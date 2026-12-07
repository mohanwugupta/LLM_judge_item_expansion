import copy
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
import threading
import time

import pytest

from leuven_expansion import luna_automated as auto
from leuven_expansion import luna_throughput as fast


def response():
    return dict(
        id="fake",
        model="gpt-6-luna",
        status="completed",
        output=[
            dict(
                content=[
                    dict(
                        type="output_text",
                        text='{"target_word":"bee","features":["has wings"]}',
                    )
                ]
            )
        ],
        usage=dict(input_tokens=100, output_tokens=50),
    )


def backend(tmp_path, transport):
    return auto.hosted.PaidBackend(
        tmp_path / "output",
        tmp_path / "ledger.sqlite3",
        auto.config(),
        transport=transport,
        pace=False,
    )


def test_worker_override_preserves_scientific_config_and_protocol(
    tmp_path, monkeypatch
):
    auto.prepare(tmp_path)
    before = auto.protocol(tmp_path, "resolve")
    seen = []
    original = auto.task.run_units
    monkeypatch.setattr(
        auto.task, "run_units", lambda *a, **kw: seen.append(kw["workers"])
    )
    with fast.runtime_environment(workers=16) as runtime:
        assert auto.protocol(tmp_path, "resolve") == before
        auto.task.run_units(None, None, None, None, None, workers=4)
        assert auto.config()["workers"] == 4
        assert auto.config()["max_requests_per_second"] == 4
    assert seen == [16]
    assert runtime.cache.statistics()["misses"] == 0
    assert auto.protocol(tmp_path, "resolve") == before


def test_shared_counts_do_not_cache_independent_generation_samples(
    tmp_path, monkeypatch
):
    lock = threading.Lock()
    counts = []
    paid = []

    def count(self, payload):
        with lock:
            counts.append(copy.deepcopy(payload))
        time.sleep(0.03)
        return dict(input_tokens=100)

    def transport(payload):
        with lock:
            paid.append(copy.deepcopy(payload))
        return response()

    monkeypatch.setattr(auto.hosted.HostedClient, "count_transport", count)
    with fast.runtime_environment(workers=16) as runtime:
        api = backend(tmp_path, transport)

        def call(i):
            return api.scope(f"automated:generate:sample{i}:attempt0").generate(
                "system", "user"
            )

        with ThreadPoolExecutor(max_workers=16) as pool:
            results = list(pool.map(call, range(20)))
        assert len(paid) == 20 and len(counts) == 1
        assert len({json.dumps(p, sort_keys=True) for p in paid}) == 1
        assert runtime.cache.statistics()["hits"] == 19
        assert api.journal.report()["n_jobs"] == 20
        assert api.journal.report()["states"] == {"complete": 20}
        assert all(r == results[0] for r in results)


def test_native_paid_receipt_replays_unchanged_through_fast_runtime(
    tmp_path, monkeypatch
):
    paid = []
    monkeypatch.setattr(
        auto.hosted.HostedClient,
        "count_transport",
        lambda self, p: dict(input_tokens=100),
    )
    api = backend(tmp_path, lambda p: paid.append(p) or response())
    native = api.scope("automated:generate:sample0:attempt0").generate("s", "u")
    before = api.journal.report()
    with fast.runtime_environment(workers=16):
        resumed = backend(tmp_path, lambda p: pytest.fail("must replay, not dispatch"))
        assert (
            resumed.scope("automated:generate:sample0:attempt0").generate("s", "u")
            == native
        )
        assert resumed.journal.report() == before
    assert len(paid) == 1


def test_count_cache_is_payload_scoped_defensive_and_does_not_cache_errors():
    cache = fast.TokenCountCache()
    calls = []

    def compute():
        calls.append(1)
        return {"input_token_bound": 356, "exact_provider_count": True}

    value = cache.get({"model": "a"}, {"input": "one"}, compute)
    value["input_token_bound"] = 0
    assert (
        cache.get({"model": "a"}, {"input": "one"}, compute)["input_token_bound"] == 356
    )
    cache.get({"model": "b"}, {"input": "one"}, compute)
    cache.get({"model": "a"}, {"input": "two"}, compute)
    assert len(calls) == 3
    with pytest.raises(ValueError):
        cache.get(
            {}, {"bad": 1}, lambda: (_ for _ in ()).throw(ValueError("bad count"))
        )
    assert cache.get({}, {"bad": 1}, compute)["input_token_bound"] == 356
    assert len(calls) == 4


def test_stop_drains_paid_receipts_and_resume_is_at_most_once(tmp_path, monkeypatch):
    monkeypatch.setattr(
        auto.hosted.HostedClient,
        "count_transport",
        lambda self, p: dict(input_tokens=100),
    )
    entered = threading.Event()
    release = threading.Event()
    paid = []

    def transport(payload):
        paid.append(payload)
        entered.set()
        assert release.wait(5)
        return response()

    api = backend(tmp_path, transport)
    folder = tmp_path / "units"
    units = [dict(key=str(i)) for i in range(10)]

    def worker(u):
        return api.scope("automated:generate:" + u["key"] + ":attempt0").generate(
            "s", "u"
        )

    with fast.runtime_environment(workers=2) as runtime:
        with ThreadPoolExecutor(max_workers=1) as controller:
            future = controller.submit(
                auto.task.run_units,
                folder,
                "fixture",
                {"frozen": True},
                units,
                worker,
                4,
            )
            assert entered.wait(5)
            runtime.request_stop()
            release.set()
            with pytest.raises(fast.GracefulStop):
                future.result(timeout=10)
        assert not json.loads((folder / "status.json").read_text())["complete"]
        assert api.journal.report()["reserved"] == 0
        assert api.journal.report()["states"] == {"complete": len(paid)}
    already_paid = len(paid)
    assert 1 <= already_paid <= 4
    # A fresh backend must replay receipts that were paid but not stored as units.
    api = backend(tmp_path, lambda p: paid.append(p) or response())
    final = auto.task.run_units(
        folder, "fixture", {"frozen": True}, units, worker, workers=4
    )
    assert final["complete"] and final["completed"] == 10
    assert len(paid) == 10 and api.journal.report()["n_jobs"] == 10


def test_existing_unknown_liability_is_not_cleared_or_retried(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    journal = auto.Journal(path, cap=50)
    journal.reserve("unknown", 0.1, {})
    journal.mark_sent("unknown")
    with fast.runtime_environment(workers=16):
        api = backend(tmp_path, lambda p: pytest.fail("unknown liability must halt"))
        with pytest.raises(auto.hosted.RunHalted):
            api.scope("new").generate("s", "u")
    assert journal.report()["reserved"] == 0.1 and journal.state("unknown") == "sent"


def test_budget_still_blocks_paid_dispatch(tmp_path, monkeypatch):
    monkeypatch.setattr(
        auto.hosted.HostedClient,
        "count_transport",
        lambda self, p: dict(input_tokens=100),
    )
    journal = auto.Journal(tmp_path / "ledger.sqlite3", cap=50)
    journal.reserve("prior", 49.9999, {})
    with fast.runtime_environment(workers=16):
        api = backend(tmp_path, lambda p: pytest.fail("insufficient budget"))
        with pytest.raises(auto.hosted.RunHalted):
            api.scope("new").generate("s", "u")
    assert journal.report()["n_jobs"] == 1 and journal.report()["cap"] == 50


def test_resume_verification_rejects_changed_protocol(tmp_path):
    auto.prepare(tmp_path)
    folder = tmp_path / "production/resolve/0000"
    folder.mkdir(parents=True)
    record = auto.protocol(tmp_path, "resolve")
    auto.task.freeze(folder / "protocol.json", record)
    assert fast.verify_resume_protocols(tmp_path)
    record["config"]["workers"] = 99
    auto.task.atomic_json(folder / "protocol.json", record)
    with pytest.raises(ValueError, match="protocol"):
        fast.verify_resume_protocols(tmp_path)


def test_runtime_records_are_append_only_and_separate_from_science(
    tmp_path, monkeypatch
):
    auto.prepare(tmp_path)
    monkeypatch.setattr(auto, "main", lambda argv: 0)
    for _ in range(2):
        assert (
            fast.main(
                [
                    "--stage",
                    "preflight",
                    "--output-dir",
                    str(tmp_path),
                    "--workers",
                    "16",
                ]
            )
            == 0
        )
    records = list((tmp_path / "runtime_sessions").glob("*.started.json"))
    assert len(records) == 2
    for path in records:
        value = json.loads(path.read_text())
        assert value["workers"] == 16 and value["requests_per_second"] == 4
        assert value["response_cache_enabled"] is False
        assert value["launcher_sha256"] == auto.task.sha(fast.__file__)
    assert auto.config()["workers"] == 4


def test_signals_request_cooperative_stop_and_restore_handlers():
    import signal

    runtime = fast.Runtime(16)
    previous = signal.getsignal(signal.SIGINT)
    with fast.stop_signals(runtime):
        handler = signal.getsignal(signal.SIGINT)
        handler(signal.SIGINT, None)
        assert runtime.stopping.is_set()
    assert signal.getsignal(signal.SIGINT) == previous


def test_active_stage_lock_is_never_bypassed(tmp_path):
    stage = tmp_path / "production/generate/0000"
    with auto.task.lock(stage):
        with pytest.raises(ValueError, match="still running"):
            fast.assert_idle(tmp_path)
    fast.assert_idle(tmp_path)


def test_cli_stop_exit_records_drain_without_changing_scientific_files(
    tmp_path, monkeypatch
):
    auto.prepare(tmp_path)
    before = auto.task.sha(tmp_path / "automation_config.json")

    def stop(argv):
        raise fast.GracefulStop()

    monkeypatch.setattr(auto, "main", stop)
    assert (
        fast.main(
            [
                "--stage",
                "run",
                "--live",
                "--workers",
                "16",
                "--output-dir",
                str(tmp_path),
            ]
        )
        == 130
    )
    finished = list((tmp_path / "runtime_sessions").glob("*.finished.json"))
    assert len(finished) == 1
    assert json.loads(finished[0].read_text())["exit_code"] == 130
    assert auto.task.sha(tmp_path / "automation_config.json") == before


def test_count_cache_evicts_completed_entries():
    cache = fast.TokenCountCache(max_entries=2)
    for i in range(4):
        cache.get({}, dict(i=i), lambda: dict(input_token_bound=356))
    assert cache.statistics()["entries"] == 2
