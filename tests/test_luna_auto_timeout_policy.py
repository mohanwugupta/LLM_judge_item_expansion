import json
import sqlite3

import pytest

from leuven_expansion import luna_automated as auto
from leuven_expansion import luna_throughput as fast
from leuven_expansion import luna_automatic_recovery as recovery

AUTH = dict(
    authorized_by="user",
    date="2026-11-23",
    record="Apply bounded recovery automatically across stages",
)
KEYS = {
    "resolve": "ISC0000",
    "generate": "ISC0000:v3:A:0",
    "classify_initial": "a" * 64,
    "adjudicate": "b" * 64,
}
ROLES = {
    "resolve": "resolution",
    "generate": "generation",
    "classify_initial": "classification",
    "adjudicate": "adjudication",
}


def prepare(tmp_path, monkeypatch):
    cfg = auto.config()
    cfg["budget_ledger"] = str(tmp_path / "budget/accounting.sqlite3")
    monkeypatch.setattr(auto, "config", lambda: cfg)
    out = tmp_path / "isc_stage1_luna_automated_fixture"
    auto.prepare(out)
    ledger = tmp_path / "budget/accounting.sqlite3"
    auto.Journal(ledger, cap=50)
    return out, ledger


def timeout(out, ledger, stage):
    def fail(payload):
        raise TimeoutError("fixture")

    api = auto.hosted.PaidBackend(
        out, ledger, auto.config(), transport=fail, counter=lambda p: 100, pace=False
    )
    unit = f"automated:{stage}:{KEYS[stage]}:attempt0"
    with pytest.raises(auto.hosted.RunHalted):
        api.scope(unit, ROLES[stage]).generate("s", "u")
    with sqlite3.connect(ledger) as db:
        row = db.execute("SELECT * FROM jobs WHERE state='unknown'").fetchone()
    return row


@pytest.mark.parametrize("stage", list(KEYS))
def test_policy_covers_all_four_stages_with_reserved_liability(
    tmp_path, monkeypatch, stage
):
    out, ledger = prepare(tmp_path, monkeypatch)
    row = timeout(out, ledger, stage)
    before = auto.Journal(ledger, cap=50).report()
    recovery.enable_automatic_policy(out, ledger, authorization=AUTH)
    records = recovery.recover_pending_timeouts(out, ledger)
    assert len(records) == 1 and records[0]["stage"] == stage
    assert records[0]["replacement_unit"].endswith(":attempt1")
    assert records[0]["authorization"]["policy_sha256"]
    after = auto.Journal(ledger, cap=50).report()
    assert (
        after["reserved"] == before["reserved"] and after["n_jobs"] == before["n_jobs"]
    )
    assert after["cap"] == 50 and not (ledger.parent / "HALT.json").exists()
    assert recovery.recover_pending_timeouts(out, ledger) == []


def test_automatic_recovery_requires_installed_explicit_policy(tmp_path, monkeypatch):
    out, ledger = prepare(tmp_path, monkeypatch)
    row = timeout(out, ledger, "classify_initial")
    with pytest.raises(ValueError, match="policy"):
        recovery.recover_pending_timeouts(out, ledger)
    assert auto.Journal(ledger, cap=50).state(row[0]) == "unknown"


def test_simultaneous_timeouts_share_one_atomic_backup(tmp_path, monkeypatch):
    out, ledger = prepare(tmp_path, monkeypatch)
    row = timeout(out, ledger, "classify_initial")
    req = json.loads(row[4])
    receipt = json.loads(row[5])
    req["unit"] = "automated:classify_initial:" + "c" * 64 + ":attempt0"
    lid = auto.task.digest(dict(scope=req["scope"], unit=req["unit"], slot=0))
    receipt["request"] = req
    journal = auto.Journal(ledger, cap=50)
    journal.reserve(lid, row[1] / 1e12, req)
    journal.mark_sent(lid)
    journal.finish(lid, receipt, cost=None)
    auto.task.freeze(out / "receipts" / (lid + ".json"), receipt)
    before = journal.report()
    recovery.enable_automatic_policy(out, ledger, authorization=AUTH)
    records = recovery.recover_pending_timeouts(out, ledger)
    assert len(records) == 2 and len({r["backup_path"] for r in records}) == 1
    assert journal.report()["reserved"] == before["reserved"]
    assert journal.report()["states"] == {"abandoned_reserved": 2}
    assert not (ledger.parent / "HALT.json").exists()


def test_non_timeout_liability_stays_blocked(tmp_path, monkeypatch):
    out, ledger = prepare(tmp_path, monkeypatch)
    row = timeout(out, ledger, "generate")
    receipt = json.loads(row[5])
    receipt["error_class"] = "ConnectionResetError"
    with sqlite3.connect(ledger) as db:
        db.execute(
            "UPDATE jobs SET response=? WHERE id=?", (json.dumps(receipt), row[0])
        )
    recovery.enable_automatic_policy(out, ledger, authorization=AUTH)
    with pytest.raises(ValueError, match="timeout"):
        recovery.recover_pending_timeouts(out, ledger)
    assert auto.Journal(ledger, cap=50).state(row[0]) == "unknown"
    assert (ledger.parent / "HALT.json").exists()


@pytest.mark.parametrize("replacement_times_out", [False, True])
def test_runner_automatically_resumes_once_but_never_third_attempt(
    tmp_path, monkeypatch, replacement_times_out
):
    out, ledger = prepare(tmp_path, monkeypatch)
    recovery.enable_automatic_policy(out, ledger, authorization=AUTH)
    paid = []
    runs = []

    def transport(payload):
        paid.append(payload)
        if len(paid) == 1 or replacement_times_out:
            raise TimeoutError("fixture")
        return dict(
            id="replacement",
            model="gpt-6-luna",
            status="completed",
            output=[dict(content=[dict(type="output_text", text="ok")])],
            usage=dict(input_tokens=100, output_tokens=50),
        )

    def scientific_main(argv):
        runs.append(argv)
        api = auto.hosted.PaidBackend(
            out,
            ledger,
            auto.config(),
            transport=transport,
            counter=lambda p: 100,
            pace=False,
        )
        try:
            raw, meta = api.scope(
                "automated:classify_initial:" + "a" * 64 + ":attempt0", "classification"
            ).generate("s", "u")
            assert meta["timeout_replacement_of_request_id"]
            return 0
        except auto.hosted.RunHalted:
            return 2

    monkeypatch.setattr(auto, "main", scientific_main)
    code = fast.main(["--stage", "run", "--live", "--output-dir", str(out)])
    assert code == (2 if replacement_times_out else 0)
    assert len(runs) == 2 and len(paid) == 2
    report = auto.Journal(ledger, cap=50).report()
    assert report["n_jobs"] == 2 and report["cap"] == 50
    assert report["states"].get("abandoned_reserved") == 1
    if replacement_times_out:
        assert (
            report["states"]["unknown"] == 1 and (ledger.parent / "HALT.json").exists()
        )
    else:
        finished = json.loads(
            next((out / "runtime_sessions").glob("*.finished.json")).read_text()
        )
        assert (
            finished["run_attempts"] == 2 and len(finished["timeout_recoveries"]) == 1
        )


def test_policy_is_scoped_and_immutable(tmp_path, monkeypatch):
    out, ledger = prepare(tmp_path, monkeypatch)
    policy = recovery.enable_automatic_policy(out, ledger, authorization=AUTH)
    assert recovery.load_automatic_policy(out, ledger) == policy
    assert recovery.load_automatic_policy(tmp_path / "different", ledger) is None
    with pytest.raises(ValueError):
        recovery.enable_automatic_policy(
            out, ledger, authorization=dict(AUTH, record="different approval")
        )


def test_batch_failure_rolls_back_every_timeout(tmp_path, monkeypatch):
    out, ledger = prepare(tmp_path, monkeypatch)
    row = timeout(out, ledger, "generate")
    req = json.loads(row[4])
    receipt = json.loads(row[5])
    req["unit"] = "automated:generate:ISC0001:v3:A:0:attempt0"
    lid = auto.task.digest(dict(scope=req["scope"], unit=req["unit"], slot=0))
    receipt["request"] = req
    journal = auto.Journal(ledger, cap=50)
    journal.reserve(lid, row[1] / 1e12, req)
    journal.mark_sent(lid)
    journal.finish(lid, receipt, cost=None)
    auto.task.freeze(out / "receipts" / (lid + ".json"), receipt)
    before = journal.report()
    recovery.enable_automatic_policy(out, ledger, authorization=AUTH)
    original = recovery.manual._validate_record
    validated = []

    def fail_second(db, record):
        validated.append(record["request_id"])
        if len(validated) == 2:
            raise ValueError("injected second-record failure")
        return original(db, record)

    monkeypatch.setattr(recovery.manual, "_validate_record", fail_second)
    with pytest.raises(ValueError, match="injected"):
        recovery.recover_pending_timeouts(out, ledger)
    assert journal.report() == before and (ledger.parent / "HALT.json").exists()


def test_interrupted_archive_finishes_locally_without_more_reservations(
    tmp_path, monkeypatch
):
    out, ledger = prepare(tmp_path, monkeypatch)
    row = timeout(out, ledger, "classify_initial")
    recovery.enable_automatic_policy(out, ledger, authorization=AUTH)
    archive = recovery.manual._archive_halt

    def interrupted(*args):
        raise OSError("interrupted archive")

    monkeypatch.setattr(recovery.manual, "_archive_halt", interrupted)
    with pytest.raises(OSError):
        recovery.recover_pending_timeouts(out, ledger)
    before = auto.Journal(ledger, cap=50).report()
    assert before["states"] == {"abandoned_reserved": 1}
    monkeypatch.setattr(recovery.manual, "_archive_halt", archive)
    records = recovery.recover_pending_timeouts(out, ledger)
    assert len(records) == 1 and auto.Journal(ledger, cap=50).report() == before
    assert not (ledger.parent / "HALT.json").exists()


def test_sent_calls_are_not_treated_as_safe_timeouts(tmp_path, monkeypatch):
    out, ledger = prepare(tmp_path, monkeypatch)
    row = timeout(out, ledger, "resolve")
    with sqlite3.connect(ledger) as db:
        db.execute("UPDATE jobs SET state='sent' WHERE id=?", (row[0],))
    recovery.enable_automatic_policy(out, ledger, authorization=AUTH)
    with pytest.raises(ValueError):
        recovery.recover_pending_timeouts(out, ledger)
    assert auto.Journal(ledger, cap=50).state(row[0]) == "sent"
    assert (ledger.parent / "HALT.json").exists()


def test_policy_cannot_lose_its_authorization_record(tmp_path, monkeypatch):
    out, ledger = prepare(tmp_path, monkeypatch)
    policy = recovery.enable_automatic_policy(out, ledger, authorization=AUTH)
    policy["authorization"]["record"] = ""
    auto.task.atomic_json(recovery.policy_path(out, ledger), policy)
    with pytest.raises(ValueError, match="authorization"):
        recovery.load_automatic_policy(out, ledger)
