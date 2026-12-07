import json
from pathlib import Path
import sqlite3

import pytest

from leuven_expansion import luna_automated as auto
from leuven_expansion import luna_throughput as fast
from leuven_expansion import luna_timeout_recovery as recovery


AUTH = dict(
    authorized_by="user",
    date="2026-11-23",
    record="Keep the reservation and allow a labeled replacement",
)
UNIT = "automated:generate:ISC0000:v3:A:0:attempt0"


def setup_timeout(tmp_path):
    output = tmp_path / "isc_stage1_luna_automated_fixture"
    auto.prepare(output)
    ledger = tmp_path / "budget/accounting.sqlite3"

    def timeout(payload):
        raise TimeoutError("fixture")

    api = auto.hosted.PaidBackend(
        output,
        ledger,
        auto.config(),
        transport=timeout,
        counter=lambda p: 100,
        pace=False,
    )
    with pytest.raises(auto.hosted.RunHalted):
        api.scope(UNIT).generate("s", "u")
    with sqlite3.connect(ledger) as db:
        row = db.execute("SELECT * FROM jobs").fetchone()
    return output, ledger, row


def authorize(output, ledger, lid):
    return recovery.authorize_timeout(output, ledger, lid, authorization=AUTH)


def reply(payload):
    return dict(
        id="replacement-response",
        model="gpt-6-luna",
        status="completed",
        output=[dict(content=[dict(type="output_text", text="replacement")])],
        usage=dict(input_tokens=100, output_tokens=50),
    )


def test_authorization_preserves_unknown_charge_payload_and_cap(tmp_path):
    output, ledger, before = setup_timeout(tmp_path)
    report = auto.Journal(ledger, cap=50).report()
    event = authorize(output, ledger, before[0])
    with sqlite3.connect(ledger) as db:
        after = db.execute("SELECT * FROM jobs").fetchone()
    assert after[0:3] == before[0:3] and after[4:] == before[4:]
    assert after[3] == "abandoned_reserved" and after[2] is None
    current = auto.Journal(ledger, cap=50).report()
    assert current["cap"] == 50 and current["n_jobs"] == report["n_jobs"]
    assert (
        current["reserved"] == report["reserved"]
        and current["settled"] == report["settled"]
    )
    assert event["replacement_unit"].endswith(":attempt1")
    assert event["authorization"] == AUTH
    assert not (ledger.parent / "HALT.json").exists()
    assert Path(event["halt_archive"]).exists()
    with sqlite3.connect(event["backup_path"]) as db:
        assert db.execute("SELECT state FROM jobs").fetchone()[0] == "unknown"


def test_authorization_is_idempotent_and_routes_survive_new_runtime(tmp_path):
    output, ledger, row = setup_timeout(tmp_path)
    event = authorize(output, ledger, row[0])
    assert authorize(output, ledger, row[0]) == event
    with sqlite3.connect(ledger) as db:
        assert db.execute("SELECT COUNT(*) FROM timeout_recoveries").fetchone()[0] == 1
    routes = recovery.load_routes(ledger, event["scope"])
    assert routes[UNIT]["replacement_unit"] == UNIT[:-1] + "1"


def test_one_labeled_replacement_and_then_free_replay(tmp_path):
    output, ledger, row = setup_timeout(tmp_path)
    event = authorize(output, ledger, row[0])
    paid = []
    before = auto.Journal(ledger, cap=50).report()
    for _ in range(2):
        with fast.runtime_environment(workers=16):
            api = auto.hosted.PaidBackend(
                output,
                ledger,
                auto.config(),
                transport=lambda p: paid.append(p) or reply(p),
                counter=lambda p: 100,
                pace=False,
            )
            raw, meta = api.scope(UNIT).generate("s", "u")
            assert raw == "replacement"
            assert meta["timeout_replacement_of_request_id"] == row[0]
            assert meta["replacement_request_id"] == event["replacement_request_id"]
    report = auto.Journal(ledger, cap=50).report()
    assert len(paid) == 1 and report["n_jobs"] == 2
    assert (
        report["reserved"] == before["reserved"]
        and report["settled"] > before["settled"]
    )
    assert auto.Journal(ledger, cap=50).mark_sent(row[0]) is False


def test_other_unknown_liability_prevents_clearing_halt(tmp_path):
    output, ledger, row = setup_timeout(tmp_path)
    journal = auto.Journal(ledger, cap=50)
    journal.reserve("other", 0.1, {})
    journal.mark_sent("other")
    journal.finish("other", {}, cost=None)
    with pytest.raises(ValueError, match="Other"):
        authorize(output, ledger, row[0])
    assert journal.state(row[0]) == "unknown"
    assert (ledger.parent / "HALT.json").exists()


def test_replacement_timeout_does_not_get_a_third_attempt(tmp_path):
    output, ledger, row = setup_timeout(tmp_path)
    event = authorize(output, ledger, row[0])

    def timeout(p):
        raise TimeoutError("second timeout")

    with fast.runtime_environment(workers=16):
        api = auto.hosted.PaidBackend(
            output,
            ledger,
            auto.config(),
            transport=timeout,
            counter=lambda p: 100,
            pace=False,
        )
        with pytest.raises(auto.hosted.RunHalted):
            api.scope(UNIT).generate("s", "u")
    journal = auto.Journal(ledger, cap=50)
    assert journal.report()["n_jobs"] == 2
    with pytest.raises(ValueError, match="attempt0"):
        authorize(output, ledger, event["replacement_request_id"])
    assert (ledger.parent / "HALT.json").exists()
    assert journal.report()["states"] == {"abandoned_reserved": 1, "unknown": 1}


def test_missing_authorization_or_unrelated_halt_is_not_bypassed(tmp_path):
    output, ledger, row = setup_timeout(tmp_path)
    with pytest.raises(ValueError, match="authorization"):
        recovery.authorize_timeout(output, ledger, row[0], authorization={})
    auto.task.atomic_json(
        ledger.parent / "HALT.json", dict(reason="unrelated safety failure")
    )
    with pytest.raises(ValueError, match="HALT"):
        authorize(output, ledger, row[0])
    assert auto.Journal(ledger, cap=50).state(row[0]) == "unknown"


def test_unknown_reservation_is_preserved_when_budget_blocks_replacement(tmp_path):
    output, ledger, row = setup_timeout(tmp_path)
    authorize(output, ledger, row[0])
    journal = auto.Journal(ledger, cap=50)
    remaining = journal.report()["remaining"]
    journal.reserve("other-reservation", remaining - 0.00001, {})
    with fast.runtime_environment(workers=16):
        api = auto.hosted.PaidBackend(
            output,
            ledger,
            auto.config(),
            transport=lambda p: pytest.fail("must not overspend"),
            counter=lambda p: 100,
            pace=False,
        )
        with pytest.raises(auto.hosted.RunHalted):
            api.scope(UNIT).generate("s", "u")
    assert journal.report()["n_jobs"] == 2 and journal.report()["cap"] == 50
    assert journal.state(row[0]) == "abandoned_reserved"


def test_replacement_may_not_change_the_original_scientific_payload(tmp_path):
    output, ledger, row = setup_timeout(tmp_path)
    authorize(output, ledger, row[0])
    paid = []
    with fast.runtime_environment(workers=16):
        api = auto.hosted.PaidBackend(
            output,
            ledger,
            auto.config(),
            transport=lambda p: paid.append(p) or reply(p),
            counter=lambda p: 100,
            pace=False,
        )
        with pytest.raises(auto.hosted.RunHalted):
            api.scope(UNIT).generate("different prompt", "u")
    assert not paid and auto.Journal(ledger, cap=50).report()["n_jobs"] == 1


def test_transaction_failure_rolls_back_without_clearing_halt(tmp_path, monkeypatch):
    output, ledger, row = setup_timeout(tmp_path)
    before = auto.Journal(ledger, cap=50).report()

    def failure(db, record):
        raise ValueError("injected validation failure")

    monkeypatch.setattr(recovery, "_validate_record", failure)
    with pytest.raises(ValueError, match="injected"):
        authorize(output, ledger, row[0])
    assert auto.Journal(ledger, cap=50).report() == before
    assert auto.Journal(ledger, cap=50).state(row[0]) == "unknown"
    assert (ledger.parent / "HALT.json").exists()


def test_attempt1_replay_never_funds_a_third_generation(tmp_path):
    output, ledger, row = setup_timeout(tmp_path)
    event = authorize(output, ledger, row[0])
    paid = []
    with fast.runtime_environment(workers=16):
        api = auto.hosted.PaidBackend(
            output,
            ledger,
            auto.config(),
            transport=lambda p: paid.append(p) or reply(p),
            counter=lambda p: 100,
            pace=False,
        )
        api.scope(UNIT).generate("s", "u")
        api.scope(event["replacement_unit"]).generate("s", "u")
    assert len(paid) == 1 and auto.Journal(ledger, cap=50).report()["n_jobs"] == 2


def test_route_record_must_match_the_preserved_original_payload(tmp_path):
    output, ledger, row = setup_timeout(tmp_path)
    record = authorize(output, ledger, row[0])
    record["original_payload"]["model"] = "different-model"
    with sqlite3.connect(ledger) as db:
        db.execute(
            "UPDATE timeout_recoveries SET record=? WHERE request_id=?",
            (json.dumps(record), row[0]),
        )
    with pytest.raises(ValueError, match="payload"):
        recovery.load_routes(ledger, record["scope"])
