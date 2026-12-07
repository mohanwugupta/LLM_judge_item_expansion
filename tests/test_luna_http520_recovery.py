import json
import sqlite3
import urllib.error
from io import BytesIO

import pytest

from leuven_expansion import luna_automated as auto
from leuven_expansion import luna_automatic_recovery as recovery
from leuven_expansion import luna_throughput as fast

AUTH = dict(authorized_by="user", date="2026-11-24",
            record="Allow bounded HTTP 520 recovery; retain full original liability and total $50 cap")


def fixture(tmp_path, monkeypatch):
    cfg = auto.config()
    ledger = tmp_path / "budget/accounting.sqlite3"
    cfg["budget_ledger"] = str(ledger)
    monkeypatch.setattr(auto, "config", lambda: cfg)
    out = tmp_path / "isc_stage1_luna_automated_fixture"
    auto.prepare(out)
    auto.Journal(ledger, cap=50)
    recovery.enable_automatic_policy(out, ledger, authorization=AUTH)
    return out, ledger


def fail(out, ledger, status=520, attempt=0):
    def transport(payload):
        raise urllib.error.HTTPError("https://fixture.invalid", status, "gateway", {}, BytesIO(b""))

    api = auto.hosted.PaidBackend(out, ledger, auto.config(), transport=transport,
                                  counter=lambda p: 100, pace=False)
    key = "automated:classify_initial:" + "a" * 64 + f":attempt{attempt}"
    with pytest.raises(auto.hosted.RunHalted):
        api.scope(key, "classification").generate("s", "u")
    with sqlite3.connect(ledger) as db:
        return db.execute("SELECT * FROM jobs WHERE state='unknown'").fetchone()


def test_explicit_new_policy_required_without_rewriting_timeout_approval(tmp_path, monkeypatch):
    out, ledger = fixture(tmp_path, monkeypatch)
    original_policy = recovery.policy_path(out, ledger).read_bytes()
    row = fail(out, ledger)
    before = auto.Journal(ledger, cap=50).report()
    with pytest.raises(ValueError): recovery.recover_pending_timeouts(out, ledger)
    assert auto.Journal(ledger, cap=50).report() == before
    policy = recovery.enable_http520_policy(out, ledger, authorization=AUTH)
    records = recovery.recover_pending_timeouts(out, ledger)
    assert recovery.policy_path(out, ledger).read_bytes() == original_policy
    assert records[0]["recovery_kind"] == "unknown_http520"
    assert records[0]["http_status"] == 520
    assert records[0]["gateway_authorization"]["policy_sha256"]
    assert policy["authorization"] == AUTH
    assert records[0]["replacement_unit"].endswith(":attempt1")
    after = auto.Journal(ledger, cap=50).report()
    assert after["cap"] == 50 and after["n_jobs"] == before["n_jobs"]
    assert after["reserved"] == before["reserved"] and after["settled"] == 0
    assert after["states"] == {"abandoned_reserved": 1}
    assert not (ledger.parent / "HALT.json").exists()
    assert recovery.recover_pending_timeouts(out, ledger) == []
    assert fast.recovery.load_routes(ledger, policy["scope"])[json.loads(row[4])["unit"]]


@pytest.mark.parametrize("case", ["other_status", "known_response", "usage", "second_attempt", "sent", "mismatched_request", "quota", "unrelated_halt"])
def test_narrow_policy_never_releases_other_uncertainty(tmp_path, monkeypatch, case):
    out, ledger = fixture(tmp_path, monkeypatch)
    recovery.enable_http520_policy(out, ledger, authorization=AUTH)
    row = fail(out, ledger, status=502 if case == "other_status" else 520,
               attempt=1 if case == "second_attempt" else 0)
    receipt = json.loads(row[5])
    if case == "known_response": receipt["raw_response"] = {"id": "known"}
    if case == "usage": receipt["metadata"] = dict(input_tokens=10)
    if case == "mismatched_request": receipt["request"]["unit"] = "different"
    if case == "quota": receipt["quota_exhausted"] = True
    with sqlite3.connect(ledger) as db:
        db.execute("UPDATE jobs SET response=?,state=? WHERE id=?", (
            json.dumps(receipt), "sent" if case == "sent" else "unknown", row[0]))
    auto.task.atomic_json(out / "receipts" / (row[0] + ".json"), receipt)
    if case == "unrelated_halt": auto.task.atomic_json(ledger.parent / "HALT.json", dict(reason="Identity mismatch"))
    before = auto.Journal(ledger, cap=50).report()
    with pytest.raises(ValueError): recovery.recover_pending_timeouts(out, ledger)
    assert auto.Journal(ledger, cap=50).report() == before
    assert (ledger.parent / "HALT.json").exists()


def test_runner_replays_paid_success_then_dispatches_only_one_labeled_replacement(tmp_path, monkeypatch):
    out, ledger = fixture(tmp_path, monkeypatch)
    recovery.enable_http520_policy(out, ledger, authorization=AUTH)
    calls = []

    def transport(payload):
        calls.append(payload)
        if len(calls) == 1:
            raise urllib.error.HTTPError("https://fixture.invalid", 520, "gateway", {}, BytesIO(b""))
        return dict(id="replacement", model=auto.config()["model_id"], status="completed",
                    usage=dict(input_tokens=100, output_tokens=50),
                    output=[dict(content=[dict(type="output_text", text="ok")])])

    def pipeline(args):
        api = auto.hosted.PaidBackend(out, ledger, auto.config(), transport=transport,
                                      counter=lambda p: 100, pace=False)
        try:
            raw, metadata = api.scope("automated:classify_initial:" + "a" * 64 + ":attempt0", "classification").generate("s", "u")
            assert raw == "ok" and metadata["replacement_origin_http_status"] == 520
            return 0
        except auto.hosted.RunHalted: return 2

    monkeypatch.setattr(auto, "main", pipeline)
    assert fast.main(["--stage", "run", "--live", "--output-dir", str(out)]) == 0
    assert len(calls) == 2
    before = auto.Journal(ledger, cap=50).report()
    assert fast.main(["--stage", "run", "--live", "--output-dir", str(out)]) == 0
    assert len(calls) == 2 and auto.Journal(ledger, cap=50).report() == before


def test_policy_is_immutable_scoped_and_checked_before_route_replay(tmp_path, monkeypatch):
    out, ledger = fixture(tmp_path, monkeypatch)
    recovery.enable_http520_policy(out, ledger, authorization=AUTH)
    row = fail(out, ledger)
    recovery.recover_pending_timeouts(out, ledger)
    assert recovery.load_http520_policy(tmp_path / "different", ledger) is None
    with pytest.raises(ValueError):
        recovery.enable_http520_policy(out, ledger, authorization=dict(AUTH, record="changed"))
    recovery.http520_policy_path(out, ledger).unlink()
    api = auto.hosted.PaidBackend(out, ledger, auto.config(), transport=lambda p: pytest.fail("no unapproved replay"), pace=False)
    with fast.runtime_environment():
        with pytest.raises(ValueError, match="authorization"):
            api.scope(json.loads(row[4])["unit"], "classification")
