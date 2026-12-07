import json
import sqlite3

import pytest

from leuven_expansion import luna_automated as auto
from leuven_expansion import luna_automatic_recovery as automatic
from leuven_expansion import luna_classification_fallback as fallback
from leuven_expansion import luna_local_storage as storage
from leuven_expansion import luna_receipt_recovery as recovery
from leuven_expansion import luna_throughput as fast


def interrupted(tmp_path, monkeypatch):
    out = tmp_path / "run"
    ledger = tmp_path / "budget/accounting.sqlite3"
    response = dict(
        id="resp-fixture", model=auto.config()["model_id"], status="completed",
        service_tier="default", usage=dict(input_tokens=100, output_tokens=50),
        output=[dict(content=[dict(type="output_text", text="invalid labels")])],
    )
    api = auto.hosted.PaidBackend(
        out, ledger, auto.config(), transport=lambda p: response,
        counter=lambda p: 100, pace=False,
    )
    monkeypatch.setattr(api.journal, "finish", lambda *a, **kw: (_ for _ in ()).throw(sqlite3.OperationalError("disk I/O error")))
    with pytest.raises(auto.hosted.RunHalted, match="write interrupted"):
        api.scope("automated:classify_initial:fixture:attempt0", "classification").generate("s", "u")
    return out, ledger


def test_saved_receipt_settles_without_api_or_accepting_invalid_labels(tmp_path, monkeypatch):
    out, ledger = interrupted(tmp_path, monkeypatch)
    before = auto.Journal(ledger, cap=50).report()
    records = recovery.reconcile(out, ledger, auto.config())
    assert len(records) == 1 and records[0]["provider_calls"] == 0
    journal = auto.Journal(ledger, cap=50)
    assert journal.report()["cap"] == 50
    assert journal.report()["n_jobs"] == before["n_jobs"]
    assert journal.report()["states"] == {"complete": 1}
    api = auto.hosted.PaidBackend(out, ledger, auto.config(), transport=lambda p: pytest.fail("no API"), pace=False)
    assert api.scope("automated:classify_initial:fixture:attempt0", "classification").generate("s", "u")[0] == "invalid labels"
    assert recovery.reconcile(out, ledger, auto.config()) == []
    with sqlite3.connect(ledger) as db:
        assert db.execute("SELECT COUNT(*) FROM receipt_reconciliations").fetchone()[0] == 1


@pytest.mark.parametrize("corruption", ["request", "usage", "cost", "model", "fatal", "raw_text", "metadata"])
def test_mismatched_receipt_never_releases_liability(tmp_path, monkeypatch, corruption):
    out, ledger = interrupted(tmp_path, monkeypatch)
    path = next((out / "receipts").glob("*.json"))
    value = json.loads(path.read_text())
    if corruption == "request": value["request"]["unit"] = "other"
    if corruption == "usage": value["raw_response"].pop("usage")
    if corruption == "cost": value["settlement_upper_usd"] = 0
    if corruption == "model": value["raw_response"]["model"] = "other"
    if corruption == "fatal": value["fatal"] = True
    if corruption == "raw_text": value["raw_text"] = "invented answer"
    if corruption == "metadata": value["metadata"]["response_model"] = "other"
    path.write_text(json.dumps(value))
    before = auto.Journal(ledger, cap=50).report()
    with pytest.raises(ValueError): recovery.reconcile(out, ledger, auto.config())
    assert auto.Journal(ledger, cap=50).report() == before


def test_relocation_preserves_rows_receipts_policy_identity_and_single_authority(tmp_path, monkeypatch):
    out, ledger = interrupted(tmp_path / "cloud", monkeypatch)
    auth = dict(authorized_by="user", date="2026-11-24", record="fixture")
    automatic.enable_automatic_policy(out, ledger, authorization=auth)
    fallback.enable_policy(out, ledger, authorization=auth)
    policies = [automatic.policy_path(out, ledger), fallback.policy_path(out, ledger)]
    policy_bytes = [p.read_bytes() for p in policies]
    before = auto.Journal(ledger, cap=50).report()
    receipt_bytes = next((out / "receipts").glob("*.json")).read_bytes()
    manifest = tmp_path / "cloud/relocation.json"
    record = storage.relocate(out, ledger, tmp_path / "local", manifest)
    assert out.is_symlink() and ledger.parent.is_symlink()
    assert auto.Journal(ledger, cap=50).report() == before
    assert next((out / "receipts").glob("*.json")).read_bytes() == receipt_bytes
    assert automatic.load_automatic_policy(out, ledger)
    assert fallback.load_policy(out, ledger.resolve())
    assert [p.read_bytes() for p in policies] == policy_bytes
    assert storage.relocate(out, ledger, tmp_path / "local", manifest) == record
    recovery.reconcile(out, ledger, auto.config())
    assert auto.Journal(ledger.resolve(), cap=50).report()["states"] == {"complete": 1}
    with sqlite3.connect(ledger) as db:
        db.execute("BEGIN EXCLUSIVE")
        db.execute("INSERT INTO metadata VALUES ('probe','1')")
        assert ledger.resolve().with_name("accounting.sqlite3-journal").exists()
        db.rollback()
    snapshot = storage.snapshot(out, ledger, tmp_path / "snapshots")
    assert snapshot["sha256"] == auto.task.sha(snapshot["archive"])


def test_refuses_nonempty_destination_and_does_not_move_live_locked_output(tmp_path, monkeypatch):
    out, ledger = interrupted(tmp_path / "cloud", monkeypatch)
    local = tmp_path / "local"
    local.mkdir()
    (local / "user-file").write_text("preserve")
    with pytest.raises(ValueError): storage.relocate(out, ledger, local, tmp_path / "manifest.json")
    assert not out.is_symlink() and ledger.exists()
    assert (local / "user-file").read_text() == "preserve"


def test_live_stage_lock_prevents_migration(tmp_path, monkeypatch):
    out, ledger = interrupted(tmp_path / "cloud", monkeypatch)
    with auto.task.lock(out / "production/classify_initial/0000"):
        with pytest.raises(ValueError, match="owns this shard"):
            storage.relocate(out, ledger, tmp_path / "local", tmp_path / "manifest.json")
    assert not out.is_symlink() and ledger.exists()


def test_interrupted_rename_is_resumable_without_copying_ledger(tmp_path, monkeypatch):
    out, ledger = interrupted(tmp_path / "cloud", monkeypatch)
    original = storage.os.rename
    calls = []

    def fail_second(a, b):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("fixture interruption")
        return original(a, b)

    monkeypatch.setattr(storage.os, "rename", fail_second)
    with pytest.raises(OSError, match="interruption"):
        storage.relocate(out, ledger, tmp_path / "local", tmp_path / "manifest.json")
    monkeypatch.setattr(storage.os, "rename", original)
    record = storage.relocate(out, ledger, tmp_path / "local", tmp_path / "manifest.json")
    assert record["status"] == "complete" and out.is_symlink() and ledger.parent.is_symlink()
    assert auto.Journal(ledger, cap=50).report()["states"] == {"sent": 1}


def test_preflight_controller_settles_receipt_before_check_without_paid_calls(tmp_path, monkeypatch):
    out, ledger = interrupted(tmp_path, monkeypatch)
    cfg = auto.config()
    cfg["budget_ledger"] = str(ledger)
    monkeypatch.setattr(auto, "config", lambda: cfg)
    monkeypatch.setattr(fast, "verify_resume_protocols", lambda p: {})

    def preflight(args):
        assert auto.Journal(ledger, cap=50).report()["states"] == {"complete": 1}
        return 0

    monkeypatch.setattr(auto, "main", preflight)
    assert fast.main(["--stage", "preflight", "--output-dir", str(out)]) == 0


def test_reconciliation_preserves_unrelated_unknown_reservations(tmp_path, monkeypatch):
    out, ledger = interrupted(tmp_path, monkeypatch)
    journal = auto.Journal(ledger, cap=50)
    journal.reserve("unrelated", .01, dict(scope="other"))
    journal.mark_sent("unrelated")
    journal.finish("unrelated", dict(error_class="TimeoutError"), cost=None)
    recovery.reconcile(out, ledger, auto.config())
    assert journal.report()["states"] == {"complete": 1, "unknown": 1}
    assert journal.report()["reserved"] == .01


def test_controller_recovers_interrupted_settlement_within_same_invocation(tmp_path, monkeypatch):
    cfg = auto.config()
    ledger = tmp_path / "budget/accounting.sqlite3"
    cfg["budget_ledger"] = str(ledger)
    monkeypatch.setattr(auto, "config", lambda: cfg)
    out = tmp_path / "run"
    auto.Journal(ledger, cap=50)
    automatic.enable_automatic_policy(out, ledger, authorization=dict(
        authorized_by="user", date="2026-11-24", record="fixture"))
    monkeypatch.setattr(fast, "verify_resume_protocols", lambda p: {})
    calls = []

    def pipeline(args):
        calls.append(1)
        if len(calls) == 1:
            interrupted(tmp_path, monkeypatch)
            return 2
        assert auto.Journal(ledger, cap=50).report()["states"] == {"complete": 1}
        return 0

    monkeypatch.setattr(auto, "main", pipeline)
    assert fast.main(["--stage", "run", "--live", "--output-dir", str(out)]) == 0
    assert len(calls) == 2


def test_unrelated_output_cannot_trigger_snapshot_of_shared_live_ledger(tmp_path, monkeypatch):
    out, ledger = interrupted(tmp_path / "cloud", monkeypatch)
    storage.relocate(out, ledger, tmp_path / "local", tmp_path / "manifest.json")
    recovery.reconcile(out, ledger, auto.config())
    cfg = auto.config()
    cfg["budget_ledger"] = str(ledger)
    monkeypatch.setattr(auto, "config", lambda: cfg)
    monkeypatch.setattr(fast, "verify_resume_protocols", lambda p: {})
    monkeypatch.setattr(auto, "main", lambda args: 0)
    monkeypatch.setattr(storage, "snapshot", lambda *a, **kw: pytest.fail("unrelated output"))
    assert fast.main(["--stage", "run", "--live", "--output-dir", str(tmp_path / "unrelated")]) == 0
