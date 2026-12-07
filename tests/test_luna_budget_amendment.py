import json
import sqlite3

import pytest

from leuven_expansion.hosted_support.journal import Journal, amend_cap


AUTH = dict(
    authorized_by="user",
    date="2026-11-23",
    record="Increase total project cap to $50 including prior spending",
    total_usd=50,
)


def rows(path):
    with sqlite3.connect(path) as db:
        return db.execute("SELECT * FROM jobs ORDER BY id").fetchall()


def test_amendment_preserves_all_jobs_and_unknown_reservations(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    old = Journal(path, cap=25)
    old.reserve("paid", 1, {"payload": "original"})
    old.mark_sent("paid")
    old.finish("paid", {"raw": "original"}, cost=0.004283)
    old.reserve("held", 2, {"unknown": True})
    old.mark_sent("held")
    old.finish("held", {"uncertain": True}, cost=None)
    before = rows(path)
    record = amend_cap(
        path, old_cap=25, new_cap=50, authorization=AUTH, amendment_id="user-cap50"
    )
    assert rows(path) == before
    current = Journal(path, cap=50).report()
    assert current["settled"] == 0.004283 and current["reserved"] == 2
    assert current["remaining"] == 47.995717 and current["n_jobs"] == 2
    assert record["jobs_before_sha256"] == record["jobs_after_sha256"]
    assert record["backup_path"] and record["authorization"] == AUTH
    assert (
        amend_cap(
            path, old_cap=25, new_cap=50, authorization=AUTH, amendment_id="user-cap50"
        )
        == record
    )
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM budget_amendments").fetchone()[0] == 1


def test_missing_or_unauthorized_ledger_is_not_initialized_or_reset(tmp_path):
    path = tmp_path / "missing.sqlite3"
    with pytest.raises(ValueError):
        amend_cap(
            path, old_cap=25, new_cap=50, authorization=AUTH, amendment_id="cap50"
        )
    assert not path.exists()
    Journal(path, cap=25)
    with pytest.raises(ValueError):
        amend_cap(
            path, old_cap=25, new_cap=100, authorization=AUTH, amendment_id="cap100"
        )
    assert Journal(path, cap=25).report()["cap"] == 25


def test_authoritative_cap_and_audit_survive_reopening(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    old = Journal(path, cap=25)
    amend_cap(path, old_cap=25, new_cap=50, authorization=AUTH, amendment_id="cap50")
    old.reserve("new", 49, {"new": True})
    with pytest.raises(ValueError):
        Journal(path, cap=50).reserve("extra", 2, {"extra": True})
    assert Journal(path, cap=50).report()["reserved"] == 49
