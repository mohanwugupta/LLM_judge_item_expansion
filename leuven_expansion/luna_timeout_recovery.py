"""Authorized timeout quarantine: retain full liability, never resend attempt 0."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3

from . import luna_automated as auto
from .hosted_support.journal import SCALE, _jobs_hash
from .luna_sqlite_runtime import portable_backup

STATE = "abandoned_reserved"
HALT_REASON = "Provider accounting/identity or dispatch uncertainty"


def _hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _others_hash(db, request_id):
    rows = db.execute(
        "SELECT * FROM jobs WHERE id!=? ORDER BY id", (request_id,)
    ).fetchall()
    return _hash(json.dumps(rows, separators=(",", ":")))


def _check_other_failures(db, request_id):
    others = db.execute(
        "SELECT id FROM jobs WHERE id!=? AND (state IN ('sent','unknown','overrun') OR (state='complete' AND json_extract(response,'$.fatal')=1))",
        (request_id,),
    ).fetchall()
    if others:
        raise ValueError(
            "Other unresolved liabilities or fatal receipts remain; HALT must not be cleared"
        )


def _validate_record(db, record):
    row = db.execute(
        "SELECT * FROM jobs WHERE id=?", (record["request_id"],)
    ).fetchone()
    if (
        not row
        or row[3] != STATE
        or row[2] is not None
        or row[1] != record["reserved_units"]
        or _hash(row[4]) != record["request_sha256"]
        or _hash(row[5]) != record["response_sha256"]
    ):
        raise ValueError("Recovered timeout evidence or full reservation changed")
    request = json.loads(row[4])
    replacement = request["unit"][:-1] + "1"
    expected_id = auto.task.digest(
        dict(scope=request["scope"], unit=replacement, slot=0)
    )
    if (
        record["original_payload"] != request["payload"]
        or record["scope"] != request["scope"]
        or record["original_unit"] != request["unit"]
        or record["replacement_unit"] != replacement
        or record["replacement_request_id"] != expected_id
    ):
        raise ValueError(
            "Recovery route or payload differs from the preserved original request"
        )
    return row


def _archive_halt(db, ledger, record):
    halt = ledger.parent / "HALT.json"
    if not halt.exists():
        return
    _check_other_failures(db, record["request_id"])
    raw = halt.read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["halt_sha256"]:
        raise ValueError("HALT changed; unrelated safety holds must not be cleared")
    archive = Path(record["halt_archive"])
    if archive.exists():
        if archive.read_bytes() != raw:
            raise ValueError("HALT archive differs; preserve both records")
    else:
        with archive.open("xb") as file:
            file.write(raw)
            file.flush()
            os.fsync(file.fileno())
    if halt.read_bytes() != raw:
        raise ValueError("HALT changed before archival; leave it in place")
    halt.unlink()


def authorize_timeout(output, ledger, request_id, *, authorization):
    output, ledger = Path(output), Path(ledger)
    if (
        not ledger.is_file()
        or authorization.get("authorized_by") != "user"
        or not authorization.get("record")
        or not authorization.get("date")
        or not re.fullmatch("[a-f0-9]{64}", request_id)
    ):
        raise ValueError("Existing ledger and explicit user authorization required")
    from .luna_throughput import assert_idle, verify_resume_protocols

    assert_idle(output)
    verify_resume_protocols(output)
    with auto.task.lock(output / "runtime_control"):
        db = sqlite3.connect(ledger, timeout=30, isolation_level=None)
        db.execute("PRAGMA synchronous=FULL")
        try:
            cap = db.execute("SELECT value FROM metadata WHERE key='cap'").fetchone()
            if not cap or int(cap[0]) != 50 * SCALE:
                raise ValueError("Existing authorized total-$50 ledger required")
            exists = db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='timeout_recoveries' AND type='table'"
            ).fetchone()
            previous = (
                db.execute(
                    "SELECT record FROM timeout_recoveries WHERE request_id=?",
                    (request_id,),
                ).fetchone()
                if exists
                else None
            )
            if previous:
                record = json.loads(previous[0])
                if record["authorization"] != authorization or record[
                    "output_directory"
                ] != str(output.resolve()):
                    raise ValueError(
                        "Conflicting timeout authorization or output scope"
                    )
                _validate_record(db, record)
                auto.task.freeze(
                    Path(record["backup_path"]).parent / "authorization.json", record
                )
                _archive_halt(db, ledger, record)
                return record
            row = db.execute("SELECT * FROM jobs WHERE id=?", (request_id,)).fetchone()
            if not row:
                raise ValueError(
                    "Unknown request ID; do not initialize or manufacture a record"
                )
            request = json.loads(row[4])
            receipt = json.loads(row[5]) if row[5] else {}
            unit = request.get("unit", "")
            match = re.fullmatch(
                r"automated:generate:(ISC\d{4}):(v3|v3\.1):([ABC]):(\d+):attempt0", unit
            )
            if not match or int(match[4]) >= 20 or request.get("slot") != 0:
                raise ValueError(
                    "Only first-attempt generation timeouts (attempt0) have one remaining slot"
                )
            if request.get("scope") != auto.config()["protocol"] + ":" + output.name:
                raise ValueError("Request belongs to another output namespace")
            if (
                row[3] != "unknown"
                or row[2] is not None
                or row[1] <= 0
                or receipt.get("error_class") != "TimeoutError"
                or not receipt.get("fatal")
                or receipt.get("raw_response") is not None
                or receipt.get("settlement_upper_usd") is not None
            ):
                raise ValueError(
                    "Only an unknown timeout with no response/usage is eligible"
                )
            _check_other_failures(db, request_id)
            halt = ledger.parent / "HALT.json"
            if (
                not halt.exists()
                or json.loads(halt.read_text()).get("reason") != HALT_REASON
            ):
                raise ValueError("Matching timeout HALT evidence required")
            receipt_path = output / "receipts" / (request_id + ".json")
            if (
                not receipt_path.exists()
                or json.loads(receipt_path.read_text()) != receipt
            ):
                raise ValueError("Saved timeout receipt must match the ledger")
            folder = ledger.parent / "timeout_recoveries" / request_id
            folder.mkdir(parents=True, exist_ok=True)
            backup = folder / "accounting.before.sqlite3"
            if not backup.exists():
                with backup.open("xb"):
                    pass
                portable_backup(db, backup)
            with sqlite3.connect(f"file:{backup}?mode=ro", uri=True) as snapshot:
                before_hash = _jobs_hash(snapshot)
            db.execute("BEGIN EXCLUSIVE")
            if _jobs_hash(db) != before_hash:
                raise ValueError(
                    "Ledger changed since backup; do not overwrite or reset it"
                )
            _check_other_failures(db, request_id)
            others_before = _others_hash(db, request_id)
            replacement = unit[:-1] + "1"
            replacement_id = auto.task.digest(
                dict(scope=request["scope"], unit=replacement, slot=0)
            )
            if db.execute(
                "SELECT 1 FROM jobs WHERE id=?", (replacement_id,)
            ).fetchone():
                raise ValueError("Replacement slot already exists; do not overwrite it")
            record = dict(
                version="luna-timeout-recovery-1",
                request_id=request_id,
                original_unit=unit,
                replacement_unit=replacement,
                replacement_request_id=replacement_id,
                scope=request["scope"],
                authorization=dict(authorization),
                original_payload=request["payload"],
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                output_directory=str(output.resolve()),
                budget_cap_usd=50,
                old_state="unknown",
                new_state=STATE,
                reserved_units=row[1],
                reserved_usd=row[1] / SCALE,
                request_sha256=_hash(row[4]),
                response_sha256=_hash(row[5]),
                receipt_sha256=auto.task.sha(receipt_path),
                jobs_before_sha256=before_hash,
                other_jobs_sha256=others_before,
                backup_path=str(backup.resolve()),
                backup_sha256=auto.task.sha(backup),
                halt_archive=str((folder / "HALT.before.json").resolve()),
                halt_sha256=auto.task.sha(halt),
                policy="Keep full original liability; at most one labeled replacement in attempt1; no attempt2",
            )
            db.execute("UPDATE jobs SET state=? WHERE id=?", (STATE, request_id))
            if _others_hash(db, request_id) != others_before:
                raise ValueError("Unrelated spending records changed")
            record["jobs_after_sha256"] = _jobs_hash(db)
            db.execute(
                "CREATE TABLE IF NOT EXISTS timeout_recoveries (request_id TEXT PRIMARY KEY,record TEXT NOT NULL)"
            )
            db.execute(
                "INSERT INTO timeout_recoveries VALUES (?,?)",
                (request_id, json.dumps(record, sort_keys=True)),
            )
            _validate_record(db, record)
            db.commit()
            auto.task.freeze(folder / "authorization.json", record)
            _archive_halt(db, ledger, record)
            return record
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()


def load_routes(ledger, scope):
    ledger = Path(ledger)
    if not ledger.exists():
        return {}
    with sqlite3.connect(f"file:{ledger}?mode=ro", uri=True) as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='timeout_recoveries'"
        ).fetchone():
            return {}
        records = [
            json.loads(r[0])
            for r in db.execute("SELECT record FROM timeout_recoveries")
        ]
        routes = {}
        for record in records:
            if record["scope"] != scope:
                continue
            _validate_record(db, record)
            for unit in (record["original_unit"], record["replacement_unit"]):
                routes[unit] = record
        return routes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-id", required=True)
    parser.add_argument("--authorize-replacement", action="store_true")
    parser.add_argument(
        "--output-dir", type=Path, default=auto.ROOT / auto.config()["output_directory"]
    )
    args = parser.parse_args(argv)
    if not args.authorize_replacement:
        parser.error(
            "Explicit --authorize-replacement approval required; no provider calls are made"
        )
    try:
        record = authorize_timeout(
            args.output_dir,
            auto.ROOT / auto.config()["budget_ledger"],
            args.request_id,
            authorization=dict(
                authorized_by="user",
                date="2026-11-23",
                record="Keep the reservation and allow a labeled replacement",
            ),
        )
        print(json.dumps(record, indent=2, sort_keys=True))
        return 0
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(json.dumps(dict(error=str(exc), provider_calls=0)))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
