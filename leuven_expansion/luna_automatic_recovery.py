"""Explicitly authorized, bounded timeout recovery across collection stages."""

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3

from . import luna_automated as auto
from . import luna_timeout_recovery as manual
from . import luna_classification_fallback as singleton
from .hosted_support.journal import SCALE, _jobs_hash
from .luna_local_storage import logical_ledger_path
from .luna_sqlite_runtime import portable_backup

STAGES = ("resolve", "generate", "classify_initial", "adjudicate")
GATEWAY_HALT_REASON = "Provider dispatch outcome is uncertain"


def _scope(output):
    return auto.config()["protocol"] + ":" + Path(output).name


def policy_path(output, ledger):
    key = auto.task.digest(
        dict(scope=_scope(output), ledger=logical_ledger_path(ledger))
    )
    return Path(ledger).parent / "timeout_recovery_policies" / (key + ".json")


def enable_automatic_policy(output, ledger, *, authorization):
    ledger = Path(ledger)
    if (
        not ledger.is_file()
        or authorization.get("authorized_by") != "user"
        or not authorization.get("record")
        or not authorization.get("date")
    ):
        raise ValueError(
            "Existing ledger and explicit user policy authorization required"
        )
    with sqlite3.connect(f"file:{ledger}?mode=ro", uri=True) as db:
        if (
            int(db.execute("SELECT value FROM metadata WHERE key='cap'").fetchone()[0])
            != 50 * SCALE
        ):
            raise ValueError("Existing total-$50 budget required")
    record = dict(
        version="luna-auto-timeout-policy-1",
        scope=_scope(output),
        ledger=logical_ledger_path(ledger),
        authorization=dict(authorization),
        budget_cap_usd=50,
        stages=list(STAGES),
        error_class="TimeoutError",
        original_attempt=0,
        replacement_attempt=1,
        max_replacements_per_unit=1,
        retain_full_reservation=True,
        max_run_attempts_per_invocation=32,
    )
    auto.task.freeze(policy_path(output, ledger), record)
    return record


def load_automatic_policy(output, ledger):
    path = policy_path(output, ledger)
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    expected = dict(
        version="luna-auto-timeout-policy-1",
        scope=_scope(output),
        ledger=logical_ledger_path(ledger),
        budget_cap_usd=50,
        stages=list(STAGES),
        error_class="TimeoutError",
        original_attempt=0,
        replacement_attempt=1,
        max_replacements_per_unit=1,
        retain_full_reservation=True,
        max_run_attempts_per_invocation=32,
    )
    auth = value.get("authorization", {})
    if (
        any(value.get(k) != v for k, v in expected.items())
        or auth.get("authorized_by") != "user"
        or not auth.get("record")
        or not auth.get("date")
    ):
        raise ValueError(
            "Automatic timeout policy differs from its bounded authorization"
        )
    return value


def http520_policy_path(output, ledger):
    return Path(ledger).parent / "http520_recovery_policies" / policy_path(output, ledger).name


def _http520_policy(output, ledger):
    return dict(
        version="luna-http520-policy-1", scope=_scope(output),
        ledger=logical_ledger_path(ledger), budget_cap_usd=50,
        stages=list(STAGES), error_class="HTTPError", http_status=520,
        original_attempt=0, replacement_attempt=1, max_replacements_per_unit=1,
        retain_full_reservation=True, require_absent_response_and_usage=True,
    )


def enable_http520_policy(output, ledger, *, authorization):
    # This is a separate approval, never an amendment to the timeout-only record.
    if load_automatic_policy(output, ledger) is None:
        raise ValueError("Existing bounded automatic policy required")
    if (authorization.get("authorized_by") != "user"
            or not authorization.get("record") or not authorization.get("date")):
        raise ValueError("Explicit HTTP 520 authorization required")
    with sqlite3.connect(f"file:{ledger}?mode=ro", uri=True) as db:
        if int(db.execute("SELECT value FROM metadata WHERE key='cap'").fetchone()[0]) != 50 * SCALE:
            raise ValueError("Existing total-$50 ledger required")
    record = dict(_http520_policy(output, ledger), authorization=dict(authorization))
    auto.task.freeze(http520_policy_path(output, ledger), record)
    return record


def load_http520_policy(output, ledger):
    path = http520_policy_path(output, ledger)
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    expected = _http520_policy(output, ledger)
    auth = record.get("authorization", {})
    if (any(record.get(k) != v for k, v in expected.items())
            or auth.get("authorized_by") != "user" or not auth.get("record")
            or not auth.get("date")):
        raise ValueError("HTTP 520 policy differs from its bounded authorization")
    return record


def _approved_http520(request, receipt, output, db):
    return bool(
        db is not None
        and receipt.get("error_class") == "HTTPError"
        and type(receipt.get("http_status")) is int and receipt["http_status"] == 520
        and receipt.get("request") == request
        and receipt.get("fatal") is True
        and receipt.get("raw_text") is None and receipt.get("metadata") is None
        and receipt.get("usage") is None
        and receipt.get("accounted_upper_usd") is None
        and not receipt.get("quota_exhausted") and not receipt.get("rejected")
        and receipt.get("model") == auto.config()["model_id"]
        and request.get("payload", {}).get("model") == auto.config()["model_id"]
        and load_http520_policy(output, singleton.db_path(db))
    )


def validate_http520_authorization(output, ledger, record):
    if record.get("recovery_kind") != "unknown_http520":
        return
    policy = load_http520_policy(output, ledger)
    if (policy is None or record.get("gateway_authorization") != dict(
            policy["authorization"], policy_sha256=auto.task.sha(http520_policy_path(output, ledger)))):
        raise ValueError("HTTP 520 recovery authorization changed")


def _eligible(row, output, db=None):
    request = json.loads(row[4])
    receipt = json.loads(row[5]) if row[5] else {}
    match = re.fullmatch(
        r"automated:(resolve|generate|classify_initial|adjudicate):(.+):attempt0",
        request.get("unit", ""),
    )
    if not match or request.get("slot") != 0:
        if db is not None:
            return singleton.eligible_timeout(row, output, db)
        raise ValueError(
            "Only attempt0 timeouts have a remaining replacement slot; no third attempt"
        )
    stage, key = match.groups()
    if stage == "generate":
        m = re.fullmatch(r"ISC\d{4}:(v3|v3\.1):[ABC]:(\d+)", key)
        valid = m is not None and int(m[2]) < 20
    elif stage == "resolve":
        valid = re.fullmatch(r"ISC\d{4}", key) is not None
    else:
        valid = re.fullmatch("[a-f0-9]{64}", key) is not None
    if not valid or request.get("scope") != _scope(output):
        raise ValueError("Timeout unit is outside the authorized collection scope")
    if (
        row[3] != "unknown"
        or row[2] is not None
        or row[1] <= 0
        or not (receipt.get("error_class") == "TimeoutError"
                or _approved_http520(request, receipt, output, db))
        or not receipt.get("fatal")
        or receipt.get("raw_response") is not None
        or receipt.get("settlement_upper_usd") is not None
    ):
        raise ValueError("Only unknown timeout outcomes without response/usage qualify; HTTP 520 requires its separate bounded policy")
    return stage, request, receipt


def _others_hash(db, ids):
    placeholders = ",".join("?" for _ in ids)
    rows = db.execute(
        f"SELECT * FROM jobs WHERE id NOT IN ({placeholders}) ORDER BY id", ids
    ).fetchall()
    return manual._hash(json.dumps(rows, separators=(",", ":")))


def recover_pending_timeouts(output, ledger, *, _controller_locked=False):
    output, ledger = Path(output), Path(ledger)
    policy = load_automatic_policy(output, ledger)
    if policy is None:
        raise ValueError("No explicitly authorized automatic timeout policy installed")
    from .luna_throughput import assert_idle, verify_resume_protocols

    assert_idle(output)
    verify_resume_protocols(output)
    lock = (
        nullcontext()
        if _controller_locked
        else auto.task.lock(output / "runtime_control")
    )
    with lock:
        db = sqlite3.connect(ledger, timeout=30, isolation_level=None)
        db.execute("PRAGMA synchronous=FULL")
        try:
            if (
                int(
                    db.execute("SELECT value FROM metadata WHERE key='cap'").fetchone()[
                        0
                    ]
                )
                != 50 * SCALE
            ):
                raise ValueError("Authorized total-$50 cap changed")
            rows = db.execute(
                "SELECT * FROM jobs WHERE state IN ('unknown','sent','overrun') ORDER BY id"
            ).fetchall()
            if not rows:
                return _finish_interrupted_archive(db, output, ledger)
            evidence = {row[0]: _eligible(row, output, db) for row in rows}
            ids = [row[0] for row in rows]
            # Every blocking row must qualify; no arbitrary unknown/sent call is ignored.
            fatal = db.execute(
                "SELECT id FROM jobs WHERE state='complete' AND json_extract(response,'$.fatal')=1"
            ).fetchall()
            if fatal:
                raise ValueError("Other fatal provider receipts remain")
            halt = ledger.parent / "HALT.json"
            has_gateway = any(r[2].get("error_class") == "HTTPError" for r in evidence.values())
            halt_reasons = {manual.HALT_REASON}
            if has_gateway:
                halt_reasons.add(GATEWAY_HALT_REASON)
            if (
                not halt.exists()
                or json.loads(halt.read_text()).get("reason") not in halt_reasons
            ):
                raise ValueError(
                    "Matching timeout HALT required; unrelated holds are not cleared"
                )
            for row in rows:
                path = output / "receipts" / (row[0] + ".json")
                if (
                    not path.exists()
                    or json.loads(path.read_text()) != evidence[row[0]][2]
                ):
                    raise ValueError("Saved timeout receipt differs from the ledger")
            group = "automatic_" + auto.task.digest(ids)[:24]
            folder = ledger.parent / "timeout_recoveries" / group
            folder.mkdir(parents=True, exist_ok=True)
            backup = folder / "accounting.before.sqlite3"
            if not backup.exists():
                with backup.open("xb"):
                    pass
                portable_backup(db, backup)
            with sqlite3.connect(f"file:{backup}?mode=ro", uri=True) as snapshot:
                before_hash = _jobs_hash(snapshot)
            db.execute("BEGIN EXCLUSIVE")
            if (
                _jobs_hash(db) != before_hash
                or int(
                    db.execute("SELECT value FROM metadata WHERE key='cap'").fetchone()[
                        0
                    ]
                )
                != 50 * SCALE
            ):
                raise ValueError("Ledger changed during recovery; no changes committed")
            others = _others_hash(db, ids)
            backup_sha = auto.task.sha(backup)
            halt_sha = auto.task.sha(halt)
            policy_sha = auto.task.sha(policy_path(output, ledger))
            authorization = dict(policy["authorization"], policy_sha256=policy_sha)
            records = []
            for row in rows:
                lid = row[0]
                stage, request, receipt = evidence[lid]
                replacement = request["unit"][:-1] + "1"
                singleton_mode = request["unit"].endswith(":attempt1")
                replacement_id = auto.task.digest(
                    dict(scope=request["scope"], unit=replacement, slot=0)
                )
                if (
                    not singleton_mode
                    and db.execute(
                        "SELECT 1 FROM jobs WHERE id=?", (replacement_id,)
                    ).fetchone()
                ):
                    raise ValueError(
                        "Replacement slot already exists; never overwrite a call"
                    )
                record = dict(
                    version="luna-timeout-recovery-2",
                    request_id=lid,
                    stage=stage,
                    original_unit=request["unit"],
                    replacement_unit=replacement,
                    replacement_request_id=replacement_id,
                    scope=request["scope"],
                    authorization=authorization,
                    original_payload=request["payload"],
                    timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    output_directory=str(output.resolve()),
                    budget_cap_usd=50,
                    old_state="unknown",
                    new_state=manual.STATE,
                    reserved_units=row[1],
                    reserved_usd=row[1] / SCALE,
                    request_sha256=manual._hash(row[4]),
                    response_sha256=manual._hash(row[5]),
                    receipt_sha256=auto.task.sha(output / "receipts" / (lid + ".json")),
                    jobs_before_sha256=before_hash,
                    other_jobs_sha256=others,
                    backup_path=str(backup.resolve()),
                    backup_sha256=backup_sha,
                    halt_archive=str((folder / "HALT.before.json").resolve()),
                    halt_sha256=halt_sha,
                    authorization_path=str(
                        (folder / (lid + ".authorization.json")).resolve()
                    ),
                    policy="Retain full liability; one identical-payload replacement in attempt1; never attempt2",
                )
                if receipt.get("error_class") == "HTTPError":
                    gateway = load_http520_policy(output, ledger)
                    record.update(
                        recovery_kind="unknown_http520", error_class="HTTPError", http_status=520,
                        gateway_authorization=dict(
                            gateway["authorization"],
                            policy_sha256=auto.task.sha(http520_policy_path(output, ledger)),
                        ),
                    )
                if singleton_mode:
                    record.update(
                        replacement_mode="singleton_fallback",
                        replacement_unit=None,
                        replacement_request_id=None,
                        singleton_policy_sha256=auto.task.sha(
                            singleton.policy_path(output, ledger)
                        ),
                        fallback_authorization=singleton.load_policy(output, ledger)[
                            "authorization"
                        ],
                        policy="Retain full timeout liability; only approved one-call-per-feature fallback may classify this exhausted batch",
                    )
                db.execute("UPDATE jobs SET state=? WHERE id=?", (manual.STATE, lid))
                records.append(record)
            if _others_hash(db, ids) != others:
                raise ValueError("Unrelated ledger rows changed")
            after_hash = _jobs_hash(db)
            db.execute(
                "CREATE TABLE IF NOT EXISTS timeout_recoveries (request_id TEXT PRIMARY KEY,record TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS singleton_timeout_holds (request_id TEXT PRIMARY KEY,record TEXT NOT NULL)"
            )
            for record in records:
                record["jobs_after_sha256"] = after_hash
                table = (
                    "singleton_timeout_holds"
                    if record.get("replacement_mode") == "singleton_fallback"
                    else "timeout_recoveries"
                )
                db.execute(
                    f"INSERT INTO {table} VALUES (?,?)",
                    (record["request_id"], json.dumps(record, sort_keys=True)),
                )
                if table == "singleton_timeout_holds":
                    singleton.validate_hold(db, record)
                else:
                    manual._validate_record(db, record)
            db.commit()
            for record in records:
                auto.task.freeze(Path(record["authorization_path"]), record)
            manual._archive_halt(db, ledger, records[0])
            return records
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()


def _finish_interrupted_archive(db, output, ledger):
    halt = ledger.parent / "HALT.json"
    if not halt.exists():
        return []
    exists = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='timeout_recoveries'"
    ).fetchone()
    if not exists:
        return []
    records = [
        json.loads(r[0]) for r in db.execute("SELECT record FROM timeout_recoveries")
    ]
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='singleton_timeout_holds'"
    ).fetchone():
        records += [
            json.loads(r[0])
            for r in db.execute("SELECT record FROM singleton_timeout_holds")
        ]
    sha = auto.task.sha(policy_path(output, ledger))
    current = _jobs_hash(db)
    matching = [
        r
        for r in records
        if r.get("authorization", {}).get("policy_sha256") == sha
        and r["scope"] == _scope(output)
        and r["jobs_after_sha256"] == current
    ]
    if not matching:
        return []
    for record in matching:
        validate_http520_authorization(output, ledger, record)
        if record.get("replacement_mode") == "singleton_fallback":
            singleton.validate_hold(db, record)
        else:
            manual._validate_record(db, record)
        auto.task.freeze(Path(record["authorization_path"]), record)
    manual._archive_halt(db, ledger, matching[0])
    return matching


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enable-automatic", action="store_true")
    parser.add_argument("--enable-http520", action="store_true")
    parser.add_argument("--recover-pending", action="store_true")
    parser.add_argument(
        "--output-dir", type=Path, default=auto.ROOT / auto.config()["output_directory"]
    )
    args = parser.parse_args(argv)
    if not (args.enable_automatic or args.enable_http520 or args.recover_pending):
        parser.error("Choose an offline policy/recovery action")
    ledger = auto.ROOT / auto.config()["budget_ledger"]
    try:
        if args.enable_automatic:
            enable_automatic_policy(
                args.output_dir,
                ledger,
                authorization=dict(
                    authorized_by="user",
                    date="2026-11-23",
                    record="Apply bounded recovery automatically across stages",
                ),
            )
        if args.enable_http520:
            enable_http520_policy(
                args.output_dir, ledger,
                authorization=dict(
                    authorized_by="user", date="2026-11-24",
                    record="Allow bounded HTTP 520 recovery with no response/usage; retain full original possible charge and unchanged total $50 cap",
                ),
            )
        records = (
            recover_pending_timeouts(args.output_dir, ledger)
            if args.recover_pending
            else []
        )
        print(
            json.dumps(
                dict(
                    policy_path=str(policy_path(args.output_dir, ledger)),
                    recovered_request_ids=[r["request_id"] for r in records],
                    provider_calls=0,
                ),
                indent=2,
            )
        )
        return 0
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(json.dumps(dict(error=str(exc), provider_calls=0)))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
