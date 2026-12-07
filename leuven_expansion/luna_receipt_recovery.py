"""Offline, identity-checked settlement of durable responses after write failure."""

from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

from . import luna_automated as auto
from .hosted_support.io import canonical
from .hosted_support.journal import SCALE, units, _jobs_hash
from .luna_sqlite_runtime import portable_backup


def _validate(lid, request, bound, receipt, config):
    expected = auto.task.digest({k: request[k] for k in ("scope", "unit", "slot")})
    if (lid != expected or receipt.get("request") != request
            or receipt.get("fatal") is not False or receipt.get("rejected")
            or receipt.get("error_class") or receipt.get("model") != config["model_id"]
            or request["payload"].get("model") != config["model_id"]):
        raise ValueError("Saved receipt identity or safety status differs")
    response = receipt.get("raw_response", {})
    raw, metadata = auto.hosted.parse_api_response(response)
    n, o = metadata.get("input_tokens"), metadata.get("output_tokens")
    if (not response.get("id") or metadata.get("response_model") != config["model_id"]
            or response.get("service_tier") not in (None, "default")
            or type(n) is not int or type(o) is not int or min(n, o) < 0
            or n > receipt["input_bound"] or o > receipt["output_bound"]
            or receipt["output_bound"] != request["payload"].get("max_output_tokens")
            or raw != receipt.get("raw_text")
            or any(receipt.get("metadata", {}).get(k) != v for k, v in metadata.items())):
        raise ValueError("Saved receipt response, usage or envelope differs")
    prices = config["prices"]
    amount = (n * prices["accounted_input_upper_rate_per_million"]
              + o * prices["output_per_million"]) / 1e6
    cost = units(amount)
    if (cost > bound or units(receipt["settlement_upper_usd"]) != cost
            or units(receipt["quoted_upper_usd"]) != bound
            or units(receipt["accounted_upper_usd"]) != cost):
        raise ValueError("Saved receipt accounting differs")
    return cost


def reconcile(output, ledger, config):
    """Settle known usage only; never validate semantic labels or call a provider."""
    output, ledger = Path(output), Path(ledger)
    if not ledger.is_file():
        raise ValueError("Existing ledger required; never initialize a replacement")
    with closing(sqlite3.connect(ledger, timeout=30)) as db:
        db.execute("PRAGMA synchronous=FULL")
        if int(db.execute("SELECT value FROM metadata WHERE key='cap'").fetchone()[0]) != 50 * SCALE:
            raise ValueError("Existing total-$50 ledger required")
        rows = db.execute("SELECT id,bound,request FROM jobs WHERE state='sent'").fetchall()
        pending = []
        scope = config["protocol"] + ":" + output.name
        for lid, bound, payload in rows:
            request = json.loads(payload)
            path = output / "receipts" / (lid + ".json")
            if request.get("scope") != scope or not path.exists():
                continue
            receipt = json.loads(path.read_text())
            cost = _validate(lid, request, bound, receipt, config)
            pending.append((lid, cost, payload, receipt, auto.task.sha(path)))
        if not pending:
            return []
        folder = ledger.parent / "receipt_reconciliation"
        folder.mkdir(exist_ok=True)
        stamp = auto.task.digest([p[0] for p in pending])
        backup = folder / (stamp + ".before.sqlite3")
        if not backup.exists():
            portable_backup(db, backup)
        db.execute("BEGIN EXCLUSIVE")
        try:
            db.execute("CREATE TABLE IF NOT EXISTS receipt_reconciliations (id TEXT PRIMARY KEY, record TEXT NOT NULL)")
            before_hash = _jobs_hash(db)
            records = []
            for lid, cost, payload, receipt, receipt_sha in pending:
                row = db.execute("SELECT state,request FROM jobs WHERE id=?", (lid,)).fetchone()
                if row != ("sent", payload):
                    raise ValueError("Ledger changed during receipt reconciliation")
                record = dict(request_id=lid, settled_usd=cost / SCALE,
                              receipt_sha256=receipt_sha, provider_calls=0,
                              timestamp_utc=datetime.now(timezone.utc).isoformat(),
                              backup_path=str(backup), jobs_before_sha256=before_hash,
                              semantic_answer_validated=False)
                db.execute("UPDATE jobs SET state='complete',cost=?,response=? WHERE id=?",
                           (cost, canonical(receipt), lid))
                db.execute("INSERT INTO receipt_reconciliations VALUES (?,?)", (lid, canonical(record)))
                records.append(record)
            db.commit()
            return records
        except BaseException:
            db.rollback()
            raise
