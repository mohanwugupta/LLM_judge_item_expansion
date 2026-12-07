"""Durable reservations and at-most-once dispatch. Unknown calls are never retried."""

from pathlib import Path
import sqlite3
import json
import hashlib
import re
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
from contextlib import contextmanager

from .io import canonical

SCALE = 10**12


def units(value):
    value = Decimal(str(value))
    if not value.is_finite() or value < 0:
        raise ValueError("Cost must be finite and nonnegative")
    return int((value * SCALE).to_integral_value(rounding=ROUND_CEILING))


class Journal:
    def __init__(self, path, *, cap):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cap = units(cap)
        with self._db() as c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, bound INTEGER, cost INTEGER, state TEXT, request TEXT, response TEXT)"
            )
            c.execute(
                "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT)"
            )
            old = c.execute("SELECT value FROM metadata WHERE key='cap'").fetchone()
            if old and int(old[0]) != self.cap:
                raise ValueError("Budget cannot silently change on resume")
            c.execute(
                "INSERT OR IGNORE INTO metadata VALUES ('cap',?)", (str(self.cap),)
            )

    @contextmanager
    def _db(self):
        c = sqlite3.connect(self.path, timeout=30, isolation_level="EXCLUSIVE")
        c.execute("PRAGMA synchronous=FULL")
        try:
            with c:
                yield c
        finally:
            c.close()

    def reserve(self, job_id, bound, request):
        amount = units(bound)
        payload = canonical(request)
        with self._db() as c:
            c.execute("BEGIN EXCLUSIVE")
            old = c.execute(
                "SELECT request,bound FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
            if old:
                if old != (payload, amount):
                    raise ValueError("Request identity changed on resume")
                return
            accounted = c.execute(
                "SELECT COALESCE(SUM(CASE WHEN cost IS NULL THEN bound ELSE cost END),0) FROM jobs"
            ).fetchone()[0]
            authoritative_cap = int(
                c.execute("SELECT value FROM metadata WHERE key='cap'").fetchone()[0]
            )
            if not amount or accounted + amount > authoritative_cap:
                raise ValueError(
                    "Unapproved or insufficient budget; no request dispatched"
                )
            c.execute(
                "INSERT INTO jobs VALUES (?,?,NULL,?, ?,NULL)",
                (job_id, amount, "reserved", payload),
            )

    def mark_sent(self, job_id):
        with self._db() as c:
            c.execute("BEGIN EXCLUSIVE")
            row = c.execute("SELECT state FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise ValueError("Request must be reserved first")
            if row[0] != "reserved":
                return False
            c.execute("UPDATE jobs SET state='sent' WHERE id=?", (job_id,))
            return True

    def finish(self, job_id, response, *, cost):
        overrun = False
        with self._db() as c:
            c.execute("BEGIN EXCLUSIVE")
            r = c.execute(
                "SELECT bound,state,response FROM jobs WHERE id=?", (job_id,)
            ).fetchone()
            if not r or r[1] != "sent":
                raise ValueError("Only a dispatched job can settle once")
            overrun = cost is not None and units(cost) > r[0]
            state = (
                "overrun" if overrun else "complete" if cost is not None else "unknown"
            )
            c.execute(
                "UPDATE jobs SET response=?,cost=?,state=? WHERE id=?",
                (
                    canonical(response),
                    units(cost) if cost is not None else None,
                    state,
                    job_id,
                ),
            )
        if overrun:
            raise ValueError(
                "Provider cost exceeds reservation; actual charge recorded and execution halted"
            )

    def result(self, job_id):
        with self._db() as c:
            r = c.execute("SELECT response FROM jobs WHERE id=?", (job_id,)).fetchone()
        return json.loads(r[0]) if r and r[0] else None

    def state(self, job_id):
        with self._db() as c:
            r = c.execute("SELECT state FROM jobs WHERE id=?", (job_id,)).fetchone()
        return r[0] if r else None

    def report(self):
        with self._db() as c:
            rr = c.execute("SELECT bound,cost,state FROM jobs").fetchall()
            cap = int(
                c.execute("SELECT value FROM metadata WHERE key='cap'").fetchone()[0]
            )
        settled = sum(r[1] or 0 for r in rr)
        reserved = sum(r[0] for r in rr if r[1] is None)
        return dict(
            cap=cap / SCALE,
            settled=settled / SCALE,
            reserved=reserved / SCALE,
            remaining=(cap - settled - reserved) / SCALE,
            n_jobs=len(rr),
            states={s: sum(r[2] == s for r in rr) for s in sorted({r[2] for r in rr})},
        )


def _jobs_hash(db):
    digest = hashlib.sha256(b"[")
    for index, row in enumerate(db.execute("SELECT * FROM jobs ORDER BY id")):
        if index:
            digest.update(b",")
        digest.update(json.dumps(row, separators=(",", ":")).encode())
    digest.update(b"]")
    return digest.hexdigest()


def amend_cap(path, *, old_cap, new_cap, authorization, amendment_id):
    """Append an authorized cap increase; preserve every original job row in-place."""
    path = Path(path)
    if (
        not path.is_file()
        or type(old_cap) not in (int, float)
        or type(new_cap) not in (int, float)
        or not 0 < old_cap < new_cap
        or authorization.get("authorized_by") != "user"
        or authorization.get("total_usd") != new_cap
        or not authorization.get("record")
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", amendment_id)
    ):
        raise ValueError(
            "Existing ledger and matching explicit user authorization for increased total cap required"
        )
    db = sqlite3.connect(path, timeout=30)
    db.execute("PRAGMA synchronous=FULL")
    try:
        db.execute(
            "CREATE TABLE IF NOT EXISTS budget_amendments (id TEXT PRIMARY KEY, record TEXT NOT NULL)"
        )
        db.commit()
        existing = db.execute(
            "SELECT record FROM budget_amendments WHERE id=?", (amendment_id,)
        ).fetchone()
        if existing:
            record = json.loads(existing[0])
            if record["authorization"] != authorization or int(
                db.execute("SELECT value FROM metadata WHERE key='cap'").fetchone()[0]
            ) != units(new_cap):
                raise ValueError("Conflicting amendment authorization/cap")
            return record
        current = db.execute("SELECT value FROM metadata WHERE key='cap'").fetchone()
        if not current or int(current[0]) != units(old_cap):
            raise ValueError("Existing cap differs; never reset or overwrite a ledger")
        backup = path.with_name(path.stem + ".before_" + amendment_id + ".sqlite3")
        if not backup.exists():
            with backup.open("xb"):
                pass
            with sqlite3.connect(backup) as target:
                db.backup(target)
        # Online backup copies the WAL header. Make the snapshot standalone
        # before opening it read-only; no absent sidecar may be required.
        with sqlite3.connect(backup) as target:
            if target.execute("PRAGMA journal_mode=DELETE").fetchone()[0] != "delete":
                raise ValueError("Budget backup could not become standalone")
        with sqlite3.connect(f"file:{backup}?mode=ro", uri=True) as snapshot:
            prior_hash = _jobs_hash(snapshot)
        db.execute("BEGIN EXCLUSIVE")
        if _jobs_hash(db) != prior_hash or int(
            db.execute("SELECT value FROM metadata WHERE key='cap'").fetchone()[0]
        ) != units(old_cap):
            raise ValueError(
                "Ledger changed during amendment; stop active collectors and retry safely"
            )
        n, settled, reserved = db.execute(
            "SELECT COUNT(*),COALESCE(SUM(cost),0),COALESCE(SUM(CASE WHEN cost IS NULL THEN bound ELSE 0 END),0) FROM jobs"
        ).fetchone()
        record = dict(
            amendment_id=amendment_id,
            old_cap_usd=old_cap,
            new_total_cap_usd=new_cap,
            authorization=authorization,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            job_count=n,
            settled_preserved_usd=settled / SCALE,
            reserved_preserved_usd=reserved / SCALE,
            jobs_before_sha256=prior_hash,
            backup_path=str(backup),
            backup_sha256=hashlib.sha256(backup.read_bytes()).hexdigest(),
        )
        db.execute(
            "UPDATE metadata SET value=? WHERE key='cap'", (str(units(new_cap)),)
        )
        record["jobs_after_sha256"] = _jobs_hash(db)
        if record["jobs_after_sha256"] != prior_hash:
            raise ValueError("Job rows changed during budget amendment")
        db.execute(
            "INSERT INTO budget_amendments VALUES (?,?)",
            (amendment_id, canonical(record)),
        )
        db.commit()
        audit = path.with_name(amendment_id + ".json")
        if not audit.exists():
            with audit.open("x") as f:
                f.write(json.dumps(record, indent=2, sort_keys=True) + "\n")
        return record
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()
