"""Serialized local ledger transactions; never repeat an API dispatch."""

from contextlib import contextmanager, closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import threading
import time

from .hosted_support.journal import Journal, canonical, units


def portable_backup(source, destination):
    # SQLite backup copies the WAL header; normalize standalone backup files.
    with closing(sqlite3.connect(destination)) as target:
        source.backup(target)
        if target.execute("PRAGMA journal_mode=DELETE").fetchone()[0] != "delete":
            raise ValueError("Standalone ledger backup could not leave WAL mode")


def _transient(error):
    code = getattr(error, "sqlite_errorcode", None)
    if code is not None:
        return code & 255 in {sqlite3.SQLITE_IOERR, sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}
    return str(error).lower() in {
        "disk i/o error", "database is locked", "database table is locked",
    }


class LedgerRuntime:
    def __init__(self):
        self.lock = threading.RLock()
        self.connections = {}
        self.opened = 0
        self.errors = []

    def connection(self, path):
        path = Path(path).resolve()
        if "CloudStorage" in path.parts:
            raise ValueError("Active ledger must be relocated outside CloudStorage")
        if path not in self.connections:
            db = sqlite3.connect(path, timeout=30, isolation_level="EXCLUSIVE", check_same_thread=False)
            try:
                if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                    raise ValueError("Local ledger WAL initialization failed")
                db.execute("PRAGMA synchronous=FULL")
                db.execute("PRAGMA busy_timeout=30000")
            except BaseException:
                db.close()
                raise
            self.connections[path] = db
            self.opened += 1
        return self.connections[path]

    @contextmanager
    def database(self, journal):
        with self.lock:
            db = self.connection(journal.path)
            try:
                yield db
                db.commit()
            except BaseException:
                try:
                    db.rollback()
                except sqlite3.Error:
                    pass
                raise

    def drop(self, path):
        db = self.connections.pop(Path(path).resolve(), None)
        if db is not None:
            try:
                db.close()
            except sqlite3.Error:
                pass

    def note(self, operation, path, error):
        self.errors.append(dict(
            operation=operation, path=str(Path(path).resolve()),
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            error=str(error), sqlite_errorcode=getattr(error, "sqlite_errorcode", None),
            sqlite_errorname=getattr(error, "sqlite_errorname", None),
        ))

    def run(self, operation, original, journal, job_id, *args, **kwargs):
        # The lock covers read-back as well as the original transaction, not HTTP.
        with self.lock:
            for attempt in range(3):
                try:
                    return original(journal, job_id, *args, **kwargs)
                except sqlite3.Error as error:
                    self.note(operation, journal.path, error)
                    self.drop(journal.path)
                    if not _transient(error):
                        raise
                    with self.database(journal) as db:
                        row = db.execute("SELECT bound,cost,state,request,response FROM jobs WHERE id=?", (job_id,)).fetchone()
                    if operation == "reserve" and row is not None:
                        if row[0] != units(args[0]) or row[3] != canonical(args[1]):
                            raise ValueError("Request identity changed during local recovery")
                        return None
                    if operation == "mark_sent" and (row is None or row[2] != "reserved"):
                        from .luna_collection import RunHalted

                        raise RunHalted("Local dispatch state is uncertain; no API retry authorized") from error
                    if operation == "finish" and row is not None and row[2] != "sent":
                        cost = kwargs["cost"]
                        target_cost = units(cost) if cost is not None else None
                        target_state = "complete" if cost is not None else "unknown"
                        if row[1] == target_cost and row[4] == canonical(args[0]):
                            if row[2] == target_state:
                                return None
                            if row[2] == "overrun":
                                raise ValueError("Provider cost exceeds reservation; actual accounting retained")
                        raise ValueError("Settlement identity changed during local recovery")
                    if attempt == 2:
                        raise
                    time.sleep(.1 * (attempt + 1))

    def statistics(self):
        return dict(connections=self.opened, errors=list(self.errors),
                    journal_mode="wal", synchronous="FULL", max_local_attempts=3)

    def close(self):
        with self.lock:
            for path in list(self.connections):
                self.drop(path)


@contextmanager
def ledger_runtime():
    runtime = LedgerRuntime()
    originals = {name: getattr(Journal, name) for name in ("_db", "reserve", "mark_sent", "finish")}

    def database(journal):
        return runtime.database(journal)

    def reserve(journal, job_id, bound, request):
        return runtime.run("reserve", originals["reserve"], journal, job_id, bound, request)

    def mark_sent(journal, job_id):
        return runtime.run("mark_sent", originals["mark_sent"], journal, job_id)

    def finish(journal, job_id, response, *, cost):
        return runtime.run("finish", originals["finish"], journal, job_id, response, cost=cost)

    Journal._db, Journal.reserve, Journal.mark_sent, Journal.finish = database, reserve, mark_sent, finish
    try:
        yield runtime
    finally:
        runtime.close()
        for name, value in originals.items():
            setattr(Journal, name, value)
