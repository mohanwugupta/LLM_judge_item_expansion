"""Keep active Luna state outside cloud sync, retaining logical paths and IDs."""

import argparse
from contextlib import ExitStack, closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import tarfile
from uuid import uuid4

from . import luna_automated as auto

IDENTITY = "local_storage_identity.json"


def logical_ledger_path(ledger):
    ledger = Path(ledger)
    identity = ledger.resolve().parent / IDENTITY
    if identity.exists():
        record = json.loads(identity.read_text())
        if str(ledger.resolve()) != record["physical_ledger"]:
            raise ValueError("Local ledger identity mismatch")
        return record["logical_ledger"]
    return str(ledger.resolve())


def is_local_run(output, ledger):
    path = Path(ledger).resolve().parent / IDENTITY
    if not path.exists():
        return False
    record = json.loads(path.read_text())
    return (str(Path(output).resolve()) == record["physical_output"]
            and str(Path(ledger).resolve()) == record["physical_ledger"])


def _locks(stack, output, controller_locked=False):
    if not controller_locked:
        stack.enter_context(auto.task.lock(output / "runtime_control"))
    for folder in sorted((output / "production").glob("*/*")):
        if folder.is_dir():
            stack.enter_context(auto.task.lock(folder))


def relocate(output, ledger, destination, manifest):
    """Same-volume rename, not a ledger fork. Interrupted cutovers are resumable."""
    output, ledger = Path(output).absolute(), Path(ledger).absolute()
    destination, manifest = Path(destination).absolute(), Path(manifest)
    if manifest.exists():
        record = json.loads(manifest.read_text())
        if (record["logical_output"] != str(output)
                or record["logical_ledger"] != str(ledger)
                or record["destination"] != str(destination)):
            raise ValueError("Conflicting storage migration")
        if record["status"] == "complete":
            if not output.is_symlink() or not ledger.parent.is_symlink():
                raise ValueError("Authoritative storage links changed")
            if (str(output.resolve()) != record["physical_output"]
                    or str(ledger.resolve()) != record["physical_ledger"]):
                raise ValueError("Storage link points to another run")
            return record
    else:
        if destination.exists() and any(destination.iterdir()):
            raise ValueError("Destination must be new or empty")
        if not ledger.is_file() or output.is_symlink() or ledger.parent.is_symlink():
            raise ValueError("Existing unsymlinked output and ledger required")
        destination.mkdir(parents=True, exist_ok=True)
        record = dict(
            version="luna-local-storage-1", status="prepared",
            destination=str(destination), logical_output=str(output),
            logical_ledger=str(ledger), physical_output=str(destination / output.name),
            physical_ledger=str(destination / ledger.parent.name / ledger.name),
            ledger_before_sha256=auto.task.sha(ledger),
            created_utc=datetime.now(timezone.utc).isoformat(),
            authority="one relocated ledger; old paths are aliases, not copies",
        )
        auto.task.freeze(manifest, record)
    # If a rename completed before interruption, restore its alias before locking.
    for source, target in [(output, Path(record["physical_output"])),
                           (ledger.parent, Path(record["physical_ledger"]).parent)]:
        if not source.exists() and target.exists():
            source.symlink_to(target, target_is_directory=True)
    with ExitStack() as stack:
        _locks(stack, output)
        db = stack.enter_context(closing(sqlite3.connect(ledger, timeout=30)))
        db.execute("BEGIN EXCLUSIVE")
        if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("Ledger integrity check failed")
        if auto.task.sha(ledger) != record["ledger_before_sha256"]:
            raise ValueError("Ledger changed since migration preparation")
        for source, target in [(output, Path(record["physical_output"])),
                               (ledger.parent, Path(record["physical_ledger"]).parent)]:
            if source.is_symlink():
                if source.resolve() != target:
                    raise ValueError("Conflicting storage alias")
                continue
            # Refuse cross-volume copying: it could leave two spendable ledgers.
            os.rename(source, target)
            source.symlink_to(target, target_is_directory=True)
        if auto.task.sha(ledger) != record["ledger_before_sha256"]:
            raise ValueError("Ledger bytes changed during relocation")
        identity = {k: record[k] for k in (
            "version", "logical_output", "logical_ledger", "physical_output",
            "physical_ledger", "created_utc", "authority",
        )}
        auto.task.freeze(ledger.parent / IDENTITY, identity)
        record["status"] = "complete"
        auto.task.atomic_json(manifest, record)
    return record


def snapshot(output, ledger, destination, *, controller_locked=False):
    """Immutable archive, not another live/dispatchable ledger directory."""
    output, ledger, destination = Path(output), Path(ledger), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:8]
    path = destination / (stamp + ".tar.gz")
    partial = path.with_suffix(".partial")
    with ExitStack() as stack:
        _locks(stack, output, controller_locked)
        db = stack.enter_context(closing(sqlite3.connect(ledger, timeout=30)))
        if db.execute("PRAGMA journal_mode").fetchone()[0] == "wal":
            if db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                raise ValueError("Ledger checkpoint is busy; local state retained")
        db.execute("BEGIN EXCLUSIVE")
        if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("Ledger integrity check failed")
        with tarfile.open(partial, "w:gz", compresslevel=1) as archive:
            archive.add(output.resolve(), arcname=output.name)
            archive.add(ledger.resolve().parent, arcname=ledger.parent.name)
        with partial.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(partial, path)
        record = dict(archive=str(path), sha256=auto.task.sha(path),
                      authoritative_ledger=str(ledger.resolve()),
                      usage="backup only; do not resume an extracted ledger concurrently")
        auto.task.freeze(path.with_suffix(".manifest.json"), record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["migrate", "snapshot"], required=True)
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args(argv)
    output = auto.ROOT / auto.config()["output_directory"]
    ledger = auto.ROOT / auto.config()["budget_ledger"]
    if args.stage == "migrate":
        from .luna_throughput import verify_resume_protocols
        verify_resume_protocols(output)
        destination = args.destination or (
            Path.home() / "Library/Application Support/ISC-CI_Luna" / output.name
        )
        result = relocate(output, ledger, destination,
                          auto.ROOT / "artifacts/luna_local_storage_migration.json")
    else:
        result = snapshot(output, ledger, args.destination or auto.ROOT / "artifacts/luna_snapshots")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
