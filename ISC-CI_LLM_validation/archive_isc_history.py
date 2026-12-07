"""Archive ISC history without removing bytes or invalidating recorded old paths."""

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "archive/isc_history_20261122"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def archive_directory(source, target):
    source, target = Path(source), Path(target)
    if source.is_symlink():
        if source.resolve() != target.resolve():
            raise ValueError(f"Wrong archive link: {source}")
        return
    if target.exists():
        raise ValueError(f"Archive destination already exists: {target}")
    if not source.is_dir():
        raise ValueError(f"Missing source directory: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    source.rename(target)
    try:
        source.symlink_to(
            os.path.relpath(target, source.parent), target_is_directory=True
        )
    except BaseException:
        target.rename(source)
        raise


def candidates():
    tracked = (
        subprocess.run(
            ["git", "ls-files", "-z"], cwd=ROOT.parent, capture_output=True, check=True
        )
        .stdout.decode()
        .split("\0")
    )
    result = []
    for kind in ["artifacts", "reports"]:
        for source in sorted((ROOT / kind).glob("semantic_retraining_*")):
            if not source.is_dir():
                continue
            relative = str(source.relative_to(ROOT.parent)) + "/"
            if any(p.startswith(relative) for p in tracked):
                raise ValueError(f"Tracked scientific inputs must not move: {source}")
            result.append((source, ARCHIVE / kind / source.name))
    return result


def snapshot_sources():
    paths = list((ROOT / "semantic_retraining").glob("*.py"))
    paths += [
        p
        for p in (ROOT / "configs").glob("*.json")
        if any(
            t in p.name
            for t in [
                "semantic_retraining",
                "provisional_isc",
                "upstream_faithful",
                "isc_native",
                "isc_remediation",
            ]
        )
    ]
    paths += [
        ROOT / name
        for name in [
            "run_semantic_retraining.py",
            "run_native_isc.sh",
            "run_provisional_isc_training.py",
            "run_isc_encoder_diagnostics.py",
            "run_isc_paper_replication.py",
            "run_isc_mean_neutral_padding.py",
            "run_isc_human_comparisons.py",
        ]
    ]
    paths += list((ROOT.parent / "docs/iscci_semantic_retraining").glob("*.md"))
    manifest = {str(p.relative_to(ROOT.parent)): sha(p) for p in sorted(set(paths))}
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    destination = ARCHIVE / "source_snapshot.tar.gz"
    if destination.exists():
        with tarfile.open(destination) as archive:
            recorded = json.load(archive.extractfile("SOURCE_HASHES.json"))
        if recorded != manifest:
            raise ValueError("History snapshot already frozen; do not overwrite")
        return manifest
    with destination.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for p in sorted(set(paths)):
                    payload = p.read_bytes()
                    entry = tarfile.TarInfo(str(p.relative_to(ROOT.parent)))
                    entry.size = len(payload)
                    entry.mtime = 0
                    entry.mode = 0o644
                    archive.addfile(entry, io.BytesIO(payload))
                payload = json.dumps(manifest, sort_keys=True, indent=2).encode()
                entry = tarfile.TarInfo("SOURCE_HASHES.json")
                entry.size = len(payload)
                archive.addfile(entry, io.BytesIO(payload))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    plan = candidates()
    if not args.apply:
        print(json.dumps([dict(old=str(a), archive=str(b)) for a, b in plan], indent=2))
        return
    sources = snapshot_sources()
    manifest_path = ARCHIVE / "relocations.json"
    if manifest_path.exists():
        records = json.loads(manifest_path.read_text())
    else:
        records = [
            dict(
                old=str(a),
                archive=str(b),
                files={
                    str(p.relative_to(a)): sha(p) for p in a.rglob("*") if p.is_file()
                },
            )
            for a, b in plan
        ]
        manifest_path.write_text(json.dumps(records, sort_keys=True, indent=2) + "\n")
    for record in records:
        source, target = Path(record["old"]), Path(record["archive"])
        if not source.exists() and target.is_dir():
            source.symlink_to(
                os.path.relpath(target, source.parent), target_is_directory=True
            )
        else:
            archive_directory(source, target)
        for name, h in record["files"].items():
            if sha(source / name) != h:
                raise ValueError(f"Archived bytes changed: {source/name}")
    print(
        json.dumps(
            dict(
                archived_directories=len(records),
                snapshot_files=len(sources),
                compatibility_links_verified=True,
            )
        )
    )


if __name__ == "__main__":
    main()
