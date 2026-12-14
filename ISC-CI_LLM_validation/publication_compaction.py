"""Lossless publication-only recovery; frozen scientific sources stay unchanged."""
import argparse
import hashlib
from pathlib import Path
import re
import resource
import shutil
import subprocess
import sys
import tarfile
import time


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def verify_archive(path, members):
    with subprocess.Popen([compressor_binary(), '-q', '-dc', '--long=27', str(path)], stdout=subprocess.PIPE) as process:
        try:
            seen = set()
            with tarfile.open(fileobj=process.stdout, mode='r|') as archive:
                for entry in archive:
                    if entry.name in seen or entry.name not in members:
                        raise ValueError('Archive membership differs')
                    if not entry.isfile():
                        raise ValueError('Nonregular archive member')
                    seen.add(entry.name)
                    with archive.extractfile(entry) as handle:
                        if hashlib.file_digest(handle, 'sha256').hexdigest() != members[entry.name]:
                            raise ValueError('Archive member hash differs: '+entry.name)
            process.stdout.read()
            if process.wait() != 0:
                raise ValueError('Zstandard decompression failed')
            if seen != set(members):
                raise ValueError('Archive membership differs')
        finally:
            if process.poll() is None:
                process.terminate()
    return len(seen)


def compressor_binary():
    binary = shutil.which('zstd')
    if binary is None:
        raise ValueError('Public Zstandard command-line utility required; no scientific dependency changes')
    return binary


def pack(root, members, target, guard=None):
    root, target = Path(root), Path(target)
    for name, digest in members.items():
        p = Path(name)
        if p.is_absolute() or '..' in p.parts or not p.parts:
            raise ValueError('Safe relative archive paths required')
        if (root/p).is_symlink() or sha(root/p) != digest:
            raise ValueError('Retained source hash differs: '+name)
    if target.exists():
        return verify_archive(target, members)
    temporary = target.with_suffix(target.suffix+'.partial')
    checked = time.monotonic()
    with temporary.open('wb') as destination:
        with subprocess.Popen([compressor_binary(), '-q', '-T1', '-3', '-c', '--long=27'],
                              stdin=subprocess.PIPE, stdout=destination) as process:
            try:
                with tarfile.open(fileobj=process.stdin, mode='w|') as archive:
                    for name in members:
                        archive.add(root/name, arcname=name, recursive=False)
                        if guard and time.monotonic()-checked > 10:
                            guard(); checked = time.monotonic()
                process.stdin.close()
                if process.wait() != 0:
                    raise ValueError('Zstandard compression failed')
            finally:
                if process.poll() is None:
                    process.terminate()
    verify_archive(temporary, members)
    if temporary.stat().st_size > 1_900_000_000:
        raise ValueError('LFS object safety limit exceeded')
    temporary.replace(target)
    if guard:
        guard()
    return len(members)


def remove_obsolete(archives, sources, inputs):
    inputs = Path(inputs)
    for p in archives:
        p = Path(p)
        if p.parent != inputs or p.is_symlink() or not re.fullmatch(
                r'functional_predictive_foundations_v1_outputs\.part\d+\.tar\.gz', p.name):
            raise ValueError('Obsolete archive cleanup scope violation')
    for p, digest in sources.items():
        if Path(p).is_symlink() or sha(p) != digest:
            raise ValueError('Retained source hash differs: '+str(p))
    for p, digest in archives.items():
        if sha(p) != digest:
            raise ValueError('Obsolete archive changed before cleanup')
    for p in archives:
        Path(p).unlink()


def build():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from leuven_expansion import stage1_collection as io
    from semantic_retraining import functional_study as study
    from semantic_retraining.functional_publication import may_archive
    from semantic_retraining.environment_interactions_publication import publication_files
    from semantic_retraining.unified_publication import partition
    study.verify()
    completion = study.read(study.OUTPUT/'complete.json')
    manifest_path = study.REPORT/'REPRODUCIBILITY_MANIFEST.json'
    if not completion['complete'] or completion['manifest_sha256'] != sha(manifest_path):
        raise ValueError('Verified scientific completion required')
    scientific = study.read(manifest_path)
    for key in ['source_hashes', 'code_hashes', 'report_hashes']:
        study.previous.causal_execution._verify(scientific[key])
    recovery = study.OUTPUT/'publication_recovery_v1'; recovery.mkdir(exist_ok=True)
    inputs = study.ROOT/'inputs'
    target = inputs/'functional_predictive_foundations_v1_publication_manifest.json'
    available = [p for p in publication_files(study.OUTPUT, study.REPORT)
                 if not p.is_relative_to(recovery)]
    files = [p for p in available if may_archive(p)]
    members = {str(p.relative_to(study.ROOT)): sha(p) for p in files}
    pattern = re.compile(rb'(?:sk-[A-Za-z0-9_-]{20,}|github_pat_[A-Za-z0-9_]{30,}|gh[pousr]_[A-Za-z0-9]{30,})')
    for p in files:
        if p.suffix in ['.json', '.md', '.txt', '.csv', '.html', '.log'] and pattern.search(p.read_bytes()):
            raise ValueError('Possible credential in publication')
    groups = partition([(p, p.stat().st_size) for p in files], 900_000_000)
    obsolete = {p: sha(p) for p in sorted(inputs.glob('functional_predictive_foundations_v1_outputs.part*.tar.gz'))}
    audit = recovery/'cleanup_audit.json'
    if not audit.exists():
        io.freeze(audit, dict(scientific_manifest_sha256=sha(manifest_path),
            retained_sources=members, obsolete_archives={str(p): digest for p, digest in obsolete.items()},
            preceding_resource_record=study.read(study.OUTPUT/'resource_progress.json'),
            action='Regenerate unpublished archive copies only; preserve every scientific source byte'))
    if obsolete:
        remove_obsolete(obsolete, {p: members[str(p.relative_to(study.ROOT))] for p in files}, inputs)
    base = study.read(audit)['preceding_resource_record']['cpu_seconds']
    prior_path = recovery/'resources.json'
    prior_cpu = study.read(prior_path).get('recovery_cpu_seconds', 0) if prior_path.exists() else 0
    started = time.process_time(); child_start = resource.getrusage(resource.RUSAGE_CHILDREN)
    def guard():
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == 'darwin' else 1024)
        size = sum(p.stat().st_size for root in [study.OUTPUT, study.REPORT] for p in root.rglob('*') if p.is_file())
        size += sum(p.stat().st_size for p in inputs.glob('functional_predictive_foundations_v1_outputs.part*') if p.is_file())
        prior = recovery/'resources.json'
        old = study.read(prior) if prior.exists() else {}
        # The old study ledger is immutable during this packaging-only recovery.
        child = resource.getrusage(resource.RUSAGE_CHILDREN)
        recovery_cpu = prior_cpu+time.process_time()-started+child.ru_utime+child.ru_stime-child_start.ru_utime-child_start.ru_stime
        cpu = base+recovery_cpu
        record = dict(cpu_seconds=cpu, disk_bytes=size, rss_bytes=rss,
                      maximum_disk_bytes=max(size, old.get('maximum_disk_bytes', 0)),
                      recovery_cpu_seconds=recovery_cpu)
        io.atomic_json(prior, record)
        limits = study.config()['resource_limits']
        if cpu > limits['cpu_hours']*3600 or rss > limits['rss_bytes'] or size > limits['disk_bytes']:
            raise ValueError('Publication recovery resource ceiling reached')
    guard(); archives = []
    for i, group in enumerate(groups, 1):
        path = inputs/f'functional_predictive_foundations_v1_outputs.part{i:02d}.tar.zst'
        subset = {str(p.relative_to(study.ROOT)): members[str(p.relative_to(study.ROOT))] for p in group}
        pack(study.ROOT, subset, path, guard)
        archives.append(dict(path=str(path.relative_to(study.ROOT)), sha256=sha(path), bytes=path.stat().st_size))
        print(f'Verified archive {i}/{len(groups)}: {path.stat().st_size:,} bytes', flush=True)
    excluded = {str(p.relative_to(study.ROOT)): dict(sha256=sha(p), reason='Unverified third-party license; original retrieval documented')
                for p in available if not may_archive(p) and p != study.OUTPUT/'resource_progress.json'}
    record = dict(complete=True, archives=archives, members=members, excluded_third_party_sources=excluded,
        reference_commit=study.config()['reference_commit'], scientific_manifest_sha256=sha(manifest_path),
        compression='Zstandard level3, 128MiB long-distance window, one thread; byte-exact regular members',
        live_resource_ledger_excluded=True, scientific_artifacts_unchanged=True,
        recovery_source_sha256=sha(Path(__file__)), all_completion_bound_permitted_outputs_included=True)
    io.freeze(target, record); guard()
    print(f'Publication verified: {len(members)} files, {sum(a["bytes"] for a in archives):,} archive bytes', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', action='store_true', required=True)
    parser.parse_args()
    build()
