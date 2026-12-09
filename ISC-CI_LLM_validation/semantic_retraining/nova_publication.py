"""Curated NOVA result publication; excludes live accounting and cancelled fits."""
import json
from pathlib import Path
import re
import tarfile

from . import nova_comparisons as study

ROOT = study.study.ROOT
ARTIFACTS = ['nova_matched_20261208_v1', 'nova_only_20261208_v2', 'nova_only_comparisons_20261208_v2']
REPORTS = ['nova_matched_20261208_v1', 'nova_only_20261208_v2', 'nova_only_comparisons_20261208_v2']
ARCHIVE = ROOT/'inputs/nova_20261208_outputs.tar.gz'


def include_artifact(relative):
    parts = Path(relative).parts
    if len(parts) < 3 or parts[0] != 'artifacts' or parts[1] not in ARTIFACTS or '..' in parts: return False
    name = parts[-1].lower(); nested = parts[2:]
    if any(part in ['receipts', 'logs', 'external', '__pycache__'] for part in nested): return False
    if name.startswith('.env') or name.endswith(('.log', '.tmp', '.part', '.lock', '.pyc')): return False
    if '.sqlite' in name or name.endswith(('.db', '.db-wal', '.db-shm')): return False
    if parts[1] == 'nova_matched_20261208_v1' and nested[0] in ['stage1', 'stage2']: return False
    if parts[1] == 'nova_only_20261208_v2':
        if nested[0] == 'stage1' and len(nested) > 1 and nested[1] != 'nova': return False
        if nested[0] == 'stage2':
            if len(nested) > 1 and nested[1] not in ['nova_min4', 'nova_min1']: return False
            if any(part.startswith('epoch_') and part != 'epoch_0400' for part in nested): return False
    return True


def verify_results():
    report = study.REPORT
    for folder in ['behavior', 'statistics', 'representations', 'stage1', 'figures']:
        if not study.study.followup.complete(report/folder): raise ValueError('Incomplete results: '+folder)
    if not study.study.followup.complete(report): raise ValueError('Final comparison report incomplete')
    study.study.previous.verify(json.loads((study.trained.OUTPUT/'sources.json').read_text()))
    markers = list((study.trained.OUTPUT/'stage1').glob('*/seed_*/complete.json'))+list((study.trained.OUTPUT/'stage2').glob('*/seed_*/complete.json'))
    if len(markers) != 12: raise ValueError('Expected four NOVA encoders and eight context models')
    for marker in markers: study.study.previous.verify(json.loads(marker.read_text())['files'])


def prepare_bundle():
    verify_results()
    members = []
    for name in ARTIFACTS:
        for path in (ROOT/'artifacts'/name).rglob('*'):
            if path.is_symlink(): raise ValueError('Publication never follows symlinks: '+str(path))
            if path.is_file() and include_artifact(path.relative_to(ROOT)): members.append(path)
    members = sorted(members)
    secret = re.compile(rb'(?:sk-[A-Za-z0-9_-]{20,}|github_pat_[A-Za-z0-9_]{30,}|gh[pousr]_[A-Za-z0-9]{30,})')
    for path in members:
        if path.suffix in ['.json', '.csv', '.txt', '.md', '.py', '.yaml', '.yml'] and secret.search(path.read_bytes()):
            raise ValueError('Potential credential; refusing publication: '+str(path))
    hashes = {str(p.relative_to(ROOT)): study.study.previous.io.sha(p) for p in members}
    if not ARCHIVE.exists():
        temporary = ARCHIVE.with_suffix('.partial')
        with tarfile.open(temporary, 'w:gz', compresslevel=3) as bundle:
            for path in members: bundle.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
        if temporary.stat().st_size > 1_900_000_000: raise ValueError('Archive exceeds safe Git LFS object limit')
        temporary.replace(ARCHIVE)
    # Verify actual archived bytes, not only the list of intended members.
    import hashlib
    with tarfile.open(ARCHIVE, 'r:gz') as bundle:
        if set(bundle.getnames()) != set(hashes): raise ValueError('Existing archive has different selected members')
        for member in bundle:
            if not member.isfile(): raise ValueError('Nonregular archive member')
            with bundle.extractfile(member) as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != hashes[member.name]: raise ValueError('Archived bytes differ: '+member.name)
    record = dict(archive=str(ARCHIVE.relative_to(ROOT)), archive_sha256=study.study.previous.io.sha(ARCHIVE),
        archive_bytes=ARCHIVE.stat().st_size, artifact_members=hashes, report_directories=REPORTS,
        no_credentials=True, no_live_ledger=True, no_provider_receipts=True,
        cancelled_non_nova_checkpoints_excluded=True, public_pretrained_weights_excluded=True,
        semantic_epoch_5_10_20_30_40_optimizer_rng_states_included=True,
        context_final_epoch400_optimizer_rng_states_included=True,
        redundant_context_epochs25_through375_excluded=True,
        completed_comparisons_only=True, all_completed_report_manifests_verified=True)
    destination = ROOT/'inputs/nova_20261208_publication_manifest.json'
    study.study.previous.io.freeze(destination, record)
    print(json.dumps(dict(archive=str(ARCHIVE), bytes=record['archive_bytes'], members=len(members),
        sha256=record['archive_sha256'])), flush=True)


if __name__ == '__main__': prepare_bundle()
