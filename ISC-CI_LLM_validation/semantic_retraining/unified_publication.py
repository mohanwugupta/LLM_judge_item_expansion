"""Verified, size-bounded publication of completed unified/expanded results."""
import hashlib
import json
from pathlib import Path
import re
import tarfile

from leuven_expansion import stage1_collection as io
from . import unified_expansion as study

NAME = 'unified_expanded_20261208_v1'
PREFIX = 'unified_expanded_20261209_outputs'


def include_artifact(relative):
    p = Path(relative).parts
    if len(p) < 3 or p[0] != 'artifacts' or '..' in p: return False
    if p[1] == 'nova_matched_20261208_v1':
        if len(p) < 6 or p[2] != 'stage1' or p[3] not in ['human', 'v5', 'v6'] or p[4] != 'seed_0': return False
    elif p[1] != NAME: return False
    tail = p[2:]; name = p[-1].lower()
    if any(x in ['receipts', 'logs', 'external', '__pycache__', 'predictions', 'representation_cache'] for x in tail): return False
    if name.startswith('.env') or name.endswith(('.log', '.tmp', '.partial', '.pyc', '.lock')): return False
    if '.sqlite' in name or name.endswith(('.db', '.db-wal', '.db-shm')) or name.endswith('_lock'): return False
    if tail[0] == 'stage2' and any(x.startswith('epoch_') and x != 'epoch_0400' for x in tail): return False
    return True


def partition(entries, limit):
    groups = []; active = []; size = 0
    for path, count in entries:
        if count > limit: raise ValueError('Individual archive member exceeds limit')
        if active and size+count > limit: groups.append(active); active = []; size = 0
        active.append(path); size += count
    if active: groups.append(active)
    return groups


def verify_results():
    output, report = study.locations()
    state = json.loads((output/'pipeline_status.json').read_text())
    if not state.get('evaluation_complete') or not state.get('training_complete'): raise ValueError('Pipeline incomplete')
    study.previous.followup.complete(report/'completed')
    study.previous.previous.verify(json.loads((output/'training_sources.json').read_text()))
    study.previous.previous.verify(json.loads((output/'evaluation_checkpoint_hashes.json').read_text()))
    study.previous.previous.verify(json.loads((report/'figure_manifest.json').read_text()))
    manifest = json.loads((report/'controls/manifest.json').read_text())
    study.previous.previous.verify({str(report/'controls'/p): h for p, h in manifest['output_hashes'].items()})
    if len(list((output/'representation_cache').glob('*.npz'))) != 240: raise ValueError('Incomplete representational evaluations')
    if len(list((output/'membership').glob('*.csv.gz'))) != 240: raise ValueError('Incomplete membership diagnostics')
    return output, report


def prepare_bundle():
    output, report = verify_results(); root = study.ROOT
    members = []; links = {}
    roots = [output]+[root/'artifacts/nova_matched_20261208_v1/stage1'/c/'seed_0' for c in ['human', 'v5', 'v6']]
    for folder in roots:
        for path in folder.rglob('*'):
            if path.is_symlink(): links[str(path.relative_to(root))] = str(path.resolve()); continue
            if path.is_file() and include_artifact(path.relative_to(root)): members.append(path)
    members = sorted(set(members))
    secret = re.compile(rb'(?:sk-[A-Za-z0-9_-]{20,}|github_pat_[A-Za-z0-9_]{30,}|gh[pousr]_[A-Za-z0-9]{30,})')
    for p in members+list(report.rglob('*')):
        if p.is_file() and p.suffix in ['.json', '.csv', '.md', '.txt', '.yaml', '.yml'] and secret.search(p.read_bytes()):
            raise ValueError('Potential credential; refusing publication: '+str(p))
    hashes = {str(p.relative_to(root)): io.sha(p) for p in members}
    groups = partition([(p, p.stat().st_size) for p in members], 1_000_000_000)
    print(json.dumps(dict(files=len(members), parts=len(groups), selected_bytes=sum(p.stat().st_size for p in members))), flush=True)
    archives = []
    for i, paths in enumerate(groups, 1):
        archive = root/'inputs'/f'{PREFIX}.part{i:02d}.tar.gz'
        if not archive.exists():
            temporary = archive.with_suffix('.partial')
            with tarfile.open(temporary, 'w:gz', compresslevel=3) as bundle:
                for p in paths: bundle.add(p, arcname=str(p.relative_to(root)), recursive=False)
            if temporary.stat().st_size > 1_900_000_000: raise ValueError('Archive exceeds Git LFS safety ceiling')
            temporary.replace(archive)
        with tarfile.open(archive, 'r:gz') as bundle:
            expected = {str(p.relative_to(root)) for p in paths}
            if set(bundle.getnames()) != expected: raise ValueError('Archive membership changed')
            for member in bundle:
                if not member.isfile(): raise ValueError('Archive contains nonregular member')
                with bundle.extractfile(member) as stream: actual = hashlib.file_digest(stream, 'sha256').hexdigest()
                if actual != hashes[member.name]: raise ValueError('Archive byte verification failed: '+member.name)
        row = dict(path=str(archive.relative_to(root)), bytes=archive.stat().st_size, sha256=io.sha(archive), members=len(paths))
        archives.append(row); print(json.dumps(row), flush=True)
    record = dict(complete=True, archives=archives, artifact_members=hashes, report_directory=str(report.relative_to(root)),
        report_hashes={str(p.relative_to(root)): io.sha(p) for p in report.rglob('*') if p.is_file()},
        symlinks_not_archived=links, no_live_accounting_or_credentials=True, no_raw_provider_receipts=True,
        no_new_training_or_api_calls=True, semantic_milestones_and_optimizer_rng_included=True,
        final_context_optimizer_rng_included=True, intermediate_context_snapshots_excluded=True,
        large_regenerable_prediction_and_representation_caches_excluded=True,
        item_predictions_and_named_probe_configuration_retained_in_reports=True,
        reused_matched_seed0_checkpoints_added=True,
        earlier_model_dependencies=['nova_20261208_outputs.tar.gz', 'v6_full_pipeline_20261208_outputs.tar.gz', 'luna_isc40_70_20261207_outputs.tar.gz'])
    io.freeze(root/'inputs/unified_expanded_20261209_publication_manifest.json', record)
    print(json.dumps(dict(complete=True, archives=len(archives), total_archive_bytes=sum(a['bytes'] for a in archives))), flush=True)


if __name__ == '__main__': prepare_bundle()
