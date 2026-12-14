"""Immutable source registry and bounded execution for the mechanistic batch."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import resource
import shutil
import sys
import time
from leuven_expansion import stage1_collection as io
from . import environment_interactions_study as previous, causal_execution

ROOT = previous.ROOT
OUTPUT = ROOT/'artifacts/mechanistic_foundations_v1'
REPORT = ROOT/'reports/mechanistic_foundations_v1'
DOC = ROOT.parent/'docs/iscci_semantic_retraining/mechanistic_foundations'
CONFIG = ROOT/'configs/mechanistic_foundations.json'
REQUEST = Path('/Users/mg9965/.codex/attachments/eae9fd65-ab26-4e53-afdd-c431c711a368/Pasted text.txt')
_LAST_CPU = time.process_time()


def read(path):
    return json.loads(Path(path).read_text())


def validate_config(c):
    if (c['isc_epochs'], c['ci_epochs'], c['hub'], c['seeds']) != (40, 400, 64, [0, 1, 2, 3]):
        raise ValueError('Frozen reference training changed')
    if not all(c[k] for k in ['no_paid_calls', 'no_reference_retraining', 'no_human_selection']):
        raise ValueError('Scientific scope changed')
    if c['training_workers'] != 1 or c['resource_limits'] != dict(cpu_hours=48, rss_bytes=6000000000, disk_bytes=25000000000):
        raise ValueError('Existing resource limits changed')
    return c


def config():
    return validate_config(read(CONFIG))


def references():
    return previous.references()


def identity(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def done(folder):
    folder = Path(folder); marker = folder/'complete.json'
    if marker.exists():
        causal_execution._verify(read(marker)['files'])
        return True
    folder.mkdir(parents=True, exist_ok=True)
    return False


def finish(folder, extra_files=(), **metadata):
    folder = Path(folder)
    files = [p for p in folder.iterdir() if p.is_file() and p.name not in ['complete.json', 'status.json']]
    files += [Path(p) for p in extra_files]
    io.freeze(folder/'complete.json', dict(files={str(p): io.sha(p) for p in files}, **metadata))


def source_files():
    return sorted(list((ROOT/'semantic_retraining').glob('mechanistic_*.py')) +
                  list((ROOT/'tests').glob('test_mechanistic_*.py')) + [CONFIG] +
                  list(DOC.glob('*SPECIFICATION.md')) +
                  ([ROOT/'run_mechanistic_foundations.py'] if (ROOT/'run_mechanistic_foundations.py').exists() else []))


def initialize():
    for folder in [OUTPUT, REPORT, DOC]:
        folder.mkdir(parents=True, exist_ok=True)
    config()
    path = OUTPUT/'source_registry.json'
    if path.exists():
        causal_execution._verify(read(path)['sources'])
        return read(path)
    previous.verify()
    manifest = read(previous.REPORT/'reproducibility_manifest.json')
    for key in ['source_hashes', 'code_hashes', 'report_hashes']:
        causal_execution._verify(manifest[key])
    paths = [CONFIG, ROOT.parent/'mega_prd.md', previous.REPORT/'reproducibility_manifest.json',
             previous.OUTPUT/'complete.json', ROOT/'upstream/ISC_original_paper.pdf',
             ROOT.parent/'ISCCI_2026Jan_ArXiv.pdf']
    if REQUEST.exists():
        shutil.copy2(REQUEST, OUTPUT/'IMPLEMENTATION_REQUEST.md')
        paths.append(OUTPUT/'IMPLEMENTATION_REQUEST.md')
    sources = {str(p): io.sha(p) for p in paths}
    sources.update(manifest['source_hashes']); sources.update(manifest['code_hashes'])
    sources.update(manifest['report_hashes'])
    record = dict(reference_commit=config()['reference_commit'], sources=sources,
                  historical_results_immutable=True, new_study_limits=config()['resource_limits'])
    io.freeze(path, record)
    return record


def active_code_registry_path():
    pointer = OUTPUT/'active_code_revision.json'
    if not pointer.exists():
        return OUTPUT/'code_registry.json'
    record = read(pointer); relative = Path(record['path'])
    if relative.is_absolute() or '..' in relative.parts or not relative.parts or relative.parts[0] != 'engineering_revisions':
        raise ValueError('Invalid engineering revision path')
    path = OUTPUT/relative
    if io.sha(path) != record['sha256']:
        raise ValueError('Engineering revision registry changed')
    return path


def freeze_code():
    gate = read(OUTPUT/'preflight.json')
    if not gate.get('passed') or not gate.get('validation_source_hashes'):
        raise ValueError('Passed source-bound preflight required')
    causal_execution._verify(gate['validation_source_hashes'])
    active = active_code_registry_path()
    if active != OUTPUT/'code_registry.json':
        verify(); record = read(active)
        if record['files'] != gate['validation_source_hashes']:
            raise ValueError('Active revision differs from current preflight; activate a validated successor')
        return record
    snapshot = OUTPUT/'validation/executed_sources'/identity(gate['validation_source_hashes'])
    snapshot.mkdir(parents=True, exist_ok=True)
    copied = {}
    for name, digest in gate['validation_source_hashes'].items():
        source = Path(name); target = snapshot/source.name
        if not target.exists():
            shutil.copy2(source, target)
        if io.sha(target) != digest:
            raise ValueError('Executed source snapshot changed')
        copied[str(target)] = digest
    record = dict(files=gate['validation_source_hashes'],
                  source_registry_sha256=io.sha(OUTPUT/'source_registry.json'),
                  executed_source_snapshot_hashes=copied)
    io.freeze(OUTPUT/'code_registry.json', record)
    return record


def verify():
    active = active_code_registry_path(); code = read(active)
    if active != OUTPUT/'code_registry.json':
        if io.sha(OUTPUT/'code_registry.json') != code['parent_code_registry_sha256']:
            raise ValueError('Original code registry changed')
        causal_execution._verify(code['parent_snapshot_hashes'])
        causal_execution._verify({code['validation_record_path']: code['preflight_sha256']})
        causal_execution._verify({code['parent_active_registry_path']: code['parent_active_registry_sha256']})
        causal_execution._verify(code['retained_completed_output_hashes'])
    if io.sha(OUTPUT/'source_registry.json') != code['source_registry_sha256']:
        raise ValueError('Scientific source registry changed')
    causal_execution._verify(code['files'])
    causal_execution._verify(code.get('executed_source_snapshot_hashes', {}))
    causal_execution._verify(read(OUTPUT/'source_registry.json')['sources'])


@contextmanager
def blocking_lock(path):
    while True:
        manager = io.lock(path)
        try:
            manager.__enter__(); break
        except ValueError as exc:
            if str(exc) != 'Another process owns this shard':
                raise
            time.sleep(2)
    try:
        yield
    finally:
        manager.__exit__(None, None, None)


def budget():
    global _LAST_CPU
    OUTPUT.mkdir(parents=True, exist_ok=True)
    now = time.process_time(); delta = max(0, now-_LAST_CPU); _LAST_CPU = now
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == 'darwin' else 1024)
    with blocking_lock(OUTPUT/'accounting_lock'):
        path = OUTPUT/'resource_progress.json'
        old = read(path) if path.exists() else dict(cpu_seconds=0)
        record = dict(cpu_seconds=old['cpu_seconds']+delta, peak_rss_bytes=rss,
                      max_observed_rss_bytes=max(rss, old.get('max_observed_rss_bytes', 0)),
                      disk_bytes=sum(p.stat().st_size for p in OUTPUT.rglob('*') if p.is_file()))
        io.atomic_json(path, record)
    limit = config()['resource_limits']
    if record['cpu_seconds'] > limit['cpu_hours']*3600 or rss > limit['rss_bytes'] or record['disk_bytes'] > limit['disk_bytes']:
        raise ValueError('Existing resource safeguard reached; partial results preserved')
    return record


def charge_subprocess_cpu(seconds, purpose):
    if not 0 <= seconds < float('inf'):
        raise ValueError('Finite nonnegative waited subprocess CPU required')
    with blocking_lock(OUTPUT/'accounting_lock'):
        path = OUTPUT/'resource_progress.json'
        record = read(path) if path.exists() else dict(cpu_seconds=0)
        record['cpu_seconds'] += seconds
        io.atomic_json(path, record)
        ledger = OUTPUT/'subprocess_cpu_ledger.json'
        history = read(ledger) if ledger.exists() else dict(events=[])
        history['events'].append(dict(cpu_seconds=seconds, purpose=purpose))
        io.atomic_json(ledger, history)


@contextmanager
def training_lock():
    with blocking_lock(OUTPUT/'training_lock'):
        budget()
        try:
            yield
        finally:
            budget()


def require_training_gate():
    gate = read(OUTPUT/'preflight.json')
    if not gate.get('passed'):
        raise ValueError('Passed preflight required before training')
    verify(); budget()


def classify_previous_pending(reason, outcome=None):
    text = str(reason).lower()
    if 'shared-defined' in text:
        return 'unavailable'
    if 'one task/dataset' in text:
        return 'deferred' if outcome == 'computational' else 'unresolved'
    if 'untrained' in text or 'not scheduled' in text:
        return 'deferred'
    return 'unresolved'
