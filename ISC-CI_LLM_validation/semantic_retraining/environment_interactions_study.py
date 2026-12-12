"""Shared immutable inputs and existing completion/lock conventions for A--E."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import resource
import sys
import time
from leuven_expansion import stage1_collection as io
from . import hybrid_improvements_study as previous, causal_execution

ROOT=previous.ROOT
OUTPUT=ROOT/'artifacts/environment_computation_interactions_v1'
REPORT=ROOT/'reports/environment_computation_interactions_v1'
DOC=ROOT.parent/'docs/iscci_semantic_retraining/environment_computation_interactions'
CONFIG=ROOT/'configs/environment_computation_interactions.json'
REQUEST=Path('/Users/mg9965/.codex/attachments/38a0b5f6-51f1-4ed0-a162-6d0b9e82d159/Pasted text.txt')
_LAST_CPU=time.process_time()


def read(path):return json.loads(Path(path).read_text())


def validate_config(c):
    if (c['isc_epochs'],c['ci_epochs'],c['episodes_per_epoch'],c['seeds'])!=(40,400,1024,[0,1,2,3]):raise ValueError('Native schedule changed')
    if not c['no_paid_calls'] or not c['no_reference_retraining'] or c['training_workers']!=1:raise ValueError('Scientific/resource scope changed')
    return c


def config():return validate_config(read(CONFIG))


def done(folder):
    folder=Path(folder);p=folder/'complete.json'
    if p.exists():causal_execution._verify(read(p)['files']);return True
    folder.mkdir(parents=True,exist_ok=True);return False


def finish(folder,extra_files=(),**metadata):
    folder=Path(folder)
    files=[p for p in folder.iterdir() if p.is_file() and p.name not in ['complete.json','status.json']]+list(extra_files)
    io.freeze(folder/'complete.json',dict(files={str(p):io.sha(p) for p in files},**metadata))


def fit_identity(record):return hashlib.sha256(json.dumps(record,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def references():return previous.read(previous.OUTPUT/'registry.json')['references']


def initialize():
    OUTPUT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    config();p=OUTPUT/'source_registry.json'
    dependency=read(previous.REPORT/'reproducibility_manifest.json')
    io.freeze(OUTPUT/'dependency_registry.json',dict(sources=dependency['source_hashes'],reports=dependency['report_hashes'],manifest_sha256=io.sha(previous.REPORT/'reproducibility_manifest.json')))
    if p.exists():causal_execution._verify(read(p)['sources']);return read(p)
    manifest=dependency
    causal_execution._verify(manifest['source_hashes']);causal_execution._verify(manifest['report_hashes'])
    sources={str(CONFIG):io.sha(CONFIG),str(ROOT.parent/'mega_prd.md'):io.sha(ROOT.parent/'mega_prd.md'),str(previous.REPORT/'reproducibility_manifest.json'):io.sha(previous.REPORT/'reproducibility_manifest.json')}
    if REQUEST.exists():
        import shutil
        shutil.copy2(REQUEST,OUTPUT/'IMPLEMENTATION_REQUEST.md');sources[str(OUTPUT/'IMPLEMENTATION_REQUEST.md')]=io.sha(OUTPUT/'IMPLEMENTATION_REQUEST.md')
    for j in references():
        for k in ['checkpoint','matrix']:sources[j[k]]=io.sha(Path(j[k]))
    io.freeze(p,dict(sources=sources,config=config(),historical_results_immutable=True));return read(p)


def active_code_registry_path():
    pointer=OUTPUT/'active_code_revision.json'
    if not pointer.exists():return OUTPUT/'code_registry.json'
    record=read(pointer);relative=Path(record['path'])
    if relative.is_absolute() or '..' in relative.parts or not relative.parts or relative.parts[0]!='engineering_revisions':raise ValueError('Invalid engineering revision path')
    path=OUTPUT/relative
    if io.sha(path)!=record['sha256']:raise ValueError('Engineering revision registry changed')
    return path


def freeze_code():
    gate=read(OUTPUT/'preflight.json')
    if not gate.get('passed') or not gate.get('validation_source_hashes'):raise ValueError('Source-bound preflight required before freezing production code')
    causal_execution._verify(gate['validation_source_hashes'])
    if active_code_registry_path()!=OUTPUT/'code_registry.json':
        verify();return read(active_code_registry_path())
    files=list((ROOT/'semantic_retraining').glob('environment_interactions_*.py'))+list((ROOT/'tests').glob('test_environment_interactions_*.py'))+[ROOT/'run_environment_interactions.py']
    files+=list(DOC.glob('*SPECIFICATION.md'))
    value=dict(files={str(p):io.sha(p) for p in files},source_registry_sha256=io.sha(OUTPUT/'source_registry.json'),dependency_registry_sha256=io.sha(OUTPUT/'dependency_registry.json'))
    io.freeze(OUTPUT/'code_registry.json',value);return value


def verify():
    path=active_code_registry_path();code=read(path)
    if path!=OUTPUT/'code_registry.json':
        if io.sha(OUTPUT/'code_registry.json')!=code['parent_code_registry_sha256']:raise ValueError('Original code registry changed')
        causal_execution._verify(code['parent_snapshot_hashes'])
        causal_execution._verify(code['retained_completed_output_hashes'])
        causal_execution._verify({code['validation_record_path']:code['preflight_sha256']})
        if 'parent_active_registry_path' in code:causal_execution._verify({code['parent_active_registry_path']:code['parent_active_registry_sha256']})
    if io.sha(OUTPUT/'source_registry.json')!=code['source_registry_sha256'] or io.sha(OUTPUT/'dependency_registry.json')!=code['dependency_registry_sha256']:raise ValueError('Frozen registry changed')
    causal_execution._verify(read(OUTPUT/'source_registry.json')['sources']);causal_execution._verify(code['files'])
    dependency=read(OUTPUT/'dependency_registry.json');causal_execution._verify(dependency['sources']);causal_execution._verify(dependency['reports'])


def verify_recorded_sources(files):
    """Resolve a superseded code hash to its archive, never substitute input data."""
    for filename,expected in files.items():
        current=io.sha(Path(filename))
        if current==expected:continue
        path=active_code_registry_path()
        if path==OUTPUT/'code_registry.json':raise ValueError('Frozen source changed: '+filename)
        code=read(path);original=read(OUTPUT/'code_registry.json')
        if original['files'].get(str(filename))!=expected or code['files'].get(str(filename))!=current:
            raise ValueError('Frozen source/artifact changed: '+filename)
        if expected not in code['parent_snapshot_hashes'].values():raise ValueError('Missing original source archive: '+filename)
        verify()


def budget():
    global _LAST_CPU
    OUTPUT.mkdir(parents=True,exist_ok=True)
    limits=config()['resource_limits'];rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    now=time.process_time();delta=max(0,now-_LAST_CPU);_LAST_CPU=now
    with blocking_lock(OUTPUT/'accounting_lock'):
        p=OUTPUT/'resource_progress.json';old=read(p) if p.exists() else {'cpu_seconds':0}
        record=dict(cpu_seconds=old['cpu_seconds']+delta,peak_rss_bytes=rss,max_observed_rss_bytes=max(rss,old.get('max_observed_rss_bytes',0)),disk_bytes=sum(p.stat().st_size for p in OUTPUT.rglob('*') if p.is_file()))
        io.atomic_json(p,record)
    if rss>limits['rss_bytes'] or record['cpu_seconds']>limits['cpu_hours']*3600 or record['disk_bytes']>limits['disk_bytes']:raise ValueError('Existing resource safeguard reached; partial results retained')
    return record


@contextmanager
def blocking_lock(path):
    while True:
        manager=io.lock(path)
        try:
            manager.__enter__();break
        except ValueError as exc:
            if str(exc)!='Another process owns this shard':raise
            time.sleep(2)
    try:yield
    finally:manager.__exit__(None,None,None)


@contextmanager
def training_lock():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with blocking_lock(OUTPUT/'training_lock'):
        budget();yield;budget()
