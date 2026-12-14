"""Source-bound successor study; historical scientific outputs remain read-only."""
from pathlib import Path
import resource
import shutil
import sys
import time
from leuven_expansion import stage1_collection as io
from . import mechanistic_study as previous

ROOT = previous.ROOT
OUTPUT = ROOT/'artifacts/functional_predictive_foundations_v1'
REPORT = ROOT/'reports/functional_predictive_foundations_v1'
DOC = ROOT.parent/'docs/iscci_semantic_retraining/functional_predictive_foundations'
CONFIG = ROOT/'configs/functional_predictive_foundations.json'
REQUEST = Path('/Users/mg9965/.codex/attachments/35c42508-8979-4181-841a-19240f24e2ec/Pasted text.txt')
read, identity, done, finish, blocking_lock = [getattr(previous, k) for k in ['read', 'identity', 'done', 'finish', 'blocking_lock']]
_LAST_CPU = time.process_time()


def config():
    c = read(CONFIG)
    if not all(c[k] for k in ['no_paid_calls', 'no_encoder_training', 'no_reference_changes']):
        raise ValueError('Scientific restrictions changed')
    if c['seeds'] != list(range(4)) or c['training_workers'] != 1:
        raise ValueError('Paired seed or fit-concurrency restriction changed')
    return c


def source_files():
    return sorted(list((ROOT/'semantic_retraining').glob('functional_*.py')) +
                  list((ROOT/'tests').glob('test_functional_*.py')) + [CONFIG] +
                  [ROOT/'requirements-functional-predictive.txt'] +
                  list(DOC.glob('*SPECIFICATION.md')) +
                  list(ROOT.glob('run_functional_predictive_foundations.py')))


def initialize():
    for folder in [OUTPUT, REPORT, DOC]:
        folder.mkdir(parents=True, exist_ok=True)
    path = OUTPUT/'source_registry.json'
    if path.exists():
        previous.causal_execution._verify(read(path)['sources'])
        return read(path)
    previous.verify(); config()
    manifest = read(previous.REPORT/'reproducibility_manifest.json')
    for k in ['source_hashes', 'code_hashes', 'report_hashes']:
        previous.causal_execution._verify(manifest[k])
    shutil.copy2(REQUEST, OUTPUT/'IMPLEMENTATION_REQUEST.md')
    sources = dict(manifest['source_hashes'])
    sources.update(manifest['code_hashes']); sources.update(manifest['report_hashes'])
    paths = [CONFIG, DOC/'SCIENTIFIC_SPECIFICATION.md', OUTPUT/'IMPLEMENTATION_REQUEST.md',
             previous.REPORT/'reproducibility_manifest.json', previous.OUTPUT/'complete.json',
             ROOT.parent/'Semantic_Cognition_Theory_Note.docx', ROOT.parent/'deep-research-report (7).md']
    sources.update({str(p): io.sha(p) for p in paths})
    record = dict(sources=sources, reference_commit=config()['reference_commit'],
                  external_eligibility=config()['external_eligibility'],
                  external_outcomes_not_yet_inspected=True, historical_results_immutable=True)
    io.freeze(path, record)
    return record


def verify():
    previous.causal_execution._verify(read(OUTPUT/'source_registry.json')['sources'])
    extra=OUTPUT/'additional_source_registry.json'
    if extra.exists(): previous.causal_execution._verify(read(extra)['sources'])
    extra=OUTPUT/'correction_source_registry.json'
    if extra.exists(): previous.causal_execution._verify(read(extra)['sources'])
    inputs=OUTPUT/'input_registry.json'
    if inputs.exists(): previous.causal_execution._verify(read(inputs)['sources'])
    path = OUTPUT/'code_registry.json'
    if path.exists():
        record=read(path)
        previous.causal_execution._verify(record['registry_hashes'])
        previous.causal_execution._verify(record['files'])


def freeze_code():
    gate = read(OUTPUT/'preflight.json')
    if not gate['passed']:
        raise ValueError('Passed source-bound preflight required')
    previous.causal_execution._verify(gate['validation_source_hashes'])
    registries=[OUTPUT/(name+'.json') for name in ['source_registry','input_registry','additional_source_registry','correction_source_registry']]
    if not all(p.exists() for p in registries): raise ValueError('Complete prepared input registries required')
    io.freeze(OUTPUT/'code_registry.json', dict(files=gate['validation_source_hashes'],
        registry_hashes={str(p):io.sha(p) for p in registries}))


def budget(child_cpu=0.):
    global _LAST_CPU
    now = time.process_time(); delta = max(0, now-_LAST_CPU)+child_cpu; _LAST_CPU = now
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == 'darwin' else 1024)
    with blocking_lock(OUTPUT/'accounting_lock'):
        path = OUTPUT/'resource_progress.json'
        old = read(path) if path.exists() else dict(cpu_seconds=0)
        record = dict(cpu_seconds=old['cpu_seconds']+delta,
                      max_observed_rss_bytes=max(rss, old.get('max_observed_rss_bytes', 0)),
                      disk_bytes=sum(p.stat().st_size for root in [OUTPUT,REPORT] for p in root.rglob('*') if p.is_file())+
                      sum(p.stat().st_size for p in (ROOT/'inputs').glob('functional_predictive_foundations_v1_outputs.part*.tar.gz')))
        io.atomic_json(path, record)
    limit = config()['resource_limits']
    if record['cpu_seconds'] > limit['cpu_hours']*3600 or rss > limit['rss_bytes'] or record['disk_bytes'] > limit['disk_bytes']:
        raise ValueError('Study resource ceiling reached; resume records retained')
    return record


def require_training_gate():
    gate=read(OUTPUT/'preflight.json')
    if not gate['passed']:
        raise ValueError('Passed preflight required')
    previous.causal_execution._verify(gate['validation_source_hashes'])
    verify(); budget()
