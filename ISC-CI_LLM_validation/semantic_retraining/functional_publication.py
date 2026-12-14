"""Source-verified bounded archives and a scoped local commit, never auto-push."""
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tarfile
from leuven_expansion import stage1_collection as io
from . import functional_study as study


def may_archive(path):
    p=Path(path)
    if p==study.OUTPUT/'resource_progress.json': return False
    third_party='external_sources' in p.parts and any(k in p.parts for k in ['Bhatia2024','Bhatia2024_tables'])
    return not third_party or p.suffix=='.json'


def append_completion_note(path,resources,controls,applications):
    marker='## Functional Predictive Foundations V1: Scientific Completion'
    path=Path(path)
    if marker in path.read_text(): return
    with path.open('a') as handle:
        handle.write('\n'+marker+'\n\n'+
            f'Completed {controls} common-controller fits and {applications} new application readouts; '
            'no ISC or CI400 retraining. All registered workstreams and report/source gates passed. '
            f"Scientific resource snapshot: {resources['cpu_seconds']:.2f} checked CPU-seconds. " +
            'Independent human validation remains unestablished under the frozen coverage/independence gates. '
            'Complete results: ISC-CI_LLM_validation/reports/functional_predictive_foundations_v1/index.html. '
            'Publication verifies bounded archives before a scoped local commit. No automatic push; '
            'see publication_complete.json for the actual commit outcome.\n')


def publish(commit=False):
    if not (study.OUTPUT/'complete.json').exists():
        raise ValueError('Scientific completion required before publication')
    study.verify(); manifest=study.read(study.REPORT/'REPRODUCIBILITY_MANIFEST.json')
    for key in ['source_hashes','code_hashes','report_hashes']:
        study.previous.causal_execution._verify(manifest[key])
    controls=len(list((study.OUTPUT/'A/controllers').glob('*/complete.json')))+len(list((study.OUTPUT/'A/conditional_nova/controllers').glob('*/complete.json')))
    append_completion_note(study.ROOT.parent/'docs/iscci_semantic_retraining/SCRATCHPAD.md',manifest['resource_snapshot'],controls,
        sum(not j['reuse'] for j in study.read(study.OUTPUT/'B/manifest.json')['jobs']))
    from .environment_interactions_publication import publication_files
    from .unified_publication import partition
    available=publication_files(study.OUTPUT,study.REPORT)
    excluded={str(p.relative_to(study.ROOT)):dict(sha256=io.sha(p),reason='Original third-party source license unverified; retain locally and retrieve from original OSF')
              for p in available if not may_archive(p) and p!=study.OUTPUT/'resource_progress.json'}
    files=[p for p in available if may_archive(p)]; members={str(p.relative_to(study.ROOT)):io.sha(p) for p in files}
    secret=re.compile(rb'(?:sk-[A-Za-z0-9_-]{20,}|github_pat_[A-Za-z0-9_]{30,}|gh[pousr]_[A-Za-z0-9]{30,})')
    for p in files:
        if p.suffix in ['.json','.md','.txt','.csv','.html','.log'] and secret.search(p.read_bytes()):
            raise ValueError('Possible credential; refusing publication')
    archives=[]
    for i,group in enumerate(partition([(p,p.stat().st_size) for p in files],900_000_000),1):
        path=study.ROOT/'inputs'/f'functional_predictive_foundations_v1_outputs.part{i:02d}.tar.gz'
        if not path.exists():
            temporary=path.with_suffix('.partial')
            with tarfile.open(temporary,'w:gz',compresslevel=3) as archive:
                for p in group: archive.add(p,arcname=str(p.relative_to(study.ROOT)),recursive=False)
            temporary.replace(path)
        with tarfile.open(path,'r:gz') as archive:
            if set(archive.getnames())!={str(p.relative_to(study.ROOT)) for p in group}: raise ValueError('Archive membership changed')
            for member in archive:
                if not member.isfile(): raise ValueError('Nonregular scientific archive member')
                with archive.extractfile(member) as handle:
                    if hashlib.file_digest(handle,'sha256').hexdigest()!=members[member.name]: raise ValueError('Archive content changed')
        if path.stat().st_size>1_900_000_000: raise ValueError('LFS object safety ceiling exceeded')
        archives.append(dict(path=str(path.relative_to(study.ROOT)),sha256=io.sha(path),bytes=path.stat().st_size))
        study.budget()
    target=study.ROOT/'inputs/functional_predictive_foundations_v1_publication_manifest.json'
    io.freeze(target,dict(complete=True,archives=archives,members=members,excluded_third_party_sources=excluded,
        live_resource_ledger_excluded=True,scientific_resource_snapshot='REPRODUCIBILITY_MANIFEST.json',
        original_source='https://osf.io/gebqv/',source_fetch='PYTHONPATH=ISC-CI_LLM_validation python -m semantic_retraining.functional_external --bhatia-tables',
        generated_results_included=True,reference_commit=study.config()['reference_commit']))
    if not commit: return archives
    repo=study.ROOT.parent
    def git(*args):
        return subprocess.run(['git',*args],cwd=repo,capture_output=True,text=True,check=True).stdout.strip()
    if git('branch','--show-current')!='main': raise ValueError('Scoped scientific commit requires main')
    if subprocess.run(['git','diff','--cached','--quiet'],cwd=repo).returncode: raise ValueError('Preexisting staged changes; refusing automatic commit')
    subprocess.run(['git','merge-base','--is-ancestor',study.config()['reference_commit'],'HEAD'],cwd=repo,check=True)
    paths=[Path(p) for p in study.read(study.OUTPUT/'code_registry.json')['files']]+list(study.DOC.glob('*.md'))
    paths += [repo/'docs/iscci_semantic_retraining/SCRATCHPAD.md',target]+[study.ROOT/a['path'] for a in archives]
    large=[study.ROOT/a['path'] for a in archives]+[p for p in study.REPORT.rglob('*') if p.is_file() and p.stat().st_size>=40_000_000]
    for p in large: git('lfs','track',str(p.relative_to(repo)))
    git('add','--',*[str(p.relative_to(repo)) for p in paths],'.gitattributes')
    git('add','-f','--',str(study.REPORT.relative_to(repo)))
    if large: git('add','--renormalize','-f','--',*[str(p.relative_to(repo)) for p in large])
    git('-c','core.whitespace=-blank-at-eof','diff','--cached','--check')
    for p in large:
        content=subprocess.run(['git','show',':'+str(p.relative_to(repo))],cwd=repo,capture_output=True,check=True).stdout
        if not content.startswith(b'version https://git-lfs.github.com/spec/v1\n'): raise ValueError('Large scientific output is not an LFS pointer')
    if subprocess.run(['git','diff','--cached','--quiet'],cwd=repo).returncode:
        git('commit','-m','Complete functional and predictive ISC-CI foundations study')
    head=git('rev-parse','HEAD')
    io.atomic_json(study.OUTPUT/'publication_complete.json',dict(committed=True,commit=head,pushed=False,archives=archives))
    io.atomic_json(study.OUTPUT/'status.json',dict(complete=True,stage='complete',commit_pending=False,commit=head,pushed=False))
    print('Committed '+head+' locally; no automatic push',flush=True)
    return archives
