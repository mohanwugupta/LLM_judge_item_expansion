"""Completion-gated verified Git LFS bundles using the existing publisher pattern."""
import hashlib
from pathlib import Path
import re
import subprocess
import tarfile
from leuven_expansion import stage1_collection as io
from . import environment_interactions_study as study,causal_execution
from .experience_report import publication_member
from .unified_publication import partition

PREFIX='environment_computation_interactions_v1'


def include_member(relative):
    p=Path(relative)
    validation_log=p.suffix=='.log' and any(part in ['validation','tdd'] for part in p.parts)
    if (not publication_member(p) and not validation_log) or p.name.endswith('_pid.json') or p.name in ['status.json','publication_complete.json']:return False
    return not any(part.startswith('epoch_') and part not in ['epoch_040','epoch_0400'] for part in p.parts)


def publication_files(output,report):
    roots=[Path(output),Path(report)];required=set()
    for root in roots:
        markers=list(root.rglob('complete.json'))+list(root.rglob('code_registry.json'))
        for marker in markers:
            record=study.read(marker)
            keys=['files'] if marker.name=='complete.json' else ['parent_snapshot_hashes','retained_completed_output_hashes']
            for name in {p for key in keys for p in record.get(key,{})}:
                path=Path(name)
                if any(path.is_relative_to(r) for r in roots):
                    if not path.is_file() or path.is_symlink():raise ValueError('Missing or nonregular bound output: '+name)
                    required.add(path)
    return sorted({p for root in roots for p in root.rglob('*') if p.is_file() and not p.is_symlink() and (include_member(p.relative_to(root)) or p in required)})


def publish(push=False):
    if not study.read(study.OUTPUT/'complete.json').get('complete'):raise ValueError('Scientific completion required')
    manifest=study.read(study.REPORT/'reproducibility_manifest.json')
    for key in ['source_hashes','code_hashes','report_hashes']:causal_execution._verify(manifest[key])
    study.verify();files=publication_files(study.OUTPUT,study.REPORT)
    members={str(p.relative_to(study.ROOT)):io.sha(p) for p in files};archives=[]
    secret=re.compile(rb'(?:sk-[A-Za-z0-9_-]{20,}|github_pat_[A-Za-z0-9_]{30,}|gh[pousr]_[A-Za-z0-9]{30,})')
    for p in files:
        if p.suffix in ['.json','.md','.txt','.csv','.html','.log'] and secret.search(p.read_bytes()):raise ValueError('Potential credential in publication')
    for i,group in enumerate(partition([(p,p.stat().st_size) for p in files],900_000_000),1):
        path=study.ROOT/'inputs'/f'{PREFIX}_outputs.part{i:02d}.tar.gz'
        if not path.exists():
            temporary=path.with_suffix('.partial')
            with tarfile.open(temporary,'w:gz',compresslevel=3) as bundle:
                for p in group:bundle.add(p,arcname=str(p.relative_to(study.ROOT)),recursive=False)
            temporary.replace(path)
        with tarfile.open(path,'r:gz') as bundle:
            if set(bundle.getnames())!={str(p.relative_to(study.ROOT)) for p in group}:raise ValueError('Archive member mismatch')
            for member in bundle:
                if not member.isfile():raise ValueError('Nonregular archive member')
                with bundle.extractfile(member) as data:digest=hashlib.file_digest(data,'sha256').hexdigest()
                if digest!=members[member.name]:raise ValueError('Archive content hash mismatch')
        if path.stat().st_size>1_900_000_000:raise ValueError('LFS object safety limit exceeded')
        archives.append(dict(path=str(path.relative_to(study.ROOT)),sha256=io.sha(path),bytes=path.stat().st_size))
    record=study.ROOT/'inputs'/f'{PREFIX}_publication_manifest.json'
    io.freeze(record,dict(complete=True,archives=archives,members=members,reference_commit=study.config()['reference_commit'],all_completion_bound_artifacts_included=True,unbound_intermediate_states_retained_locally=True))
    if not push:return
    repo=study.ROOT.parent
    def git(*args):return subprocess.run(['git',*args],cwd=repo,capture_output=True,text=True,check=True).stdout.strip()
    if git('branch','--show-current')!='main':raise ValueError('Publication requires main')
    if subprocess.run(['git','diff','--cached','--quiet'],cwd=repo).returncode:raise ValueError('Pre-existing staged changes; refusing automatic commit')
    paths=[Path(p) for p in study.read(study.active_code_registry_path())['files']]+[study.CONFIG,repo/'.gitattributes',repo/'docs/iscci_semantic_retraining/SCRATCHPAD.md',record]
    paths+=list(study.DOC.glob('*.md'))+[study.ROOT/a['path'] for a in archives]
    lfs=[str((study.ROOT/a['path']).relative_to(repo)) for a in archives]
    attributes=git('check-attr','filter','--',*lfs).splitlines()
    if len(attributes)!=len(lfs) or any(not line.endswith(': lfs') for line in attributes):raise ValueError('Archive is not covered by Git LFS')
    git('add','--',*[str(p.relative_to(repo)) for p in paths]);git('add','-f','--',str(study.REPORT.relative_to(repo)));git('diff','--cached','--check')
    if subprocess.run(['git','diff','--cached','--quiet'],cwd=repo).returncode:git('commit','-m','Complete ISC-CI environment and computational interaction study')
    git('push','origin','main');head=git('rev-parse','HEAD')
    if git('ls-remote','origin','refs/heads/main').split()[0]!=head:raise ValueError('Remote commit verification failed')
    io.atomic_json(study.OUTPUT/'publication_complete.json',dict(pushed=True,commit=head,archives=archives));print('Published '+head,flush=True)
