"""Publish only a scientifically complete, hash-verified hybrid study."""
import hashlib
from pathlib import Path
import re
import subprocess
import tarfile
from leuven_expansion import stage1_collection as io
from . import hybrid_improvements_study as study,causal_execution
from .experience_report import publication_member
from .unified_publication import partition


def publish(push=False):
    if not study.read(study.OUTPUT/'complete.json').get('complete'):raise ValueError('Completed scientific gate required')
    m=study.read(study.REPORT/'reproducibility_manifest.json');causal_execution._verify(m['source_hashes']);causal_execution._verify(m['report_hashes'])
    code=study.freeze_code()
    files=[]
    for root in [study.OUTPUT,study.REPORT]:
        for p in root.rglob('*'):
            if not p.is_file() or p.is_symlink() or not publication_member(p.relative_to(root)):continue
            if p.name.endswith('_pid.json') or p.name in ['status.json','publication_complete.json']:continue
            if any(q.startswith('epoch_') and q not in ['epoch_040','epoch_0400'] for q in p.relative_to(root).parts):continue
            files.append(p)
    files=sorted(files);members={str(p.relative_to(study.ROOT)):io.sha(p) for p in files};parts=[]
    secret=re.compile(rb'(?:sk-[A-Za-z0-9_-]{20,}|github_pat_[A-Za-z0-9_]{30,}|gh[pousr]_[A-Za-z0-9]{30,})')
    for p in files:
        if p.suffix in ['.json','.md','.csv','.txt'] and secret.search(p.read_bytes()):raise ValueError('Potential credential in publication')
    for i,group in enumerate(partition([(p,p.stat().st_size) for p in files],900_000_000),1):
        p=study.ROOT/'inputs'/f'hybrid_improvements_20261210_outputs.part{i:02d}.tar.gz'
        if not p.exists():
            tmp=p.with_suffix('.partial')
            with tarfile.open(tmp,'w:gz',compresslevel=3) as bundle:
                for source in group:bundle.add(source,arcname=str(source.relative_to(study.ROOT)),recursive=False)
            tmp.replace(p)
        with tarfile.open(p,'r:gz') as bundle:
            if set(bundle.getnames())!={str(q.relative_to(study.ROOT)) for q in group}:raise ValueError('Bundle member mismatch')
            for member in bundle:
                if not member.isfile():raise ValueError('Nonregular archive member')
                with bundle.extractfile(member) as content:h=hashlib.file_digest(content,'sha256').hexdigest()
                if h!=members[member.name]:raise ValueError('Bundle data hash mismatch')
        if p.stat().st_size>1_900_000_000:raise ValueError('LFS object safety limit exceeded')
        parts.append(dict(path=str(p.relative_to(study.ROOT)),bytes=p.stat().st_size,sha256=io.sha(p)))
    manifest=study.ROOT/'inputs/hybrid_improvements_20261210_publication_manifest.json';io.freeze(manifest,dict(complete=True,archives=parts,members=members,prior_dependency_commit=study.config()['reference_commit'],intermediate_states_retained_locally=True))
    if not push:return
    repo=study.ROOT.parent
    if io.sha(repo/'.gitattributes')!=code['publication_attributes_sha256']:raise ValueError('LFS attributes changed; manual publication review required')
    def git(*args):return subprocess.run(['git',*args],cwd=repo,check=True,capture_output=True,text=True).stdout.strip()
    if git('branch','--show-current')!='main':raise ValueError('Publication requires main')
    if subprocess.run(['git','diff','--cached','--quiet'],cwd=repo).returncode:raise ValueError('Pre-existing staged changes; refusing automatic commit')
    paths=[Path(p) for p in code['files']]+[study.CONFIG,repo/'.gitattributes',manifest,repo/'docs/iscci_semantic_retraining/SCRATCHPAD.md']
    paths+=list(study.DOC.glob('*.md'))+[study.ROOT/a['path'] for a in parts]
    git('add','--',*[str(p.relative_to(repo)) for p in paths]);git('add','-f','--',str(study.REPORT.relative_to(repo)));git('diff','--cached','--check')
    if subprocess.run(['git','diff','--cached','--quiet'],cwd=repo).returncode:git('commit','-m','Complete controlled hybrid ISC-CI study and reproducible results')
    git('push','origin','main');head=git('rev-parse','HEAD')
    if git('ls-remote','origin','refs/heads/main').split()[0]!=head:raise ValueError('Remote commit verification failed')
    io.atomic_json(study.OUTPUT/'publication_complete.json',dict(pushed=True,commit=head,archives=parts));print('Published '+head,flush=True)
