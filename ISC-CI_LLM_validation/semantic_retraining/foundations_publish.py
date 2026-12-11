"""Publish only gated completed foundations results, with verified LFS bundles."""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import re
from leuven_expansion import stage1_collection as io
from . import foundations_study as study,causal_execution
from .foundations_supplement import OUTPUT,REPORT,read
from .experience_report import publication_member
from .unified_publication import partition


def publish(push=False):
    if not read(OUTPUT/'complete.json')['complete']:raise ValueError('Completion gate required')
    manifest=read(REPORT/'reproducibility_manifest.json');causal_execution._verify(manifest['source_hashes']);causal_execution._verify(manifest['report_hashes'])
    if (OUTPUT/'publication_complete.json').exists():
        record=read(OUTPUT/'publication_complete.json')
        for part in record['archives']:
            if io.sha(study.ROOT/part['path'])!=part['sha256']:raise ValueError('Published bundle changed')
        print(json.dumps(dict(already_published=True,commit=record['commit'])),flush=True);return
    root=study.ROOT;files=[]
    for folder in [study.OUTPUT,study.REPORT]:
        for p in folder.rglob('*'):
            if not p.is_file() or p.is_symlink() or not publication_member(p.relative_to(folder)):continue
            if p.name.endswith('_pid.json') or p.name in ['status.json']:continue
            if any(part.startswith('epoch_') and part!='epoch_0400' for part in p.relative_to(folder).parts):continue
            files.append(p)
    files=sorted(files);hashes={str(p.relative_to(root)):io.sha(p) for p in files};parts=[]
    secret=re.compile(rb'(?:sk-[A-Za-z0-9_-]{20,}|github_pat_[A-Za-z0-9_]{30,}|gh[pousr]_[A-Za-z0-9]{30,})')
    for p in files:
        if p.suffix in ['.json','.csv','.md','.txt','.yaml'] and secret.search(p.read_bytes()):raise ValueError('Potential credential; refusing publication: '+str(p))
    for i,group in enumerate(partition([(p,p.stat().st_size) for p in files],900_000_000),1):
        path=root/'inputs'/f'computational_foundations_20261210_outputs.part{i:02d}.tar.gz'
        if not path.exists():
            tmp=path.with_suffix('.partial')
            with tarfile.open(tmp,'w:gz',compresslevel=3) as bundle:
                for p in group:bundle.add(p,arcname=str(p.relative_to(root)),recursive=False)
            tmp.replace(path)
        if path.stat().st_size>1_900_000_000:raise ValueError('LFS safety ceiling exceeded')
        with tarfile.open(path,'r:gz') as bundle:
            if set(bundle.getnames())!={str(p.relative_to(root)) for p in group}:raise ValueError('Archive membership mismatch')
            for member in bundle:
                if not member.isfile():raise ValueError('Nonregular archive member')
                with bundle.extractfile(member) as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
                if actual!=hashes[member.name]:raise ValueError('Archive byte mismatch')
        parts.append(dict(path=str(path.relative_to(root)),sha256=io.sha(path),bytes=path.stat().st_size))
        print(json.dumps(parts[-1]),flush=True)
    pm=root/'inputs/computational_foundations_20261210_publication_manifest.json'
    io.freeze(pm,dict(complete=True,archives=parts,members=hashes,intermediate_optimizer_snapshots_retained_locally=True,paid_api_calls=0,restore='Extract all parts from ISC-CI_LLM_validation; earlier frozen source/model bundles remain dependencies.'))
    if not push:return
    repo=root.parent
    source=read(OUTPUT/'sources.json')
    if io.sha(repo/'.gitattributes')!=source['publication_attributes_sha256']:raise ValueError('Git attributes changed; manual publication review required')
    def git(*args):
        r=subprocess.run(['git',*args],cwd=repo,check=True,capture_output=True,text=True);print(r.stdout+r.stderr,flush=True);return r
    if subprocess.run(['git','diff','--cached','--quiet'],cwd=repo).returncode:raise ValueError('Pre-existing staged changes; refusing automatic commit')
    if git('branch','--show-current').stdout.strip()!='main':raise ValueError('Refusing publication outside main')
    controlled=[Path(p) for p in manifest['source_hashes']]+[repo/'.gitattributes',pm]+[root/p['path'] for p in parts]
    controlled += [Path(p) for p,h in source.get('publication_docs',{}).items() if io.sha(Path(p))==h]
    # Do not stage unrelated workspace changes or invoke reset/rebase/force-push.
    git('add','--',*[str(p.relative_to(repo)) for p in controlled])
    direct=[p for p in study.REPORT.rglob('*') if p.is_file() and p.suffix in ['.md','.json','.csv','.png','.pdf'] and p.stat().st_size<80_000_000]
    git('add','-f','--',*[str(p.relative_to(repo)) for p in direct]);git('diff','--cached','--check')
    if subprocess.run(['git','diff','--cached','--quiet'],cwd=repo).returncode:git('commit','-m','Complete computational foundations experiments and verified results')
    git('push','origin','main');commit=git('rev-parse','HEAD').stdout.strip();remote=git('ls-remote','origin','refs/heads/main').stdout.split()[0]
    if commit!=remote:raise ValueError('Remote main verification failed')
    io.atomic_json(OUTPUT/'publication_complete.json',dict(pushed=True,commit=commit,archives=parts));print(json.dumps(dict(published=True,commit=commit)),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--push',action='store_true');args=p.parse_args();publish(args.push)
