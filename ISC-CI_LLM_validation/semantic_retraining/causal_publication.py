"""Byte-verified publication of the completed primary causal study; no fitting."""
import hashlib
import json
from pathlib import Path
import re
import tarfile

from leuven_expansion import stage1_collection as io
from . import causal_study as study
from .causal_execution import plan, _verify
from .experience_report import publication_member
from .unified_publication import partition

NAME='causal_environments_20261210_v1'
PREFIX='causal_environments_20261210_outputs'


def include_member(relative):
    p=Path(relative)
    if len(p.parts)<3 or p.parts[0] not in ['artifacts','reports'] or p.parts[1]!=NAME or '..' in p.parts:return False
    if not publication_member(p) or any(v.startswith('.') for v in p.parts):return False
    if p.name=='coordinator_pid.json':return False
    if any(v in ['logs','fit_lock','pipeline_lock','coordinator_lock'] for v in p.parts):return False
    if p.parts[0]=='artifacts' and 'models' in p.parts:
        if any(v.startswith('epoch_') and v not in ['epoch_040','epoch_0400'] for v in p.parts):return False
    return True


def direct_report(relative):
    p=Path(relative)
    return (len(p.parts)==1 and p.suffix in ['.md','.csv','.json']) or (p.parts[0]=='figures' and p.suffix in ['.csv','.png','.pdf'])


def verify_results():
    output,report=study.locations();record=plan()
    if not json.loads((output/'complete.json').read_text())['complete']:raise ValueError('Primary study incomplete')
    _verify(record['sources'])
    evaluation=json.loads((report/'evaluation_complete.json').read_text())
    if not evaluation['complete']:raise ValueError('Evaluation incomplete')
    _verify(evaluation['files']);counts=dict(ISC=0,CI=0,reused=0,evaluations=0)
    for job in record['jobs']:
        if job['reuse']:counts['reused']+=1
        else:
            marker=json.loads((Path(job['directory'])/'complete.json').read_text())
            if not marker['complete']:raise ValueError('Incomplete model: '+job['id'])
            _verify(marker['files']);counts[job['kind']]+=1
        if job['kind']=='CI':
            marker=json.loads((report/'neural'/job['id']/'complete.json').read_text())
            _verify(marker['files'])
            if io.sha(Path(job['checkpoint']))!=marker['checkpoint_sha256']:raise ValueError('Evaluated checkpoint changed')
            counts['evaluations']+=1
    for marker in (report/'predictions').glob('*/*.json'):_verify(json.loads(marker.read_text())['files'])
    if counts!=dict(ISC=24,CI=128,reused=8,evaluations=136):raise ValueError('Primary fit/evaluation count mismatch')
    return output,report,counts


def publish():
    output,report,counts=verify_results();root=study.ROOT
    members=sorted(p for folder in [output,report] for p in folder.rglob('*')
        if not p.is_symlink() and p.is_file() and include_member(p.relative_to(root)))
    secret=re.compile(rb'(?:sk-[A-Za-z0-9_-]{20,}|github_pat_[A-Za-z0-9_]{30,}|gh[pousr]_[A-Za-z0-9]{30,})')
    for p in members:
        if p.suffix in ['.json','.csv','.md','.txt','.yaml','.yml'] and secret.search(p.read_bytes()):raise ValueError('Potential credential: '+str(p))
    groups=partition([(p,p.stat().st_size) for p in members],900_000_000)
    print(json.dumps(dict(stage='publication',counts=counts,files=len(members),parts=len(groups),uncompressed_bytes=sum(p.stat().st_size for p in members))),flush=True)
    archives=[];hashes={str(p.relative_to(root)):io.sha(p) for p in members}
    for i,paths in enumerate(groups,1):
        path=root/'inputs'/f'{PREFIX}.part{i:02d}.tar.gz'
        if not path.exists():
            tmp=path.with_suffix('.partial')
            with tarfile.open(tmp,'w:gz',compresslevel=3) as bundle:
                for p in paths:bundle.add(p,arcname=str(p.relative_to(root)),recursive=False)
            if tmp.stat().st_size>1_900_000_000:raise ValueError('LFS archive exceeds safety ceiling')
            tmp.replace(path)
        with tarfile.open(path,'r:gz') as bundle:
            expected={str(p.relative_to(root)) for p in paths}
            if set(bundle.getnames())!=expected:raise ValueError('Archive member mismatch')
            for member in bundle:
                if not member.isfile():raise ValueError('Nonregular archive member')
                with bundle.extractfile(member) as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
                if actual!=hashes[member.name]:raise ValueError('Archive bytes changed: '+member.name)
        row=dict(path=str(path.relative_to(root)),sha256=io.sha(path),bytes=path.stat().st_size,members=len(paths))
        archives.append(row);print(json.dumps(row),flush=True)
    manifest=dict(complete=True,scope='Completed primary A0-A5 and B1/B2 with historical references',counts=counts,
        archives=archives,artifact_and_report_members=hashes,
        direct_reports={str(p.relative_to(root)):io.sha(p) for p in report.rglob('*') if p.is_file() and direct_report(p.relative_to(report))},
        final_checkpoints_and_optimizer_rng_included=True,intermediate_snapshots_retained_locally_not_uploaded=True,
        paid_calls=0,scientific_code_or_results_modified=False,
        interpretation_status='Generated reports and numeric tables; full empirical synthesis and conditional source replication remain separate work',
        code_sha256={str(Path(__file__).relative_to(root)):io.sha(Path(__file__))},
        restore='Extract all part*.tar.gz files in ISC-CI_LLM_validation; member paths begin artifacts/ or reports/. Earlier published source/model dependency bundles are still required.')
    target=root/'inputs'/f'{PREFIX}_publication_manifest.json';io.freeze(target,manifest)
    print(json.dumps(dict(publication_complete=True,parts=len(archives),compressed_bytes=sum(r['bytes'] for r in archives),manifest=str(target))),flush=True)


if __name__=='__main__':publish()
