"""Immutable registry and bounded fit manifest for the hybrid ISC-CI study."""
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from leuven_expansion import stage1_collection as io
from . import foundations_study as previous,causal_study,causal_execution

ROOT=previous.ROOT
DOC=ROOT.parent/'docs/iscci_semantic_retraining/hybrid_improvements'
CONFIG=ROOT/'configs/hybrid_improvements.json'
OUTPUT=ROOT/'artifacts/hybrid_improvements_20261210_v1'
REPORT=ROOT/'reports/hybrid_improvements_20261210_v1'
REQUEST=Path('/Users/mg9965/.codex/attachments/a82fa02a-9302-448a-9cf7-8083a804d92d/Pasted text.txt')


def read(path):return json.loads(Path(path).read_text())


def config():
    c=read(CONFIG)
    if (c['isc_epochs'],c['ci_epochs'],c['episodes_per_epoch'],c['seeds'])!=(40,400,1024,[0,1,2,3]):raise ValueError('Reference schedule changed')
    if not c['no_paid_calls'] or not c['no_reference_retraining']:raise ValueError('Scope changed')
    return c


def done(folder):
    folder=Path(folder);p=folder/'complete.json'
    if p.exists():causal_execution._verify(read(p)['files']);return True
    folder.mkdir(parents=True,exist_ok=True);return False


def finish(folder,extra_files=(),**kwargs):
    folder=Path(folder);files=[p for p in folder.iterdir() if p.is_file() and p.name!='complete.json']+list(extra_files)
    io.freeze(folder/'complete.json',dict(files={str(p):io.sha(p) for p in files},**kwargs))


def prepare():
    OUTPUT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True);path=OUTPUT/'registry.json'
    if path.exists():r=read(path);causal_execution._verify(r['sources']);return r
    from .foundations_supplement import models
    from .foundations_training import plan
    from iscci_validation.training import load_trained_model
    base=read(previous.REPORT/'completion_v1/reproducibility_manifest.json');causal_execution._verify(base['source_hashes']);causal_execution._verify(base['report_hashes'])
    config();jobs=[]
    for j in models():
        env=j.get('environment')
        if env in ['A0','A1','B0'] and j['localization']=='context':
            jobs.append(dict(id=j['id'],environment={'A0':'human_original','A1':'human_unified','B0':'v6'}[env],representation='ISC64',seed=j['seed'],checkpoint=j['checkpoint'],matrix=j['context_matrix']))
        elif j['id'].startswith('nova277_restricted228_min4_seed'):
            jobs.append(dict(id=j['id'],environment='nova',representation='ISC64',seed=j['seed'],checkpoint=j['checkpoint'],matrix=j['context_matrix']))
    for j in plan()['jobs']:
        if j['context'] in ['A1','B0'] and j['representation'] in ['PCA64','SVD64']:
            jobs.append(dict(id=j['id'],environment='human_unified' if j['context']=='A1' else 'v6',representation=j['representation'],seed=j['seed'],checkpoint=j['checkpoint'],matrix=j['matrix']))
    if len(jobs)!=32:raise ValueError('Expected32 deduplicated frozen context models')
    sources={str(CONFIG):io.sha(CONFIG),str(DOC/'SCIENTIFIC_SPECIFICATION.md'):io.sha(DOC/'SCIENTIFIC_SPECIFICATION.md')}
    for j in jobs:
        model,meta=load_trained_model(Path(j['checkpoint']));matrix=pd.read_csv(j['matrix'],index_col=0)
        if meta['object_names']!=matrix.index.tolist() or meta['task_names']!=matrix.columns.tolist():raise ValueError('Reference identity mismatch')
        j['reference_trainable_parameters']=sum(p.numel() for p in model.parameters() if p.requires_grad)
        for key in ['matrix','checkpoint']:sources[j[key]]=io.sha(Path(j[key]))
    if REQUEST.exists():shutil.copy2(REQUEST,OUTPUT/'IMPLEMENTATION_REQUEST.md')
    if (OUTPUT/'IMPLEMENTATION_REQUEST.md').exists():sources[str(OUTPUT/'IMPLEMENTATION_REQUEST.md')]=io.sha(OUTPUT/'IMPLEMENTATION_REQUEST.md')
    for p in [ROOT.parent/'mega_prd.md',ROOT/'upstream/ISC_original_paper.pdf',ROOT.parent/'ISCCI_2026Jan_ArXiv.pdf']:sources[str(p)]=io.sha(p)
    r=dict(version=config()['version'],reference_commit=config()['reference_commit'],sources=sources,references=jobs,
           new_native_isc_fits=12,new_native_ci_fits=60,conditional_ci_fits_at_most=8,selection_independent_of_new_human_scores=True,
           resource_budget=config()['resource_limits'],seeds=[0,1,2,3],matrix_draws=[0,1,2],paid_calls=0)
    io.freeze(path,r);shutil.copy2(DOC/'SCIENTIFIC_SPECIFICATION.md',REPORT/'SCIENTIFIC_SPECIFICATION.md');return r


def active_code_registry_path():
    pointer=OUTPUT/'active_code_revision.json'
    if not pointer.exists():return OUTPUT/'code_registry.json'
    record=read(pointer);relative=Path(record['path'])
    if relative.is_absolute() or '..' in relative.parts or relative.parts[0]!='engineering_revisions':raise ValueError('Invalid engineering revision path')
    path=OUTPUT/relative
    if io.sha(path)!=record['sha256']:raise ValueError('Engineering revision registry changed')
    return path


def freeze_code():
    path=active_code_registry_path()
    if path!=OUTPUT/'code_registry.json':
        r=read(path)
        if io.sha(OUTPUT/'code_registry.json')!=r['parent_code_registry_sha256']:raise ValueError('Original code registry changed')
        causal_execution._verify(r['parent_snapshot_hashes']);causal_execution._verify(r['files'])
        causal_execution._verify(r.get('retained_completed_output_hashes',{}))
        if r.get('registry_sha256')!=io.sha(OUTPUT/'registry.json'):raise ValueError('Scientific input registry changed')
        return r
    files=list((ROOT/'semantic_retraining').glob('hybrid_improvements_*.py'))+list((ROOT/'tests').glob('test_hybrid_improvements_*.py'))+[ROOT/'run_hybrid_improvements.py',ROOT/'requirements-hybrid-improvements.txt',DOC/'ENGINEERING_NOTES.md']
    r=dict(files={str(p):io.sha(p) for p in files},registry_sha256=io.sha(OUTPUT/'registry.json'),publication_attributes_sha256=io.sha(ROOT.parent/'.gitattributes'))
    io.freeze(OUTPUT/'code_registry.json',r);return r
