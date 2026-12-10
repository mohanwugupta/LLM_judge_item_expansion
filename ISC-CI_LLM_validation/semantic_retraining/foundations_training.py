"""Gated alternative-input native CI400 fits; no architecture or pooling edits."""
import argparse
import json
from pathlib import Path
import resource
import sys
import time
import numpy as np
import pandas as pd
import torch
from leuven_expansion import stage1_collection as io
from . import foundations_study as study,causal_study,causal_execution
from .foundations_math import match_moments


def require_offline_gate(record):
    if not record.get('complete'):raise ValueError('Initial offline phase must finish before alternative-model fits')


def experimental_embedding(values):
    x=np.asarray(values)
    if x.ndim!=2 or x.shape[1]!=64 or not np.isfinite(x).all():raise ValueError('Finite named64-dimensional experimental input required')
    return torch.cat([torch.from_numpy(x.astype(np.float32)),torch.zeros(1,64)],0)


def plan():
    require_offline_gate(json.loads((study.OUTPUT/'initial_offline_complete.json').read_text()))
    study.prepare();path=study.OUTPUT/'alternative_training_manifest.json'
    if path.exists():
        r=json.loads(path.read_text());causal_execution._verify(r['sources']);return r
    design=json.loads((study.OUTPUT/'contingent_fit_manifest.json').read_text());old=causal_execution.plan();lookup={e['id']:e for e in old['environments']};previous=causal_study.sources()['registry'];jobs=[]
    sources={str(Path(__file__)):io.sha(Path(__file__)),str(study.OUTPUT/'contingent_fit_manifest.json'):io.sha(study.OUTPUT/'contingent_fit_manifest.json')}
    environments={e['id']:e for e in study.prepare()['environments']}
    for j in design['jobs']:
        if j['context'] in lookup:context=lookup[j['context']]['context']['path']
        else:context=next(c['matrix'] for c in previous['contexts'] if c['condition']==j['context'])
        e=environments[j['semantic_environment']];source=study.OUTPUT/'representations'/e['id']/'representations.npz';z=np.load(source)
        label=j['representation']+f"_seed{j['seed']}" if j['representation'] in ['RP64','IDENTITY64'] else j['representation']
        values=match_moments(z[label],z[f"ISC64_seed{j['seed']}"])[e['common_indices']].astype(np.float32)
        folder=study.OUTPUT/'alternative_models'/j['id'];folder.mkdir(parents=True,exist_ok=True);np.save(folder/'frozen_embeddings.npy',values)
        matrix=pd.read_csv(context,index_col=0)
        from iscci_validation.modeling import initialize_model
        model=initialize_model(matrix.shape[1],experimental_embedding(values),j['seed'])
        jobs.append(dict(**j,matrix=context,directory=str(folder),checkpoint=str(folder/'checkpoint.pt'),
            embedding=str(folder/'frozen_embeddings.npy'),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)))
        for p in [source,Path(context),folder/'frozen_embeddings.npy']:sources[str(p)]=io.sha(p)
    if len({j['id'] for j in jobs})!=len(jobs):raise ValueError('Duplicate experimental fit')
    result=dict(jobs=jobs,sources=sources,new_fits=len(jobs),selection_independent_of_human_scores=True)
    io.freeze(path,result);return result


def fit(ident,epochs=400):
    record=plan();j=next(j for j in record['jobs'] if j['id']==ident);folder=Path(j['directory']);marker=folder/'complete.json'
    if marker.exists():causal_execution._verify(json.loads(marker.read_text())['files']);return
    from .capacity_exposure import fit as native_fit
    from .transfer_embeddings import SETTINGS
    from iscci_validation.training import save_checkpoint
    torch.set_num_threads(1);matrix=pd.read_csv(j['matrix'],index_col=0).astype(np.int8);embedding=experimental_embedding(np.load(j['embedding']));saved=sorted(folder.glob('epoch_*/training_state.pt'))
    model,metrics=native_fit(matrix,embedding,j['seed'],128,epochs,directory=folder,milestones=tuple(sorted({2,25,100,200,300,400,epochs})),resume=saved[-1] if saved else None)
    if not torch.equal(model.input_to_independent.weight,embedding):raise ValueError('Experimental frozen input changed')
    if epochs!=400:return
    save_checkpoint(Path(j['checkpoint']),model,matrix,j['id'],j['seed'],400,SETTINGS,dict(experimental_representation=j['representation'],preprocessing=j['preprocessing'],trainable_parameters=j['trainable_parameters']))
    metrics.to_csv(folder/'training_metrics.csv',index=False)
    io.freeze(marker,dict(complete=True,files={str(p):io.sha(p) for p in [Path(j['checkpoint']),folder/'training_metrics.csv',folder/'epoch_0400/training_state.pt']}))


def profile():
    record=plan();path=study.REPORT/'alternative_resource_profile.json'
    if path.exists():return json.loads(path.read_text())
    rows=[]
    for ident in ['human_unified_PCA64_seed0','v6_PCA64_seed0']:
        start=time.monotonic();fit(ident,2);rows.append(dict(id=ident,seconds=time.monotonic()-start,epochs=2))
    seconds=max(r['seconds']/2 for r in rows)*400*len(record['jobs'])
    r=dict(profiles=rows,estimated_serial_hours=seconds/3600,workers=1,peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),
        caveat='Native2epoch signed-input prefixes retained; extrapolation includes startup and is not a runtime guarantee')
    io.freeze(path,r);return r


def run():
    record=plan();profile()
    from .foundations_localization import analyze
    from iscci_validation.training import load_trained_model
    from iscci_validation.behavior import predict_task
    from .unified_evaluation import _tasks
    with io.lock(study.OUTPUT/'alternative_training_lock'):
        for stage in ['single_seed_feasibility','replication','targeted_compensation']:
            for j in record['jobs']:
                if j['stage']!=stage:continue
                fit(j['id']);model,meta=load_trained_model(Path(j['checkpoint']));rows=[]
                folder=Path(j['directory'])
                for task,data in _tasks('common').items():
                    items,trials=predict_task(task,data,model,meta['object_names'],20260804);items['condition']=j['id'];items['seed']=j['seed'];trials.to_csv(folder/(task+'_trials.csv.gz'),index=False);rows.append(items)
                pd.concat(rows).to_csv(folder/'native_items.csv.gz',index=False);analyze(j,j['matrix'])
        io.freeze(study.OUTPUT/'alternative_training_complete.json',dict(complete=True,new_fits=len(record['jobs'])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['plan','profile','fit','run'],required=True);p.add_argument('--id');a=p.parse_args()
    if a.stage=='fit':fit(a.id)
    else:globals()[a.stage]()
