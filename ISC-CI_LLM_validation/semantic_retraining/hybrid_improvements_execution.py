"""Deduplicated intermediate ISC40/CI400 and pooling fits, with retained prefixes."""
from pathlib import Path
import json
import resource
import sys
import time
import numpy as np
import pandas as pd
import torch
from leuven_expansion import stage1_collection as io
from . import hybrid_improvements_study as study,causal_study,causal_execution
from .hybrid_improvements_environments import prepare_intermediates

_LAST_CPU=resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime


def budget():
    global _LAST_CPU
    limits=study.config()['resource_limits'];used=sum(p.stat().st_size for p in study.OUTPUT.rglob('*') if p.is_file())
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    cpu=resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime
    path=study.OUTPUT/'resource_progress.json';old=study.read(path) if path.exists() else dict(cpu_seconds=0.)
    total=old['cpu_seconds']+max(0,cpu-_LAST_CPU);_LAST_CPU=cpu
    historical_peak=max(old.get('max_observed_rss_bytes',old.get('peak_rss_bytes',0)),rss)
    record=dict(disk_bytes=used,peak_rss_bytes=rss,max_observed_rss_bytes=historical_peak,
                prior_memory_limit_exceeded=historical_peak>limits['rss_bytes'],cpu_seconds=total);io.atomic_json(path,record)
    if used>limits['disk_bytes'] or rss>limits['rss_bytes'] or total>limits['cpu_hours']*3600:raise ValueError('Frozen computational resource ceiling reached; retained partial results')
    return record


def plan():
    path=study.OUTPUT/'fit_manifest.json'
    if path.exists():return study.read(path)
    study.prepare();mid=prepare_intermediates()['environments'];jobs=[]
    for row in mid:
        draw=row['draw']
        for seed in range(4):
            sem=f'intermediate_draw{draw}_ISC_seed{seed}'
            jobs.append(dict(id=sem,kind='ISC',draw=draw,seed=seed,semantic=row['semantic'],dependencies=[]))
            for sl,cl in [('intact','intermediate'),('intermediate','intact'),('intermediate','intermediate')]:
                jobs.append(dict(id=f'{sl}_{cl}_draw{draw}_seed{seed}',kind='CI',draw=draw,seed=seed,semantic_level=sl,context_level=cl,
                                 context=row['context'] if cl=='intermediate' else next(e['context']['path'] for e in causal_execution.plan()['environments'] if e['id']=='B0'),dependencies=[sem] if sl=='intermediate' else []))
    for j in study.prepare()['references']:
        if j['environment'] not in ['human_original','human_unified','v6'] or j['representation']!='ISC64':continue
        for pooling in ['cardinality','product']:
            jobs.append(dict(id=j['environment']+'_'+pooling+f"_seed{j['seed']}",kind='pooling',seed=j['seed'],draw=-1,pooling=pooling,context=j['matrix'],reference=j['checkpoint'],environment=j['environment'],dependencies=[]))
    for j in jobs:j['directory']=str(study.OUTPUT/'models'/j['id'])
    if len(jobs)!=72 or len({j['id'] for j in jobs})!=72:raise ValueError('Fit deduplication mismatch')
    io.freeze(path,dict(jobs=jobs,seeds=[0,1,2,3],selections_before_new_human_scores=True,isc=12,intermediate_ci=36,pooling_ci=24,conditional_fits_at_most=8));return study.read(path)


def intermediate_hub(draw,seed):
    from summarize_isc_training import hub
    folder=study.OUTPUT/'models'/f'intermediate_draw{draw}_ISC_seed{seed}'
    if not study.done(folder):raise ValueError('Intermediate semantic model incomplete')
    return hub(torch.load(folder/'epoch_040/model.pt',map_location='cpu',weights_only=True))


def inputs(job):
    from .unified_training import encoder_values
    from iscci_validation.training import load_trained_model
    source=causal_study.sources();matrix=pd.read_csv(job['context'],index_col=0).astype(np.int8)
    if job['kind']=='pooling':m,_=load_trained_model(Path(job['reference']));embedding=m.input_to_independent.weight.detach().clone()
    else:
        if job['semantic_level']=='intact':values,_=encoder_values(source['registry'],f"v6277_seed{job['seed']}")
        else:values=intermediate_hub(job['draw'],job['seed'])
        values=values[source['common'].matched_index.to_numpy(int)];embedding=torch.cat([torch.tensor(values,dtype=torch.float32),torch.zeros(1,64)])
    return matrix,embedding


def fit(job,profile=False):
    from .unified_expansion import auxiliary_dataset
    from .nova_training import fit_semantic
    from .capacity_exposure import fit as native_fit
    from iscci_validation.training import save_checkpoint
    from .transfer_embeddings import SETTINGS
    from .hybrid_improvements_training import fit_pooling
    folder=Path(job['directory'])
    if study.done(folder):return
    budget();started=time.monotonic();seed=job['seed'];torch.set_num_threads(1)
    if job['kind']=='ISC':
        source=causal_study.sources();matrix=pd.read_csv(job['semantic'],index_col=0).astype(np.int8)
        assignments=dict(zip(matrix.columns,map(int,source['task'])));aux=pd.read_csv(source['base']/'objects/matched277_aux.csv')
        data=auxiliary_dataset(matrix,assignments,aux);original=auxiliary_dataset(source['actual'],assignments,aux)
        if not np.array_equal(data.pairs,original.pairs):raise ValueError('Intermediate positive object/task sampler changed')
        model,curve=fit_semantic(data,seed,1 if profile else 40,folder,milestones=(1,5,10,20,30,40))
    else:
        matrix,embedding=inputs(job)
        if job['kind']=='pooling':
            model,rows=fit_pooling(matrix,embedding,seed,job['pooling'],folder,epochs=2 if profile else 400)
            curve=pd.DataFrame(rows)
            if not profile:io.freeze(folder/'model.json',dict(kind='pooling',pooling=job['pooling'],seed=seed,matrix=job['context'],parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),capacity_not_matched_to_native=True))
        else:
            states=sorted(folder.glob('epoch_*/training_state.pt'));model,curve=native_fit(matrix,embedding,seed,128,2 if profile else 400,directory=folder,milestones=(2,25,100,200,300,400),resume=states[-1] if states else None)
            if not profile:save_checkpoint(folder/'checkpoint.pt',model,matrix,job['id'],seed,400,SETTINGS,dict(study=study.config()['version'],semantic_level=job['semantic_level'],context_level=job['context_level']))
        if not torch.equal(model.input_to_independent.weight,embedding):raise ValueError('Frozen hub changed')
        if not profile:curve.to_csv(folder/'training_metrics.csv',index=False)
    if not profile:
        checkpoint=folder/'epoch_040/model.pt' if job['kind']=='ISC' else folder/'epoch_0400/state.pt' if job['kind']=='pooling' else folder/'epoch_0400/training_state.pt'
        study.finish(folder,extra_files=[checkpoint],kind=job['kind'],seed=seed,seconds=time.monotonic()-started)
    return dict(seconds=time.monotonic()-started,epochs=(1 if job['kind']=='ISC' else 2) if profile else 40 if job['kind']=='ISC' else 400,**budget())


def load(job):
    from iscci_validation.training import load_trained_model
    from .hybrid_improvements_training import PoolingModel
    folder=Path(job['directory']);matrix,embedding=inputs(job)
    if job['kind']=='pooling':
        m=PoolingModel(matrix.shape[1],embedding,job['seed'],job['pooling']);state=torch.load(folder/'epoch_0400/state.pt',map_location='cpu',weights_only=False);m.load_state_dict(state['model']);return m.eval(),matrix
    return load_trained_model(folder/'checkpoint.pt')[0].eval(),matrix


def profile():
    path=study.OUTPUT/'resource_profile.json'
    if path.exists():return study.read(path)
    jobs=plan()['jobs'];measure=[]
    for kind in ['ISC','CI','pooling']:
        j=next(j for j in jobs if j['kind']==kind and (kind!='CI' or not j['dependencies']) and (kind!='pooling' or (j['environment']=='v6' and j['pooling']=='product')))
        measure.append(dict(kind=kind,**fit(j,profile=True)))
    estimated=sum(r['seconds']/r['epochs']*(40*12 if r['kind']=='ISC' else 400*36 if r['kind']=='CI' else 400*24) for r in measure)
    io.freeze(path,dict(profiles=measure,estimated_training_hours=estimated/3600,analysis_hours_not_in_estimate=True,prefixes_retained=True,one_worker=True,resource_ceiling=study.config()['resource_limits']))
    return study.read(path)


def run_group(kind):
    for j in plan()['jobs']:
        if j['kind']==kind:fit(j)


def evaluate_neural():
    from .hybrid_improvements_application import behavior,diagnostic
    from .hybrid_improvements_readouts import episodes,probabilities,exact_probabilities
    for j in plan()['jobs']:
        if j['kind']=='ISC':continue
        folder=study.OUTPUT/'evaluation'/j['id']
        if study.done(folder):continue
        model,matrix=load(j);model.eval();torch.set_num_threads(1)
        family=j['environment']+'_ISC64_P_'+j['pooling'] if j['kind']=='pooling' else 'native_'+j['semantic_level']+'_'+j['context_level']+'_Q0'
        behavior(model,matrix,folder/'native',family,j['seed'],j['draw']);s,f,y=episodes(matrix.values,512,20261213);p,h,q=probabilities(model,s,matrix.values);exact=exact_probabilities(matrix.values,s);truth=exact@matrix.values.T
        d,c=diagnostic(q,truth,s,p,exact,f,matrix.sum(0).values);d.to_csv(folder/'query_diagnostics.csv',index=False);c.to_csv(folder/'calibration.csv',index=False)
        np.savez_compressed(folder/'query_predictions.npz',support=s,native=q,truth=truth,posterior=p)
        io.freeze(folder/'parameters.json',dict(trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),pooling=j.get('pooling','native'),frozen_hub=True,parameters_not_matched=j['kind']=='pooling'))
        study.finish(folder)
