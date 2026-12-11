"""Targeted matched-preprocessing sensitivity, independent of human outcomes."""
import json
import resource
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from leuven_expansion import stage1_collection as io
from . import foundations_study as study,causal_study
from .foundations_supplement import OUTPUT,done,finish


def standardized(values):
    x=np.asarray(values,float);sd=x.std(0);z=np.divide(x-x.mean(0),sd,out=np.zeros_like(x),where=sd>np.finfo(np.float32).eps)
    norm=np.mean(np.sum(z*z,axis=1))
    if norm==0:raise ValueError('No varying representation coordinates')
    return (z*np.sqrt(64/norm)).astype(np.float32)


def plan():
    path=OUTPUT/'preprocessing_manifest.json'
    if path.exists():return json.loads(path.read_text())
    e=next(e for e in study.prepare()['environments'] if e['id']=='human350');source=study.OUTPUT/'representations/human350/representations.npz';z=np.load(source);jobs=[]
    from .foundations_training import plan as primary_plan
    parameters=next(j['trainable_parameters'] for j in primary_plan()['jobs'] if j['id']=='human_unified_PCA64_seed0')
    for label in ['ISC64','PCA64','SVD64']:
        for seed in range(4):
            key=f'ISC64_seed{seed}' if label=='ISC64' else label;values=standardized(z[key][e['common_indices']]);folder=OUTPUT/'preprocessing_models'/f'human_unified_Z_{label}_seed{seed}';folder.mkdir(parents=True,exist_ok=True);np.save(folder/'embedding.npy',values)
            jobs.append(dict(id=folder.name,directory=str(folder),checkpoint=str(folder/'checkpoint.pt'),embedding=str(folder/'embedding.npy'),embedding_sha256=io.sha(folder/'embedding.npy'),seed=seed,representation=label,trainable_parameters=parameters))
    io.freeze(path,dict(jobs=jobs,source_sha256=io.sha(source),purpose='Within-source centering/coordinate scale/total norm sensitivity; not an isolated mean intervention',selected_using_human_scores=False))
    return json.loads(path.read_text())


def run():
    from .capacity_exposure import fit
    from .foundations_training import experimental_embedding
    from iscci_validation.training import save_checkpoint
    from .transfer_embeddings import SETTINGS
    from iscci_validation.behavior import predict_task
    from .unified_evaluation import _tasks
    matrix=pd.read_csv(causal_study.prepare_A()['environments'][1]['context']['path'],index_col=0).astype(np.int8);torch.set_num_threads(1)
    record=plan()
    source=study.OUTPUT/'representations/human350/representations.npz'
    if io.sha(source)!=record['source_sha256']:raise ValueError('Standardization source changed')
    profile=OUTPUT/'preprocessing_profile.json'
    if not profile.exists():
        j=record['jobs'][0];e=experimental_embedding(np.load(j['embedding']));start=time.monotonic();fit(matrix,e,j['seed'],128,2,directory=Path(j['directory']),milestones=(2,));seconds=time.monotonic()-start
        io.freeze(profile,dict(seconds_for_two_epochs=seconds,estimated_serial_hours=seconds*200*12/3600,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),fits=12,prefix_retained=True))
    for j in record['jobs']:
        folder=Path(j['directory'])
        if done(folder):continue
        if io.sha(Path(j['embedding']))!=j['embedding_sha256']:raise ValueError('Standardized input changed')
        e=experimental_embedding(np.load(j['embedding']));saved=sorted(folder.glob('epoch_*/training_state.pt'))
        model,curve=fit(matrix,e,j['seed'],128,400,directory=folder,milestones=(25,100,200,300,400),resume=saved[-1] if saved else None)
        if not np.isfinite(curve.loss).all():raise ValueError('Nonfinite standardized-input loss')
        if not torch.equal(model.input_to_independent.weight,e):raise ValueError('Standardized embedding changed')
        save_checkpoint(Path(j['checkpoint']),model,matrix,j['id'],j['seed'],400,SETTINGS,dict(preprocessing='coordinate_standardized_RMS8',not_pure_mean_intervention=True));curve.to_csv(folder/'training_metrics.csv',index=False)
        rows=[]
        for task,data in _tasks('common').items():
            items,trials=predict_task(task,data,model,matrix.index.tolist(),20260804);items['condition']=j['id'];items['seed']=j['seed'];rows.append(items);trials.to_csv(folder/(task+'_trials.csv.gz'),index=False)
        pd.concat(rows).to_csv(folder/'native_items.csv.gz',index=False);finish(folder)
        from .foundations_localization import analyze
        analyze(j,causal_study.prepare_A()['environments'][1]['context']['path'])


if __name__=='__main__':run()
