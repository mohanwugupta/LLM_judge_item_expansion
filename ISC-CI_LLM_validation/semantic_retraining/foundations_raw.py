"""One resource-gated, information-rich raw-input supplementary pilot."""
import json
from pathlib import Path
import resource
import sys
import time
import numpy as np
import pandas as pd
import torch
from leuven_expansion import stage1_collection as io
from . import foundations_study as study,causal_study
from .foundations_training import require_offline_gate
from .foundations_supplement import OUTPUT,done,finish


def run():
    folder=OUTPUT/'raw_pilot'
    if done(folder):return
    require_offline_gate(json.loads((study.OUTPUT/'initial_offline_complete.json').read_text()))
    registry=study.prepare();e=next(e for e in registry['environments'] if e['id']=='human350');z=np.load(study.OUTPUT/'representations/human350/representations.npz');raw=z['RAW'].astype(float);ref=z['ISC64_seed0'].astype(float)
    centered=raw-raw.mean(0);centered*=np.sqrt(np.mean(np.sum((ref-ref.mean(0))**2,axis=1))/np.mean(np.sum(centered**2,axis=1)))
    values=(centered+np.linalg.norm(ref.mean(0))/np.sqrt(raw.shape[1]))[e['common_indices']].astype(np.float32);embedding=torch.cat([torch.from_numpy(values),torch.zeros(1,values.shape[1])])
    matrix=pd.read_csv(causal_study.prepare_A()['environments'][1]['context']['path'],index_col=0).astype(np.int8)
    from .capacity_exposure import fit
    from iscci_validation.modeling import initialize_model
    from iscci_validation.training import save_checkpoint
    from .transfer_embeddings import SETTINGS
    torch.set_num_threads(1);model=initialize_model(matrix.shape[1],embedding,0)
    io.freeze(folder/'design.json',dict(seed=0,epochs=400,episodes_per_epoch=1024,input_width=values.shape[1],context_width=128,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),global_mean=float(values.mean()),global_sd=float(values.std()),mean_row_norm=float(np.linalg.norm(values,axis=1).mean()),
        profile_memory_limit_bytes=4_000_000_000,profile_projected_hours_limit=6,supplementary_not_width_matched=True))
    saved=sorted(folder.glob('epoch_*/training_state.pt'));profile=folder/'profile.json'
    if not profile.exists():
        started=time.monotonic();fit(matrix,embedding,0,128,2,directory=folder,milestones=(2,),resume=saved[-1] if saved else None)
        seconds=time.monotonic()-started;rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
        io.freeze(profile,dict(seconds=seconds,projected_hours=seconds*200/3600,peak_rss_bytes=rss,passed=rss<=4_000_000_000 and seconds*200/3600<=6))
    if not json.loads(profile.read_text())['passed']:finish(folder,trained=False,reason='raw resource feasibility gate failed');return
    saved=sorted(folder.glob('epoch_*/training_state.pt'));model,metrics=fit(matrix,embedding,0,128,400,directory=folder,milestones=(25,100,200,300,400),resume=saved[-1])
    if not torch.equal(model.input_to_independent.weight,embedding):raise ValueError('Raw frozen input changed')
    save_checkpoint(folder/'checkpoint.pt',model,matrix,'human_unified_RAW_supplementary',0,400,SETTINGS,dict(raw_supplementary=True,input_width=values.shape[1],not_width_matched=True))
    metrics.to_csv(folder/'training_metrics.csv',index=False);np.save(folder/'frozen_embeddings.npy',values)
    from iscci_validation.behavior import predict_task
    from .unified_evaluation import _tasks
    rows=[]
    for task,data in _tasks('common').items():
        items,trials=predict_task(task,data,model,matrix.index.tolist(),20260804);items['condition']='human_unified_RAW';items['seed']=0;rows.append(items);trials.to_csv(folder/(task+'_trials.csv.gz'),index=False)
    pd.concat(rows).to_csv(folder/'native_items.csv.gz',index=False);finish(folder,trained=True)
    from .foundations_localization import analyze
    analyze(dict(id='human_unified_RAW_supplementary',seed=0,checkpoint=str(folder/'checkpoint.pt')),causal_study.prepare_A()['environments'][1]['context']['path'])


if __name__=='__main__':run()
