"""Offline native/hybrid query decomposition, without optimizer or decision tuning."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import xlogy
from leuven_expansion import stage1_collection as io
from .foundations_math import PosteriorHybrid,semantic_kernel,mixed_membership
from . import foundations_study as study,causal_study,causal_execution
from .experience_math import Experience
from .unified_evaluation import _tasks
from iscci_validation.training import load_trained_model
from iscci_validation.behavior import predict_task,metrics_for_items,cross_validated_mapping


def analyze(job,context_path):
    folder=study.OUTPUT/'localization'/job['id'];folder.mkdir(parents=True,exist_ok=True);marker=folder/'complete.json'
    if marker.exists():causal_execution._verify(json.loads(marker.read_text())['files']);return
    matrix=pd.read_csv(context_path,index_col=0);network,meta=load_trained_model(Path(job['checkpoint']));network.eval();torch.set_num_threads(1)
    if matrix.index.tolist()!=meta['object_names']:raise ValueError('Object alignment failed')
    hybrid=PosteriorHybrid(network,matrix.values,matrix.columns.tolist(),meta['task_names'])
    rows=[];trials=[]
    for task,data in _tasks('common').items():
        items,observations=predict_task(task,data,hybrid,meta['object_names'],20260804)
        for frame in [items,observations]:frame['condition']=job['id'];frame['mechanism']='learned_posterior_analytic_membership';frame['seed']=job['seed']
        rows.append(items);trials.append(observations)
    pd.concat(rows).to_csv(folder/'hybrid_items.csv.gz',index=False);pd.concat(trials).to_csv(folder/'hybrid_trials.csv.gz',index=False)
    N=len(matrix);e=Experience(matrix.values);rng=np.random.default_rng(20261210);supports=[];generating=[]
    for i in range(256):
        f=int(rng.integers(e.F));t=int(rng.integers(1,3));s=rng.choice(np.flatnonzero(e.x[:,f]),t,replace=False).tolist()+[N]*(2-t)
        supports.append(s);generating.append(f)
    for i in range(256):
        t=1+i%2;supports.append(rng.choice(N,t,replace=False).tolist()+[N]*(2-t));generating.append(-1)
    cp=[];native=[];context=[]
    with torch.no_grad():
        for start in range(0,512,32):
            sx=torch.tensor(supports[start:start+32]);c=network.get_context_rep(sx);context.extend(c.numpy());cp.extend(torch.softmax(network.context_to_task_output(c),-1).numpy());q=torch.arange(N+1).repeat(len(c),1);native.extend(torch.sigmoid(network.get_ft_output(q,c).squeeze(-1)).numpy())
    cp=np.array(cp);native=np.array(native);analytic=np.column_stack([cp@matrix.values.T,np.zeros(512)]);summary=[]
    categories=causal_study.sources()['categories'];kernel=semantic_kernel(network.input_to_independent.weight.detach().numpy()[:N],10)
    informed=[];oracle_membership=[]
    for i,s in enumerate(supports):
        z=e.infer(s);real=[v for v in s if v<N];mask=np.ones(N,bool);mask[real]=False;truth=e.membership(z['posterior'])[:N]
        informed.append(mixed_membership(z['posterior'],matrix.values,kernel,.5) if z['status']=='defined' else np.full(N+1,np.nan))
        oracle_membership.append(np.r_[matrix.values[:,generating[i]],0.] if generating[i]>=0 else np.full(N+1,np.nan))
        status=dict(probe=i,scope='training' if i<256 else 'uniform',status=z['status'],generating_context=generating[i],
            generating_prevalence=int(e.n[generating[i]]) if generating[i]>=0 else np.nan,compatible=z['compatible_contexts'],cross_category=len(set(categories[real]))>1)
        for mechanism,p in [('native',native[i,:N]),('hybrid',analytic[i,:N]),('semantic_informed_fixed_k10_half',informed[-1][:N])]:
            p=np.clip(p,1e-7,1-1e-7);oracle=-xlogy(truth,truth)-xlogy(1-truth,1-truth)
            summary.append(dict(**status,mechanism=mechanism,brier_excess=float(np.mean((p[mask]-truth[mask])**2)) if z['status']=='defined' else np.nan,
                logloss_excess=float(np.mean((-truth*np.log(p)-(1-truth)*np.log1p(-p)-oracle)[mask])) if z['status']=='defined' else np.nan,
                native_hybrid_mse=float(np.mean((native[i,:N][mask]-analytic[i,:N][mask])**2))))
    np.savez_compressed(folder/'query_decomposition.npz',support=supports,generating_context=generating,context_representation=context,context_posterior=cp,native=native,hybrid=analytic,semantic_informed=informed,generating_context_oracle=oracle_membership)
    pd.DataFrame(summary).to_csv(folder/'probe_statistics.csv',index=False)
    io.freeze(marker,dict(checkpoint_sha256=io.sha(Path(job['checkpoint'])),context_sha256=io.sha(Path(context_path)),files={str(p):io.sha(p) for p in folder.iterdir() if p.is_file()}))
    print(json.dumps(dict(stage='hybrid',model=job['id'])),flush=True)


def run():
    record=causal_execution.plan();environments={e['id']:e for e in record['environments']}
    for j in record['jobs']:
        if j['kind']=='CI':analyze(j,environments[j.get('context_environment',j['environment'])]['context']['path'])
    old=causal_study.sources()['registry']
    for c in old['contexts']:
        if c['condition'] in ['nova277_restricted228_min4','nova787_restricted228_min4']:
            analyze(dict(id=c['id'],checkpoint=c['checkpoint'],seed=c['seed']),c['matrix'])
    rows=[]
    for path in (study.OUTPUT/'localization').glob('*/hybrid_items.csv.gz'):
        frame=pd.read_csv(path)
        for (task,dataset),part in frame.groupby(['task','dataset']):
            valid=part[np.isfinite(part.prediction)&np.isfinite(part.human)]
            if task!='phenomena' and len(valid):rows.append(dict(condition=path.parent.name,task=task,dataset=dataset,**metrics_for_items(cross_validated_mapping(valid,5))))
    pd.DataFrame(rows).to_csv(study.REPORT/'hybrid_behavior_statistics.csv',index=False)
