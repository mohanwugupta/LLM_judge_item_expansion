"""Explicit context KL/calibration alongside native query diagnostics."""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.special import xlogy
from iscci_validation.training import load_trained_model
from . import foundations_study as study,foundations_training as training,causal_study
from .foundations_supplement import OUTPUT,models,done,finish
from .experience_math import Experience


def jobs():
    out=models()+[dict(**j,context_matrix=j['matrix']) for j in training.plan()['jobs']]
    from .foundations_preprocessing import plan
    context=causal_study.prepare_A()['environments'][1]['context']['path']
    out += [dict(**j,context_matrix=context) for j in plan()['jobs']]
    if (OUTPUT/'raw_pilot/checkpoint.pt').exists():out.append(dict(id='human_unified_RAW_supplementary',seed=0,checkpoint=str(OUTPUT/'raw_pilot/checkpoint.pt'),context_matrix=context))
    return out


def run():
    from .foundations_localization import analyze
    folder=OUTPUT/'context_metrics'
    if done(folder):return
    rows=[];cal=[]
    for j in jobs():
        marker=study.OUTPUT/'localization'/j['id']/'complete.json'
        if not marker.exists():analyze(j,j['context_matrix'])
        matrix=pd.read_csv(j['context_matrix'],index_col=0);_,meta=load_trained_model(Path(j['checkpoint']))
        if meta['task_names']!=matrix.columns.tolist():raise ValueError('Context KL label alignment mismatch')
        z=np.load(marker.parent/'query_decomposition.npz');e=Experience(matrix.values)
        for i,s in enumerate(z['support']):
            result=e.infer(s);q=z['context_posterior'][i].astype(float);q=q/q.sum();top=int(q.argmax());c=int(z['generating_context'][i]);scope='training' if c>=0 else 'uniform'
            if result['status']=='defined':
                p=result['posterior'];kl=float(np.sum(xlogy(p,p)-xlogy(p,np.maximum(q,1e-30))));brier=float(np.sum((p-q)**2));target=float(p[top])
            else:kl=brier=target=np.nan
            rows.append(dict(model=j['id'],seed=j['seed'],probe=i,scope=scope,status=result['status'],contexts=e.F,generating_prevalence=float(e.n[c]) if c>=0 else np.nan,effective_support=int(np.sum(s<e.N)),exact_entropy_bits=result['entropy_bits'],context_kl=kl,context_brier_excess=brier,top_probability=float(q[top]),exact_mass_at_top=target,observed_top_correct=float(top==c) if c>=0 else np.nan,compatible=result['compatible_contexts'],neural_padding_probability=float(z['native'][i,-1])))
            if c>=0:cal.append(dict(model=j['id'],seed=j['seed'],probe=i,bin=min(9,int(q[top]*10)),confidence=float(q[top]),correct=int(top==c),exact_target=target))
    pd.DataFrame(rows).to_csv(folder/'context_identification.csv.gz',index=False);pd.DataFrame(cal).to_csv(folder/'context_calibration.csv.gz',index=False)
    pd.DataFrame(rows).groupby(['model','scope'])[['context_kl','context_brier_excess','neural_padding_probability']].mean().reset_index().to_csv(folder/'per_model_statistics.csv',index=False);finish(folder)


if __name__=='__main__':run()
