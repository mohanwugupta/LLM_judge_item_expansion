"""Experiment3.1: frozen-context membership accessibility and matched application."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import xlogy
from scipy.stats import spearmanr
from leuven_expansion import stage1_collection as io
from iscci_validation.training import load_trained_model
from . import hybrid_improvements_study as study,causal_study
from .hybrid_improvements_math import reconstruction,fit_recalibration,calibrated_probability
from .hybrid_improvements_readouts import QueryAdapter,episodes,probabilities,exact_probabilities


def scorer_parity(adapter,tasks,names,upstream):
    from types import SimpleNamespace
    from iscci_validation.behavior_fidelity import original_analysis
    from iscci_validation.simulations import score_arguments
    loader=SimpleNamespace(dataset=SimpleNamespace(df=pd.DataFrame(index=names)));rows=[]
    with original_analysis(upstream) as original:
        for task in ['induction','phenomena']:
            if task not in tasks:continue
            expected=original.calc_argument_strength(tasks[task].copy(),adapter,loader)['ISC-CI'].values
            actual=score_arguments(adapter,tasks[task],names);valid=np.isfinite(expected)&np.isfinite(actual)
            error=float(np.max(abs(expected[valid]-actual[valid]))) if valid.any() else 0.
            rows.append(dict(task=task,passed=bool(np.array_equal(np.isfinite(expected),np.isfinite(actual)) and error<=1e-5),max_absolute_error=error,defined_items=int(valid.sum()),tolerance=1e-5,reference='unedited upstream argument helper on the SAME named experimental mechanism'))
    return pd.DataFrame(rows)


def analytic_task_predictions(task,data,adapter,names):
    """Preserve structurally undefined exact predictions without relaxing neural QC."""
    from types import SimpleNamespace
    from .experience_evaluation import analytic_items
    from iscci_validation.behavior import item_table
    proxy=SimpleNamespace(experience=adapter.experience,variant='actual',eval=adapter.eval,
                          get_context_rep=adapter.get_context_rep,get_ft_output=adapter.get_ft_output)
    items=analytic_items(task,data,proxy,names);_,keys=item_table(task,data)
    status_columns=[c for c in items if c.endswith('_status')];statuses=[]
    for row in items.to_dict('records'):
        causes=list(dict.fromkeys(row[c] for c in status_columns if row[c]!='defined'))
        finite=bool(np.isfinite(row['prediction']))
        if finite==bool(causes):raise ValueError('Prediction finiteness disagrees with mathematically defined analytic supports')
        statuses.append(';'.join(causes) if causes else 'defined')
    items['prediction_status']=statuses
    if task in ['induction','phenomena']:trials=items.copy()
    else:
        prediction_columns=[c for c in items if c not in data or c in ['item_id','cluster_id']]
        trials=data.merge(items[keys+prediction_columns],on=keys,how='left',validate='many_to_one')
        observed='Normalized Similarity' if task=='similarity' else 'Argument 2 Chosen'
        trials['observed']=trials[observed].astype(float)
    if len(trials)!=len(data) or trials.prediction_status.isna().any():raise ValueError('Original analytic trial rows were lost')
    return items,trials


def behavior(adapter,matrix,folder,condition,seed,draw=-1):
    from .unified_evaluation import _tasks
    from iscci_validation.behavior import predict_task
    from .unified_expansion import previous
    folder=Path(folder)
    if study.done(folder):return
    frames=[];trials=[]
    for task,data in _tasks('common').items():
        if task=='context' and hasattr(adapter,'experience') and getattr(adapter,'network',None) is None:
            from iscci_validation.behavior import item_table
            from iscci_validation.simulations import model_similarity_context_predictions
            a,keys=item_table(task,data);out=[];names=matrix.index.tolist()
            for _,row in a.iterrows():
                supports=[[names.index(row['Premise 1']),names.index(row[c])] for c in ['Conclusion 1','Conclusion 2','Distractor 1','Distractor 2']]
                valid=all(adapter.experience.infer(s)['status']=='defined' for s in supports)
                out.append(model_similarity_context_predictions(row,adapter,names,20260804) if valid else dict(model_effect=np.nan))
            a=pd.concat([a,pd.DataFrame(out,index=a.index)],axis=1);a['prediction']=a.model_effect
            derived=['model_effect','prediction']+[f'{c}-{d}' for c in ['c1','c2'] for d in ['Distractor 1','Distractor 2']]
            for column in derived:
                if column not in a:a[column]=np.nan
            b=data.merge(a[keys+derived],on=keys,how='left',validate='many_to_one')
            for c in ['c1','c2']:b['predicted_'+c]=np.where(b['Participant Group'].eq('Distractor 1'),b[c+'-Distractor 1'],b[c+'-Distractor 2'])
        elif hasattr(adapter,'experience') and getattr(adapter,'network',None) is None:
            a,b=analytic_task_predictions(task,data,adapter,matrix.index.tolist())
        else:a,b=predict_task(task,data,adapter,matrix.index.tolist(),20260804)
        for f in [a,b]:f['family']=condition;f['seed']=seed;f['draw']=draw
        frames.append(a);trials.append(b)
    pd.concat(frames).to_csv(folder/'items.csv.gz',index=False);pd.concat(trials).to_csv(folder/'trials.csv.gz',index=False)
    parity=scorer_parity(adapter,_tasks('common'),matrix.index.tolist(),previous.previous.UPSTREAM)
    if not parity.passed.all():raise ValueError('Original behavioral scorer parity failed')
    parity.to_csv(folder/'scorer_parity.csv',index=False);study.finish(folder)


def diagnostic(p,truth,support,posterior=None,exact=None,generating=None,prevalence=None):
    p=np.asarray(p,float);truth=np.asarray(truth,float);rows=[];calibration=[]
    for i in range(len(p)):
        mask=np.isfinite(truth[i]);mask[support[i][support[i]<p.shape[1]]]=False;a=np.clip(p[i,mask],1e-7,1-1e-7);t=truth[i,mask]
        oracle=-xlogy(t,t)-xlogy(1-t,1-t)
        row=dict(episode=i,support_count=int((support[i]<p.shape[1]).sum()),excess_brier=float(np.mean((a-t)**2)),
                 excess_logloss=float(np.mean(-t*np.log(a)-(1-t)*np.log1p(-a)-oracle)),ranking_spearman=float(spearmanr(a,t).statistic) if len(np.unique(t))>1 and len(np.unique(a))>1 else np.nan)
        if posterior is not None and exact is not None:
            row.update(context_kl=float(np.sum(xlogy(exact[i],np.maximum(exact[i],1e-30)/np.maximum(posterior[i],1e-30)))),
                       entropy=float(-np.sum(xlogy(exact[i],exact[i]))),compatible=int((exact[i]>0).sum()))
        if generating is not None:
            row['generating_feature']=int(generating[i]);row['generating_prevalence']=int(prevalence[generating[i]])
        rows.append(row)
        for b in range(10):
            use=(a>=b/10)&(a<(b+1)/10)
            if use.any():calibration.append(dict(episode=i,bin=b,n=int(use.sum()),prediction=float(a[use].mean()),target=float(t[use].mean())))
    return pd.DataFrame(rows),pd.DataFrame(calibration)


def run_one(job):
    folder=study.OUTPUT/'application'/job['id']
    if study.done(folder):return
    matrix=pd.read_csv(job['matrix'],index_col=0);network,meta=load_trained_model(Path(job['checkpoint']));network.eval();torch.set_num_threads(1)
    before=io.sha(Path(job['checkpoint']));values=network.input_to_independent.weight.detach().numpy()[:-1]
    p=folder/'reconstruction.npz'
    if not p.exists():
        r=reconstruction(values,matrix.values);np.savez_compressed(p,**{k:v for k,v in r.items() if k!='splits'});io.freeze(folder/'decoder_splits.json',dict(splits=r['splits'],kind='nested_object_disjoint_ridge',known_object_fit='median_inner_alpha_then_full_fit',no_human_supervision=True))
    r=np.load(p);stats=[];categories=causal_study.sources()['categories'];families={}
    source=causal_study.sources()['base']/'task_labels'/({'v6':'v6277','nova':'nova277','human_unified':'human350','human_original':'human350'}[job['environment']]+'.csv')
    if source.exists():
        labels=pd.read_csv(source)
        if {'feature_id','task_id'}<=set(labels):families=dict(zip(labels.feature_id.astype(str),labels.task_id))
    for mode in ['known','oof']:
        for f,name in enumerate(matrix.columns):
            target=matrix.iloc[:,f].values;pred=r[mode][:,f];cats=len(set(categories[target>0]))
            stats.append(dict(feature=name,mode=mode,prevalence=int(target.sum()),mse=float(np.mean((pred-target)**2)),
                              precision=float(target[pred>.5].mean()) if (pred>.5).any() else np.nan,
                              recall=float((pred[target>0]>.5).mean()),categories=cats,cross_category=cats>1,
                              task_id=families.get(str(name),np.nan),task_status='original_numeric_unnamed' if job['environment'].startswith('human') else 'automated_reconstructed'))
    pd.DataFrame(stats).to_csv(folder/'reconstruction_statistics.csv',index=False)
    cfg=study.config();train_s,train_f,train_y=episodes(matrix.values,cfg['readout_train_episodes'],20261212)
    test_s,test_f,test_y=episodes(matrix.values,cfg['readout_test_episodes'],20261213)
    cp,h,_=probabilities(network,train_s,matrix.values);tp,th,native=probabilities(network,test_s,matrix.values)
    exact=exact_probabilities(matrix.values,test_s);truth=exact@matrix.values.T
    np.savez_compressed(folder/'test_episodes.npz',support=test_s,generating_feature=test_f,exact_posterior=exact,native_posterior=tp,truth=truth)
    predictions={'Q0_native':native,'Q1_explicit':tp@matrix.values.T}
    modes=[('explicit',matrix.values)]+[(mode,r[mode]) for mode in ['known','oof']]
    for mode,x in modes:
        analytic=QueryAdapter(network,x,matrix.columns.tolist(),meta['task_names']);m=cp@x.T;weights=fit_recalibration(m,h,train_y,cfg['readout_l2'])
        io.freeze(folder/(mode+'_readout.json'),dict(weights=weights.tolist(),train_episodes=len(train_s),test_episodes=len(test_s),fitted_parameters=3,l2=cfg['readout_l2'],frozen_network_sha256=before,
                                                   information='posterior and '+mode+' memberships',no_human_supervision=True))
        label='Q1_explicit' if mode=='explicit' else 'Q2_'+mode
        predictions[label]=tp@x.T;predictions['Q3_explicit' if mode=='explicit' else 'Q4_'+mode]=calibrated_probability(tp@x.T,th,weights)
        for name,adapter in [(label,analytic),('Q3_explicit' if mode=='explicit' else 'Q4_'+mode,QueryAdapter(network,x,matrix.columns.tolist(),meta['task_names'],weights))]:
            behavior(adapter,matrix,folder/name,job['environment']+'_'+job['representation']+'_'+name,job['seed'])
    predictions['Q5_exact']=truth;summary=[]
    for name,pred in predictions.items():
        a,b=diagnostic(pred,truth,test_s,tp,exact,test_f,matrix.sum(0).values);a['mechanism']=name;b['mechanism']=name;summary.append(a);b.to_csv(folder/(name+'_calibration.csv'),index=False)
    pd.concat(summary).to_csv(folder/'query_diagnostics.csv',index=False);np.savez_compressed(folder/'query_predictions.npz',**predictions)
    if before!=io.sha(Path(job['checkpoint'])):raise ValueError('Reference checkpoint changed')
    study.finish(folder,checkpoint_sha256=before,parameters=dict(Q0=job['reference_trainable_parameters'],Q1=0,Q2='ridge64_by_contexts_plus_intercepts',Q3=3,Q4=3))


def run():
    for job in study.prepare()['references']:run_one(job)


if __name__=='__main__':run()
