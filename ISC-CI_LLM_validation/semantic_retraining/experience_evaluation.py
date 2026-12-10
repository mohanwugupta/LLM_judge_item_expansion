"""Frozen checkpoint and original human-task comparisons; no optimizer or provider."""
import importlib.util
import json
from pathlib import Path
import sys
import time
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, xlogy
from scipy.stats import spearmanr

from leuven_expansion import stage1_collection as io
from iscci_validation.behavior import (predict_task,item_table,cross_validated_mapping,
    metrics_for_items,metric_arrays,safe_correlation)
from . import experience_pipeline as study
from .experience_math import Experience,InferenceAdapter,entropy

VARIANTS=['actual','manuscript','manuscript_loss','uniform','noisy']
FOCAL=[('v6277_restricted228_min4','random277_restricted228_min4','V6 versus randomized V6'),
    ('human350_restricted293_min4','historical_human_min4','Unified versus original human contexts'),
    ('nova277_restricted228_min4','v6277_restricted228_min4','NOVA versus V6'),
    ('nova787_restricted228_min4','nova277_restricted228_min4','Expanded versus matched NOVA')]
EXPANSION=[('nova787_expanded787_min4','nova277_expanded277_min4','Full NOVA787 versus NOVA277 environments'),
    ('nova787_matched_vocab_intersection277_min4','nova277_expanded277_min4','Matched-vocabulary encoder expansion, fixed277contexts'),
    ('nova787_expanded787_locked_to_intersection277_min4','nova277_expanded277_min4','Full787objects with fixed277context IDs')]


def bootstrap_weights(frame,draws,seed):
    rng=np.random.default_rng(seed);clusters=[np.flatnonzero(frame.cluster_id.values==c) for c in frame.cluster_id.unique()]
    counts=rng.multinomial(len(clusters),np.full(len(clusters),1/len(clusters)),size=draws)
    weight=np.zeros((draws,len(frame)))
    for j,indices in enumerate(clusters):weight[:,indices]=counts[:,j,None]
    return weight


def weighted_statistics(frame,weight):
    h=frame.human.to_numpy(float);p=frame.prediction.to_numpy(float);sw=weight.sum(1)
    eh=weight@h/sw;ep=weight@p/sw
    cov=weight@(h*p)/sw-eh*ep
    vh=np.maximum(weight@(h*h)/sw-eh**2,0);vp=np.maximum(weight@(p*p)/sw-ep**2,0)
    r=np.divide(cov,np.sqrt(vh*vp),out=np.full(len(sw),np.nan),where=vh*vp>1e-24)
    task=frame.task.iloc[0];selected=frame.paper_selected.to_numpy(bool)
    if task in ['similarity','induction']:paper=r
    elif task in ['asymmetry','context']:
        success=((p>0)==(h>.5)) if task=='asymmetry' else p>0
        den=weight@selected;paper=np.divide(weight@(success*selected),den,out=np.full(len(sw),np.nan),where=den>0)
    else:paper=weight@(p>0)/sw
    return dict(paper_statistic=paper,pearson_r=r)


def _align(det_frames,neural_frames):
    ids=set(det_frames[0].item_id)
    for f in det_frames+neural_frames:
        ids &= set(f.loc[np.isfinite(f.prediction)&np.isfinite(f.human),'item_id'])
    ids=sorted(ids)
    def subset(f):
        part=f.set_index('item_id').loc[ids].reset_index()
        return cross_validated_mapping(part,5) if len(part) else part
    return [subset(f) for f in det_frames],[subset(f) for f in neural_frames]


def paired_mechanisms(deterministic,neural,det_condition,neural_condition,draws=2000,seed=20261209):
    a=deterministic[deterministic.condition.eq(det_condition)];b=neural[neural.condition.eq(neural_condition)];rows=[]
    for (task,dataset),part in a.groupby(['task','dataset']):
        if task=='phenomena':continue
        bn=b[b.task.eq(task)&b.dataset.eq(dataset)];seeds=sorted(bn.seed.unique())
        if not seeds:continue
        da,nb=_align([part],[bn[bn.seed.eq(s)] for s in seeds]);ref=da[0]
        if len(ref)<3:continue
        w=bootstrap_weights(ref,draws,seed);dm=weighted_statistics(ref,w)
        nm=[weighted_statistics(f,w) for f in nb];rng=np.random.default_rng(seed+1);chosen=rng.integers(0,len(seeds),(draws,len(seeds)))
        ds=weighted_statistics(ref,np.ones((1,len(ref))))
        ns=[weighted_statistics(f,np.ones((1,len(f)))) for f in nb]
        for metric in dm:
            nn=np.array([r[metric] for r in nm]).T;draw=dm[metric]-np.take_along_axis(nn,chosen,axis=1).mean(1)
            finite=draw[np.isfinite(draw)]
            rows.append(dict(condition=det_condition,neural_condition=neural_condition,task=task,dataset=dataset,metric=metric,
                deterministic_environments=1,neural_seeds=len(seeds),paired_items=len(ref),original_items=len(part),
                exact_statistic=float(ds[metric][0]),neural_statistic=float(np.mean([r[metric][0] for r in ns])),
                difference_exact_minus_neural=float(ds[metric][0]-np.mean([r[metric][0] for r in ns])),
                ci_low=float(np.quantile(finite,.025)) if len(finite) else np.nan,
                ci_high=float(np.quantile(finite,.975)) if len(finite) else np.nan,finite_draws=len(finite)))
    return pd.DataFrame(rows)


def load_neural(model):
    if model['loader']=='trained':
        from iscci_validation.training import load_trained_model
        network,metadata=load_trained_model(Path(model['checkpoint']));return network,metadata['object_names'],metadata['task_names']
    from .nova_comparisons import load_model
    network,names,_=load_model(model['condition'],model['seed']);return network,names,None


def neural_probe(model,plan):
    output,report=study.locations();folder=report/'neural'/f"{model['condition']}_seed{model['seed']}";marker=folder/'complete.json'
    if marker.exists():study.verify(json.loads(marker.read_text())['files']);return
    started=time.monotonic();folder.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    matrix=pd.read_csv(plan['matrix'],index_col=0);network,names,labels=load_neural(model)
    if names!=matrix.index.tolist() or (labels is not None and labels!=matrix.columns.tolist()):raise ValueError('Checkpoint label/row ordering mismatch')
    e=Experience(matrix.values);probes=pd.read_csv(report/'inventories'/plan['id']/'probes.csv')
    if network.context_to_task_output.out_features!=e.F:raise ValueError('Checkpoint context head does not match original inventory')
    supports=torch.tensor([list(map(int,s.split(','))) for s in probes.support]);N=e.N
    context_probs=[];query_probs=[];rows=[];bins=[];traces=[]
    with torch.no_grad():
        for start in range(0,len(probes),32):
            context=network.get_context_rep(supports[start:start+32]);task=torch.softmax(network.context_to_task_output(context),dim=-1).numpy()
            queries=torch.arange(N+1).repeat(len(context),1);prediction=torch.sigmoid(network.get_ft_output(queries,context).squeeze(-1)).numpy()
            context_probs.append(task);query_probs.append(prediction)
    cp=np.concatenate(context_probs);qp=np.concatenate(query_probs)
    np.savez_compressed(folder/'neural_probabilities.npz',context=cp,query=qp,support=supports.numpy(),
        feature_ids=np.array(matrix.columns),object_names=np.array(matrix.index))
    for i,r in enumerate(probes.itertuples()):
        s=supports[i].tolist();real=[j for j in s if j<N];mask=np.ones(N,bool);mask[real]=False
        z=e.infer(s);posterior=z['posterior'];p=e.membership(posterior)[:N];prob=np.clip(qp[i,:N],1e-7,1-1e-7)
        base=dict(probe=r.probe,scope=r.scope,effective=r.effective,generating_prevalence=r.generating_prevalence,
            status=z['status'],entropy_bits=z['entropy_bits'],compatible_contexts=z['compatible_contexts'],
            neural_padding_probability=float(qp[i,N]),support_positive_error=float((1-qp[i,real]).mean()),
            neural_top_probability=float(cp[i].max()),
            generating_top_correct=float(np.argmax(cp[i])==r.generating_context) if r.generating_context>=0 else np.nan,
            generating_duplicate_size=int((e.duplicate_group==e.duplicate_group[int(r.generating_context)]).sum()) if r.generating_context>=0 else np.nan)
        if z['status']=='defined':
            soft=np.clip(cp[i],1e-30,1);ce=-np.sum(xlogy(posterior,soft));h=entropy(posterior)*np.log(2)
            cross=-(p*np.log(prob)+(1-p)*np.log(1-prob));oracle=-xlogy(p,p)-xlogy(1-p,1-p)
            ranking=np.argsort(-cp[i]);rank=np.empty(e.F,int);rank[ranking]=np.arange(1,e.F+1)
            base.update(context_cross_entropy=float(ce),context_kl=float(ce-h),context_expected_rank=float(posterior@rank),
                posterior_mass_at_neural_top=float(posterior[np.argmax(cp[i])]),query_brier_excess=float(np.mean((prob[mask]-p[mask])**2)),
                query_logloss_excess=float(np.mean(cross[mask]-oracle[mask])),
                query_rank_correlation=safe_correlation(prob[mask],p[mask],'spearman'))
        rows.append(base)
        for bin_id in range(10):
            selected=mask&(prob>=bin_id/10)&((prob<(bin_id+1)/10) if bin_id<9 else prob<=1)
            if not selected.any():continue
            truth=e.x[:,int(r.generating_context)] if r.generating_context>=0 else p
            bins.append(dict(probe=r.probe,scope=r.scope,bin=bin_id,n=int(selected.sum()),
                prediction=float(prob[selected].mean()),bayes_target=float(p[selected].mean()),observed=float(truth[selected].mean())))
        rng=np.random.default_rng(study.config()['seed']+i);q=rng.choice(np.flatnonzero(mask),min(32,int(mask.sum())),replace=False)
        for j in q:traces.append(dict(probe=r.probe,scope=r.scope,query=names[j],query_prevalence=float(e.x[j].mean()),
            generating_prevalence=r.generating_prevalence,effective=r.effective,entropy_bits=z['entropy_bits'],status=z['status'],
            neural_probability=float(prob[j]),bayes_probability=float(p[j]),residual=float(prob[j]-p[j])))
    pd.DataFrame(rows).to_csv(folder/'probe_statistics.csv',index=False)
    pd.DataFrame(bins).to_csv(folder/'query_calibration.csv',index=False)
    pd.DataFrame(traces).to_csv(folder/'query_traces.csv.gz',index=False)
    io.freeze(marker,dict(elapsed_seconds=time.monotonic()-started,files={str(p):io.sha(p) for p in folder.iterdir() if p.is_file()}))
    print(json.dumps(dict(stage='neural_diagnostic',condition=model['condition'],seed=model['seed'],seconds=time.monotonic()-started)),flush=True)


def neural_all():
    record=study.prepare();output,report=study.locations();plans={p['id']:p for p in record['inventories']};rows=[]
    for model in record['models']:
        neural_probe(model,plans[model['inventory']])
        part=pd.read_csv(report/'neural'/f"{model['condition']}_seed{model['seed']}"/'probe_statistics.csv')
        part['condition']=model['condition'];part['seed']=model['seed'];part['inventory']=model['inventory'];rows.append(part)
    pd.concat(rows).to_csv(report/'all_neural_probe_statistics.csv.gz',index=False)


@lru_cache(maxsize=1)
def _original_module():
    upstream=study.previous.previous.previous.previous.UPSTREAM
    old={name:sys.modules.get(name) for name in ['data','models','utils']}
    try:
        for name in ['data','models','utils']:
            spec=importlib.util.spec_from_file_location(name,upstream/(name+'.py'));module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);sys.modules[name]=module
        spec=importlib.util.spec_from_file_location('experience_original_analysis',upstream/'analysis.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    finally:
        for name,value in old.items():
            if value is None:sys.modules.pop(name,None)
            else:sys.modules[name]=value
    return module


def static_items(task,data,matrix,mechanism):
    from iscci_validation.simulations import _paired_arguments
    items,_=item_table(task,data);lookup={n:i for i,n in enumerate(matrix.index)};x=matrix.to_numpy(float)
    def score(arguments):
        if len(arguments)>128:
            return np.concatenate([score(arguments.iloc[i:i+128]) for i in range(0,len(arguments),128)])
        if mechanism in ['tversky','scm']:
            original=_original_module();output,_=study.locations();path=output/'static_inputs'/f'{study.inventory_key(matrix)}_float.csv';path.parent.mkdir(exist_ok=True)
            if not path.exists():matrix.astype(float).to_csv(path)
            if mechanism=='tversky':
                values=np.full(len(arguments),np.nan);valid=arguments['Premise 2'].isna();selected=arguments.loc[valid].copy()
                if len(selected):values[valid]=original.calc_argument_strength_contrast(selected,n_rater_cutoff=1,ft_path=str(path))['Contrast']
                return values
            category_source=study.previous.previous.previous.previous.UPSTREAM/'data/leuven_dataset/leuven_categories.csv'
            category=pd.read_csv(category_source,index_col=0)
            if not set(matrix.index)<=set(category.index):return np.full(len(arguments),np.nan)
            category_path=path.with_suffix('.categories.csv');subset=category.loc[matrix.index].copy();subset.index.name='Name';subset.to_csv(category_path)
            return original.calc_argument_strength_scm(arguments.copy(),ft_path=str(path),category_path=str(category_path))['SCM'].to_numpy()
        values=[];weight=1/np.maximum(x.sum(0),1) if mechanism=='weighted_overlap' else np.ones(x.shape[1])
        for r in arguments.to_dict('records'):
            support=[lookup[r[k]] for k in ['Premise 1','Premise 2','Premise 3'] if pd.notna(r.get(k))];a=x[support].sum(0);q=x[lookup[r['Conclusion']]]
            if mechanism in ['raw_overlap','weighted_overlap']:a=(a>0).astype(float)
            den=np.sqrt(np.sum(weight*a*a)*np.sum(weight*q*q));values.append(np.sum(weight*a*q)/den if den else np.nan)
        return np.array(values)
    if task=='context':items['prediction']=np.nan;items['incompatible_reason']='No common context-conditioned drift representation for static score; not invented'
    elif task in ['induction','phenomena']:items['prediction']=score(items)
    elif task=='similarity':
        a=items[['Premise 1','Conclusion']].copy();a['Premise 2']=np.nan;a['Premise 3']=np.nan;b=a.copy();b['Premise 1']=a['Conclusion'];b['Conclusion']=a['Premise 1'];items['prediction']=(score(a)+score(b))/2
    else:
        a,b=_paired_arguments(items);items['argument1_score']=score(a);items['argument2_score']=score(b);items['prediction']=items.argument2_score-items.argument1_score
    return items


def analytic_items(task,data,adapter,names):
    """Original item definitions/scoring, but undefined Bayes predictions remain NA."""
    from iscci_validation.simulations import score_arguments,_paired_arguments
    items,_=item_table(task,data);lookup={n:i for i,n in enumerate(names)}
    def score(arguments,prefix):
        values=score_arguments(adapter,arguments,names);statuses=[]
        for r in arguments.to_dict('records'):
            s=[lookup[r[k]] for k in ['Premise 1','Premise 2','Premise 3'] if pd.notna(r.get(k))]
            status=adapter.experience.infer(s,adapter.variant)['status']
            if status=='defined' and adapter.variant=='manuscript_loss' and lookup[r['Conclusion']] in s:status='query_excluded_in_protocol'
            statuses.append(status)
        items[prefix+'_status']=statuses
        return values
    if task in ['induction','phenomena']:
        items['raw_logit']=score(items,'argument');items['prediction']=items.raw_logit if task=='induction' else expit(items.raw_logit)
    elif task=='similarity':
        a=items[['Premise 1','Conclusion']].copy();a['Premise 2']=np.nan;a['Premise 3']=np.nan
        b=a.copy();b['Premise 1']=a['Conclusion'];b['Conclusion']=a['Premise 1']
        items['forward_logit']=score(a,'forward');items['reverse_logit']=score(b,'reverse')
        items['prediction']=(expit(items.forward_logit)+expit(items.reverse_logit))/2
    else:
        a,b=_paired_arguments(items);items['argument1_logit']=score(a,'argument1');items['argument2_logit']=score(b,'argument2')
        items['prediction']=items.argument2_logit-items.argument1_logit
    return items


def predict_inventory(plan,variant,tasks):
    output,report=study.locations();folder=report/'behavior_cache'/plan['id'];folder.mkdir(parents=True,exist_ok=True)
    path=folder/(variant+'.csv.gz');marker=path.with_suffix('.json')
    if marker.exists():study.verify(json.loads(marker.read_text())['files']);return
    matrix=pd.read_csv(plan['matrix'],index_col=0);e=Experience(matrix.values,epsilon=study.config()['epsilon']);rows=[];adapter=InferenceAdapter(e,variant,study.config()['logit_clip'])
    protocol=json.loads((study.previous.previous.locations()[0]/'evaluation_plan/protocol.json').read_text())
    simulation_seed=protocol['settings']['evaluation']['seed']
    for task,frame in tasks.items():
        if variant in VARIANTS:
            # Undefined exact drift must not be turned into choices by argmax(NaN).
            if task=='context':
                from iscci_validation.simulations import model_similarity_context_predictions
                items,_=item_table(task,frame);pred=[];status=[]
                for _,r in items.iterrows():
                    valid=True
                    for d in ['Distractor 1','Distractor 2']:
                        for option in ['Conclusion 1','Conclusion 2',d]:
                            s=[matrix.index.get_loc(r['Premise 1']),matrix.index.get_loc(r[option])]
                            if e.infer(s,variant)['status']!='defined' or variant=='manuscript_loss':valid=False
                    if valid:
                        result=model_similarity_context_predictions(r,adapter,matrix.index.tolist(),simulation_seed);pred.append(result['model_effect']);status.append('defined')
                    else:pred.append(np.nan);status.append('incompatible_or_zero_likelihood_drift')
                items['prediction']=pred;items['status']=status
            else:items=analytic_items(task,frame,adapter,matrix.index.tolist())
        else:items=static_items(task,frame,matrix,variant)
        items['mechanism']=variant;items['inventory']=plan['id'];items['seed']=0
        items['condition']=plan['id']+'::'+variant;rows.append(items)
    result=pd.concat(rows,ignore_index=True);result.to_csv(path,index=False)
    pd.DataFrame(adapter.traces).to_csv(folder/(variant+'_argument_trace.csv.gz'),index=False)
    io.freeze(marker,dict(files={str(path):io.sha(path)}))
    print(json.dumps(dict(stage='human_predictions',inventory=plan['id'],variant=variant,items=len(result),finite=int(np.isfinite(result.prediction).sum()))),flush=True)


def behavior_all():
    from .unified_evaluation import _tasks
    record=study.prepare();output,report=study.locations();tasks=_tasks('common')
    plans={p['id']:p for p in record['inventories']};actual={m['inventory'] for m in record['models']}
    for key in sorted(actual):
        for variant in VARIANTS:predict_inventory(plans[key],variant,tasks)
    # Static models are descriptive common-domain baselines, not altered training environments.
    projected={p['inventory'] for p in record['projections'] if p['minimum']==4}
    for key in sorted(projected):
        for variant in ['actual','uniform','noisy','manuscript','manuscript_loss','raw_overlap','weighted_overlap','centroid','tversky','scm']:
            predict_inventory(plans[key],variant,tasks)


def decompose_gap(det_a,det_b,neural_a,neural_b,draws,seed):
    """Same item/seed draws for both environment effects and their difference."""
    seeds=sorted(set(neural_a.seed)&set(neural_b.seed));rows=[]
    for (task,dataset),a in det_a.groupby(['task','dataset']):
        if task=='phenomena':continue
        def select(frame):return frame[frame.task.eq(task)&frame.dataset.eq(dataset)]
        b=select(det_b);na=select(neural_a);nb=select(neural_b)
        if b.empty or not seeds:continue
        da,nn=_align([a,b],[f[f.seed.eq(s)] for f in [na,nb] for s in seeds]);ref=da[0]
        if len(ref)<3:continue
        weight=bootstrap_weights(ref,draws,seed);unit=np.ones((1,len(ref)))
        exact=[weighted_statistics(f,weight) for f in da];learned=[weighted_statistics(f,weight) for f in nn]
        pe=[weighted_statistics(f,unit) for f in da];pn=[weighted_statistics(f,unit) for f in nn]
        rng=np.random.default_rng(seed+1);choice=rng.integers(0,len(seeds),(draws,len(seeds)));k=len(seeds)
        for metric in ['paper_statistic','pearson_r']:
            dd=exact[0][metric]-exact[1][metric];ns=np.array([r[metric] for r in learned]).T
            nd=np.take_along_axis(ns[:,:k],choice,axis=1).mean(1)-np.take_along_axis(ns[:,k:],choice,axis=1).mean(1)
            pdd=float(pe[0][metric][0]-pe[1][metric][0]);pnd=float(np.mean([r[metric][0] for r in pn[:k]])-np.mean([r[metric][0] for r in pn[k:]]))
            row=dict(task=task,dataset=dataset,metric=metric,paired_items=len(ref),neural_seeds=k,deterministic_environments=2,
                exact_environment_difference=pdd,neural_environment_difference=pnd,difference_between_mechanisms=pdd-pnd)
            for label,values in [('exact',dd),('neural',nd),('interaction',dd-nd)]:
                finite=values[np.isfinite(values)];row[label+'_ci_low']=float(np.quantile(finite,.025)) if len(finite) else np.nan;row[label+'_ci_high']=float(np.quantile(finite,.975)) if len(finite) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def statistics():
    record=study.prepare();output,report=study.locations();by_condition={m['condition']:m['inventory'] for m in record['models']}
    old=study.previous.previous.locations()[1]
    neural=pd.read_csv(old/'behavior/common_all_items.csv.gz',low_memory=False)
    neural=neural[neural.condition.isin(by_condition)]
    deterministic={};summaries=[];coverage=[];projected=[];comparisons=[]
    for key in sorted(set(by_condition.values())|{p['inventory'] for p in record['projections'] if p['minimum']==4}):
        folder=report/'behavior_cache'/key
        for path in sorted(folder.glob('*.csv.gz')):
            if path.name.endswith('_argument_trace.csv.gz'):continue
            mechanism=path.name.removesuffix('.csv.gz');frame=pd.read_csv(path,low_memory=False)
            frame=cross_validated_mapping(frame,5);deterministic[(key,mechanism)]=frame
            mapped=report/'behavior_mapped'/key/(mechanism+'.csv.gz');mapped.parent.mkdir(parents=True,exist_ok=True)
            if not mapped.exists():frame.to_csv(mapped,index=False)
            for (task,dataset),part in frame.groupby(['task','dataset']):
                valid=part[np.isfinite(part.prediction)&np.isfinite(part.human)]
                coverage.append(dict(inventory=key,mechanism=mechanism,task=task,dataset=dataset,items=len(part),defined=int(np.isfinite(part.prediction).sum()),human_observed=int(part.human.notna().sum())))
                if task=='phenomena' or valid.empty:continue
                summaries.append(dict(inventory=key,mechanism=mechanism,task=task,dataset=dataset,items=len(valid),**metrics_for_items(valid)))
    pd.DataFrame(coverage).to_csv(report/'behavior_coverage.csv',index=False)
    pd.DataFrame(summaries).to_csv(report/'deterministic_behavior_statistics.csv',index=False)
    for condition,key in by_condition.items():
        # All mechanisms are deterministic; preserve one set of predictions, not four pseudo-seeds.
        f=deterministic[(key,'actual')].copy();f['condition']=condition
        path=report/'paired_cache'/f'{condition}.csv';path.parent.mkdir(exist_ok=True)
        if not path.exists():paired_mechanisms(f,neural,condition,condition,study.config()['bootstrap_draws'],study.config()['seed']).to_csv(path,index=False)
        comparisons.append(pd.read_csv(path))
    pd.concat(comparisons).to_csv(report/'exact_vs_neural_paired.csv',index=False)
    gaps=[]
    for a,b,label in FOCAL:
        path=report/'paired_cache'/f'gap_{a}_{b}.csv'
        if not path.exists():
            frame=decompose_gap(deterministic[(by_condition[a],'actual')],deterministic[(by_condition[b],'actual')],
                neural[neural.condition.eq(a)],neural[neural.condition.eq(b)],study.config()['bootstrap_draws'],study.config()['seed'])
            frame['comparison']=label;frame.to_csv(path,index=False)
        gaps.append(pd.read_csv(path))
    complete_gaps=pd.concat(gaps)
    if (report/'expansion_controls_decomposition.csv').exists():
        complete_gaps=pd.concat([complete_gaps,pd.read_csv(report/'expansion_controls_decomposition.csv')])
    complete_gaps.to_csv(report/'behavior_gap_decomposition.csv',index=False)
    sensitivity=[]
    focal_conditions=sorted({c for a,b,_ in FOCAL for c in [a,b]})
    for condition in focal_conditions:
        key=by_condition[condition]
        for mechanism in ['manuscript','manuscript_loss','uniform','noisy']:
            path=report/'paired_cache'/f'sensitivity_{condition}_{mechanism}.csv'
            if not path.exists():
                f=deterministic[(key,mechanism)].copy();f['condition']=condition
                result=paired_mechanisms(f,neural,condition,condition,study.config()['bootstrap_draws'],study.config()['seed'])
                result['mechanism']=mechanism;result.to_csv(path,index=False)
            sensitivity.append(pd.read_csv(path))
    pd.concat(sensitivity).to_csv(report/'mechanism_sensitivity_paired.csv',index=False)
    from iscci_validation.behavior import phenomenon_statistics
    qualitative=[]
    for (key,mechanism),frame in deterministic.items():
        q=frame[frame.task.eq('phenomena')]
        if len(q):
            result=phenomenon_statistics(q);result['inventory']=key;result['mechanism']=mechanism;qualitative.append(result)
    pd.concat(qualitative).to_csv(report/'qualitative_simulations.csv',index=False)
    # Predictions are stored once per actual inventory/variant; mappings are one row per condition.
    pd.DataFrame([dict(condition=c,inventory=k,mechanism=v,predictions=str(report/'behavior_cache'/k/(v+'.csv.gz')),
        deterministic_not_network_seed=True) for c,k in by_condition.items() for v in VARIANTS]).to_csv(report/'condition_prediction_map.csv',index=False)
    from .unified_evaluation import _tasks
    from iscci_validation.behavior import reliability_tables
    for name in ['constant_response_baselines.csv','human_reliability.csv','human_preferences.csv']:
        src=old/(('behavior/' if name!='constant_response_baselines.csv' else '')+name)
        if src.exists():
            import shutil
            shutil.copy2(src,report/('existing_'+name))
    io.freeze(output/'statistics_complete.json',dict(complete=True,neural_conditions=len(by_condition),provider_calls=0,new_training=0))


def expansion_statistics():
    record=study.prepare();output,report=study.locations();mapping={m['condition']:m['inventory'] for m in record['models']}
    source=study.previous.previous.locations()[1]/'behavior/common_all_items.csv.gz';neural=pd.read_csv(source,low_memory=False);rows=[]
    for a,b,label in EXPANSION:
        path=report/'paired_cache'/f'gap_{a}_{b}.csv'
        if not path.exists():
            da=pd.read_csv(report/'behavior_cache'/mapping[a]/'actual.csv.gz',low_memory=False)
            db=pd.read_csv(report/'behavior_cache'/mapping[b]/'actual.csv.gz',low_memory=False)
            f=decompose_gap(da,db,neural[neural.condition.eq(a)],neural[neural.condition.eq(b)],study.config()['bootstrap_draws'],study.config()['seed'])
            f['comparison']=label;f.to_csv(path,index=False)
        rows.append(pd.read_csv(path))
    result=pd.concat(rows);result.to_csv(report/'expansion_controls_decomposition.csv',index=False);return result
