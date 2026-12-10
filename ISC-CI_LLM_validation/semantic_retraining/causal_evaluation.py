"""Paired original-task evaluation without outcome-dependent inventory selection."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import xlogy

from leuven_expansion import stage1_collection as io
from . import causal_study as study
from .experience_math import Experience,InferenceAdapter,entropy
from .experience_evaluation import analytic_items,static_items,bootstrap_weights,weighted_statistics


def selection_guard(record):
    if not record.get('selection_frozen_before_new_behavior') or not record.get('no_B5'):
        raise ValueError('Outcome-blind manifest required')
    return True


def holm(p):
    values=np.asarray(p,float);result=np.full(len(values),np.nan);valid=np.flatnonzero(np.isfinite(values))
    order=valid[np.argsort(values[valid])];adjusted=np.maximum.accumulate(values[order]*(len(order)-np.arange(len(order))))
    result[order]=np.minimum(1,adjusted);return result


def hierarchical_difference(frame,a,b,metric='pearson_r',draws=2000,seed=20261210,return_draws=False):
    """Shared cluster draws; paired matrix/seed indices, fixed references not replicated."""
    aa=frame[frame.family.eq(a)];bb=frame[frame.family.eq(b)]
    groups=[[(key,part) for key,part in side.groupby(['draw','seed'])] for side in [aa,bb]]
    if any(not group for group in groups):raise ValueError('Missing contrast condition')
    ids=set(groups[0][0][1].item_id)
    for group in groups:
        for key,part in group:ids &= set(part.loc[np.isfinite(part.prediction)&np.isfinite(part.human),'item_id'])
    ids=sorted(ids)
    if len(ids)<3:raise ValueError('Too few jointly defined items')
    align=lambda part:part.set_index('item_id').loc[ids].reset_index()
    ref=align(groups[0][0][1]);w=bootstrap_weights(ref,draws,seed);unit=np.ones((1,len(ref)))
    rng=np.random.default_rng(seed+1);max_m=max(len(side['draw'].unique()) for side in [aa,bb])
    max_s=max(len(side['seed'].unique()) for side in [aa,bb]);matrix_u=rng.random((draws,max_m));seed_u=rng.random((draws,max_s))
    means=[];samples=[]
    for group in groups:
        by_draw={};point=[]
        for (draw,network_seed),part in group:
            part=align(part)
            if metric=='mean_prediction':values=w@part.prediction.values/w.sum(1);p=float(part.prediction.mean())
            else:
                values=weighted_statistics(part,w)[metric];p=float(weighted_statistics(part,unit)[metric][0])
            by_draw.setdefault(draw,[]).append(values);point.append(p)
        keys=sorted(by_draw);chosen=np.minimum((matrix_u[:,:len(keys)]*len(keys)).astype(int),len(keys)-1);sample=np.zeros(draws)
        for slot in range(len(keys)):
            value=np.zeros(draws)
            for k,key in enumerate(keys):
                stack=np.array(by_draw[key]).T;sidx=np.minimum((seed_u[:,:stack.shape[1]]*stack.shape[1]).astype(int),stack.shape[1]-1)
                v=np.take_along_axis(stack,sidx,axis=1).mean(1);mask=chosen[:,slot]==k;value[mask]=v[mask]
            sample+=value/len(keys)
        means.append(float(np.mean(point)));samples.append(sample)
    difference=samples[0]-samples[1];finite=difference[np.isfinite(difference)]
    # Empirical centered-bootstrap two-sided tail, not a parametric significance test.
    observed=means[0]-means[1];p=(1+np.count_nonzero(np.abs(finite-observed)>=abs(observed)))/(1+len(finite))
    result=dict(a=a,b=b,metric=metric,paired_items=len(ids),a_mean=means[0],b_mean=means[1],difference=observed,
        ci_low=float(np.quantile(finite,.025)) if len(finite) else np.nan,ci_high=float(np.quantile(finite,.975)) if len(finite) else np.nan,
        p_centered_bootstrap=float(p),a_matrices=len(aa['draw'].unique()),b_matrices=len(bb['draw'].unique()),
        a_seeds=len([s for s in aa.seed.unique() if s>=0]),b_seeds=len([s for s in bb.seed.unique() if s>=0]))
    result['equivalent_within_05r']=bool(metric=='pearson_r' and result['ci_low']>-.05 and result['ci_high']<.05)
    return (result,difference) if return_draws else result


def deterministic(e):
    from .unified_evaluation import _tasks
    from iscci_validation.behavior import item_table
    from iscci_validation.simulations import model_similarity_context_predictions
    output,report=study.locations();folder=report/'predictions'/e['id'];folder.mkdir(parents=True,exist_ok=True)
    matrix=pd.read_csv(e['context']['path'],index_col=0);names=matrix.index.tolist()
    if io.sha(Path(e['context']['path']))!=e['context']['sha256']:raise ValueError('Matrix hash changed')
    for mechanism in ['actual','uniform','noisy','raw_overlap','weighted_overlap']:
        path=folder/(mechanism+'.csv.gz');marker=folder/(mechanism+'.json')
        if marker.exists():
            from .causal_execution import _verify
            _verify(json.loads(marker.read_text())['files']);continue
        experience=Experience(matrix.values);adapter=InferenceAdapter(experience,mechanism if mechanism in ['actual','uniform','noisy'] else 'actual',1e-7);rows=[]
        for task,data in _tasks('common').items():
            if mechanism not in ['actual','uniform','noisy']:items=static_items(task,data,matrix,mechanism)
            elif task!='context':items=analytic_items(task,data,adapter,names)
            else:
                items,_=item_table(task,data);values=[];statuses=[]
                for _,r in items.iterrows():
                    supported=all(experience.infer([names.index(r['Premise 1']),names.index(r[option])],mechanism)['status']=='defined'
                        for d in ['Distractor 1','Distractor 2'] for option in ['Conclusion 1','Conclusion 2',d])
                    values.append(model_similarity_context_predictions(r,adapter,names,20260804)['model_effect'] if supported else np.nan)
                    statuses.append('defined' if supported else 'undefined_drift')
                items['prediction']=values;items['status']=statuses
            items['mechanism']=mechanism;items['family']=e['family'];items['draw']=e['draw'];items['seed']=-1;items['environment']=e['id'];rows.append(items)
        pd.concat(rows,ignore_index=True).to_csv(path,index=False)
        pd.DataFrame(adapter.traces).to_csv(folder/(mechanism+'_traces.csv.gz'),index=False)
        io.freeze(marker,dict(files={str(path):io.sha(path)},matrix_sha256=e['context']['sha256']))
        print(json.dumps(dict(stage='offline_original_tasks',environment=e['id'],mechanism=mechanism)),flush=True)


def probes(matrix,model,folder):
    from .rare_feature_sensitivity import RareFeatureDataset
    N=len(matrix);exp=Experience(matrix.values);state=np.random.get_state();np.random.seed(study.config()['seed'])
    dataset=RareFeatureDataset(matrix);supports=[];generating=[]
    try:
        for i in range(study.config()['neural_probe_samples']):
            r=dataset[i];supports.append(r['support_x']);generating.append(int(r['support_c'][0]))
    finally:np.random.set_state(state)
    cp=[];qp=[];sx=torch.tensor(np.array(supports),dtype=torch.long)
    with torch.no_grad():
        for start in range(0,len(sx),32):
            c=model.get_context_rep(sx[start:start+32]);cp.extend(torch.softmax(model.context_to_task_output(c),-1).numpy())
            q=torch.arange(N+1).repeat(len(c),1);qp.extend(torch.sigmoid(model.get_ft_output(q,c).squeeze(-1)).numpy())
    cp=np.asarray(cp);qp=np.asarray(qp);rows=[];calibration=[]
    np.savez_compressed(folder/'probe_probabilities.npz',support=sx.numpy(),generating_context=generating,context=cp,query=qp)
    for i,s in enumerate(supports):
        z=exp.infer(s);p=z['posterior'];truth=exp.membership(p)[:N];pred=np.clip(qp[i,:N],1e-7,1-1e-7);mask=np.ones(N,bool);mask[np.asarray(s)[np.asarray(s)<N]]=False
        logloss=-truth*np.log(pred)-(1-truth)*np.log1p(-pred);oracle=-xlogy(truth,truth)-xlogy(1-truth,1-truth)
        rows.append(dict(probe=i,effective=int(np.sum(np.asarray(s)<N)),generating_context=generating[i],
            context_kl=float(-np.sum(xlogy(p,np.maximum(cp[i],1e-30)))-entropy(p)*np.log(2)),
            context_top_probability=float(cp[i].max()),context_top_correct=int(cp[i].argmax()==generating[i]),
            excess_brier=float(np.mean((pred[mask]-truth[mask])**2)),excess_logloss=float(np.mean(logloss[mask]-oracle[mask])),padding_probability=float(qp[i,N])))
        for b in range(10):
            selected=mask&(pred>=b/10)&(pred<(b+1)/10)
            if selected.any():calibration.append(dict(probe=i,bin=b,n=int(selected.sum()),prediction=float(pred[selected].mean()),bayes_target=float(truth[selected].mean())))
    pd.DataFrame(rows).to_csv(folder/'probe_statistics.csv',index=False);pd.DataFrame(calibration).to_csv(folder/'query_calibration.csv',index=False)


def neural(job,record):
    from iscci_validation.training import load_trained_model
    from iscci_validation.behavior import predict_task
    from iscci_validation.behavior_fidelity import item_fidelity
    from .unified_evaluation import _tasks
    from .causal_execution import _inputs,_verify
    output,report=study.locations();folder=report/'neural'/job['id'];folder.mkdir(parents=True,exist_ok=True);marker=folder/'complete.json'
    if marker.exists():_verify(json.loads(marker.read_text())['files']);return
    if not job['reuse']:_verify(json.loads((Path(job['directory'])/'complete.json').read_text())['files'])
    matrix,embedding=_inputs(job,record);model,metadata=load_trained_model(Path(job['checkpoint']));model.eval();torch.set_num_threads(1)
    if metadata['object_names']!=matrix.index.tolist() or metadata['task_names']!=matrix.columns.tolist():raise ValueError('Checkpoint identities changed')
    if not torch.equal(model.input_to_independent.weight,embedding):raise ValueError('Frozen encoder mismatch')
    rows=[];trials=[];env=next(e for e in record['environments'] if e['id']==job['environment']);tasks=_tasks('common')
    for task,data in tasks.items():
        item,trial=predict_task(task,data,model,matrix.index.tolist(),20260804)
        for frame in [item,trial]:
            frame['family']=env['family'];frame['draw']=env['draw'];frame['seed']=job['seed'];frame['localization']=job['localization'];frame['environment']=env['id'];frame['mechanism']='neural'
        rows.append(item);trials.append(trial)
    pd.concat(rows).to_csv(folder/'items.csv.gz',index=False);pd.concat(trials).to_csv(folder/'trials.csv.gz',index=False)
    # Use the identical, already verified release scorer path used by unified evaluation.
    from . import unified_expansion
    parity=item_fidelity(model,tasks,matrix.index.tolist(),unified_expansion.previous.previous.UPSTREAM,1e-5)
    parity.to_csv(folder/'scorer_parity.csv',index=False)
    if not parity.passed.all():raise ValueError('Original scorer parity failed')
    probes(matrix,model,folder)
    io.freeze(marker,dict(checkpoint_sha256=io.sha(Path(job['checkpoint'])),files={str(p):io.sha(p) for p in folder.iterdir() if p.is_file()}))


def _load_items():
    output,report=study.locations();rows=[]
    for p in (report/'predictions').glob('*/*.csv.gz'):
        if not p.name.endswith('_traces.csv.gz'):rows.append(pd.read_csv(p,low_memory=False))
    for p in (report/'neural').glob('*/items.csv.gz'):rows.append(pd.read_csv(p,low_memory=False))
    return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()


def reference_gate():
    output,report=study.locations();frame=_load_items();rows=[]
    for mechanism in ['actual','neural']:
        part=frame[frame.mechanism.eq(mechanism)&frame.task.eq('similarity')]
        for dataset,data in part.groupby('dataset'):
            try:r=hierarchical_difference(data,'A0','A1',draws=2000);r.update(mechanism=mechanism,dataset=dataset);rows.append(r)
            except ValueError:continue
    result=pd.DataFrame(rows);result.to_csv(report/'common_domain_reference_gate.csv',index=False)
    (report/'COMMON_DOMAIN_REFERENCE_GATE.md').write_text('# Common-Domain Reference Gate\n\nQuestion: does the historical reversal persist with identical full-human350 ISC encoders and common228 contexts?\n\n'+result.to_markdown(index=False)+'\n\nPositive differences favor original contexts. Interpret subsequent interventions against these results, not historical293 scores. This is an interpretation gate, not an outcome-dependent fit-selection rule.\n')
    return result


def report():
    from .causal_execution import plan,primary_conditions
    from iscci_validation.behavior import metrics_for_items,cross_validated_mapping
    output,destination=study.locations();record=plan();selection_guard(record);frame=_load_items()
    incomplete=[j['id'] for j in record['jobs'] if not j['reuse'] and not (Path(j['directory'])/'complete.json').exists()]
    if incomplete:raise ValueError('Cannot label results complete while fits remain: '+str(len(incomplete)))
    expected=[j for j in record['jobs'] if j['kind']=='CI']
    if any(not (destination/'neural'/j['id']/'complete.json').exists() for j in expected):raise ValueError('Evaluation incomplete')
    frame.to_csv(destination/'all_items.csv.gz',index=False);summary=[];coverage=[];qual=[]
    group=['family','draw','seed','mechanism','localization','task','dataset'];frame['localization']=frame.localization.fillna('context')
    for keys,part in frame.groupby(group):
        ident=dict(zip(group,keys));valid=part[np.isfinite(part.prediction)&np.isfinite(part.human)]
        coverage.append(dict(**ident,total_items=len(part),defined=int(np.isfinite(part.prediction).sum()),observed=len(valid)))
        if part.task.iloc[0]=='phenomena':qual.append(dict(**ident,mean_prediction=float(part.prediction.mean())));continue
        if not valid.empty:
            mapped=cross_validated_mapping(valid,5);summary.append(dict(**ident,items=len(valid),mean_prediction=float(valid.prediction.mean()),**metrics_for_items(mapped)))
    pd.DataFrame(summary).to_csv(destination/'per_environment_seed_statistics.csv',index=False);pd.DataFrame(coverage).to_csv(destination/'coverage.csv',index=False);pd.DataFrame(qual).to_csv(destination/'qualitative_only.csv',index=False)
    primary_ids={e['id'] for e in record['environments'] if e['primary']};primary=frame[frame.environment.isin(primary_ids)];contrasts=[]
    for (task,dataset),data in primary[primary.task.ne('phenomena')].groupby(['task','dataset']):
        for a,b in primary_conditions():
            for localization in ['context','ISC','CI','BOTH']:
                if a.startswith('A') and localization!='context':continue
                if a=='B0' and b=='B_reference_random' and localization!='context':continue
                if a.startswith('B') and b.startswith('B') and a!='B0' and b!='B_reference_random' and localization=='context':continue
                det=data[data.mechanism.eq('actual')].copy()
                if localization=='ISC':
                    # Encoder-only interventions leave the Bayesian context environment unchanged.
                    base=det[det.family.eq('B0')]
                    for family in [a,b]:
                        if family in ['B0','B_reference_random']:continue
                        ds=sorted(det.loc[det.family.eq(family),'draw'].unique());det=det[~det.family.eq(family)]
                        for draw in ds:
                            clone=base.copy();clone['family']=family;clone['draw']=draw;det=pd.concat([det,clone])
                neu=data[data.mechanism.eq('neural')&data.localization.isin([localization,'context'] if localization!='context' else ['context'])]
                for metric in ['paper_statistic','pearson_r','mean_prediction']:
                    try:
                        er,ed=hierarchical_difference(det,a,b,metric,return_draws=True);nr,nd=hierarchical_difference(neu,a,b,metric,return_draws=True)
                    except ValueError:continue
                    for mechanism,r in [('actual',er),('neural',nr)]:contrasts.append(dict(task=task,dataset=dataset,localization=localization,mechanism=mechanism,**r))
                    delta=ed-nd;finite=delta[np.isfinite(delta)];obs=er['difference']-nr['difference']
                    contrasts.append(dict(task=task,dataset=dataset,localization=localization,mechanism='environment_x_mechanism',a=a,b=b,metric=metric,difference=obs,
                        ci_low=float(np.quantile(finite,.025)),ci_high=float(np.quantile(finite,.975)),p_centered_bootstrap=float((1+np.count_nonzero(np.abs(finite-obs)>=abs(obs)))/(1+len(finite)))))
        for family in ['B1','B2']:
            part=data[data.family.eq(family)&data.mechanism.eq('neural')].copy()
            part['family']=family+'/'+part.localization
            for l1,l2 in [('ISC','CI'),('BOTH','CI'),('BOTH','ISC')]:
                for metric in ['paper_statistic','pearson_r','mean_prediction']:
                    try:r=hierarchical_difference(part,family+'/'+l1,family+'/'+l2,metric)
                    except ValueError:continue
                    contrasts.append(dict(task=task,dataset=dataset,localization='stage_contrast',mechanism='neural_stage_difference',**r))
    table=pd.DataFrame(contrasts)
    if not table.empty:
        table['family_test']=np.where(table.a.str.startswith('A'),'A','B')
        table['holm_p']=table.groupby(['family_test','mechanism','metric','localization']).p_centered_bootstrap.transform(lambda p:holm(p.values))
    table.to_csv(destination/'paired_hierarchical_contrasts.csv',index=False)
    _baselines(destination);_geometry(record,destination);_novel(record,destination)
    reference_gate();_figures(pd.DataFrame(summary),destination)
    _reports(pd.DataFrame(summary),table,destination)
    io.freeze(destination/'evaluation_complete.json',dict(complete=True,files={str(p):io.sha(p) for p in destination.glob('*.csv')}))


def _baselines(destination):
    from .unified_evaluation import _tasks
    from iscci_validation.behavior import item_table,reliability_tables,metrics_for_items
    rows=[]
    for task,data in _tasks('common').items():
        if task=='phenomena':continue
        items,_=item_table(task,data)
        for value in [-1.,0.,1.]:
            part=items.copy();part['prediction']=value;part=part[np.isfinite(part.human)]
            if len(part):rows.append(dict(task=task,constant=value,**metrics_for_items(part)))
    pd.DataFrame(rows).to_csv(destination/'constant_response_baselines.csv',index=False)
    reliability,agreement=reliability_tables(_tasks('common'),2000,study.config()['seed'])
    reliability.to_csv(destination/'human_reliability.csv',index=False);agreement.to_csv(destination/'human_participant_agreement.csv',index=False)


def _novel(record,destination):
    """New randomized argument probes, screened across matrices and seeds, no responses."""
    from iscci_validation.simulations import score_arguments
    from iscci_validation.training import load_trained_model
    rng=np.random.default_rng(study.config()['seed']+940000);names=study.sources()['common'].current_object.tolist();indices=[]
    for _ in range(512):indices.append(rng.choice(len(names),3,replace=False))
    arguments=pd.DataFrame([{'Premise 1':names[a],'Premise 2':names[b],'Premise 3':np.nan,'Conclusion':names[q]} for a,b,q in indices])
    arguments['candidate']=np.arange(len(arguments));arguments.to_csv(destination/'novel_candidate_stimuli.csv',index=False);rows=[]
    for family in ['A4','A5']:
        for e in record['environments']:
            if e['family']!=family or not e['primary']:continue
            matrix=pd.read_csv(e['context']['path'],index_col=0);exp=Experience(matrix.values);adapter=InferenceAdapter(exp,'actual')
            singleton=arguments.copy();singleton['Premise 2']=np.nan
            delta=score_arguments(adapter,arguments,names)-score_arguments(adapter,singleton,names)
            for i,v in enumerate(delta):rows.append(dict(family=family,draw=e['draw'],seed=-1,mechanism='actual',candidate=i,prediction=v))
            for seed in range(4):
                job=next(j for j in record['jobs'] if j['environment']==e['id'] and j['seed']==seed);model,_=load_trained_model(Path(job['checkpoint']))
                delta=score_arguments(model,arguments,names)-score_arguments(model,singleton,names)
                for i,v in enumerate(delta):rows.append(dict(family=family,draw=e['draw'],seed=seed,mechanism='neural',candidate=i,prediction=v))
    frame=pd.DataFrame(rows);frame.to_csv(destination/'novel_prediction_all_draw_seed_scores.csv.gz',index=False)
    differences=[]
    for mechanism in ['actual','neural']:
        a=frame[frame.family.eq('A4')&frame.mechanism.eq(mechanism)].set_index(['draw','seed','candidate']).prediction
        b=frame[frame.family.eq('A5')&frame.mechanism.eq(mechanism)].set_index(['draw','seed','candidate']).prediction
        delta=(a-b).rename('difference').reset_index();delta['mechanism']=mechanism;differences.append(delta)
    delta=pd.concat(differences);delta.to_csv(destination/'novel_prediction_paired_differences.csv.gz',index=False);summary=[]
    for candidate,part in delta.groupby('candidate'):
        record_row=dict(candidate=candidate)
        for mechanism in ['actual','neural']:
            p=part[part.mechanism.eq(mechanism)];mean=float(p.difference.mean());sign=np.sign(mean)
            valid=len(p)==(3 if mechanism=='actual' else 12) and np.isfinite(p.difference).all()
            robust=valid and all((np.sign(g.difference)==sign).mean()>=.75 for _,g in p.groupby('draw'))
            record_row[mechanism+'_mean_difference']=mean;record_row[mechanism+'_robust']=robust
        record_row['robust_opposing_mechanisms']=record_row['actual_robust'] and record_row['neural_robust'] and record_row['actual_mean_difference']*record_row['neural_mean_difference']<0
        record_row['semantic_plausibility']='Unreviewed automated probe; random object combination may be implausible; no altered named-feature assignments'
        summary.append(record_row)
    pd.DataFrame(summary).merge(arguments,on='candidate').to_csv(destination/'novel_robust_predictions.csv',index=False)


def _geometry(record,destination):
    from scipy.spatial.distance import pdist
    from scipy.stats import spearmanr
    from .causal_execution import _inputs
    from iscci_validation.training import load_trained_model
    from iscci_validation.evaluation import make_evaluation_contexts,evaluate_model,compare_evaluations
    settings=dict(pair_context_count=32,rdm_context_count=16,context_dependent_rdm_count=8,seed=study.config()['seed'])
    named=make_evaluation_contexts(228,**settings);np.savez_compressed(destination/'common_geometry_probes.npz',**named)
    cache=destination/'geometry';cache.mkdir(exist_ok=True);rows=[];representations={}
    human=study.sources()['human'].values;human_rdm=pdist(human,'cosine')
    for job in record['jobs']:
        if job['kind']!='CI':continue
        matrix,embedding=_inputs(job,record);model,_=load_trained_model(Path(job['checkpoint']))
        values=embedding.numpy()[:-1];path=cache/(job['id']+'.npz')
        if path.exists():result=dict(np.load(path))
        else:result=evaluate_model(model,named);np.savez_compressed(path,**result)
        representations[job['id']]=result
        rows.append(dict(id=job['id'],environment=job['environment'],seed=job['seed'],localization=job['localization'],
            feature_geometry_spearman=float(spearmanr(pdist(matrix.values,'cosine'),human_rdm).statistic),
            hub_geometry_spearman=float(spearmanr(pdist(values,'cosine'),human_rdm).statistic)))
    for row in rows:
        ref=f"A0_context_seed{row['seed']}"
        row.update(compare_evaluations(representations[row['id']],representations[ref]))
    pd.DataFrame(rows).to_csv(destination/'representational_agreement.csv',index=False)


def _figures(summary,destination):
    from .v6_training_evaluation import _matplotlib
    plt=_matplotlib();part=summary[summary.task.isin(['similarity','induction'])];path=destination/'figures';path.mkdir(exist_ok=True)
    source=part.groupby(['family','mechanism','localization','task']).pearson_r.agg(['mean','std','count']).reset_index();source.to_csv(path/'behavior_source.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(15,5))
    for ax,task in zip(axes,['similarity','induction']):
        for (mechanism,localization),p in source[source.task.eq(task)].groupby(['mechanism','localization']):
            ax.plot(p.family,p['mean'],marker='o',label=mechanism+'/'+localization)
        ax.set_title(task.title());ax.set_ylabel('Mean original-task Pearson r');ax.grid(alpha=.2);ax.tick_params(axis='x',rotation=45)
    axes[-1].legend(fontsize=7);fig.tight_layout();fig.savefig(path/'environment_mechanism.png',dpi=200);fig.savefig(path/'environment_mechanism.pdf');plt.close(fig)


def _reports(summary,contrasts,destination):
    macro=summary.groupby(['family','mechanism','localization','task']).pearson_r.mean().reset_index()
    prefix='Exploratory causal environment study. Four paired network seeds and three independently generated primary matrices per stochastic family; deterministic inference is not replicated as seeds.\n\n'
    questions={
        'EXPERIMENT_A_RESULTS':'Which context organizations support useful inference, and does their utility depend on mechanism?',
        'EXPERIMENT_B_RESULTS':'Which preserved semantic statistics explain the actual-versus-null behavioral difference?',
        'INTERVENTION_VALIDATION':'Do selected inventories and nulls meet their frozen controls?',
        'BAYESIAN_NEURAL_COMPARISONS':'Are environmental effects shared across exact and learned inference?',
        'COMPETING_EXPLANATIONS':'Which environmental and learning accounts remain consistent with the paired effects?',
        'THEORETICAL_SYNTHESIS':'How does semantic experience interact with computation?',
        'NOVEL_PREDICTIONS':'Which predictions survive independent matrix and seed variation?',
        'RECOMMENDED_NEXT_EXPERIMENTS':'What minimal tests could distinguish remaining accounts?'}
    for name,question in questions.items():
        selected=macro[macro.family.str.startswith('A' if name=='EXPERIMENT_A_RESULTS' else 'B')] if name in ['EXPERIMENT_A_RESULTS','EXPERIMENT_B_RESULTS'] else macro
        text='# '+name.replace('_',' ').title()+'\n\nImmediate question: '+question+'\n\nHigher-level purpose: identify environmental information versus learned computation, not maximize benchmark scores.\n\n'+prefix
        text+=selected.to_markdown(index=False)+'\n\n'
        if name=='INTERVENTION_VALIDATION':text+='See A_selection_validation.csv, B_null_validation.csv, environment_statistics.csv and advanced_null_feasibility.json. Approximate prevalence matching is not exact; original maximum prevalence exceeds the unified maximum. New B nulls preserve row-task and retention-stratum margins beyond the historical random control.\n\n'
        if name=='NOVEL_PREDICTIONS':text+='No new behavioral responses were collected. Robust new stimulus selection has not yet been certified across all independent environments and seeds; do not interpret individual extreme discrepancies as predictions. Candidate procedures: teach cross-category enriched/depleted inventories matched on prevalence; test held-out similarity and induction with a preregistered environment-by-mechanism interaction. Falsification requires absence or reversal of the robust predicted interaction on held-out items.\n\n'
        text+='What is established: validated fixed-protocol interventions and item-level paired estimates in paired_hierarchical_contrasts.csv. What is ruled out by design: changes in training duration, padding, width, source positives, and semantic-task sampling eligibility. What remains unresolved: unmatched semantic content, finite null-chain exploration, conditional informativeness and advanced-null feasibility, and generalization to other source inventories. No unique causal percentages or equivalence claims from nonsignificance. A decisive extension is an independently validated source-inventory replication of the prespecified cross-category contrast; do not select it by behavioral rank.\n'
        (destination/(name+'.md')).write_text(text)
