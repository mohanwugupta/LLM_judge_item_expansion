"""Native-system replay, explicit baselines and paired common-control contrasts."""
from pathlib import Path
import numpy as np
import pandas as pd
from leuven_expansion import stage1_collection as io
from . import functional_study as study, functional_control as control
from .functional_math import control_metrics
from .functional_statistics import paired_control_bootstrap
from .environment_interactions_controls import correct_families

METRICS=['relevant_positive_recall','relevant_balanced_brier','irrelevant_false_activation','retrieval_suppression_score']


def native_systems():
    folder=study.OUTPUT/'A/native_systems'
    if study.done(folder): return
    record=control.prepare(); rows=[]; availability=[]
    old=study.read(study.previous.OUTPUT/'A/manifest.json')
    for env in study.config()['primary_environments']:
        values,tasks,pairs,objects=control.dataset(env)
        for rep in control.REPRESENTATIONS:
            if rep.startswith(('R5_','R6_','R7_')):
                availability.append(dict(environment=env,condition=rep,status='no_original_task_module',
                    implication='unavailable native system; not evidence of representational incapacity'))
                continue
            actual='R3w_native_expectation' if rep=='R3w_matched' else rep
            for seed in range(4):
                job=next(j for j in old['jobs'] if j['environment']==env and j['condition']==actual and j['seed']==seed and j['scope']=='full')
                _,data,indices,source=control.representation(env,rep,seed)
                checkpoint=Path(job['checkpoint']) if rep=='R0' else Path(job['directory'])/'epoch_040/model.pt'
                original_pairs=pairs.copy(); original_pairs[:,0]=indices[pairs[:,0]]
                prediction=control.native_predictions(data,checkpoint,actual,original_pairs)
                dest=folder/f'{env}_{rep}_seed{seed}'; dest.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(dest/'predictions.npz',pairs=pairs,**control.pack_relevant_predictions(prediction,tasks,pairs[:,1]))
                io.freeze(dest/'provenance.json',dict(checkpoint=str(checkpoint),sha256=io.sha(checkpoint),
                    task_path_trained=rep=='R0',supervision='native binary masked targets' if rep=='R0' else 'unconditional joint objective; R3w expected task frequency scaled',
                    all_pairs_practiced=True,source=source))
                for i,(o,t) in enumerate(pairs):
                    target=values[o:o+1]*(tasks[None,:]==t)
                    rows.append(dict(environment=env,condition=rep,seed=seed,object=int(o),task=int(t),
                        domain='semantic' if t<33 else 'auxiliary',**control_metrics(prediction[i:i+1],target,tasks,np.array([t]))))
            availability.append(dict(environment=env,condition=rep,status='trained_native_system' if rep=='R0' else 'joint_prediction_system_no_trained_task_path',
                implication='practiced-system evaluation, not heldout task transfer'))
    pd.DataFrame(rows).to_csv(folder/'item_metrics.csv.gz',index=False)
    pd.DataFrame(availability).to_csv(folder/'availability.csv',index=False)
    study.finish(folder,extra_files=list(folder.glob('*/*')))


def summarize():
    folder=study.OUTPUT/'A/statistics'; report=study.REPORT/'A'; report.mkdir(parents=True,exist_ok=True)
    if study.done(folder): return
    record=control.prepare(); pieces=[]; curves=[]; baselines=[]
    for j in record['jobs']:
        dest=Path(j['directory'])
        if not (dest/'complete.json').exists(): raise ValueError('Incomplete registered controller '+j['id'])
        study.done(dest); frame=pd.read_csv(dest/'item_metrics.csv.gz')
        for k in ['environment','condition','seed','draw','family']: frame[k]=j[k]
        pieces.append(frame)
        curve=pd.read_csv(dest/'learning_curve.csv')
        for k in ['environment','condition','seed','draw','family']: curve[k]=j[k]
        curves.append(curve)
        if j['family']=='direct':
            unmasked=pd.read_csv(dest/'unconditional_item_metrics.csv.gz')
            unmasked=unmasked.merge(frame[['row','domain','scope']],on='row',validate='one_to_one')
            for k in ['environment','condition','seed','draw']: unmasked[k]=j[k]
            unmasked['baseline']='unconditional_from_same_direct_head'; baselines.append(unmasked)
    full=pd.concat(pieces,ignore_index=True)
    full.to_csv(report/'control_item_metrics.csv.gz',index=False)
    pd.concat(curves).to_csv(report/'learning_curves.csv.gz',index=False)
    pd.concat(baselines).to_csv(report/'unconditional_baseline_metrics.csv.gz',index=False)
    summary=full.groupby(['environment','condition','family','domain','scope','seed'])[METRICS].mean().reset_index()
    summary.to_csv(report/'per_seed_control_summary.csv',index=False)
    full.groupby(['environment','condition','family','domain','scope'])[METRICS].mean().reset_index().to_csv(report/'control_summary.csv',index=False)
    # Competition uses source-membership burden, never model outcomes.
    full['competition_bin']=full.groupby(['environment','task']).competition_positive_features.transform(
        lambda x:pd.cut(x,bins=[-np.inf,*sorted(set(np.quantile(x,[.25,.5,.75]))),np.inf],labels=False))
    full.groupby(['environment','condition','family','scope','domain','competition_bin'])[METRICS].mean().reset_index().to_csv(report/'competition_strata.csv',index=False)
    contrasts=[]
    for (env,family,domain,scope),group in full.groupby(['environment','family','domain','scope']):
        baseline=group[group.condition=='R0']
        for condition in [c for c in control.REPRESENTATIONS if c!='R0']:
            pair=group[group.condition==condition].merge(baseline,on=['draw','seed','object','task'],suffixes=('_a','_b'),validate='one_to_one')
            for metric in METRICS:
                matched=pair[['draw','seed','object','task']].copy()
                matched['difference']=pair[metric+'_a']-pair[metric+'_b']
                result=paired_control_bootstrap(matched,study.config()['bootstrap_draws'])
                contrasts.append(dict(environment=env,family=family,domain=domain,scope=scope,condition=condition,metric=metric,**result))
                study.budget()
    correct_families(pd.DataFrame(contrasts),['family','domain','scope','metric']).to_csv(report/'paired_control_contrasts.csv',index=False)
    oracle=[]
    for env in study.config()['primary_environments']:
        values,tasks,pairs,_=control.dataset(env)
        for o,t in pairs:
            target=values[o:o+1]*(tasks[None,:]==t)
            for name,pred in [('zero',np.zeros_like(target)),('full_feature_task_oracle',target)]:
                oracle.append(dict(environment=env,object=int(o),task=int(t),baseline=name,**control_metrics(pred,target,tasks,np.array([t]))))
    pd.DataFrame(oracle).to_csv(report/'oracle_and_zero_baselines.csv.gz',index=False)
    import shutil
    oldreport=study.previous.REPORT
    for name in ['A/paired_accessibility.csv','A/conditional_contrasts.csv','behavior/paired_contrasts.csv','behavior/per_seed_statistics.csv','D/representation_application_interactions.csv']:
        src=oldreport/name; dest=report/('reused_'+name.replace('/','_')); shutil.copy2(src,dest)
    original=study.ROOT/'reports/unified_expanded_20261208_v1/controls'
    for name in ['control_learning_curves.csv','human_agreement_per_seed.csv','original_interference_effects.csv',
                 'human_condition_profile_reliability.csv','human_interference_effects.csv',
                 'experiment2_size_geometry.csv','experiment2_original_human_geometry.csv','SCOPE_RECOVERY.md']:
        shutil.copy2(original/name,report/('reused_original_ISC_'+name))
    study.finish(folder,extra_files=list(report.iterdir()),no_new_semantic_or_context_fits=True)


def conditional_nova():
    path=study.OUTPUT/'A/conditional_nova_decision.json'
    if path.exists(): return study.read(path)
    table=pd.read_csv(study.REPORT/'A/paired_control_contrasts.csv')
    r=table[(table.condition=='R3_joint')&(table.domain=='semantic')&(table.scope=='heldout_pair')&
            (table.family=='learned')&(table.metric=='relevant_balanced_brier')]
    triggered=bool(len(r)==2 and (r.difference<=-.01).all() and (r.ci_high<0).all())
    record=dict(triggered=triggered,status='targeted_NOVA_required' if triggered else 'not_triggered',
        gate='R3 versus R0 >=.01 lower heldout semantic balanced Brier, paired CI excludes0 in BOTH primary environments',
        outcome_selection_uses_human=False,maximum_new_control_fits=32)
    io.freeze(path,record); return record


def prepare_nova():
    folder=study.OUTPUT/'A/conditional_nova'; path=folder/'manifest.json'
    if path.exists(): return study.read(path)
    folder.mkdir(parents=True,exist_ok=True)
    values,tasks,pairs,objects=control.dataset('nova')
    from .functional_math import pair_holdout
    np.savez_compressed(folder/'targets.npz',values=values,tasks=tasks,pairs=pairs,objects=np.asarray(objects,str))
    io.freeze(folder/'splits.json',[pair_holdout(pairs,.2,20261214+d) for d in range(2)])
    jobs=[j for j in control.planned_jobs(['nova'],range(4),range(2)) if j['condition'] in ['R0','R3_joint']]
    sources={}
    for j in jobs:
        j['directory']=str(folder/'controllers'/j['id']); j['input_directory']=str(folder)
        _,_,_,p=control.representation('nova',j['condition'],j['seed']); sources[p['path']]=p['sha256']
    record=dict(jobs=jobs,sources=sources,maximum_fits=32,source_outcomes_used=False)
    io.freeze(path,record); return record


def summarize_nova():
    folder=study.OUTPUT/'A/conditional_nova/statistics'
    if study.done(folder): return
    frames=[]
    for j in prepare_nova()['jobs']:
        dest=Path(j['directory']); study.done(dest); frame=pd.read_csv(dest/'item_metrics.csv.gz')
        for k in ['seed','draw','condition','family']: frame[k]=j[k]
        frames.append(frame)
    frame=pd.concat(frames); rows=[]
    for (family,scope),g in frame[frame.domain=='semantic'].groupby(['family','scope']):
        pair=g[g.condition=='R3_joint'].merge(g[g.condition=='R0'],on=['draw','seed','object','task'],suffixes=('_a','_b'),validate='one_to_one')
        for metric in METRICS:
            d=pair[['draw','seed','object','task']].copy(); d['difference']=pair[metric+'_a']-pair[metric+'_b']
            rows.append(dict(environment='nova',family=family,scope=scope,metric=metric,**paired_control_bootstrap(d,study.config()['bootstrap_draws'])))
    frame.groupby(['condition','family','scope','domain'])[METRICS].mean().reset_index().to_csv(study.REPORT/'A/nova_control_summary.csv',index=False)
    pd.DataFrame(rows).to_csv(study.REPORT/'A/nova_paired_contrasts.csv',index=False)
    study.finish(folder,extra_files=[study.REPORT/'A/nova_control_summary.csv',study.REPORT/'A/nova_paired_contrasts.csv'])
