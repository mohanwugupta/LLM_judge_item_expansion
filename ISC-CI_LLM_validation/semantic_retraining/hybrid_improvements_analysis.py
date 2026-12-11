"""Paired uncertainty, direct interactions and conservative combination gates."""
from pathlib import Path
import numpy as np
import pandas as pd
from leuven_expansion import stage1_collection as io
from . import hybrid_improvements_study as study,causal_study,causal_execution,foundations_study as old
from .hybrid_improvements_application import behavior
from .hybrid_improvements_math import covariance_weight

STATISTICAL_COLUMNS=['family','draw','seed','task','dataset','item_id','cluster_id','human','prediction','paper_selected']


def read_statistical_items(path=None):
    """Read exact numeric values and identifiers without unused stimulus text."""
    path=path or study.OUTPUT/'statistics/all_items.csv.gz'
    categories={k:'category' for k in ['family','task','dataset','item_id','cluster_id']}
    chunks=list(pd.read_csv(path,usecols=STATISTICAL_COLUMNS,dtype=categories,chunksize=100000))
    if not chunks:return pd.DataFrame(columns=STATISTICAL_COLUMNS)
    arrays={}
    for name in STATISTICAL_COLUMNS:
        if name in categories:arrays[name]=pd.api.types.union_categoricals([chunk[name].array for chunk in chunks],sort_categories=True)
        else:arrays[name]=np.concatenate([chunk[name].to_numpy(copy=False) for chunk in chunks])
    return pd.DataFrame(arrays)


def reference_frames():
    from .foundations_training import plan
    from .hybrid_improvements_readouts import QueryAdapter
    from iscci_validation.training import load_trained_model
    from .experience_math import Experience,InferenceAdapter
    rows=[];previous=causal_study.locations()[1];alternative={j['id']:j for j in plan()['jobs']}
    for j in study.prepare()['references']:
        if j['id'] in alternative:path=Path(alternative[j['id']]['directory'])/'native_items.csv.gz'
        elif (previous/'neural'/j['id']/'items.csv.gz').exists():path=previous/'neural'/j['id']/'items.csv.gz'
        else:
            from .foundations_finish_analysis import unified_expanded_report
            f=pd.read_csv(unified_expanded_report()/'behavior/common_all_items.csv.gz',low_memory=False);f=f[f.condition.eq(j['id'].rsplit('_seed',1)[0])&f.seed.eq(j['seed'])]
            f['family']=j['environment']+'_'+j['representation']+'_Q0_native';f['draw']=-1;rows.append(f);continue
        f=pd.read_csv(path,low_memory=False);f['family']=j['environment']+'_'+j['representation']+'_Q0_native';f['seed']=j['seed'];f['draw']=-1;rows.append(f)
    for j in causal_execution.plan()['jobs']:
        if j['kind']!='CI' or not j['environment'].startswith('B1_draw') or j['localization'] not in ['ISC','CI','BOTH']:continue
        sl,cl={'ISC':('degraded','intact'),'CI':('intact','degraded'),'BOTH':('degraded','degraded')}[j['localization']]
        f=pd.read_csv(previous/'neural'/j['id']/'items.csv.gz',low_memory=False);f['family']='native_'+sl+'_'+cl+'_Q0';f['draw']=int(j['environment'].rsplit('draw',1)[1]);rows.append(f)
    native=next(e for e in causal_execution.plan()['environments'] if e['id']=='B0')
    aliases=[]
    for f in rows:
        if f.family.iloc[0]=='v6_ISC64_Q0_native':a=f.copy();a['family']='native_intact_intact_Q0';aliases.append(a)
    from .foundations_supplement import OUTPUT as old_supplement
    from .unified_evaluation import _tasks
    from .experience_evaluation import static_items
    for env,old_env in [('human_original','A0'),('human_unified','A1'),('v6','B0'),('nova',None)]:
        j=next(j for j in study.prepare()['references'] if j['environment']==env and j['representation']=='ISC64' and j['seed']==0)
        for rule in ['actual','raw_overlap','weighted_overlap']:
            if old_env:path=previous/'predictions'/old_env/(rule+'.csv.gz');f=pd.read_csv(path,low_memory=False)
            elif rule=='actual':f=pd.read_csv(old_supplement/'models'/j['id']/'exact_items.csv.gz',low_memory=False)
            else:
                matrix=pd.read_csv(j['matrix'],index_col=0);f=pd.concat([static_items(task,data,matrix,rule) for task,data in _tasks('common').items()],ignore_index=True)
            f['family']=env+'_ISC64_'+('Q5_exact' if rule=='actual' else 'static_'+rule);f['draw']=-1;f['seed']=-1;rows.append(f)
    return rows+aliases


def load_items():
    rows=reference_frames()
    for p in sorted(study.OUTPUT.rglob('items.csv.gz')):
        f=pd.read_csv(p,low_memory=False)
        if {'family','draw','seed'}<=set(f):rows.append(f)
    frame=pd.concat(rows,ignore_index=True)
    for prefix in ['raw','hub']:
        for rule in ['context','fixed','adaptive','gate']:
            mask=frame.family.eq(prefix+'_intact_intact_'+rule)
            part=frame.loc[mask];part=part[part.draw.eq(0)].copy();part['draw']=-1
            frame=pd.concat([frame.loc[~mask],part],ignore_index=True)
    for rule in ['context','fixed','adaptive','gate']:
        part=frame[frame.family.eq('v6_ISC64_I_'+rule)].copy();part['family']='native_intact_intact_I_'+rule
        frame=pd.concat([frame,part],ignore_index=True)
    key=['family','draw','seed','task','dataset','item_id']
    if frame.duplicated(key).any():raise ValueError('Duplicate observational units in analysis')
    return frame


def summaries():
    from iscci_validation.behavior import cross_validated_mapping,metrics_for_items
    from .foundations_completion_math import paired_difference
    from .causal_evaluation import holm
    folder=study.OUTPUT/'statistics'
    if study.done(folder):return
    frame=load_items();rows=[];coverage=[]
    for key,part in frame.groupby(['family','draw','seed','task','dataset']):
        family,draw,seed,task,dataset=key;valid=part[np.isfinite(part.prediction)&np.isfinite(part.human)]
        coverage.append(dict(family=family,draw=draw,seed=seed,task=task,dataset=dataset,total=len(part),defined=len(valid)))
        if task!='phenomena' and len(valid)>=3:rows.append(dict(family=family,draw=draw,seed=seed,task=task,dataset=dataset,**metrics_for_items(cross_validated_mapping(valid,5))))
    pd.DataFrame(rows).to_csv(study.REPORT/'per_seed_statistics.csv',index=False);pd.DataFrame(coverage).to_csv(study.REPORT/'coverage.csv',index=False)
    stats=pd.DataFrame(rows)
    comparison=stats.groupby(['family','task','dataset']).agg(mean_pearson=('pearson_r','mean'),sd_across_replicates=('pearson_r','std'),defined_replicates=('pearson_r','count')).reset_index()
    comparison['uncertainty_note']='Descriptive replicate spread, not a confidence interval; use paired_contrasts.csv for inferential comparisons'
    comparison.to_csv(study.REPORT/'model_comparison.csv',index=False)
    comparisons=[]
    for job in study.prepare()['references']:
        base=job['environment']+'_'+job['representation']+'_'
        for a,b in [('Q1_explicit','Q0_native'),('Q2_known','Q1_explicit'),('Q2_oof','Q1_explicit'),('Q3_explicit','Q1_explicit'),('Q4_known','Q2_known'),('Q4_oof','Q2_oof')]:comparisons.append(('3.1',base+a,base+b))
    for env in ['human_original','human_unified','v6','nova']:
        for name in ['Q5_exact','static_raw_overlap','static_weighted_overlap']:comparisons.append(('3.1',env+'_ISC64_'+name,env+'_ISC64_Q0_native'))
        for rule in ['fixed','adaptive','gate']:comparisons.append(('3.2',env+'_ISC64_I_'+rule,env+'_ISC64_I_context'))
        comparisons.append(('3.2',env+'_ISC64_I_adaptive',env+'_ISC64_Q0_native'))
        for mechanism in ['cardinality','product']:
            if env!='nova':comparisons.append(('3.3',env+'_ISC64_P_'+mechanism,env+'_ISC64_Q0_native'))
    for prefix in ['raw','hub']:
        for sl in ['intact','intermediate','degraded']:
            for cl in ['intact','intermediate','degraded']:
                for rule in ['fixed','adaptive','gate']:comparisons.append(('3.2',prefix+'_'+sl+'_'+cl+'_'+rule,prefix+'_'+sl+'_'+cl+'_context'))
    contrasts=[]
    for task_dataset,data in frame[frame.task.ne('phenomena')].groupby(['task','dataset']):
        for experiment,a,b in sorted(set(comparisons)):
            for metric in ['pearson_r','paper_statistic','mean_prediction']:
                try:r=paired_difference(data,a,b,metric=metric,draws=2000)
                except ValueError:continue
                contrasts.append(dict(experiment=experiment,task=task_dataset[0],dataset=task_dataset[1],**r))
    contrast=pd.DataFrame(contrasts)
    contrast['holm_p']=contrast.groupby(['experiment','task','metric']).p_centered_bootstrap.transform(lambda p:holm(p.values))
    contrast.to_csv(study.REPORT/'paired_contrasts.csv',index=False)
    # Reference reports include deterministic overlap, constants, and reliability, not fake seeds.
    for name in ['constant_response_baselines.csv','human_reliability.csv','human_participant_agreement.csv']:
        import shutil
        shutil.copy2(old.REPORT/'completion_v1'/name,study.REPORT/name)
    static=[]
    for environment in ['A0','A1','B0']:
        for mechanism in ['raw_overlap','weighted_overlap','actual']:
            p=causal_study.locations()[1]/'predictions'/environment/(mechanism+'.csv.gz')
            f=pd.read_csv(p,low_memory=False);f['reference_environment']=environment;static.append(f)
    pd.concat(static).to_csv(study.REPORT/'static_reference_items.csv.gz',index=False)
    frame.to_csv(folder/'all_items.csv.gz',index=False);study.finish(folder)


def interactions():
    from .foundations_math import factorial_bootstrap
    from .causal_evaluation import holm
    folder=study.OUTPUT/'interactions'
    if study.done(folder):return
    f=read_statistical_items();rows=[]
    for prefix in ['raw','hub','native']:
        for mechanism in (['Q0','I_context','I_fixed','I_adaptive','I_gate'] if prefix=='native' else ['context','fixed','adaptive','gate']):
            for level in ['intermediate','degraded']:
                names=[prefix+'_'+a+'_'+b+'_'+mechanism for a,b in [('intact','intact'),(level,'intact'),('intact',level),(level,level)]]
                for (task,dataset),data in f[f.family.isin(names)&f.task.ne('phenomena')].groupby(['task','dataset'],observed=True):
                    cells=[];ids=set(data.item_id)
                    for name in names:
                        parts=[p for _,p in data[data.family.eq(name)].groupby(['draw','seed'])]
                        if not parts:break
                        for p in parts:ids &= set(p.loc[np.isfinite(p.prediction)&np.isfinite(p.human),'item_id'])
                        cells.append(parts)
                    if len(cells)!=4 or len(ids)<3:continue
                    ids=sorted(ids);reference=cells[0][0].set_index('item_id').loc[ids];S=len(cells[0]);arrays=[np.array([p.set_index('item_id').loc[ids].prediction.values for p in cells[0]])]
                    if any(len(p)!=3*S for p in cells[1:]):continue
                    arrays += [np.array([p.set_index('item_id').loc[ids].prediction.values for p in cell]).reshape(3,S,len(ids)) for cell in cells[1:]]
                    for metric in ['pearson','mean']:
                        result=factorial_bootstrap(*arrays,reference.human.values,reference.cluster_id.values,metric=metric)
                        identity=np.array_equal(arrays[1],np.broadcast_to(arrays[0][None],arrays[1].shape)) and np.array_equal(arrays[2],arrays[3])
                        if identity and np.isfinite(result.get('interaction',np.nan)):result.update(interaction=0.,ci_low=0.,ci_high=0.,p_centered_bootstrap=np.nan,status='exact_prediction_identity_not_inferential_evidence')
                        rows.append(dict(prefix=prefix,mechanism=mechanism,level=level,task=task,dataset=dataset,**result))
                    if task not in ['similarity','induction']:
                        selected=reference.paper_selected.to_numpy(bool) if task in ['context','asymmetry'] else np.ones(len(reference),bool)
                        if selected.sum()>=3:
                            binary=[]
                            for a in arrays:
                                v=a[...,selected]>0
                                if task=='asymmetry':v=v==(reference.human.values[selected]>.5)
                                binary.append(v.astype(float))
                            result=factorial_bootstrap(*binary,reference.human.values[selected],reference.cluster_id.values[selected],metric='mean');result['metric']='paper_directional'
                            rows.append(dict(prefix=prefix,mechanism=mechanism,level=level,task=task,dataset=dataset,**result))
    table=pd.DataFrame(rows)
    if len(table) and 'p_centered_bootstrap' in table:table['holm_p']=table.groupby(['task','metric']).p_centered_bootstrap.transform(lambda p:holm(p.values))
    table.to_csv(study.REPORT/'direct_interactions.csv',index=False);study.finish(folder)


def episode_difference(difference,draws=2000):
    difference=np.asarray(difference,float);S,N=difference.shape;rng=np.random.default_rng(20261218)
    samples=[]
    for _ in range(draws):samples.append(float(difference[rng.integers(S,size=S)][:,rng.integers(N,size=N)].mean()))
    return dict(difference=float(difference.mean()),ci_low=float(np.quantile(samples,.025)),ci_high=float(np.quantile(samples,.975)),seeds=S,episodes=N)


def computational_contrasts():
    from .causal_evaluation import holm
    folder=study.OUTPUT/'computational_statistics'
    if study.done(folder):return
    rows=[];groups={}
    for j in study.prepare()['references']:
        f=pd.read_csv(study.OUTPUT/'application'/j['id']/'query_diagnostics.csv')
        for a,b in [('Q1_explicit','Q0_native'),('Q2_known','Q1_explicit'),('Q2_oof','Q1_explicit'),('Q3_explicit','Q1_explicit'),('Q4_known','Q2_known'),('Q4_oof','Q2_oof')]:
            for metric in ['excess_brier','excess_logloss']:
                diff=f[f.mechanism.eq(a)].sort_values('episode')[metric].values-f[f.mechanism.eq(b)].sort_values('episode')[metric].values
                groups.setdefault(('3.1',j['environment']+'_'+j['representation'],a,b,metric),{}).setdefault(-1,{})[j['seed']]=diff
    for root in ['raw_grid','hub_grid','native_integration']:
        for path in sorted((study.OUTPUT/root).glob('*/query_diagnostics.csv')):
            f=pd.read_csv(path);meta=study.read(path.parent/'complete.json');rule='rule';family=meta.get('family',str(meta.get('semantic_level'))+'_'+str(meta.get('context_level')));draw=int(meta.get('draw',-1));seed=int(meta.get('seed',-1))
            pairs=[('fixed','context'),('adaptive','fixed'),('gate','adaptive')]
            if root=='native_integration':pairs += [('context','native')]
            for a,b in pairs:
                for metric in ['excess_brier','excess_logloss']:
                    diff=f[f[rule].eq(a)].sort_values('episode')[metric].values-f[f[rule].eq(b)].sort_values('episode')[metric].values
                    groups.setdefault(('3.2',root+'_'+family,a,b,metric),{}).setdefault(draw,{})[seed]=diff
    for key,bydraw in groups.items():
        keys=sorted(bydraw);seeds=sorted(set.intersection(*[set(s) for s in bydraw.values()]));v=np.array([[bydraw[d][s] for s in seeds] for d in keys]);D,S,N=v.shape;rng=np.random.default_rng(20261219);draws=[]
        for _ in range(2000):
            chosen_s=rng.integers(S,size=S);values=[]
            for d in rng.integers(D,size=D):values.append(v[d,chosen_s][:,rng.integers(N,size=N)].mean())
            draws.append(np.mean(values))
        samples=np.array(draws);observed=float(v.mean());rows.append(dict(experiment=key[0],family=key[1],a=key[2],b=key[3],metric=key[4],difference=observed,ci_low=float(np.quantile(samples,.025)),ci_high=float(np.quantile(samples,.975)),
            p_centered_bootstrap=float((1+sum(abs(samples-observed)>=abs(observed)))/2001),matrix_draws=D,model_seeds=len([s for s in seeds if s>=0]),episodes=N,interpretation='negative favors a; paired mechanisms, episode/seed/environment resampling'))
    table=pd.DataFrame(rows);table['holm_p']=table.groupby(['experiment','metric']).p_centered_bootstrap.transform(lambda p:holm(p.values));table.to_csv(study.REPORT/'paired_computational_contrasts.csv',index=False);study.finish(folder)


def adoption_gate():
    contrasts=pd.read_csv(study.REPORT/'paired_contrasts.csv');rows=[]
    for environment in ['human_original','human_unified','v6']:
        for component in ['Q1_explicit','I_adaptive','P_cardinality','P_product']:
            a=environment+'_ISC64_'+component;b=environment+'_ISC64_Q0_native'
            difference=[]
            for seed in range(4):
                job=next(j for j in study.prepare()['references'] if j['environment']==environment and j['representation']=='ISC64' and j['seed']==seed)
                f=pd.read_csv(study.OUTPUT/'application'/job['id']/'query_diagnostics.csv');base=f[f.mechanism.eq('Q0_native')].sort_values('episode').excess_brier.values
                if component=='I_adaptive':
                    integration=pd.read_csv(study.OUTPUT/'native_integration'/job['id']/'query_diagnostics.csv');base=integration[integration.rule.eq('native')].sort_values('episode').excess_brier.values;other=integration[integration.rule.eq('adaptive')].sort_values('episode').excess_brier.values
                elif component.startswith('Q'):other=f[f.mechanism.eq(component)].sort_values('episode').excess_brier.values
                else:other=pd.read_csv(study.OUTPUT/'evaluation'/f"{environment}_{component.removeprefix('P_')}_seed{seed}"/'query_diagnostics.csv').sort_values('episode').excess_brier.values
                difference.append(other-base)
            result=episode_difference(difference);part=contrasts[contrasts.a.eq(a)&contrasts.b.eq(b)&contrasts.metric.isin(['pearson_r','paper_statistic'])]
            # All original datasets/tasks must have a defined paired comparison; missingness cannot pass.
            expected=contrasts[contrasts.a.eq(environment+'_ISC64_Q1_explicit')&contrasts.b.eq(b)&contrasts.metric.isin(['pearson_r','paper_statistic'])]
            adequate=len(part)==len(expected) and len(part)>0 and np.isfinite(part.ci_low).all()
            preserved=bool(adequate and part.ci_low.gt(-.05).all())
            rows.append(dict(environment=environment,component=component,**result,computational_improvement=result['difference']<=-.001 and result['ci_high']<0,behavioral_noninferiority=preserved,coverage_gate='see per-comparison coverage; must be >=90%',eligible=False))
    table=pd.DataFrame(rows);coverage=pd.read_csv(study.REPORT/'coverage.csv')
    for i,row in table.iterrows():
        part=coverage[coverage.family.eq(row.environment+'_ISC64_'+row.component)&coverage.task.ne('phenomena')]
        covered=len(part)>0 and (part.defined/part.total).ge(.9).all()
        table.loc[i,'eligible']=row.computational_improvement and row.behavioral_noninferiority and covered
    table.to_csv(study.REPORT/'adoption_gates.csv',index=False);io.freeze(study.OUTPUT/'adoption_decision.json',dict(components=table.to_dict('records'),criteria_frozen_in_specification=True,no_unique_causal_attribution=True))
    return table


def conditional():
    from .hybrid_improvements_execution import fit,load
    from .hybrid_improvements_readouts import QueryAdapter
    from .hybrid_improvements_integration import native_one
    folder=study.OUTPUT/'conditional'
    if study.done(folder):return
    gates=pd.read_csv(study.REPORT/'adoption_gates.csv');eligible=set(gates.loc[gates.environment.eq('v6')&gates.eligible,'component'])
    # Prefer the simpler cardinality representation if BOTH prespecified alternatives pass.
    choice='cardinality' if 'P_cardinality' in eligible else 'product' if 'P_product' in eligible else None
    combined=choice is not None and 'Q1_explicit' in eligible
    jobs=[]
    if choice:
        for j in study.prepare()['references']:
            if j['environment']=='nova' and j['representation']=='ISC64':jobs.append(dict(id=f"nova_{choice}_seed{j['seed']}",kind='pooling',pooling=choice,seed=j['seed'],draw=-1,environment='nova',context=j['matrix'],reference=j['checkpoint'],directory=str(folder/'models'/f"nova_{choice}_seed{j['seed']}")))
    io.freeze(folder/'manifest.json',dict(new_fits=len(jobs),jobs=jobs,combined_overlay=combined,selected_pooling=choice,selection='frozen component gates; prefer lower input dimensionality',not_architecture_search=True))
    for j in jobs:
        fit(j);model,matrix=load(j);behavior(model,matrix,folder/'evaluation'/j['id'],'nova_ISC64_P_'+choice,j['seed']);conditional_probe(model,model,matrix,folder/'probes'/j['id'])
    if combined:
        from .hybrid_improvements_execution import plan
        for j in plan()['jobs']:
            if j['kind']=='pooling' and j['environment']=='v6' and j['pooling']==choice:
                model,matrix=load(j)
                # No new context fit: combine independently supported context and query computations.
                adapter=QueryAdapter(model,matrix.values,matrix.columns.tolist(),matrix.columns.tolist());behavior(adapter,matrix,folder/'combined'/j['id'],'v6_H4_pooling_plus_explicit_query',j['seed']);conditional_probe(adapter,model,matrix,folder/'probes'/('combined_'+j['id']))
                if 'I_adaptive' in eligible:native_one(model,matrix,'combined_'+j['id'],'v6_H4_pooling_query_integration',j['seed'])
    study.finish(folder,combined=combined,reason='independent gates passed' if combined else 'No justified combination; failed/noninferiority-undefined components not combined')


def conditional_probe(adapter,network,matrix,folder):
    import torch
    from .hybrid_improvements_application import diagnostic
    from .hybrid_improvements_readouts import episodes,probabilities,exact_probabilities
    if study.done(folder):return
    support,features,y=episodes(matrix.values,512,20261213);cp,h,native=probabilities(network,support,matrix.values);query=[]
    with torch.no_grad():
        for start in range(0,len(support),32):
            s=torch.tensor(support[start:start+32]);c=adapter.get_context_rep(s);query.extend(torch.sigmoid(adapter.get_ft_output(torch.arange(len(matrix)).expand(len(s),-1),c).squeeze(-1)).numpy())
    p=np.array(query);exact=exact_probabilities(matrix.values,support);truth=exact@matrix.values.T;d,cal=diagnostic(p,truth,support,cp,exact,features,matrix.sum(0).values)
    d.to_csv(folder/'query_diagnostics.csv',index=False);cal.to_csv(folder/'calibration.csv',index=False);np.savez_compressed(folder/'query_predictions.npz',support=support,prediction=p,truth=truth);study.finish(folder)


def conditional_summary():
    from iscci_validation.behavior import cross_validated_mapping,metrics_for_items
    from .foundations_completion_math import paired_difference
    from .causal_evaluation import holm
    paths=sorted((study.OUTPUT/'conditional').rglob('items.csv.gz'))+sorted((study.OUTPUT/'native_integration').glob('combined_*/*/items.csv.gz'))
    if not paths:
        pd.DataFrame(columns=['family','draw','seed','task','dataset','pearson_r']).to_csv(study.REPORT/'conditional_statistics.csv',index=False)
        pd.DataFrame(columns=['task','dataset','a','b','metric','difference','ci_low','ci_high','holm_p']).to_csv(study.REPORT/'conditional_contrasts.csv',index=False)
        return
    f=pd.concat([read_statistical_items()]+[read_statistical_items(p) for p in paths],ignore_index=True)
    mask=f.family.str.contains('H4',regex=False)|f.family.str.startswith('nova_ISC64_P_');rows=[];contrasts=[]
    for (family,draw,seed,task,dataset),part in f[mask&f.task.ne('phenomena')].groupby(['family','draw','seed','task','dataset'],observed=True):
        valid=part[np.isfinite(part.prediction)&np.isfinite(part.human)]
        if len(valid)>=3:rows.append(dict(family=family,draw=draw,seed=seed,task=task,dataset=dataset,**metrics_for_items(cross_validated_mapping(valid,5))))
    for (task,dataset),part in f[f.task.ne('phenomena')].groupby(['task','dataset'],observed=True):
        for family in sorted(f.loc[mask,'family'].unique()):
            baseline='nova_ISC64_Q0_native' if family.startswith('nova') else 'v6_ISC64_Q0_native'
            for metric in ['pearson_r','paper_statistic','mean_prediction']:
                try:result=paired_difference(part,family,baseline,metric=metric)
                except ValueError:continue
                contrasts.append(dict(task=task,dataset=dataset,**result))
    c=pd.DataFrame(contrasts)
    if len(c):c['holm_p']=c.groupby(['task','metric']).p_centered_bootstrap.transform(lambda p:holm(p.values))
    pd.DataFrame(rows,columns=None if rows else ['family','draw','seed','task','dataset','pearson_r']).to_csv(study.REPORT/'conditional_statistics.csv',index=False)
    c.to_csv(study.REPORT/'conditional_contrasts.csv',index=False)


def novel_result_record(record,candidate,**values):
    if record.get('candidate',candidate)!=candidate:raise ValueError('Novel stimulus identifier/order mismatch')
    return dict(record,candidate=candidate,**values)


def novel():
    from .hybrid_improvements_execution import plan,load
    from .hybrid_improvements_readouts import QueryAdapter,IntegrationAdapter
    from .foundations_math import semantic_kernel
    from iscci_validation.simulations import score_arguments
    from iscci_validation.training import load_trained_model
    folder=study.OUTPUT/'novel'
    if study.done(folder):return
    stimuli=pd.read_csv(causal_study.locations()[1]/'novel_candidate_stimuli.csv');single=stimuli.copy();single['Premise 2']=np.nan;rows=[];jobs=plan()['jobs'];sources=causal_study.sources();names=sources['common'].current_object.tolist();categories=sources['categories']
    for seed in range(4):
        j=next(j for j in study.prepare()['references'] if j['environment']=='v6' and j['representation']=='ISC64' and j['seed']==seed)
        model,meta=load_trained_model(Path(j['checkpoint']));matrix=pd.read_csv(j['matrix'],index_col=0);adaptive=study.read(study.OUTPUT/'native_integration'/j['id']/'integration.json')['adaptive_weights']
        models={'H0_native':model,'H1_explicit':QueryAdapter(model,matrix.values,matrix.columns.tolist(),meta['task_names']),
                'H2_adaptive':IntegrationAdapter(matrix.values,semantic_kernel(model.input_to_independent.weight.detach().numpy()[:-1],10),model,'adaptive',adaptive)}
        for kind in ['cardinality','product']:
            p=next(q for q in jobs if q['kind']=='pooling' and q['environment']=='v6' and q['seed']==seed and q['pooling']==kind);models['H3_'+kind]=load(p)[0]
        for condition,network in models.items():
            margin=score_arguments(network,stimuli,names)-score_arguments(network,single,names)
            for i,value in enumerate(margin):rows.append(dict(condition=condition,seed=seed,candidate=i,pair_minus_singleton_margin=float(value)))
    frame=pd.DataFrame(rows);frame.to_csv(folder/'all_predictions.csv',index=False);summaries=[]
    for condition,part in frame.groupby('condition'):
        if condition=='H0_native':continue
        for candidate,values in part.groupby('candidate'):
            base=frame[frame.condition.eq('H0_native')&frame.candidate.eq(candidate)].sort_values('seed').pair_minus_singleton_margin.values;other=values.sort_values('seed').pair_minus_singleton_margin.values
            record=stimuli.iloc[candidate].to_dict();ids=[names.index(record[c]) for c in ['Premise 1','Premise 2','Conclusion']];shared=int((matrix.values[ids].prod(0)>0).sum())
            summaries.append(novel_result_record(record,candidate,condition=condition,native_margin=float(base.mean()),modified_margin=float(other.mean()),
                robust_opposition=bool((np.sign(base)==np.sign(base.mean())).mean()>=.75 and (np.sign(other)==np.sign(other.mean())).mean()>=.75 and base.mean()*other.mean()<0),
                shared_contexts=shared,same_category=len(set(categories[ids]))==1,plausibility_screen=shared>0,
                rare_pair_contexts=int(((matrix.values[ids[:2]].prod(0)>0)&(matrix.sum(0).values<=7)).sum()),
                computational_reason={'H1_explicit':'Apply learned label posterior to explicit memberships instead of learned query transform','H2_adaptive':'Covariance-aware entropy-bin weighting changes the contribution of semantic neighbors','H3_cardinality':'Masked mean and cardinality separate actual singleton magnitude from zero padding','H3_product':'Elementwise support interaction changes contextual evidence beyond the padded mean'}[condition],
                procedure='One-versus-two-premise property induction with novel predicate; randomize argument order',
                falsification='Prespecified paired human effect has opposite sign or excludes the predicted model contrast; no responses collected',
                limitation='Automated shared-property/category evidence, not verified natural-language plausibility'))
    pd.DataFrame(summaries).to_csv(study.REPORT/'novel_predictions.csv',index=False);study.finish(folder)
