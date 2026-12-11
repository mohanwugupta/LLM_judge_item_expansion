"""Matched probe sensitivities and paired final summaries, without retraining ISC."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from leuven_expansion import stage1_collection as io
from . import foundations_study as study,causal_study,causal_execution
from .foundations_supplement import OUTPUT,REPORT,done,finish,models
from .foundations_math import exclude_targets
from .foundations_probes import nested_readout
from iscci_validation.behavior import safe_correlation,cross_validated_mapping,metrics_for_items


def probe_sensitivities():
    folder=OUTPUT/'probe_sensitivities'
    if done(folder):return
    registry=study.prepare();rows=[]
    for e in registry['environments']:
        raw=pd.read_csv(e['matrix'],index_col=0);idx=e['common_indices'];x=raw.values[idx];t=np.load(study.OUTPUT/'probes'/e['id']/'targets_and_exclusions.npz')['target_ids'];y=x[:,t];excluded=set()
        for j in t:excluded.update(set(range(x.shape[1]))-set(exclude_targets(x,j,1.)))
        path=folder/(e['id']+'_RAW_exact.npz')
        if not path.exists():
            p,fold,alpha=nested_readout(x[:,sorted(set(range(x.shape[1]))-excluded)],y);np.savez_compressed(path,prediction=p,truth=y,fold=fold,alpha=alpha,excluded_columns=sorted(excluded))
        z=np.load(path)
        for j,col in enumerate(t):rows.append(dict(environment=e['id'],representation='RAW_exact_duplicates_excluded',feature=raw.columns[col],pearson_r=safe_correlation(z['prediction'][:,j],y[:,j]),mse=float(np.mean((z['prediction'][:,j]-y[:,j])**2))))
    pd.DataFrame(rows).to_csv(folder/'raw_exclusion_sensitivity.csv',index=False)
    base=next(e for e in registry['environments'] if e['id']=='nova277');rawbase=pd.read_csv(base['matrix'],index_col=0);t=np.load(study.OUTPUT/'probes/nova277/targets_and_exclusions.npz')['target_ids'];target_names=rawbase.columns[t];truth=rawbase.iloc[base['common_indices']][target_names].values;rows=[]
    for e in registry['environments']:
        if not e['id'].startswith('nova'):continue
        raw=pd.read_csv(e['matrix'],index_col=0);x=raw.iloc[e['common_indices']];missing=set(target_names)-set(x.columns)
        if missing:raise ValueError('NOVA shared target identities missing: '+str(missing))
        if not np.array_equal(x[target_names].values,truth):raise ValueError('NOVA shared target memberships changed')
        arrays=np.load(study.OUTPUT/'representations'/e['id']/'representations.npz')
        for label in arrays.files:
            if label in ['RAW','common_indices','object_ids'] or '_e' in label:continue
            path=folder/(e['id']+'_'+label+'_common_targets.npz')
            if not path.exists():
                p,fold,alpha=nested_readout(arrays[label][e['common_indices']],truth);np.savez_compressed(path,prediction=p,truth=truth,fold=fold,alpha=alpha)
            z=np.load(path)
            for j,name in enumerate(target_names):rows.append(dict(environment=e['id'],representation=label,feature=name,pearson_r=safe_correlation(z['prediction'][:,j],truth[:,j]),mse=float(np.mean((z['prediction'][:,j]-truth[:,j])**2))))
    pd.DataFrame(rows).to_csv(folder/'nova_identical_target_readouts.csv',index=False);finish(folder)


def metadata_probes():
    folder=OUTPUT/'metadata_probes'
    if done(folder):return
    source=causal_study.sources();aux=pd.read_csv(source['base']/'objects/matched277_aux.csv').iloc[source['common'].matched_index.to_numpy(int)].reset_index(drop=True)
    targets={'category':pd.get_dummies(pd.Series(source['categories']),dtype=float).values}
    size=pd.to_numeric(aux.size_label,errors='coerce');known=size.notna().values;targets['original_size_auxiliary']=size[known].to_numpy(float)[:,None];rows=[]
    for e in study.prepare()['environments']:
        arrays=np.load(study.OUTPUT/'representations'/e['id']/'representations.npz');raw=arrays['RAW'][e['common_indices']]
        for target,y in targets.items():
            mask=np.ones(228,bool) if target=='category' else known;excluded=set();stack=np.column_stack([raw[mask],y])
            for j in range(y.shape[1]):excluded.update(set(range(raw.shape[1]))-set(exclude_targets(stack,raw.shape[1]+j,.9)))
            for label in arrays.files:
                if label in ['common_indices','object_ids'] or '_e' in label:continue
                p=folder/(e['id']+'_'+label+'_'+target+'.npz')
                if not p.exists():
                    values=raw[mask][:,sorted(set(range(raw.shape[1]))-excluded)] if label=='RAW' else arrays[label][e['common_indices']][mask]
                    prediction,fold,alpha=nested_readout(values,y);np.savez_compressed(p,prediction=prediction,truth=y,fold=fold,alpha=alpha,object_mask=mask)
                z=np.load(p);rows.append(dict(environment=e['id'],representation=label,target=target,objects=int(mask.sum()),mse=float(np.mean((z['prediction']-y)**2)),correlation=float(np.nanmean([safe_correlation(z['prediction'][:,j],y[:,j]) for j in range(y.shape[1])])),status='Known-object accessibility; size labels are original experiment-specific auxiliary targets, not universal physical-size ground truth'))
    pd.DataFrame(rows).to_csv(folder/'metadata_accessibility.csv',index=False);finish(folder)


def trajectory_probes():
    folder=OUTPUT/'trajectory_accessibility'
    if done(folder):return
    rows=[]
    for e in study.prepare()['environments']:
        arrays=np.load(study.OUTPUT/'representations'/e['id']/'representations.npz');raw=pd.read_csv(e['matrix'],index_col=0);targets=np.load(study.OUTPUT/'probes'/e['id']/'targets_and_exclusions.npz')['target_ids'];truth=raw.iloc[e['common_indices']].values[:,targets]
        for label in arrays.files:
            if not label.startswith('ISC64_e'):continue
            path=folder/(e['id']+'_'+label+'.npz')
            if not path.exists():
                p,fold,alpha=nested_readout(arrays[label][e['common_indices']],truth);np.savez_compressed(path,prediction=p,truth=truth,fold=fold,alpha=alpha)
            z=np.load(path)
            for j,t in enumerate(targets):rows.append(dict(environment=e['id'],representation=label,epoch=int(label.split('_e')[1].split('_')[0]),seed=int(label.rsplit('seed',1)[1]),feature=raw.columns[t],pearson_r=safe_correlation(z['prediction'][:,j],truth[:,j]),mse=float(np.mean((z['prediction'][:,j]-truth[:,j])**2))))
    pd.DataFrame(rows).to_csv(folder/'intermediate_accessibility.csv',index=False);finish(folder)


def full_triplets():
    folder=OUTPUT/'triplet_completion_v2'
    if done(folder):return
    from . import luna_stage1_figures as original,luna_epoch_extension as extension,unified_expansion
    from .nova_stage1_comparisons import matched_triplets
    from isc_cleanroom_independent_scoring import cosine_matrix
    source=causal_study.sources();variants=json.loads((extension.v4.OLD_REPORT/'source_data/mapping_variants.json').read_text());trials=original.original_trials(unified_expansion.previous.previous.SOURCE/'data/leuven_triplets_meanagree.csv').to_dict('records');rows=[];coverage=[]
    for e in study.prepare()['environments']:
        arrays=np.load(study.OUTPUT/'representations'/e['id']/'representations.npz')
        if e['id']=='human350':orig=list(range(350));local=np.arange(350)
        elif e['id'].startswith('nova787'):
            roster=pd.read_csv(source['base']/'objects/nova787.csv').dropna(subset=['verified_original_index']);orig=roster.verified_original_index.astype(int).tolist();local=roster.nova_index.to_numpy(int)
        else:orig=source['objects'].original_index.astype(int).tolist();local=np.arange(277)
        views=[('common228',source['common'].original_index.astype(int).tolist(),np.array(e['common_indices'])),('full_training_verified_original_stimuli',orig,local)]
        for scope,indices,local in views:
            selected,mapping,excluded=matched_triplets(trials,variants,indices)
            for variant,part in selected.items():coverage.append(dict(environment=e['id'],scope=scope,variant=variant,retained=len(part),excluded=len(trials)-len(part)))
            for label in arrays.files:
                if label in ['common_indices','object_ids']:continue
                values=arrays[label][local];seed=int(label.rsplit('seed',1)[-1]) if 'seed' in label else -1;name=label.rsplit('_seed',1)[0]
                for variant,part in selected.items():
                    predictions=original.trial_predictions(cosine_matrix(values),part,{variant:mapping[variant]},e['id']+'/'+name+'/'+scope,seed)
                    for p in predictions:p.update(scope=scope,environment=e['id'],representation=name)
                    rows.extend(predictions)
    frame=pd.DataFrame(rows);frame.to_csv(folder/'triplet_item_predictions.csv.gz',index=False);pd.DataFrame(coverage).to_csv(folder/'triplet_coverage.csv',index=False)
    latest=frame[~frame.representation.str.contains('_e',regex=False)];summary=original.summarize_trials(latest,2000);summary['replicate_axis']=summary.condition.map(lambda c:'semantic_training_seeds' if '/ISC64/' in c else 'projection_or_identity_draws' if any('/'+r+'/' in c for r in ['RP64','IDENTITY64']) else 'deterministic_representation');summary['uncertainty_scope']='Original items and representation replicates, conditional on the named feature matrix and mapping variant';summary.to_csv(folder/'triplet_summary.csv',index=False);finish(folder)


def decision_sensitivity():
    folder=OUTPUT/'decision_sensitivity_summary'
    if done(folder):return
    rows=[]
    for j in models():
        root=OUTPUT/'models'/j['id'];f=pd.read_csv(root/'precision_oracle_completion_v2/decision_sensitivity_items.csv.gz');context=f[f.task.eq('context')];ref=context[np.isclose(context['clip'],1e-7,rtol=1e-10,atol=0)].set_index('item_id')
        for clip in [1e-5,1e-9]:
            p=context[np.isclose(context['clip'],clip,rtol=1e-10,atol=0)].set_index('item_id');ids=sorted(set(p.index)&set(ref.index));a=ref.loc[ids].prediction.values;b=p.loc[ids].prediction.values
            rows.append(dict(model=j['id'],task='context',diagnostic='float64_clipping',clip=clip,items=len(ids),mean_absolute_change=float(np.mean(abs(a-b))),direction_changes=float(np.mean((a>0)!=(b>0)))))
        f=pd.read_csv(root/'decision_sensitivity_items.csv.gz');paired=f[f.task.isin(['thematic','nonmonotonicity','asymmetry'])]
        for task,p in paired.groupby('task'):
            a=p[p.score_scale.eq('logit')].set_index('item_id');b=p[p.score_scale.eq('probability')].set_index('item_id');ids=sorted(set(a.index)&set(b.index))
            rows.append(dict(model=j['id'],task=task,diagnostic='probability_versus_logit',items=len(ids),logit_human_r=safe_correlation(a.loc[ids].prediction,a.loc[ids].human),probability_human_r=safe_correlation(b.loc[ids].prediction,b.loc[ids].human),direction_changes=float(np.mean((a.loc[ids].prediction.values>0)!=(b.loc[ids].prediction.values>0)))))
    pd.DataFrame(rows).to_csv(folder/'summary.csv',index=False);finish(folder)


def behavioral_summaries():
    folder=OUTPUT/'behavior_summary'
    if done(folder):return
    rows=[];frames=[];coverage=[]
    def add(path,condition,mechanism,seed,draw=-1):
        f=pd.read_csv(path,low_memory=False);f['family']=condition;f['mechanism']=mechanism;f['seed']=seed;f['draw']=draw;frames.append(f)
        for (task,ds),part in f.groupby(['task','dataset']):
            valid=part[np.isfinite(part.human)&np.isfinite(part.prediction)];coverage.append(dict(condition=condition,mechanism=mechanism,seed=seed,draw=draw,task=task,dataset=ds,total=len(part),observed=len(valid)))
            if task!='phenomena' and len(valid):rows.append(dict(condition=condition,mechanism=mechanism,seed=seed,draw=draw,task=task,dataset=ds,**metrics_for_items(cross_validated_mapping(valid,5))))
    original=causal_study.locations()[1]
    ref={'A0':'human_original_ISC64','A1':'human_unified_ISC64','B0':'v6_ISC64'}
    semantic_seen=set();exact_seen=set()
    for j in models():
        base=j.get('environment',j['id'].rsplit('_seed',1)[0]);condition=ref.get(base,base+'_'+j['localization']);draw=int(base.rsplit('draw',1)[1]) if '_draw' in base else -1
        if base.startswith('B1_draw') and j['localization']=='CI':condition='v6_B1_ISC64'
        p=original/'neural'/j['id']/'items.csv.gz'
        if not p.exists():
            p=unified_native(j)
            if p is None:continue
            if j['semantic_environment']=='nova277':condition='nova_ISC64'
        add(p,condition,'native',j['seed'],draw)
        add(study.OUTPUT/'localization'/j['id']/'hybrid_items.csv.gz',condition,'hybrid',j['seed'],draw)
        add(OUTPUT/'models'/j['id']/'semantic_informed_items.csv.gz',condition,'semantic_informed',j['seed'],draw)
        exact_env=j.get('context_environment',base);exact_path=original/'predictions'/exact_env/'actual.csv.gz'
        if not exact_path.exists():exact_path=OUTPUT/'models'/j['id']/'exact_items.csv.gz'
        if exact_path.exists() and (condition,exact_env) not in exact_seen:
            add(exact_path,condition,'exact',-1,draw);exact_seen.add((condition,exact_env))
        source=j['semantic_environment']
        if source not in semantic_seen:add(OUTPUT/'models'/j['id']/'semantic_only_items.csv.gz',source,'semantic_only',-1,draw);semantic_seen.add(source)
    train=json.loads((study.OUTPUT/'alternative_training_manifest.json').read_text())
    for j in train['jobs']:
        condition=j['id'].rsplit('_seed',1)[0];draw=-1
        if j['stage']=='targeted_compensation':condition='v6_B1_PCA64';draw=int(j['context'].rsplit('draw',1)[1])
        add(Path(j['directory'])/'native_items.csv.gz',condition,'native',j['seed'],draw)
        add(study.OUTPUT/'localization'/j['id']/'hybrid_items.csv.gz',condition,'hybrid',j['seed'],draw)
    raw=OUTPUT/'raw_pilot/native_items.csv.gz'
    if raw.exists():add(raw,'human_unified_RAW','native',0)
    for j in json.loads((OUTPUT/'preprocessing_manifest.json').read_text())['jobs']:add(Path(j['directory'])/'native_items.csv.gz',j['id'].rsplit('_seed',1)[0],'native',j['seed'])
    pd.DataFrame(rows).to_csv(folder/'all_per_seed_statistics.csv',index=False);pd.DataFrame(coverage).to_csv(folder/'coverage.csv',index=False)
    # Every statistic/contrast uses a shared-defined item set, never zero-filled r.
    from .causal_evaluation import holm
    from .foundations_completion_math import paired_difference as hierarchical_difference
    frame=pd.concat(frames,ignore_index=True);contrasts=[]
    for (task,ds),data in frame[frame.task.ne('phenomena')].groupby(['task','dataset']):
        for prefix in ['human_original','human_unified','v6','nova','v6_B1','human_unified_Z']:
            for alt in ['PCA64','SVD64','RP64','IDENTITY64','RAW']:
                native=data[data.mechanism.eq('native')]
                seeds=set(native[native.family.eq(prefix+'_'+alt)].seed)&set(native[native.family.eq(prefix+'_ISC64')].seed)
                native=native[native.seed.isin(seeds)]
                try:r=hierarchical_difference(native,prefix+'_'+alt,prefix+'_ISC64',draws=2000)
                except ValueError:continue
                r['equivalence_eligible']=r['a_seeds']==4 and r['b_seeds']==4
                if not r['equivalence_eligible']:r['equivalent_within_05r']=False
                contrasts.append(dict(task=task,dataset=ds,comparison='representation',replication_status='four_seed' if r['a_seeds']==4 and r['b_seeds']==4 else 'single_seed_exploratory',**r))
                for metric in ['paper_statistic','mean_prediction']:
                    try:r2=hierarchical_difference(native,prefix+'_'+alt,prefix+'_ISC64',metric=metric,draws=2000)
                    except ValueError:continue
                    contrasts.append(dict(task=task,dataset=ds,comparison='representation',replication_status='four_seed' if r2['a_seeds']==4 and r2['b_seeds']==4 else 'single_seed_exploratory',**r2))
        for prefix in ['human_original_ISC64','human_unified_ISC64','v6_ISC64','nova_ISC64']:
            part=data[data.family.eq(prefix)].copy();part['family']=part.mechanism
            for a,b in [('hybrid','native'),('semantic_informed','native'),('exact','native')]:
                try:r=hierarchical_difference(part,a,b,draws=2000)
                except ValueError:continue
                contrasts.append(dict(condition=prefix,task=task,dataset=ds,comparison='mechanism',**r))
                for metric in ['paper_statistic','mean_prediction']:
                    try:r2=hierarchical_difference(part,a,b,metric=metric,draws=2000)
                    except ValueError:continue
                    contrasts.append(dict(condition=prefix,task=task,dataset=ds,comparison='mechanism',**r2))
    table=pd.DataFrame(contrasts)
    if len(table):table['holm_p']=table.groupby(['comparison','metric','task']).p_centered_bootstrap.transform(lambda p:holm(p.values))
    table.to_csv(folder/'paired_contrasts.csv',index=False);finish(folder)


def unified_native(j):
    # Earlier unified output contains identical checkpoints and original common trials.
    p=unified_expanded_report()/'behavior/common_all_items.csv.gz'
    if not p.exists():return None
    f=pd.read_csv(p,low_memory=False);condition=j['id'].rsplit('_seed',1)[0];f=f[f.condition.eq(condition)&f.seed.eq(j['seed'])]
    if f.empty:return None
    path=OUTPUT/'native_reference_cache'/(j['id']+'.csv.gz');path.parent.mkdir(exist_ok=True);f.to_csv(path,index=False);return path


def unified_expanded_report():
    from .unified_expansion import locations
    return locations()[1]


def information_interactions():
    from .foundations_math import factorial_bootstrap
    from .foundations_completion_math import interaction_draws
    folder=OUTPUT/'information_interactions'
    if done(folder):return
    all_models=models();cache={};rows=[];coverage=[]
    def frame(environment,loc,seed,mechanism):
        j=next(j for j in all_models if j.get('environment')==environment and j['localization']==loc and j['seed']==seed)
        if mechanism=='native':p=causal_study.locations()[1]/'neural'/j['id']/'items.csv.gz'
        elif mechanism=='hybrid':p=study.OUTPUT/'localization'/j['id']/'hybrid_items.csv.gz'
        else:p=OUTPUT/'models'/j['id']/'semantic_informed_items.csv.gz'
        if str(p) not in cache:cache[str(p)]=pd.read_csv(p,low_memory=False)
        return cache[str(p)]
    for family in ['B1','B2']:
        groups={m:[[frame('B0','context',s,m) for s in range(4)]]+[[frame(f'{family}_draw{d}',loc,s,m) for d in range(3) for s in range(4)] for loc in ['ISC','CI','BOTH']] for m in ['native','hybrid','semantic_informed']}
        for (task,dataset),base in groups['native'][0][0].groupby(['task','dataset']):
            if task=='phenomena':continue
            subset=lambda f:f[f.task.eq(task)&f.dataset.eq(dataset)]
            ids=set(base.item_id)
            for cells in groups.values():
                for cell in cells:
                    for f in cell:
                        p=subset(f);ids &= set(p.loc[np.isfinite(p.prediction)&np.isfinite(p.human),'item_id'])
            ids=sorted(ids);coverage.append(dict(family=family,task=task,dataset=dataset,total=len(base),shared_defined=len(ids)))
            if len(ids)<3:continue
            target=base.set_index('item_id').loc[ids];h=target.human.values;clusters=target.cluster_id.values;draws={};points={}
            for mechanism,cells in groups.items():
                arrays=[np.array([subset(f).set_index('item_id').loc[ids].prediction.values for f in cell]) for cell in cells];arrays=[arrays[0]]+[a.reshape(3,4,len(ids)) for a in arrays[1:]]
                result=factorial_bootstrap(*arrays,h,clusters,draws=2);v=interaction_draws(arrays,h,clusters)
                if not np.isfinite(result['interaction']):v[:]=np.nan
                finite=v[np.isfinite(v)];draws[mechanism]=v;points[mechanism]=result['interaction']
                point=result['interaction'];pvalue=float((1+np.count_nonzero(abs(finite-point)>=abs(point)))/(1+len(finite))) if np.isfinite(point) and len(finite) else np.nan
                rows.append(dict(family=family,task=task,dataset=dataset,mechanism=mechanism,metric='pearson',interaction=point,p_centered_bootstrap=pvalue,shared_defined=len(ids),valid_bootstrap_draws=len(finite),ci_low=float(np.quantile(finite,.025)) if len(finite) else np.nan,ci_high=float(np.quantile(finite,.975)) if len(finite) else np.nan))
            for alternative in ['hybrid','semantic_informed']:
                delta=draws['native']-draws[alternative];finite=delta[np.isfinite(delta)]
                point=points['native']-points[alternative];pvalue=float((1+np.count_nonzero(abs(finite-point)>=abs(point)))/(1+len(finite))) if np.isfinite(point) and len(finite) else np.nan
                rows.append(dict(family=family,task=task,dataset=dataset,mechanism='native_minus_'+alternative,metric='pearson',interaction=point,p_centered_bootstrap=pvalue,shared_defined=len(ids),valid_bootstrap_draws=len(finite),ci_low=float(np.quantile(finite,.025)) if len(finite) else np.nan,ci_high=float(np.quantile(finite,.975)) if len(finite) else np.nan))
            rows.append(dict(family=family,task=task,dataset=dataset,mechanism='context_only_exact_identity',metric='prediction_identity',interaction=0,ci_low=0,ci_high=0,shared_defined=len(ids),note='AA=RA and AR=RR at predictions by construction; not an estimate of a possibly undefined correlation interaction'))
    from .causal_evaluation import holm
    out=pd.DataFrame(rows);out['holm_p']=out.groupby(['mechanism','task']).p_centered_bootstrap.transform(lambda p:holm(p.values));out.to_csv(folder/'matched_information_interactions.csv',index=False);pd.DataFrame(coverage).to_csv(folder/'shared_coverage.csv',index=False);finish(folder)
