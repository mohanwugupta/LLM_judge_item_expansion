"""Full-domain source-pruned Luna V4 -> original ISC training and comparisons."""
from contextlib import chdir
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import pdist

from leuven_expansion import luna_automated as auto
from leuven_expansion import luna_automated_training as native
from leuven_expansion import stage1_collection as io
from .encoder_report import mean_interval

ROOT=Path(__file__).resolve().parents[2]
VALIDATION=ROOT/'ISC-CI_LLM_validation'
COLLECTION=ROOT/'artifacts/luna_v4_source_only_v3_1_ABC_20261202_v2'
OLD_RUN=ROOT/'artifacts/isc_stage1_luna_automated_20261123_v2'
OLD_REPORT=VALIDATION/'reports/luna_stage1_comparison_20261124_v2'
OUTPUT=VALIDATION/'artifacts/luna_v4_source_isc_20261205_v2'
REPORT=VALIDATION/'reports/luna_v4_source_isc_20261205_v2'
RECIPE=dict(epochs=30,batch_size=64,learning_rate=.05,biases=True,hub=64,task=16,dependent=128,seeds=[0,1,2,3])


def registry():
    return {f'v4_source_v3_1_{c}_{v}':dict(generation=f'v3_1_{c}',variant=v,
            filename=f'v4_source_v3_1_{c}_{v}.csv')
            for c in 'ABC' for v in ['locked','calibrated']}


def validate_matrix(frame,assignments,ids,source=None):
    if list(frame.index)!=list(ids) or not frame.columns.is_unique or not np.isin(frame.values,[0,1]).all():
        raise ValueError('Original object order, unique features and binary values required')
    if any(f not in assignments or type(assignments[f]) not in (int,np.int64,np.int32)
           or not 0<=assignments[f]<33 for f in frame.columns):
        raise ValueError('Every feature needs its existing semantic task assignment in [0,33)')
    if source is not None:
        if list(source.index)!=list(frame.index) or list(source.columns)!=list(frame.columns):
            raise ValueError('Source and judged inventories must match exactly')
        if np.any(frame.values>source.values):raise ValueError('Judging cannot add non-source positives')


def paired_differences(predictions,pairs,repetitions=2000):
    rows=[]
    for condition,reference in pairs:
        for variant in sorted(predictions.variant.unique()):
            def values(name):
                frame=predictions[(predictions.group=='hub:'+name)&(predictions.variant==variant)]
                if frame.duplicated(['seed','item']).any():raise ValueError('Duplicate predictions')
                return frame.pivot(index='seed',columns='item',values='correct').sort_index().sort_index(axis=1)
            a,b=values(condition),values(reference)
            if a.empty or a.isna().any().any() or b.isna().any().any() or not a.index.equals(b.index) or not a.columns.equals(b.columns):
                raise ValueError('Paired comparisons require identical item/seed indices')
            rows.append(dict(condition=condition,reference=reference,variant=int(variant),
                **mean_interval((a-b).values,repetitions,20261205)))
    return pd.DataFrame(rows)


def _verify(hashes):
    for p,h in hashes.items():
        if io.sha(ROOT/p)!=h:raise ValueError('Protected source changed: '+p)


def prepare(output=OUTPUT):
    output=Path(output)
    if (output/'protocol.json').exists():
        _verify(json.loads((output/'source_hashes.json').read_text()))
        return json.loads((output/'protocol.json').read_text())
    from . import luna_stage1_figures as figures
    final=COLLECTION/'finalized'
    manifest=json.loads((final/'manifest.json').read_text())
    if not manifest['complete']:raise ValueError('Complete finalized judgments required')
    _verify(manifest['source_hashes'])
    sources=dict(manifest['source_hashes'])
    for name,h in manifest['files'].items():
        path=final/name
        if io.sha(path)!=h:raise ValueError('Finalized output changed: '+name)
        sources[str(path.relative_to(ROOT))]=h
    old=json.loads((OLD_REPORT/'figure_manifest.json').read_text())
    figures.verify_hashes(old['sources'])
    # Historical manifests intentionally resolve Box symlinks to local storage.
    for p,h in old['sources'].items():sources[str(Path(p))]=h
    for p in [final/'manifest.json',OLD_REPORT/'figure_manifest.json',Path(__file__),
              VALIDATION/'run_source_v4_isc.py',VALIDATION/'semantic_retraining/training_adapter.py',
              ROOT/'leuven_expansion/luna_automated_training.py']:
        sources[str(p.relative_to(ROOT))]=io.sha(p)
    for name,h in old['output_hashes'].items():
        path=OLD_REPORT/name
        if io.sha(path)!=h:raise ValueError('Old comparison output changed: '+name)
        sources[str(path.relative_to(ROOT))]=h
    if auto.config()['training_recipe']!=RECIPE:raise ValueError('Original frozen recipe changed')
    objects=auto.canonical_objects();ids=[o['object_id'] for o in objects]
    labels=pd.read_csv(OLD_RUN/'finalized/classify/task_labels.csv')
    if labels.feature_id.duplicated().any():raise ValueError('Duplicate task labels')
    assignments={r.feature_id:int(r.task_id) for r in labels.itertuples()}
    coverage=[]
    for name,spec in registry().items():
        frame=pd.read_csv(final/spec['filename'],index_col='object_id')
        source=pd.read_csv(OLD_RUN/f"finalized/generate/{spec['generation']}_source_only.csv",index_col='object_id')
        validate_matrix(frame,assignments,ids,source)
        ds=native.dataset(frame,{f:assignments[f] for f in frame},objects)
        coverage.append(dict(condition=name,semantic_features=len(frame.columns),objects=len(frame),
            positive_cells=int(frame.values.sum()),empty_objects=int(frame.sum(1).eq(0).sum()),
            zero_features=int(frame.sum(0).eq(0).sum()),training_patterns=len(ds),
            inactive_tasks=ds.inactive_tasks,auxiliary_outputs=355,
            auxiliary_patterns=int((ds.pairs[:,1]>=33).sum())))
        if coverage[-1]['empty_objects'] or coverage[-1]['auxiliary_patterns']!=1050:
            raise ValueError('Incomplete semantic coverage or changed original auxiliary targets')
    protocol=dict(version='luna-v4-source-original-isc-2',date='2026-12-05',
        authorization='User authorized ISC training for finalized V4 and full comparisons to human/previous models',
        recipe=RECIPE,conditions=registry(),new_models=24,objects=350,
        targets='Approved full-feature correction; original positive object-task construction and auxiliary supervision',
        trainer='Unedited hash-pinned upstream ISCModel.train; no learning-rate/loss/schedule changes',
        task_labels='Existing automated 33-class labels; not human-validated',
        source_only=True,feature_subsampling=False,thresholds_refit=False,
        provisional_judgments_retained=manifest['needs_human_audit_count'],
        comparisons='Original 350-object norms, human/released/literal and six Luna conditions; 234 frozen triplets, all four mappings',
        no_isc_ci=True,no_paid_api_calls=True,no_hidden_coordinate_alignment=True)
    output.mkdir(parents=True,exist_ok=True)
    io.freeze(output/'protocol.json',protocol)
    io.freeze(output/'source_hashes.json',sources)
    pd.DataFrame(coverage).to_csv(output/'coverage.csv',index=False)
    io.atomic_json(output/'status.json',dict(stage='prepared',complete=False,new_models=24))
    return protocol


def fit_diagnostics(model,data,x,y,semantic_features):
    total=0.;counts=np.zeros((2,3),dtype=np.int64)
    with torch.no_grad():
        for start in range(0,len(data),64):
            target=y[start:start+64]
            batch=[component[start:start+64] for component in x]
            logits=model(batch,take_sigmoid=False)
            total+=float(torch.nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='sum'))
            for i,sl in enumerate([slice(0,semantic_features),slice(semantic_features,None)]):
                truth=target[:,sl]>0;pred=logits[:,sl]>0
                counts[i]+=[int((truth&pred).sum()),int(truth.sum()),int(pred.sum())]
    result=dict(final_bce=total/(len(data)*y.shape[1]))
    for prefix,(tp,n,predicted) in zip(['semantic','auxiliary'],counts):
        result[prefix+'_positive_recall']=tp/n if n else None
        result[prefix+'_positive_precision']=tp/predicted if predicted else None
    return result


def train(output=OUTPUT):
    output=Path(output);prepare(output)
    with io.lock(output/'training'):
        models=native.original_models();torch.set_num_threads(1)
        objects=auto.canonical_objects()
        labels=pd.read_csv(OLD_RUN/'finalized/classify/task_labels.csv')
        assignments={r.feature_id:int(r.task_id) for r in labels.itertuples()}
        rows=[]
        for condition,spec in registry().items():
            path=COLLECTION/'finalized'/spec['filename']
            semantic=pd.read_csv(path,index_col='object_id')
            data=native.dataset(semantic,{f:assignments[f] for f in semantic},objects)
            x=data.inputs(np.arange(len(data)));y=data.targets(np.arange(len(data)))
            for seed in RECIPE['seeds']:
                folder=output/'training'/condition/f'seed_{seed}'
                signature=dict(condition=condition,seed=seed,recipe=RECIPE,
                    matrix_sha256=io.sha(path),run_protocol_sha256=io.sha(output/'protocol.json'),
                    original_source_sha256=auto.config()['original_isc_sha256'],
                    full_target_adapter_sha256=io.sha(VALIDATION/'semantic_retraining/training_adapter.py'))
                io.freeze(folder/'protocol.json',signature)
                if (folder/'complete.json').exists():
                    done=json.loads((folder/'complete.json').read_text())
                    for name,h in done['files'].items():
                        if io.sha(folder/name)!=h:raise ValueError('Completed artifact changed')
                    rows.append(done);continue
                if any((folder/n).exists() for n in ['model.pt','semantic_representations.npz']):
                    raise ValueError('Incomplete export preserved; use a new namespace')
                torch.manual_seed(seed);np.random.seed(seed)
                model=models.ISCModel(num_objects=350,num_output=y.shape[1],num_tasks=36,
                    num_hub_hidden_units=64,num_task_context_units=16,num_context_dependent_hidden_units=128,
                    biases=True,lr=.05,device='cpu')
                started=time.monotonic()
                io.atomic_json(output/'status.json',dict(stage='training',condition=condition,seed=seed,
                    completed_models=len(rows),expected_models=24,complete=False))
                print(json.dumps(dict(stage='train',condition=condition,seed=seed,patterns=len(data),outputs=y.shape[1])),flush=True)
                with chdir(auto.ROOT/auto.config()['original_isc_source']):
                    model.train(x,y,epochs=30,batch_size=64)
                    with torch.no_grad():hub=model.get_context_independent_reps()
                if hub.shape!=(350,64) or not np.isfinite(hub).all():raise ValueError('Invalid trained semantic hub')
                diagnostics=fit_diagnostics(model,data,x,y,len(semantic.columns))
                io.freeze(folder/'learning_curves.json',native.native_learning_curves(model))
                torch.save(model.state_dict(),folder/'model.pt')
                np.savez_compressed(folder/'semantic_representations.npz',hub=hub,
                    object_ids=[o['object_id'] for o in objects],original_names=[o['original_name'] for o in objects])
                done=dict(condition=condition,seed=seed,complete=True,**diagnostics,
                    elapsed_seconds=time.monotonic()-started,exposure=data.exposure(),
                    automated_task_labels=True,human_validated=False,
                    files={n:io.sha(folder/n) for n in ['model.pt','semantic_representations.npz','learning_curves.json']})
                io.freeze(folder/'complete.json',done);rows.append(done)
                print(json.dumps(dict(stage='trained',condition=condition,seed=seed,**diagnostics,elapsed_seconds=done['elapsed_seconds'])),flush=True)
                del model
            del x,y,data,semantic
        _verify(json.loads((output/'source_hashes.json').read_text()))
        io.atomic_json(output/'training/summary.json',rows)
        io.atomic_json(output/'status.json',dict(stage='trained',complete=True,models=len(rows)))
        return rows


def compare(output=OUTPUT,destination=REPORT,repetitions=2000):
    from . import luna_stage1_figures as f
    from summarize_isc_training import rank_agreement
    from isc_cleanroom_independent_scoring import cosine_matrix
    from iscci_validation.behavior import safe_correlation
    output,destination=Path(output),Path(destination)
    if destination.exists():raise ValueError('Use a new comparison output directory')
    _verify(json.loads((output/'source_hashes.json').read_text()))
    sources={str((ROOT/p).resolve()):h for p,h in json.loads((output/'source_hashes.json').read_text()).items()}
    metadata,raw,hubs,metrics,curves=f._load(OLD_RUN,sources)
    objects=auto.canonical_objects();ids=[o['object_id'] for o in objects];names=[o['original_name'] for o in objects]
    extra_metrics=[];extra_curves=[]
    for c,spec in registry().items():
        raw[c]=f.binary_matrix(COLLECTION/'finalized'/spec['filename'],ids);hubs[c]={}
        for seed in RECIPE['seeds']:
            folder=output/'training'/c/f'seed_{seed}'
            done=json.loads((folder/'complete.json').read_text())
            protocol=json.loads((folder/'protocol.json').read_text())
            if not done['complete'] or done['condition']!=c or done['seed']!=seed or protocol['recipe']!=RECIPE:
                raise ValueError('Checkpoint identity/recipe changed')
            for n in ['complete.json','protocol.json']:
                f._capture(folder/n,sources)
            for n,h in done['files'].items():f._capture(folder/n,sources,h)
            state=torch.load(folder/'model.pt',map_location='cpu',weights_only=True)
            hubs[c][seed]=f.verified_hub(folder/'semantic_representations.npz',state,ids,names)
            history=json.loads((folder/'learning_curves.json').read_text())
            if history['epochs']!=list(range(31)):raise ValueError('Incomplete training curve')
            frame=pd.DataFrame(history);frame['condition']=c;frame['seed']=seed
            extra_curves.extend(frame.to_dict('records'))
            extra_metrics.append(dict(condition=c,seed=seed,objects=350,semantic_features=raw[c].shape[1],
                positive_cells=int(raw[c].sum()),density=float(raw[c].mean()),patterns=done['exposure']['valid_patterns'],
                final_bce=done['final_bce'],final_all_output_recall=history['all_output_positive_recall_at_0_5'][-1],
                semantic_positive_recall=done['semantic_positive_recall'],auxiliary_positive_recall=done['auxiliary_positive_recall'],automated_task_labels=True))
    metrics=pd.concat([metrics,pd.DataFrame(extra_metrics)],ignore_index=True)
    curves=pd.concat([curves,pd.DataFrame(extra_curves)],ignore_index=True)
    raw_rdms={c:pdist(x,'cosine') for c,x in raw.items()}
    rdms={c:{s:pdist(x,'cosine') for s,x in seeds.items()} for c,seeds in hubs.items()}
    if not all(np.isfinite(x).all() for x in [*raw_rdms.values(),*[v for seeds in rdms.values() for v in seeds.values()]]):
        raise ValueError('Undefined geometry; no imputation authorized')
    per_seed=f.geometry_scores(rdms,raw_rdms[f.HUMAN]);geometry=f._seed_summary(per_seed,repetitions)
    raw_scores=pd.DataFrame([dict(condition=c,**rank_agreement(x,raw_rdms[f.HUMAN])) for c,x in raw_rdms.items()])
    variants=json.loads((OLD_REPORT/'source_data/mapping_variants.json').read_text())
    trials=f.original_trials(f.SOURCE/'data/leuven_triplets_meanagree.csv')
    rows=[]
    for c,x in raw.items():rows.extend(f.trial_predictions(cosine_matrix(x),trials.to_dict('records'),variants,'raw:'+c,0))
    for c,seeds in hubs.items():
        for seed,x in seeds.items():rows.extend(f.trial_predictions(cosine_matrix(x),trials.to_dict('records'),variants,'hub:'+c,seed))
    predictions=pd.DataFrame(rows);triplets=f.summarize_trials(predictions,repetitions)
    old_predictions=pd.read_csv(OLD_REPORT/'source_data/triplet_item_predictions.csv')
    keys=['group','seed','variant','item']
    a=old_predictions.set_index(keys).sort_index();b=predictions.set_index(keys).loc[a.index]
    if not np.array_equal(a.correct.values,b.correct.values) or not np.array_equal(a.margin.values,b.margin.values):
        # CSV roundtrips permit only floating representation error, not score changes.
        if not np.array_equal(a.correct.values,b.correct.values) or not np.allclose(a.margin.values,b.margin.values,atol=1e-12,rtol=0):
            raise ValueError('Original comparison prediction parity failed')
    pairs=[(c,s['generation']) for c,s in registry().items()]
    pairs += [(c,f.HUMAN) for c in registry()]
    pairs += [(f'v4_source_v3_1_{c}_calibrated',f'v4_source_v3_1_{c}_locked') for c in 'ABC']
    paired=paired_differences(predictions,pairs,repetitions)
    pairwise=[]
    for level,distances in [('raw',raw_rdms),('hub',{c:f.reference_rdm(v) for c,v in rdms.items()})]:
        for a,left in distances.items():
            for b,right in distances.items():pairwise.append(dict(level=level,condition_a=a,condition_b=b,**rank_agreement(left,right)))
    summary=[]
    for c in hubs:
        g=geometry[geometry.condition==c];t=triplets[triplets.condition=='hub:'+c]
        raw_row=raw_scores[raw_scores.condition==c];m=metrics[metrics.condition==c]
        row=dict(condition=c,seeds=len(hubs[c]),semantic_features=raw[c].shape[1] if c in raw else 2541,
            raw_norm_rho=float(raw_row.rho.iloc[0]) if len(raw_row) else None,
            triplet_accuracy_min=float(t.agreement.min()),triplet_accuracy_max=float(t.agreement.max()),
            mean_final_bce=float(m.final_bce.mean()) if len(m) else None)
        for r in g.itertuples():
            for field in ['mean','ci_low','ci_high','seed_sd']:row[r.metric+'_'+field]=getattr(r,field)
        summary.append(row)
    summary=pd.DataFrame(summary)
    relationships=[]
    for variant in range(4):
        accuracy=triplets[triplets.variant==variant].set_index('condition')
        for human in [False,True]:
            joined=summary[summary.condition.isin(raw)].copy()
            if not human:joined=joined[joined.condition!=f.HUMAN]
            joined['accuracy']=[accuracy.loc['hub:'+c,'agreement'] for c in joined.condition]
            for metric in ['raw_norm_rho','human_hub_rho_mean']:
                relationships.append(dict(variant=variant,includes_human=human,conditions=len(joined),metric=metric,
                    pearson=safe_correlation(joined[metric],joined.accuracy),
                    spearman=safe_correlation(joined[metric],joined.accuracy,'spearman')))
    destination.mkdir(parents=True);data=destination/'source_data';data.mkdir()
    for name,frame in dict(condition_summary=summary,geometry_per_seed=per_seed,geometry_summary=geometry,
        raw_geometry=raw_scores,triplet_item_predictions=predictions,triplet_summary=triplets,
        paired_triplet_differences=paired,pairwise_geometry=pd.DataFrame(pairwise),
        training_metrics=metrics,learning_curves=curves,geometry_behavior_relationship=pd.DataFrame(relationships)).items():
        frame.to_csv(data/f'{name}.csv',index=False)
    io.freeze(data/'mapping_variants.json',variants)
    np.savez_compressed(data/'object_rdms.npz',**{**{'raw__'+c:v for c,v in raw_rdms.items()},
        **{f'hub__{c}__seed_{s}':v for c,seeds in rdms.items() for s,v in seeds.items()}})
    _plots(destination,summary,geometry,raw_scores,triplets,pd.DataFrame(pairwise),metrics,curves)
    _report(destination,summary,paired,metrics,pd.DataFrame(relationships))
    f.verify_hashes(sources)
    _verify(json.loads((output/'source_hashes.json').read_text()))
    io.freeze(destination/'figure_manifest.json',dict(complete=True,new_models=24,reused_models=48,
        objects=350,human_trials=234,mapping_variants=4,item_prediction_rows=len(predictions),
        old_prediction_parity=True,old_item_rows=len(old_predictions),bootstrap_draws=repetitions,
        sources=sources,training_protocol=io.sha(output/'protocol.json'),
        no_hidden_coordinate_alignment=True,no_isc_ci=True,no_paid_api_calls=True,
        files={str(p.relative_to(destination)):io.sha(p) for p in destination.rglob('*') if p.is_file()}))
    return summary


def _plots(destination,summary,geometry,raw,triplets,pairwise,metrics,curves):
    from . import luna_stage1_figures as f
    from .report_results import save_figure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    order=list(f.ORDER)+list(registry());cohort=[c for c in order if c in set(raw.condition)]
    labels=dict(f.LABELS,**{c:'V4 '+s['generation'][-1]+' '+s['variant'] for c,s in registry().items()})
    colors={c:plt.get_cmap('tab20')(i) for i,c in enumerate(order)}
    plt.rcParams.update({'font.size':9,'svg.fonttype':'none','pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(17,8),layout='constrained')
    for i,c in enumerate(cohort):axes[0].scatter(raw.set_index('condition').loc[c,'rho'],i,color=colors[c])
    axes[0].set(yticks=range(len(cohort)),yticklabels=[labels[c] for c in cohort],title='Raw features vs human norms',xlabel='RDM Spearman rho')
    axes[0].invert_yaxis()
    for ax,metric,title in zip(axes[1:],['human_hub_rho','released_hub_rho'],['Hub vs corrected human','Hub vs released ISC']):
        for i,c in enumerate(order):
            r=geometry[(geometry.condition==c)&(geometry.metric==metric)].iloc[0]
            ax.plot([r.ci_low,r.ci_high],[i,i],color=colors[c]);ax.scatter(r['mean'],i,color=colors[c],s=24)
        ax.set(yticks=range(len(order)),yticklabels=[labels[c] for c in order],title=title,xlabel='RDM Spearman rho; 95% seed interval');ax.invert_yaxis()
    fig.suptitle('350-object ISC: existing human/Luna baselines and source-pruned V4')
    save_figure(fig,'01_geometry',destination/'figures')
    fig,axes=plt.subplots(1,2,figsize=(16,9),layout='constrained')
    for ax,level,conditions in [(axes[0],'raw',cohort),(axes[1],'hub',order)]:
        for i,c in enumerate(conditions):
            for j in range(4):
                r=triplets[(triplets.condition==level+':'+c)&(triplets.variant==j)].iloc[0];y=i+(j-1.5)*.16
                ax.plot([r.ci_low,r.ci_high],[y,y],color=colors[c],alpha=.5,linewidth=.8)
                ax.scatter(r.agreement,y,color=colors[c],s=20,marker=['o','s','^','D'][j],label=f'Mapping {j}' if i==0 else None)
        ax.set(yticks=range(len(conditions)),yticklabels=[labels[c] for c in conditions],title=level+' human-triplet majority agreement',xlabel='Agreement; 95% item/seed interval')
        ax.invert_yaxis();ax.axvline(.5,color='#999999',linestyle=':',linewidth=.8)
    f.external_legend(axes[1]);fig.suptitle('Original 234 human trials; all frozen mapping variants, no outcome-based selection')
    save_figure(fig,'02_human_triplets',destination/'figures')
    fig,axes=plt.subplots(1,2,figsize=(18,10),layout='constrained')
    for ax,level,conditions in [(axes[0],'raw',cohort),(axes[1],'hub',order)]:
        values=pairwise[pairwise.level==level].pivot(index='condition_a',columns='condition_b',values='rho').loc[conditions,conditions]
        im=ax.imshow(values,vmin=-1,vmax=1,cmap='coolwarm')
        ax.set(xticks=range(len(conditions)),yticks=range(len(conditions)),xticklabels=[labels[c] for c in conditions],yticklabels=[labels[c] for c in conditions],title=level+' between-condition geometry')
        ax.tick_params(axis='x',labelrotation=65,labelsize=7);ax.tick_params(axis='y',labelsize=7)
        for i in range(len(conditions)):
            for j in range(len(conditions)):ax.text(j,i,f'{values.iloc[i,j]:.2f}',ha='center',va='center',fontsize=6,color='white' if abs(values.iloc[i,j])>.6 else 'black')
    fig.colorbar(im,ax=axes,shrink=.55,label='RDM Spearman rho');fig.suptitle('Distances averaged across seeds, never hidden coordinates')
    save_figure(fig,'03_between_models',destination/'figures')
    fig,axes=plt.subplots(1,3,figsize=(18,9),layout='constrained')
    for c in cohort:
        table=curves[curves.condition==c].pivot(index='seed',columns='epochs',values='all_output_positive_recall_at_0_5')
        axes[0].plot(table.columns,table.mean(),label=labels[c],color=colors[c]);axes[0].fill_between(table.columns,table.min(),table.max(),color=colors[c],alpha=.1)
    axes[0].set(title='Native pooled positive recall',xlabel='Epoch',ylabel='Semantic + auxiliary recall',ylim=(0,1))
    f.external_legend(axes[0],fontsize=6)
    for i,c in enumerate(cohort):
        m=metrics[metrics.condition==c]
        axes[1].barh(i,m.semantic_features.iloc[0],color=colors[c]);axes[2].scatter(m.final_bce,np.full(len(m),i),color=colors[c],s=18)
    for ax in axes[1:]:ax.set(yticks=range(len(cohort)),yticklabels=[labels[c] for c in cohort]);ax.invert_yaxis()
    axes[1].set(title='Semantic feature inventories',xlabel='Features');axes[2].set(title='True optimized BCE',xlabel='BCE per output cell',xscale='log')
    fig.suptitle('Same original ISC trainer and schedule; inventory-dependent BCE is not cognitive validity')
    save_figure(fig,'04_training',destination/'figures')


def _report(destination,summary,paired,metrics,relationships):
    from . import luna_stage1_figures as f
    def estimate(row,metric):return f"{row[metric+'_mean']:.3f} [{row[metric+'_ci_low']:.3f}, {row[metric+'_ci_high']:.3f}]"
    lines=['# Source-Only V4: Full-Domain ISC Training and Comparisons','',
        'Six new conditions (A/B/C, locked/calibrated), four seeds each. Reuses the full 350-object corrected human baseline, six earlier Luna V3/V3.1 conditions, ten released ISC models and ten literal-human retrains. This is ISC semantic pretraining, NOT ISC-CI or full cross-product V4 completion.','',
        '| Condition | Features | Raw norm rho | Human-hub rho (95% seed interval) | Released-hub rho (95% seed interval) | Human triplet agreement |',
        '| --- | ---: | ---: | --- | --- | --- |']
    for r in summary.to_dict('records'):
        raw='not assigned' if pd.isna(r['raw_norm_rho']) else f"{r['raw_norm_rho']:.3f}"
        lines.append(f"| {r['condition']} | {r['semantic_features']} | {raw} | {estimate(r,'human_hub_rho')} | {estimate(r,'released_hub_rho')} | {r['triplet_accuracy_min']:.1%}-{r['triplet_accuracy_max']:.1%} |")
    lines += ['', '## Methods and Scope','',
        'Original hash-pinned ISCModel.train, initialization, optimizer and schedule are unedited: 350 objects, 36 task cues, hub64/task16/dependent128, biases, Adam .05, 30 epochs, batch64, CPU. The existing approved full-feature correction and positive object-task adapter are reused; all 355 original auxiliary outputs and 1,050 auxiliary patterns are preserved. Four seeds per new condition, no feature subsampling or new labels.','',
        'Locked >0 and the previously calibrated >=1 threshold are both frozen. Neither was selected/refitted using these outcomes. Full feature inventories are retained, including zero-positive columns; no hidden >3-object rule is introduced. Existing automated 33-class task labels and 62 provisional judgment flags are retained, not portrayed as human verified.','',
        'Raw norms, learned hub and original human-triplet performance are distinct evaluation levels. Original 234 trials, scoring, tie-to-option-2 convention and all four pre-existing mapping variants are unchanged. Ranges in the table span mapping variants, not uncertainty across seeds. Item/seed intervals and paired differences are exported separately. No in-sample human rating mapping is fitted.','',
        'Geometry intervals resample seeds over the fixed 350-object inventory. Human/released self-reference excludes own seed. RDMs, never unaligned hidden coordinates, are averaged. Item intervals reuse the existing crossed item/seed bootstrap and do not fully model dependence among triplets sharing objects.','',
        'Paired V4-minus-parent, V4-minus-human and calibrated-minus-locked comparisons retain identical seed/item indices. They are exploratory, multiple unadjusted comparisons, not a formal equivalence/noninferiority claim. Old item-prediction parity is verified to absolute tolerance 1e-12 with exact choice agreement.','',
        'A zero outside generated source membership is unjudged, not verified absence. This collection prunes source assignments; it cannot discover applicability at non-source objects. Automatic task labels are reconstructed, not the historical human name-to-task dictionary. Inventory size, sparsity, task exposure, output-loss proportions and update counts still differ despite identical trainer settings. Low BCE across different output inventories is not proof of equivalent convergence.','',
        'The current human baseline uses the full original 350 x 2541 environment, original task IDs and auxiliary targets, with the approved terminal-ID-drop correction. Released/literal references retain their historical parsing convention. Original paper name mappings/noisy-control provenance remain incomplete; four mapping reconstructions are shown, not an exact claim to recover archived published item predictions. Full-domain V2 remains unavailable; older reduced 293-object V2/V4 models are not mixed into this matched Stage 1 comparison.','',
        '## Interpretation','']
    for c,spec in registry().items():
        rows=paired[(paired.condition==c)&(paired.reference==spec['generation'])]
        low,high=rows['mean'].min()*100,rows['mean'].max()*100
        lines.append(f"- {c} versus its unjudged parent: majority agreement difference {low:+.2f} to {high:+.2f} percentage points across mappings; all paired intervals in source_data/paired_triplet_differences.csv.")
    lines += ['',
        'These are descriptive outcomes, not permission to revise features, thresholds, task labels or training settings against human judgments. No further tuning, paid collection or ISC-CI model training is automatically launched.','',
        'Geometry-behavior correlations are exported with and without the human condition for every mapping. Conditions share feature inventories and judgments, so they are not independent samples; these exploratory correlations do not identify a causal mechanism. Raw feature, learned-hub and behavioral rankings need not agree.','',
        '## Files','',
        'Four figures (geometry, human triplets, between-model RDMs, training diagnostics), each PNG/PDF/SVG. source_data contains complete item predictions, condition summaries, paired intervals, fit/curves, mapping variants and per-seed RDMs. figure_manifest.json binds every protected input/checkpoint and report output. Training checkpoints and per-seed completion manifests remain in the separate versioned training directory.','',
        'This report does not run new control-learning Experiments 2/3 or downstream ISC-CI simulations; those are not the matched semantic-pretraining comparison and retain the original documented paper/release gaps. No results from such tasks are implied.']
    (destination/'RESULTS.md').write_text('\n'.join(lines)+'\n')


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['prepare','train','compare','all'],default='all')
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--report',type=Path,default=REPORT)
    parser.add_argument('--plot-dependency-dir',type=Path)
    args=parser.parse_args()
    try:
        if args.stage=='prepare':print(json.dumps(prepare(args.output),indent=2));return
        if args.stage in ['train','all']:train(args.output)
        if args.stage in ['compare','all']:
            if args.plot_dependency_dir:sys.path.insert(0,str(args.plot_dependency_dir))
            io.atomic_json(args.output/'status.json',dict(stage='comparing',complete=False))
            compare(args.output,args.report)
            io.atomic_json(args.output/'status.json',dict(stage='complete',complete=True,models=24,report=str(args.report)))
        print(json.dumps(dict(complete=True,stage=args.stage)),flush=True)
    except Exception as exc:
        io.atomic_json(args.output/'error.json',dict(error_class=type(exc).__name__,error=str(exc)))
        print(json.dumps(dict(error_class=type(exc).__name__,error=str(exc))),flush=True)
        raise


if __name__=='__main__':main()
