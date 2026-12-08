"""Original ISC/ISC-CI evaluations and cached historical comparisons for V6."""
from contextlib import chdir
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import multiprocessing
from pathlib import Path
import resource
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
import torch

from . import v6_training as study


def historical_label(condition,minimum):
    return condition if condition in ['released','original_reconstructed'] else f'historical_{condition}_min{minimum}'


def primary_pairs():
    pairs=[]
    for minimum in [4,1]:
        v=f'v6_k10_min{minimum}'
        pairs.extend([(v,f'v5_nli_min{minimum}'),(v,f'v6_k10_random_min{minimum}')])
        for c in study.config()['conditions']:
            for reference in ['human','v3_B','v3_1_B','v4_source_v3_1_B_locked']:
                pairs.append((f'{c}_min{minimum}',historical_label(reference,minimum)))
            pairs.extend([(f'{c}_min{minimum}','released'),(f'{c}_min{minimum}','original_reconstructed')])
    pairs += [(f'{c}_min1',f'{c}_min4') for c in study.config()['conditions']]
    return list(dict.fromkeys(pairs))


def _matplotlib():
    sys.path.append(str(study.ROOT/'artifacts/isc_cleanroom_20261122_v1/venv/lib/python3.11/site-packages'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def _done(directory):
    path=directory/'manifest.json'
    if path.exists():
        record=json.loads(path.read_text());study.verify({**record.get('sources',{}),**record['files']});return True
    directory.mkdir(parents=True,exist_ok=True);return False


def _finish(directory,sources=()):
    study.io.freeze(directory/'manifest.json',dict(complete=True,no_paid_calls=True,
        sources={str(p):study.io.sha(p) for p in sources},
        files={str(p):study.io.sha(p) for p in directory.rglob('*') if p.is_file() and p!=directory/'manifest.json'}))


def profile_stage1():
    from .luna_epoch_extension import diagnostics
    out,_=study.locations();path=out/'profiles/stage1.json'
    if path.exists():return
    labels=pd.read_csv(out/'task_labels/canonical_tasks.csv');matrix=pd.read_csv(out/'data/v6_k10.csv',index_col=0)
    data=study.native.dataset(matrix,dict(zip(labels.feature_id,map(int,labels.task_id))),study.auto.canonical_objects())
    x=data.inputs(np.arange(len(data)));y=data.targets(np.arange(len(data)))
    models=study.native.original_models();torch.set_num_threads(1);torch.manual_seed(0);np.random.seed(0)
    model=models.ISCModel(num_output=y.shape[1],device='cpu');model.metrics=[]
    start=time.perf_counter();model.train(x,y,epochs=1,batch_size=64);diagnostics(model,x,y,12715)
    seconds=time.perf_counter()-start
    study.io.freeze(path,dict(seconds_per_epoch_with_diagnostics=seconds,projected12_models_seconds=seconds*40*12,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),
        objects=350,semantic_features=12715,outputs=y.shape[1],positive_object_task_pairs=len(data),
        training_parity_gate='Exact native prefix verified in test_v6_training_parity.py',profile_weights_discarded=True))


def profile_stage2():
    from .capacity_exposure import fit
    from .transfer_embeddings import frozen_embedding
    out,_=study.locations();path=out/'profiles/stage2.json'
    if path.exists():return
    matrix=pd.read_csv(out/'contexts/v6_k10_min1.csv',index_col=0)
    indices=pd.read_csv(out/'release_projection.csv').original_index.to_numpy(int)
    hub=np.load(out/'stage1/v6_k10/seed_0/semantic_representations.npz')['hub'][indices].copy()
    embedding=frozen_embedding(hub,list(matrix.index),list(matrix.index));torch.set_num_threads(1)
    start=time.perf_counter();fit(matrix,embedding,0,128,2);seconds=(time.perf_counter()-start)/2
    study.io.freeze(path,dict(seconds_per_epoch=seconds,projected24_models_seconds=seconds*400*24,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),
        contexts=matrix.shape[1],hidden_width=128,profile_weights_discarded=True,native_prefix_gate=True))


def evaluate_stage1():
    from . import luna_epoch_extension as old
    from . import luna_stage1_figures as figures
    from summarize_isc_training import hub as checkpoint_hub
    from isc_cleanroom_independent_scoring import cosine_matrix
    from v5_consolidation_comparison import human_reference
    out,base=study.locations();report=base/'stage1'
    if _done(report):return
    trials=figures.original_trials(study.SOURCE/'data/leuven_triplets_meanagree.csv').to_dict('records')
    variants=json.loads((old.v4.OLD_REPORT/'source_data/mapping_variants.json').read_text())
    rows=[];rdms={};sources=[];curves=[]
    for condition in study.config()['conditions']:
        rdms[condition]={}
        for seed in range(4):
            folder=out/'stage1'/condition/f'seed_{seed}';study.verify(json.loads((folder/'complete.json').read_text())['files'])
            state=torch.load(folder/'model.pt',map_location='cpu',weights_only=True);hub=checkpoint_hub(state)
            rdms[condition][seed]=pdist(hub,'cosine')
            rows.extend(figures.trial_predictions(cosine_matrix(hub),trials,variants,'hub:'+condition,seed))
            curve=pd.read_csv(folder/'learning_curves.csv');curve['condition']=condition;curve['seed']=seed;curves.append(curve)
            sources.append(folder/'model.pt')
    for condition in old.registry():
        rdms[condition]={}
        for seed in range(4):
            folder=old.OUTPUT/'training'/condition/f'seed_{seed}'/'epoch_040'
            marker=json.loads((folder/'complete.json').read_text())
            study.verify({str(folder/n):h for n,h in marker['files'].items()})
            rows.extend(pd.read_csv(folder/'triplet_predictions.csv.gz').to_dict('records'))
            rdms[condition][seed]=pdist(checkpoint_hub(torch.load(folder/'model.pt',map_location='cpu',weights_only=True)),'cosine')
            sources += [folder/'model.pt',folder/'triplet_predictions.csv.gz']
    previous=pd.read_csv(old.v4.REPORT/'source_data/triplet_item_predictions.csv')
    released=previous[previous.group.eq('hub:'+figures.RELEASED)]
    if released.empty:raise ValueError('Released original human triplet reference missing')
    rows.extend(released.to_dict('records'));rdms[figures.RELEASED]={}
    for seed in sorted(released.seed.unique()):
        path=study.SOURCE/f'models/csc_model_{seed}.torch';rdms[figures.RELEASED][int(seed)]=pdist(checkpoint_hub(torch.load(path,map_location='cpu',weights_only=True)),'cosine');sources.append(path)
    predictions=pd.DataFrame(rows)
    if predictions.duplicated(['group','seed','variant','item']).any():raise ValueError('Repeated original ISC trials')
    predictions.to_csv(report/'triplet_item_predictions.csv.gz',index=False)
    summary=figures.summarize_trials(predictions,study.config()['bootstrap_repetitions']);summary.to_csv(report/'triplet_summary.csv',index=False)
    metadata=pd.read_csv(study.io.ASSETS/'objects_template.csv');human=human_reference(metadata.object_id.tolist(),metadata)
    geometry=figures.geometry_scores(rdms,human);geometry.to_csv(report/'geometry_per_seed.csv',index=False)
    pd.concat(curves).to_csv(report/'learning_curves.csv',index=False)
    pairs=[('v6_k10','v5_nli'),('v6_k10','v6_k10_random')]+[(c,figures.HUMAN) for c in study.config()['conditions']]
    old.v4.paired_differences(predictions,pairs,study.config()['bootstrap_repetitions']).to_csv(report/'paired_triplet_contrasts.csv',index=False)
    np.savez_compressed(report/'object_rdms.npz',**{f'{c}__seed{s}':v for c,seeds in rdms.items() for s,v in seeds.items()})
    plt=_matplotlib();fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    for c,part in pd.concat(curves).groupby('condition'):
        mean=part.groupby('epoch').mean(numeric_only=True)
        axes[0].plot(mean.index,mean.semantic_positive_recall,label=c)
        axes[1].plot(mean.index,mean.auxiliary_positive_recall,label=c)
    for ax,title in zip(axes,['Semantic recall','Auxiliary recall']):ax.set(xlabel='ISC epoch',ylabel='Positive recall',title=title);ax.legend()
    for ext in ['png','pdf']:fig.savefig(report/f'learning_curves.{ext}',dpi=180)
    plt.close(fig)
    _finish(report,sources)


def controls():
    from . import luna_control_learning as original
    from . import luna_epoch_extension as old
    out,base=study.locations();output=out/'controls';report=base/'controls'
    if (report/'manifest.json').exists():return
    paths={c:{s:out/'stage1'/c/f'seed_{s}'/'model.pt' for s in range(4)} for c in study.config()['conditions']}
    paths['human40']={s:old.OUTPUT/'training'/old.HUMAN/f'seed_{s}'/'epoch_040/model.pt' for s in range(4)}
    paths['released']={s:study.SOURCE/f'models/csc_model_{s}.torch' for s in range(4)}
    all_sources={str(p):study.io.sha(p) for group in paths.values() for p in group.values()}
    output.mkdir(parents=True,exist_ok=True);study.io.freeze(output/'source_hashes.json',all_sources)
    study.io.freeze(output/'protocol.json',dict(conditions=list(paths),seeds=list(range(4)),fits=60,
        original_control_implementation=True,all_network_updates_literal_release=True,
        criterion=.18,safety_cap=200,no_human_setting_selection=True))
    models=study.native.original_models();data=sys.modules['data'];analysis=sys.modules['analysis'];torch.set_num_threads(1)
    with study.io.lock(output/'training'),chdir(study.SOURCE):
        indices=[data.get_item_indices_by_category_and_size(c,s) for c in [['bird','fish','mammal','reptile'],['instrument']] for s in ['small','large']]
        for c,checkpoints in paths.items():
            for seed,path in checkpoints.items():
                model,state=original._load(models,path);folder=output/'experiments'/c/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
                if not (folder/'geometry.json').exists():
                    np.random.seed(20261206+seed);study.io.freeze(folder/'geometry.json',original._size_geometry(model,analysis,indices,10000))
                for kind in ['behavior','blocked','interleaved']:
                    marker=folder/kind/'complete.json'
                    if marker.exists():study.verify({str(marker.parent/n):h for n,h in json.loads(marker.read_text())['files'].items()})
                    else:original._run_one(models,data,analysis,model,state,kind,folder/kind,seed)
    with patch.object(original,'registry',lambda:paths):original.compare(output,report)
    # Historical30/70 controls are descriptive comparisons, never mislabeled epoch40.
    historical=[]
    for label,path in [('historical30',original.REPORT/'summary.csv'),('historical70',old.REPORT/'controls_70/summary.csv')]:
        if path.exists():
            f=pd.read_csv(path);f['training_epoch_reference']=label;historical.append(f)
    if historical:pd.concat(historical).to_csv(base/'historical_control_comparisons.csv',index=False)


def _historical_predictions():
    frames=[];summaries=[];sources=[]
    for minimum,report in [(4,study.PARENT_REPORT),(1,study.RARE_REPORT)]:
        path=report/'all_behavior_items.csv.gz';summary_path=report/'statistics/summary.csv'
        manifest=json.loads((report/'manifest.json').read_text())
        for p in [path,summary_path,report/'evaluation_probes.npz']:
            if manifest['files'].get(str(p))!=study.io.sha(p):raise ValueError('Historical prediction/statistics provenance mismatch')
        f=pd.read_csv(path,low_memory=False);s=pd.read_csv(summary_path)
        if minimum==1:
            f=f[~f.condition.isin(['released','original_reconstructed'])];s=s[~s.condition.isin(['released','original_reconstructed'])]
        f['condition']=f.condition.map(lambda c:historical_label(c,minimum));s['condition']=s.condition.map(lambda c:historical_label(c,minimum))
        frames.append(f);summaries.append(s);sources += [path,summary_path,report/'evaluation_probes.npz']
    return pd.concat(frames,ignore_index=True),pd.concat(summaries,ignore_index=True),sources


def evaluate_stage2(workers=2):
    from run_human_behavior_validation import run_predictions,simple_metrics
    from iscci_validation.behavior import load_tasks,reliability_tables
    from iscci_validation.behavior_fidelity import item_fidelity
    from iscci_validation.evaluation import evaluate_model,compare_evaluations
    from iscci_validation.training import load_trained_model
    from .human_evaluation import _statistics_table,contrast_job,behavior_coverage
    from .capacity_exposure import feature_probe_plan,feature_predictions,summarize_features
    from summarize_full_domain40 import phenomena_by_model
    out,base=study.locations();report=base/'stage2'
    if _done(report):return
    torch.set_num_threads(1);cfg=study.config()
    settings=json.loads((study.ROOT/'configs/v4_human_behavior_validation.json').read_text());tasks=load_tasks(study.UPSTREAM/'data')
    historical,old_summary,sources=_historical_predictions()
    probes=dict(np.load(study.PARENT_REPORT/'evaluation_probes.npz'))
    other=dict(np.load(study.RARE_REPORT/'evaluation_probes.npz'))
    if probes.keys()!=other.keys() or any(not np.array_equal(v,other[k]) for k,v in probes.items()):raise ValueError('Historical probes differ across prevalence variants')
    np.savez_compressed(report/'evaluation_probes.npz',**probes)
    rows=[];checks=[];geometry=[];feature_rows=[];representations={}
    for c in cfg['conditions']:
        for minimum in [4,1]:
            label=f'{c}_min{minimum}';matrix=pd.read_csv(out/'contexts'/f'{label}.csv',index_col=0).astype(np.int8)
            plan=feature_probe_plan(matrix,20261207)
            for seed in cfg['seeds']:
                folder=out/'stage2'/label/f'seed_{seed}';study.verify(json.loads((folder/'complete.json').read_text())['files'])
                checkpoint=folder/'checkpoint.pt';model,_=load_trained_model(checkpoint)
                expected=torch.cat([torch.from_numpy(np.load(folder/'frozen_embeddings.npy')),torch.zeros(1,64)])
                if not torch.equal(model.input_to_independent.weight,expected):raise ValueError('Frozen semantic table drift')
                check=item_fidelity(model,tasks,list(matrix.index),study.UPSTREAM,1e-5)
                if not check.passed.all():raise ValueError('Original behavioral scorer parity failed')
                check['condition']=label;check['seed']=seed;checks.append(check)
                rows.append(run_predictions(model,label,seed,tasks,list(matrix.index),settings,report/'behavior',checkpoint))
                cache=report/'representations'/f'{label}_seed{seed}.npz';cache.parent.mkdir(exist_ok=True)
                if cache.exists():ev=dict(np.load(cache))
                else:ev=evaluate_model(model,probes);np.savez_compressed(cache,**ev)
                representations[label,seed]=ev
                feature_path=report/'membership'/f'{label}_seed{seed}.csv.gz';feature_path.parent.mkdir(exist_ok=True)
                if feature_path.exists():feature=pd.read_csv(feature_path)
                else:feature=feature_predictions(model,matrix,plan);feature.to_csv(feature_path,index=False)
                summary=summarize_features(feature);summary['condition']=label;summary['seed']=seed;feature_rows.append(summary)
                sources += [checkpoint,folder/'frozen_embeddings.npy',out/'contexts'/f'{label}.csv']
                print(json.dumps(dict(stage='ci_evaluated',condition=label,seed=seed)),flush=True)
    new=pd.concat(rows,ignore_index=True);predictions=pd.concat([historical,new],ignore_index=True)
    if predictions.duplicated(['condition','seed','task','item_id']).any():raise ValueError('Repeated original human item predictions')
    predictions.to_csv(report/'all_behavior_items.csv.gz',index=False)
    pd.concat(checks).to_csv(report/'original_scorer_parity.csv',index=False)
    pd.DataFrame(behavior_coverage(new,tasks)).to_csv(report/'human_dataset_coverage.csv',index=False)
    pd.concat(feature_rows).to_csv(report/'membership_by_prevalence.csv',index=False)
    _statistics_table(new[new.task.ne('phenomena')],report/'statistics_new',workers,cfg['bootstrap_repetitions'],cfg['analysis_seed'],[])
    summary=pd.concat([old_summary,pd.read_csv(report/'statistics_new/summary.csv')],ignore_index=True)
    (report/'statistics').mkdir(exist_ok=True);summary.to_csv(report/'statistics/summary.csv',index=False)
    simple_metrics(predictions[predictions.task.ne('phenomena')]).to_csv(report/'statistics/per_seed_statistics.csv',index=False)
    pairs=primary_pairs();contrast_dir=report/'statistics/paired';contrast_dir.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures={}
        for pair in pairs:
            path=contrast_dir/(study.io.digest(list(pair))+'.csv')
            if path.exists():continue
            selected=predictions[predictions.condition.isin(pair)&predictions.task.ne('phenomena')]
            if selected.condition.nunique()!=2:raise ValueError('Missing central comparison: '+str(pair))
            futures[pool.submit(contrast_job,selected,pair,cfg['bootstrap_repetitions'],cfg['analysis_seed'])]=path
        for future in as_completed(futures):future.result().to_csv(futures[future],index=False)
    pd.concat([pd.read_csv(p) for p in contrast_dir.glob('*.csv')]).to_csv(report/'statistics/paired_contrasts.csv',index=False)
    known=set(json.loads((study.PARENT/'model_registry.json').read_text())['verified_names'])
    columns=[c for c in new if any(token in c for token in ['Premise','Conclusion','Distractor']) and c not in ['Conclusion 1 Chosen','Conclusion 2 Chosen']]
    verified=new[new[columns].apply(lambda s:s.isna()|s.isin(known)).all(axis=1)].copy()
    verified.to_csv(report/'verified_object_items.csv.gz',index=False)
    verified_pairs=[('v6_k10_min4','v5_nli_min4'),('v6_k10_min4','v6_k10_random_min4'),('v6_k10_min1','v5_nli_min1'),('v6_k10_min1','v6_k10_random_min1')]
    _statistics_table(verified[verified.task.ne('phenomena')],report/'verified_object_statistics',workers,cfg['bootstrap_repetitions'],cfg['analysis_seed'],verified_pairs)
    phenomena_by_model(predictions[predictions.task.eq('phenomena')]).to_csv(report/'qualitative_phenomena.csv',index=False)
    a,b=reliability_tables(tasks,100,cfg['analysis_seed']);a.to_csv(report/'human_reliability.csv',index=False);b.to_csv(report/'human_participant_agreement.csv',index=False)
    # Compare predictions and RDMs, never individual hidden-unit coordinates.
    for (label,seed),ev in representations.items():
        minimum=int(label.rsplit('min',1)[1]);refs=[('released',study.PARENT_REPORT),('original_reconstructed',study.PARENT_REPORT),('human',study.PARENT_REPORT if minimum==4 else study.RARE_REPORT)]
        for ref,origin in refs:
            path=origin/'model_outputs'/f'{ref}_seed{seed}.npz'
            geometry.append(dict(condition=label,seed=seed,reference=historical_label(ref,minimum),**compare_evaluations(ev,dict(np.load(path)))))
        for ref in cfg['conditions']:
            other=f'{ref}_min{minimum}'
            if other!=label:geometry.append(dict(condition=label,seed=seed,reference=other,**compare_evaluations(ev,representations[other,seed])))
    pd.DataFrame(geometry).to_csv(report/'representation_comparisons.csv',index=False)
    _finish(report,sources)
    study.verify(json.loads((out/'source_hashes.json').read_text()))


def final_report():
    out,report=study.locations()
    if (report/'manifest.json').exists():study.verify(json.loads((report/'manifest.json').read_text())['files']);return
    summaries=pd.read_csv(report/'stage2/statistics/summary.csv')
    feature=pd.read_csv(report/'feature_geometry.csv');task_audit=json.loads((out/'task_labels/audit.json').read_text())
    plt=_matplotlib()
    order=[f'{c}_min{m}' for m in [4,1] for c in study.config()['conditions']]
    historical=summaries[~summaries.condition.isin(order)].condition.drop_duplicates().tolist()
    order+=historical
    fig,axes=plt.subplots(2,3,figsize=(19,14),layout='constrained')
    for ax,task in zip(axes.flat,['induction','similarity','asymmetry','context','thematic','nonmonotonicity']):
        metric='pearson_r' if task in ['induction','similarity'] else 'directional_agreement'
        frame=summaries[(summaries.task==task)&(summaries.metric==metric)]
        for dataset,part in frame.groupby('dataset'):
            v=part.set_index('condition').reindex(order);ax.scatter(v['mean'],np.arange(len(order)),s=12,label=dataset)
        ax.set(yticks=np.arange(len(order)),yticklabels=order,title=task,xlabel=metric);ax.invert_yaxis();ax.tick_params(axis='y',labelsize=6);ax.legend(fontsize=6)
    for ext in ['png','pdf']:fig.savefig(report/f'all_human_tasks.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(14,7),layout='constrained')
    for ax,task in zip(axes,['thematic','nonmonotonicity']):
        f=summaries[(summaries.task==task)&(summaries.metric=='model_argument2_rate')].set_index('condition').reindex(order)
        ax.errorbar(f['mean'],np.arange(len(order)),xerr=[f['mean']-f.ci_low,f.ci_high-f['mean']],fmt='o',capsize=2)
        ax.set(yticks=np.arange(len(order)),yticklabels=order,title=task,xlabel='Argument2 preference,NOT human directional accuracy');ax.tick_params(axis='y',labelsize=6);ax.invert_yaxis()
    for ext in ['png','pdf']:fig.savefig(report/f'argument_preferences.{ext}',dpi=180)
    plt.close(fig)
    lines=['# V6 Full ISC40 -> ISC-CI400 Results','',
        'Twelve new ISC models and24 matched ISC-CI models;four paired seeds. Original350-object semantic training,33 semantic+3 auxiliary tasks,355 original auxiliary outputs. Stage2 uses frozen64D sigmoid hubs,original293-row projection,128D hidden layers,400 epochs,original zero padding and scoring. No paid calls.',
        'Two context variants:at least4 positive object rows,or all nonempty features with the existing capped-support sampler. Native-loop exact prefix tests and original scorer parity are required. No architecture,threshold,duration or prompt selection against human behavior.',
        'All canonical tasks reuse prior exact-description automated labels. Alias conflicts,uncertain and out-of-taxonomy flags are preserved. These are not human-verified classifications.','',json.dumps(task_audit,indent=2),
        '', '## Feature Targets and Random Control','',
        'Original assigned V5 positives plus explicit V6 positive judgments define binary presence. Verified negative,uncertain,missing and unjudged states remain distinct in provenance but all contribute zero to the unchanged full-vector BCE target. Zero does not mean verified negative ground truth. Random additions are synthetic null targets,not new applicability judgments.',
        'The random control preserves350-domain row/column margins exactly and293-projected margins by restricting swaps to equal-projection-multiplicity rows. The K10 structural zeros,finite mixing trace and original-edge overlap are reported. One frozen random matrix is trained with four seeds;between-random-matrix uncertainty is not estimated.',
        '', '## Raw Feature Geometry','',feature.to_csv(index=False),
        '', '## All Human Tasks','',
        'stage2/statistics/summary.csv contains aggregate and individual original human dataset statistics and paired item/seed95% intervals;paired_contrasts.csv contains completion-vs-V5,completion-vs-random,cutoff and historical reference comparisons. Original scorer measures and auxiliary correlations/CV errors remain separate. Verified266-object sensitivity is exported independently. Six human task families/18 dataset combinations are separate from qualitative simulation phenomena.',
        'stage1/ contains original234 similarity triplets under all frozen stimulus mappings,learning curves and seed-level semantic geometry. controls/ reproduces original ISC control adaptation and human comparisons,including literal all-network updates and partial bias transfer;the original200-epoch safety cap is retained and nonconverged fits are flagged. RoundThings uses a different human object inventory;no invented cross-inventory matches. Historical30/70 control results are labeled rather than misrepresented as epoch40.',
        '', '## Interpretation Policy','',
        'Answer the primary questions using paired learned representations and external human behavior,not the rawRDM improvement alone. Random controls retain neighbor-retrieval structure and matched degrees;their geometry may remain high. Fixed episode budgets dilute per-feature exposure and change effective one/two-shot mix when prevalence changes. These are reported design effects,not grounds to change settings after seeing outcomes.',
        'No hidden-unit coordinates are aligned or averaged across independently initialized networks. Comparisons use object/context RDMs and item-level predictions. The inherited40-epoch choice was investigator-selected after earlier curves and remains exploratory,not preregistered confirmation.',
        '', '## Reproduction','',
        'Run python ISC-CI_LLM_validation/run_v6_training.py --stage preflight,then --stage prepare,then --stage all --workers2 (use --workers 2 as separate arguments). Long jobs may use --stage background. Outputs,checkpoints,optimizer/RNG resumes,matrices,labels,randomization and raw predictions are preserved under the versioned run. No original experiment is overwritten.']
    (report/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    study.verify(json.loads((out/'source_hashes.json').read_text()))
    _finish(report,[out/'protocol.json',out/'source_hashes.json'])
