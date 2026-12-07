"""Current full-domain ISC40 -> matched ISC-CI workflow; historical runs stay frozen."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from leuven_expansion import stage1_collection as io
from . import luna_epoch_extension as extension
from . import luna_stage1_figures as stage1
from .transfer_embeddings import train_context,load_context,frozen_embedding,SETTINGS

ROOT=extension.v4.VALIDATION
CONFIG=ROOT/'configs/full_domain40.json'
UPSTREAM=ROOT/'upstream/IntegratedSemanticsControlContextInference'
STUDY=ROOT/'artifacts/semantic_retraining_human_behavior_20261103'
RETENTION_NOTE=ROOT.parent/'docs/iscci_semantic_retraining/ISC_CI_FEATURE_RETENTION_NOTE.md'


def config():
    cfg=json.loads(CONFIG.read_text())
    if cfg['stage1_epochs']!=40 or cfg['context_pairing']!='matched_only':
        raise ValueError('Current production profile requires 40 epochs and matched pairs only')
    return cfg


def locations():
    cfg=config()
    return ROOT/cfg['output_directory'],ROOT/cfg['report_directory']


def conditions():
    return {('human' if c==extension.HUMAN else c):dict(stage1_condition=c,**spec)
            for c,spec in extension.registry().items()}


def jobs():
    return [(c,c,s) for c in conditions() for s in config()['seeds']]


def check_pair(a,b,seed):
    if (a,b,seed) not in jobs():raise ValueError('Only matched source/source pairs and seeds0-3 are authorized')


def fit_stage1(x,y,seed):
    from isc_training import fit
    return fit(x,y,seed,epochs=config()['stage1_epochs'])


def release_indices(released,original,tolerance=1e-6):
    difference=np.max(np.abs(released[:,None,:]-original[None,:,:]),axis=2)
    if not ((difference<=tolerance).sum(1)==1).all():
        raise ValueError('Every released embedding must identify exactly one source row; no guessed nearest match')
    indices=difference.argmin(1)
    return indices,difference[np.arange(len(released)),indices]


def context_matrix(source,indices,names):
    if len(indices)!=len(names) or len(set(names))!=len(names) or not np.isin(source.values,[0,1]).all():
        raise ValueError('Unique original target names and binary source matrix required')
    result=source.iloc[indices].copy();result.index=list(names)
    result=result.loc[:,result.sum(0).gt(3)].astype(np.int8)
    if result.empty:raise ValueError('No contexts satisfy the original >3-object rule')
    return result


def _verify(sources):
    for name,h in sources.items():
        if io.sha(Path(name))!=h:raise ValueError('Protected input changed: '+name)


def _human():
    from iscci_validation.dataio import load_human_matrix
    return load_human_matrix(UPSTREAM/'data/leuven_dataset/leuven_combined_features_consolidated.csv')[1]


def stage1_directory(output,spec,seed,objects):
    source=ROOT/config()['stage1_checkpoint_source']/'training'/spec['stage1_condition']/f'seed_{seed}'/'epoch_040'
    if (source/'complete.json').exists():return source
    # Future runs also have an actual native 40-epoch training path, not a
    # dependency on rerunning the historical 70-epoch sensitivity analysis.
    directory=output/'stage1'/spec['stage1_condition']/f'seed_{seed}'
    if (directory/'complete.json').exists():return directory
    labels=pd.read_csv(extension.v4.OLD_RUN/'finalized/classify/task_labels.csv')
    assignments={r.feature_id:int(r.task_id) for r in labels.itertuples()}
    dataset=extension._dataset(spec['stage1_condition'],spec,assignments,objects)
    x=dataset.inputs(np.arange(len(dataset)));y=dataset.targets(np.arange(len(dataset)))
    model=fit_stage1(x,y,seed)
    with torch.no_grad():values=model.get_context_independent_reps()
    directory.mkdir(parents=True,exist_ok=True)
    torch.save(model.state_dict(),directory/'model.pt')
    np.savez_compressed(directory/'semantic_representations.npz',hub=values,
        object_ids=[o['object_id'] for o in objects],original_names=[o['original_name'] for o in objects])
    io.freeze(directory/'learning_curves.json',extension.native.native_learning_curves(model))
    io.freeze(directory/'complete.json',dict(epoch=40,condition=spec['stage1_condition'],seed=seed,
        files={n:io.sha(directory/n) for n in ['model.pt','semantic_representations.npz','learning_curves.json']}))
    return directory


def prepare():
    from .human_registry import authoritative_embedding
    from .human_study import require_baseline
    from summarize_isc_training import hub
    output,_=locations()
    if (output/'protocol.json').exists():
        _verify(json.loads((output/'source_hashes.json').read_text()))
        return json.loads((output/'model_registry.json').read_text())
    require_baseline(STUDY)
    human=_human();names=list(human.index)
    released,evidence=authoritative_embedding()
    original_path=stage1.SOURCE/'models/csc_model_0.torch'
    original=hub(torch.load(original_path,map_location='cpu',weights_only=True))
    indices,errors=release_indices(released,original)
    if len(names)!=293 or len(set(indices))!=280:raise ValueError('Original release projection changed')
    crosswalk_path=STUDY/'direct/object_crosswalk.csv'
    crosswalk=pd.read_csv(crosswalk_path);verified=crosswalk[crosswalk.matched]
    if len(verified)!=266 or not np.array_equal(indices[verified.current_index.astype(int)],verified.original_index.astype(int)):
        raise ValueError('Release projection disagrees with independently verified crosswalk')
    metadata=pd.read_csv(stage1.SOURCE/'data/leuven_size.csv')
    objects=extension.auto.canonical_objects();ids=[o['object_id'] for o in objects];original_names=[o['original_name'] for o in objects]
    output.mkdir(parents=True,exist_ok=True)
    mapping=pd.DataFrame(dict(current_object=names,original_index=indices,original_object=metadata.iloc[indices].name.values,
        maximum_coordinate_error=errors,independently_verified=[i in set(verified.current_index) for i in range(293)]))
    mapping.to_csv(output/'release_projection.csv',index=False)
    paths=[CONFIG,Path(__file__),RETENTION_NOTE,ROOT/'run_semantic_retraining.py',original_path,crosswalk_path,
        ROOT/'configs/v4_human_behavior_validation.json',STUDY/'original_baseline/fidelity_gate.json',
        UPSTREAM/'data/leuven_dataset/leuven_combined_features_consolidated.csv',
        ROOT/'semantic_retraining/transfer_embeddings.py',ROOT/'iscci_validation/training.py',
        extension.v4.OLD_RUN/'finalized/classify/task_labels.csv',
        ROOT/'iscci_validation/modeling.py',ROOT/'iscci_validation/dataio.py',
        ROOT/'run_human_behavior_validation.py',ROOT/'iscci_validation/behavior.py',ROOT/'iscci_validation/simulations.py']
    from iscci_validation.behavior import TASK_FILES
    paths += [UPSTREAM/'data'/name for name in TASK_FILES.values()]
    paths += [UPSTREAM/'data/leuven_dataset/leuven_singular_to_plural.csv']
    records=[];coverage=[]
    for condition,spec in conditions().items():
        if condition=='human':
            matrix=human.astype(np.int8);source_features=None;row_reuse_eligible=None
        else:
            paths.append(spec['matrix'])
            source=pd.read_csv(spec['matrix'],index_col=0)
            source_features=source.shape[1]
            matrix=context_matrix(source,indices,names)
            unique_counts=source.iloc[np.unique(indices)].sum(0)
            row_reuse_eligible=int(unique_counts.loc[matrix.columns].le(3).sum())
        (output/'data_matrices').mkdir(exist_ok=True)
        matrix.to_csv(output/'data_matrices'/f'{condition}.csv')
        coverage.append(dict(condition=condition,stage2_objects=len(matrix),context_features=matrix.shape[1],
            positive_cells=int(matrix.values.sum()),empty_objects=int(matrix.sum(1).eq(0).sum()),
            original_source_rows=len(set(indices)),unverified_projection_rows=27,
            luna_features_before_stage2_filter=source_features,
            luna_retained_fraction=matrix.shape[1]/source_features if source_features else None,
            luna_contexts_passing_only_due_to_released_row_reuse=row_reuse_eligible))
        for seed in config()['seeds']:
            directory=stage1_directory(output,spec,seed,objects)
            checkpoint=directory/'model.pt';manifest=json.loads((directory/'complete.json').read_text())
            if manifest['epoch']!=40 or manifest['condition']!=spec['stage1_condition'] or manifest['seed']!=seed:
                raise ValueError('Stage1 checkpoint is not the requested epoch40 source/seed')
            for n,h in manifest['files'].items():
                if io.sha(directory/n)!=h:raise ValueError('Selected epoch40 export changed')
            state=torch.load(checkpoint,map_location='cpu',weights_only=True)
            values=stage1.verified_hub(directory/'semantic_representations.npz',state,ids,original_names)[indices].copy()
            frozen_embedding(values,names,names)
            dest=output/'embeddings'/condition/f'seed_{seed}.npy';dest.parent.mkdir(parents=True,exist_ok=True)
            np.save(dest,values)
            records.append(dict(condition=condition,seed=seed,stage1_checkpoint=str(checkpoint),
                stage1_sha256=io.sha(checkpoint),stage1_epoch=40,embedding=str(dest),embedding_sha256=io.sha(dest)))
            paths += [checkpoint,directory/'semantic_representations.npz',directory/'complete.json']
    for seed in config()['seeds']:
        paths += [UPSTREAM/f'models/1and2shot_isc-seed{seed}.pt',
            STUDY/f'original_baseline/models/seed_{seed}/checkpoint.pt']
    for name,h in json.loads((STUDY/'original_baseline/fidelity_gate.json').read_text())['output_sha256'].items():
        p=STUDY/'original_baseline'/name
        if io.sha(p)!=h:raise ValueError('Original fidelity evidence changed')
        paths.append(p)
    protocol=dict(config=config(),new_models=52,stage1_objects=350,stage2_objects=293,downstream_settings=SETTINGS,
        source_selection='Post-hoc epoch40; exploratory downstream recovery, not preregistered confirmation',
        projection='Exact released tensor row provenance, not semantic identity approval;13 reused rows and27 unverified names',
        context_source='Matched only: human->human, each LLM->same LLM; no crosses',
        labels='Existing Luna binary features; CI contexts are feature columns, not33 ISC semantic task classes',
        unknown_cells='Source-only zeros are unjudged outside generated membership, not verified negatives',
        empty_objects='Retained as in the fixed object inventory, reported explicitly; no imputation',
        original_fidelity_gate=str(STUDY/'original_baseline/fidelity_gate.json'),released_embedding_evidence=evidence,
        no_new_paid_calls=True,no_hidden_coordinate_alignment=True)
    io.freeze(output/'protocol.json',protocol)
    sources={str(p):io.sha(p) for p in paths}
    sources.update({str(p):io.sha(p) for p in [*list((output/'data_matrices').glob('*.csv')),
        *list((output/'embeddings').rglob('*.npy')),output/'release_projection.csv']})
    io.freeze(output/'source_hashes.json',sources)
    pd.DataFrame(coverage).to_csv(output/'coverage.csv',index=False)
    registry=dict(models=records,object_names=names,verified_names=verified.current_object.tolist())
    io.freeze(output/'model_registry.json',registry)
    io.atomic_json(output/'status.json',dict(stage='prepared',complete=False,matched_models=52))
    return registry


def train():
    registry=prepare();output,_=locations();torch.set_num_threads(1)
    from .human_study import require_baseline
    require_baseline(STUDY)
    for index,record in enumerate(registry['models']):
        c,s=record['condition'],record['seed'];check_pair(c,c,s)
        matrix=pd.read_csv(output/'data_matrices'/f'{c}.csv',index_col=0).astype(np.int8)
        values=np.load(record['embedding'])
        io.atomic_json(output/'status.json',dict(stage='training_iscci',condition=c,seed=s,completed_models=index,expected_models=52,complete=False))
        print(json.dumps(dict(stage='iscci',condition=c,seed=s,contexts=matrix.shape[1])),flush=True)
        train_context(matrix,values,registry['object_names'],c,c,s,output/'models'/c/f'seed_{s}',
            dict(stage1_epoch=40,stage1_checkpoint=record['stage1_checkpoint'],stage1_sha256=record['stage1_sha256'],
                protocol_sha256=io.sha(output/'protocol.json'),projection_sha256=io.sha(output/'release_projection.csv')),
            resume=True)
    _verify(json.loads((output/'source_hashes.json').read_text()))
    io.atomic_json(output/'status.json',dict(stage='trained',complete=False,models=52))


def _references():
    from evaluate_validation import released_model
    for seed in config()['seeds']:
        path=UPSTREAM/f'models/1and2shot_isc-seed{seed}.pt'
        released=released_model(path)
        yield 'released',seed,released,path
        path=STUDY/f'original_baseline/models/seed_{seed}/checkpoint.pt'
        model,_,_=load_context(path.parent,_human().astype(np.int8),released.input_to_independent.weight.detach(),
            expected_identity=dict(semantic_source='original_semantic',context_source='human',seed=seed))
        yield 'original_reconstructed',seed,model,path


def evaluate(workers=2):
    from run_human_behavior_validation import run_predictions,input_geometry
    from iscci_validation.behavior import load_tasks,phenomenon_statistics,reliability_tables
    from iscci_validation.behavior_fidelity import item_fidelity
    from iscci_validation.evaluation import make_evaluation_contexts,evaluate_model,compare_evaluations
    from .human_evaluation import _statistics_table
    registry=prepare();output,report=locations();torch.set_num_threads(1)
    if (report/'manifest.json').exists():
        _verify(json.loads((report/'manifest.json').read_text())['files']);return
    report.mkdir(parents=True,exist_ok=True)
    settings=json.loads((ROOT/config()['downstream_protocol']).read_text())
    tasks=load_tasks(UPSTREAM/'data');names=registry['object_names']
    e=settings['evaluation'];probes=make_evaluation_contexts(293,e['pair_contexts'],e['rdm_contexts'],e['context_dependent_rdm_contexts'],e['seed'])
    np.savez_compressed(report/'evaluation_probes.npz',**probes)
    models=list(_references())
    for record in registry['models']:
        c,s=record['condition'],record['seed']
        matrix=pd.read_csv(output/'data_matrices'/f'{c}.csv',index_col=0).astype(np.int8)
        path=output/'models'/c/f'seed_{s}'
        model,_,_=load_context(path,matrix,frozen_embedding(np.load(record['embedding']),names,names),
            expected_identity=dict(semantic_source=c,context_source=c,seed=s))
        models.append((c,s,model,path/'checkpoint.pt'))
    rows=[];checks=[];evaluations={}
    for c,s,model,path in models:
        print(json.dumps(dict(stage='evaluate',condition=c,seed=s)),flush=True)
        check=item_fidelity(model,tasks,names,UPSTREAM,1e-5)
        if not check.passed.all():raise ValueError('Original ISC-CI scorer parity failed')
        check['condition']=c;check['seed']=s;checks.append(check)
        rows.append(run_predictions(model,c,s,tasks,names,settings,report/'behavior',path))
        ev=evaluate_model(model,probes);evaluations[c,s]=ev
        dest=report/'model_outputs'/f'{c}_seed{s}.npz';dest.parent.mkdir(exist_ok=True)
        np.savez_compressed(dest,**ev)
    predictions=pd.concat(rows,ignore_index=True);predictions.to_csv(report/'all_behavior_items.csv.gz',index=False)
    pd.concat(checks).to_csv(report/'original_scorer_parity.csv',index=False)
    pairs=[(c,'human') for c in conditions() if c!='human']
    pairs += [(c,ref) for c in conditions() for ref in ['released','original_reconstructed']]
    pairs += [(c,spec['generation']) for c,spec in extension.v4.registry().items()]
    _statistics_table(predictions,report/'statistics',workers,2000,20261207,pairs)
    known=set(registry['verified_names']);source_columns=[c for c in predictions if ('Premise' in c or 'Conclusion' in c or 'Distractor' in c) and c not in ['Conclusion 1 Chosen','Conclusion 2 Chosen']]
    mask=predictions[source_columns].apply(lambda col:col.isna()|col.isin(known)).all(axis=1)
    sensitivity=predictions[mask].copy();sensitivity.to_csv(report/'verified_object_items.csv.gz',index=False)
    _statistics_table(sensitivity,report/'verified_object_statistics',workers,2000,20261207,[])
    phenotype=predictions[predictions.task=='phenomena']
    if len(phenotype):phenomenon_statistics(phenotype).to_csv(report/'phenomena_statistics.csv',index=False)
    a,b=reliability_tables(tasks,100,20261207);a.to_csv(report/'human_reliability.csv',index=False);b.to_csv(report/'human_participant_agreement.csv',index=False)
    comparisons=[]
    for (c,s),ev in evaluations.items():
        for ref in ['released','original_reconstructed','human',c]:
            for t in config()['seeds']:
                if ref==c and t==s:continue
                comparisons.append(dict(condition=c,seed=s,reference=ref,reference_seed=t,**compare_evaluations(ev,evaluations[ref,t])))
    pd.DataFrame(comparisons).to_csv(report/'representation_comparisons.csv',index=False)
    from iscci_validation.evaluation import _pearson_from_ranks,_ranked_cosine_rdm
    semantic_ranks={c:[] for c in conditions()}
    for record in registry['models']:
        semantic_ranks[record['condition']].append((record['seed'],_ranked_cosine_rdm(np.load(record['embedding']))))
    original_ranks=_ranked_cosine_rdm(models[0][2].input_to_independent.weight[:-1].detach().numpy())
    geometry=[]
    for c in conditions():
        matrix=pd.read_csv(output/'data_matrices'/f'{c}.csv',index_col=0).astype(np.int8)
        raw=input_geometry(matrix,_human().astype(np.int8))
        for seed,ranks in semantic_ranks[c]:
            human_reference=np.mean([r for s,r in semantic_ranks['human'] if c!='human' or s!=seed],axis=0)
            geometry.append(dict(condition=c,seed=seed,level='stage2_input_and_frozen_semantic_activations',
                **raw,semantic_to_released_rdm_spearman=_pearson_from_ranks(ranks,original_ranks),
                semantic_to_human40_rdm_spearman=_pearson_from_ranks(ranks,human_reference)))
    pd.DataFrame(geometry).to_csv(report/'input_and_semantic_geometry.csv',index=False)
    _report(report)
    _verify(json.loads((output/'source_hashes.json').read_text()))
    io.freeze(report/'manifest.json',dict(complete=True,protocol_sha256=io.sha(output/'protocol.json'),
        files={str(p):io.sha(p) for p in report.rglob('*') if p.is_file()}))
    io.atomic_json(output/'status.json',dict(stage='complete',complete=True,models=52,references=8,report=str(report)))


def _report(report):
    from .threshold_labels import display_label
    sys.path.append(str(ROOT/'artifacts/isc_cleanroom_20261122_v1/venv/lib/python3.11/site-packages'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary=pd.read_csv(report/'statistics/summary.csv')
    order=['released','original_reconstructed',*conditions()]
    name=lambda c:'Human ISC40 -> human ISC-CI' if c=='human' else stage1.LABELS.get(c,display_label(c))
    fig,axes=plt.subplots(1,2,figsize=(16,9),layout='constrained')
    for ax,task in zip(axes,['nonmonotonicity','thematic']):
        f=summary[(summary.task==task)&(summary.metric=='model_argument2_rate')].set_index('condition').reindex(order)
        ax.errorbar(f['mean'],np.arange(len(order)),xerr=[f['mean']-f.ci_low,f.ci_high-f['mean']],fmt='o',color='#216c70',capsize=3)
        ax.set(yticks=range(len(order)),yticklabels=[name(c) for c in order],xlabel='Argument-2 preference; 95% item/seed interval',title=task,xlim=(0,1))
        ax.invert_yaxis();ax.axvline(.5,color='.6',linestyle=':')
    for ext in ['png','pdf']:fig.savefig(report/f'argument_preferences.{ext}',dpi=180)
    plt.close(fig)
    columns=['induction','similarity','asymmetry','context']
    fig,axes=plt.subplots(2,2,figsize=(17,13),layout='constrained')
    for ax,task in zip(axes.flat,columns):
        f=summary[(summary.task==task)&(summary.metric=='paper_statistic')]
        for j,dataset in enumerate(f.dataset.unique()):
            g=f[f.dataset==dataset].set_index('condition').reindex(order)
            ax.scatter(g['mean'],np.arange(len(order))+.12*j,label=dataset,s=20)
        ax.set(yticks=range(len(order)),yticklabels=[name(c) for c in order],title=task,xlabel='Original paper statistic');ax.invert_yaxis();ax.legend(fontsize=7)
    for ext in ['png','pdf']:fig.savefig(report/f'human_task_agreement.{ext}',dpi=180)
    plt.close(fig)
    lines=['# Matched ISC40 -> ISC-CI Results','',
        '52 matched models and eight frozen released/reconstructed references. Stage1:350 objects,40 epochs. Stage2:original293-object convention, native context filtering and frozen400-epoch protocol.',
        'The 40-epoch choice followed inspection of earlier training and human-triplet results: post-hoc sensitivity analysis, not preregistered confirmation.',
        'Stage2 uses each model\'s own feature space; no cross-condition training grid. Features are context labels, not the33 Stage1 semantic task categories.',
        'The released projection reuses13 original rows and includes27 aliases without independent semantic verification. It is preserved as release provenance, not new ground truth. Verified-object sensitivity results are separate.',
        'Original zero padding, raw frozen sigmoid embeddings, scoring and external human trials are unchanged. Source-only zeros remain unjudged outside generated membership. Empty-object counts are in coverage.csv, not silently dropped.',
        'Four paired semantic/downstream seeds per new condition. Released and reconstructed-reference downstream seeds share the same released semantic table; their seed uncertainty does not include independent semantic pretraining.',
        '', '## Nonmonotonicity','', '| Condition | Argument-2 preference | 95% interval |','|---|---:|---:|']
    f=summary[(summary.task=='nonmonotonicity')&(summary.metric=='model_argument2_rate')].set_index('condition')
    for c in order:
        r=f.loc[c];lines.append(f"| {name(c)} | {r['mean']:.1%} | {r.ci_low:.1%}-{r.ci_high:.1%} |")
    g=pd.read_csv(report/'input_and_semantic_geometry.csv').groupby('condition').mean(numeric_only=True)
    representation=pd.read_csv(report/'representation_comparisons.csv')
    lines += ['', '## Three Evaluation Levels','',
        '| Condition | Input object RDM vs human | Frozen semantic RDM vs released | ISC-CI context RDM vs released | ISC-CI membership-logit agreement |',
        '|---|---:|---:|---:|---:|']
    for c in conditions():
        r=g.loc[c];m=representation[(representation.condition==c)&(representation.reference=='released')].mean(numeric_only=True)
        lines.append(f"| {name(c)} | {r.input_object_rdm_spearman:.3f} | {r.semantic_to_released_rdm_spearman:.3f} | {m.context_rdm_spearman:.3f} | {m.membership_logit_spearman:.3f} |")
    lines += ['', 'All original task statistics, CV mapping errors, seed/item intervals, paired contrasts and item predictions are exported. Human feature judgments and behavioral observations never revise feature matrices or training settings.',
        'Representation comparisons use RDMs and predictions only: hidden-unit coordinates are not averaged or aligned across independent networks. No paid calls or new labels were needed.']
    lines += ['', RETENTION_NOTE.read_text(), '', '## Observed Context Retention', '']
    coverage=pd.read_csv(locations()[0]/'coverage.csv')
    lines += ['| Condition | Luna features before Stage2 | Retained contexts | Retained fraction | Empty objects |',
              '|---|---:|---:|---:|---:|']
    for row in coverage.itertuples():
        before='human baseline' if pd.isna(row.luna_features_before_stage2_filter) else str(int(row.luna_features_before_stage2_filter))
        fraction='not comparable' if pd.isna(row.luna_retained_fraction) else f'{row.luna_retained_fraction:.2%}'
        lines.append(f'| {name(row.condition)} | {before} | {row.context_features} | {fraction} | {row.empty_objects} |')
    (report/'RESULTS.md').write_text('\n'.join(lines)+'\n')


def main(argv=None):
    p=argparse.ArgumentParser(description='Current full-domain ISC40 and matched ISC-CI pipeline')
    p.add_argument('--stage',choices=['plan','prepare','train','downstream','evaluate','all'],default='plan')
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args(argv)
    if args.stage=='plan':
        print(json.dumps(dict(stage1_epochs=40,matched_models=len(jobs()),pairs=[(a,b) for a,b,s in jobs() if s==0],
            output=str(locations()[0]),selection=config()['stage1_selection_status'])))
    elif args.stage in ['prepare','train']:prepare()
    elif args.stage=='downstream':train()
    elif args.stage=='evaluate':evaluate(args.workers)
    else:train();evaluate(args.workers)
    return 0
