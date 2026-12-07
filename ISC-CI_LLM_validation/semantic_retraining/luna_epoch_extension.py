"""Prespecified 70-epoch ISC sensitivity analysis, preserving the 30-epoch study."""
from contextlib import chdir
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
import torch

from leuven_expansion import luna_automated as auto
from leuven_expansion import luna_automated_training as native
from leuven_expansion import stage1_collection as io
from . import source_v4 as v4
from . import luna_stage1_figures as figures
from .threshold_labels import display_label,report_text

ROOT=v4.ROOT
HUMAN=figures.HUMAN
SEEDS=[0,1,2,3]
EPOCHS=[30,40,50,60,70]
OUTPUT=v4.VALIDATION/'artifacts/luna_isc_70epochs_20261206_v1'
REPORT=v4.VALIDATION/'reports/luna_isc_70epochs_20261206_v1'


def registry():
    result={HUMAN:dict(matrix=None,previous=v4.OLD_RUN/f'training/{HUMAN}')}
    result.update({c:dict(matrix=v4.OLD_RUN/f'finalized/generate/{c}_source_only.csv',
                          previous=v4.OLD_RUN/f'training/{c}') for c in figures.LUNA})
    result.update({c:dict(matrix=v4.COLLECTION/'finalized'/s['filename'],previous=v4.OUTPUT/'training'/c)
                   for c,s in v4.registry().items()})
    return result


def label(condition):
    return figures.LABELS.get(condition,display_label(condition))


def diagnostics(model,x,y,semantic_features):
    counts=np.zeros((3,3),dtype=np.int64);loss=0.
    with torch.no_grad():
        for start in range(0,len(y),64):
            truth=y[start:start+64]
            logits=model([a[start:start+64] for a in x],take_sigmoid=False)
            loss+=float(torch.nn.functional.binary_cross_entropy_with_logits(logits,truth,reduction='sum'))
            predicted=torch.sigmoid(logits)>.5;positive=truth>.5
            for i,sl in enumerate([slice(None),slice(0,semantic_features),slice(semantic_features,None)]):
                a,b=predicted[:,sl],positive[:,sl]
                counts[i]+=[int((a&b).sum()),int(b.sum()),int(a.sum())]
    result=dict(true_bce=loss/y.numel())
    for name,(tp,n,p) in zip(['pooled','semantic','auxiliary'],counts):
        result[name+'_positive_recall']=float(tp/n) if n else None
        result[name+'_positive_precision']=float(tp/p) if p else None
        result[name+'_positive_targets']=int(n)
        result[name+'_predicted_positives']=int(p)
    return result


def assert_parity(state,reference):
    if state.keys()!=reference.keys() or any(not torch.equal(v,reference[k]) for k,v in state.items()):
        raise ValueError('Exact epoch-30 checkpoint parity failed')


def _torch_save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.part')
    torch.save(value,temp);os.replace(temp,path)


def save_resume(path,model,epoch,history,signature):
    state=np.random.get_state()
    _torch_save(path,dict(model=model.state_dict(),optimizer=model.optimizer.state_dict(),epoch=epoch,
        history=history,signature=signature,torch_rng=torch.get_rng_state(),
        np_kind=state[0],np_keys=torch.from_numpy(state[1].astype(np.int64)),np_position=state[2],
        np_has_gauss=state[3],np_cached_gaussian=state[4]))


def restore_resume(path,model,signature):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if saved['signature']!=signature:raise ValueError('Resume signature changed')
    model.load_state_dict(saved['model']);model.optimizer.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['torch_rng'])
    np.random.set_state((saved['np_kind'],saved['np_keys'].numpy().astype(np.uint32),
        saved['np_position'],saved['np_has_gauss'],saved['np_cached_gaussian']))
    return saved['epoch'],saved['history']


def prepare(output=OUTPUT):
    output=Path(output)
    if (output/'protocol.json').exists():
        v4._verify(json.loads((output/'source_hashes.json').read_text()))
        return json.loads((output/'protocol.json').read_text())
    native.original_models()
    if auto.config()['training_recipe']!=v4.RECIPE:raise ValueError('Frozen original recipe changed')
    paths=[Path(__file__),v4.VALIDATION/'run_luna_epoch_extension.py',
        ROOT/'leuven_expansion/luna_automated_training.py',v4.VALIDATION/'semantic_retraining/training_adapter.py',
        v4.VALIDATION/'semantic_retraining/original_isc.py',v4.VALIDATION/'semantic_retraining/luna_control_learning.py',
        ROOT/'configs/stage1_luna_automated.json',v4.OLD_RUN/'finalized/classify/task_labels.csv',
        v4.OLD_REPORT/'source_data/mapping_variants.json',v4.REPORT/'source_data/triplet_item_predictions.csv',
        v4.REPORT/'source_data/triplet_summary.csv']
    paths += [figures.SOURCE/n for n in ['Simulations.ipynb','data/leuven_triplets_meanagree.csv']]
    paths += [figures.SOURCE/n for n in auto.config()['original_isc_sha256']]
    for spec in registry().values():
        if spec['matrix'] is not None:paths.append(spec['matrix'])
        paths += [spec['previous']/f'seed_{s}'/'model.pt' for s in SEEDS]
    paths += [figures.SOURCE/f'models/csc_model_{s}.torch' for s in SEEDS]
    sources={str(p):io.sha(p) for p in paths}
    protocol=dict(version='luna-isc-70epochs-1',date='2026-12-06',conditions=list(registry()),seeds=SEEDS,
        models=52,epochs=70,evaluation_epochs=EPOCHS,primary_extended_endpoint=70,
        original_recipe=v4.RECIPE,changes=['Stage 1 epochs: 30 -> 70'],
        unchanged='Original constructor, Adam .05, batch64, full-output BCE, data, labels, positive pairs and auxiliary supervision',
        epoch30_gate='Bitwise state_dict equality to each existing 30-epoch checkpoint; stop on any mismatch',
        restart='From original seed; save model, Adam, Torch and NumPy RNG every five epochs for exact resume',
        metrics='Batched true optimized BCE, separate semantic/auxiliary and pooled positive recall and precision; no RNG draws',
        human_evaluation='Original 234 triplets, original scorer, all four frozen mappings, item/seed bootstrap at all milestones; original controls at epoch70',
        no_human_epoch_selection=True,no_hidden_coordinate_alignment=True,no_paid_calls=True,no_isc_ci=True)
    output.mkdir(parents=True,exist_ok=True)
    io.freeze(output/'protocol.json',protocol);io.freeze(output/'source_hashes.json',sources)
    io.atomic_json(output/'status.json',dict(stage='prepared',complete=False,expected_models=52))
    return protocol


def _dataset(condition,spec,assignments,objects):
    if condition==HUMAN:return native.corrected_human_dataset()
    matrix=pd.read_csv(spec['matrix'],index_col='object_id')
    v4.validate_matrix(matrix,assignments,[o['object_id'] for o in objects])
    return native.dataset(matrix,{f:assignments[f] for f in matrix},objects)


def _milestone(model,folder,condition,seed,epoch,trials,variants,objects,previous):
    destination=folder/f'epoch_{epoch:03d}'
    if epoch==30:
        reference=torch.load(previous,map_location='cpu',weights_only=True)
        assert_parity(model.state_dict(),reference)
        io.freeze(folder/'epoch30_parity.json',dict(passed=True,bitwise=True,previous_sha256=io.sha(previous)))
    if (destination/'complete.json').exists():
        done=json.loads((destination/'complete.json').read_text())
        for n,h in done['files'].items():
            if io.sha(destination/n)!=h:raise ValueError('Milestone artifact changed')
        return
    destination.mkdir(parents=True,exist_ok=True)
    _torch_save(destination/'model.pt',model.state_dict())
    with torch.no_grad():hub=model.get_context_independent_reps()
    if hub.shape!=(350,64) or not np.isfinite(hub).all():raise ValueError('Invalid semantic hub')
    np.savez_compressed(destination/'semantic_representations.npz',hub=hub,
        object_ids=[o['object_id'] for o in objects],original_names=[o['original_name'] for o in objects])
    from isc_cleanroom_independent_scoring import cosine_matrix
    predictions=figures.trial_predictions(cosine_matrix(hub),trials,variants,'hub:'+condition,seed)
    pd.DataFrame(predictions).to_csv(destination/'triplet_predictions.csv.gz',index=False)
    io.freeze(destination/'complete.json',dict(epoch=epoch,condition=condition,seed=seed,
        files={n:io.sha(destination/n) for n in ['model.pt','semantic_representations.npz','triplet_predictions.csv.gz']}))


def train(output=OUTPUT):
    output=Path(output);prepare(output)
    with io.lock(output/'training'):
        models=native.original_models();torch.set_num_threads(1)
        objects=auto.canonical_objects()
        assignments={r.feature_id:int(r.task_id) for r in pd.read_csv(v4.OLD_RUN/'finalized/classify/task_labels.csv').itertuples()}
        trials=figures.original_trials(figures.SOURCE/'data/leuven_triplets_meanagree.csv').to_dict('records')
        variants=json.loads((v4.OLD_REPORT/'source_data/mapping_variants.json').read_text())
        results=[]
        for condition,spec in registry().items():
            data=_dataset(condition,spec,assignments,objects)
            x=data.inputs(np.arange(len(data)));y=data.targets(np.arange(len(data)))
            semantic_features=y.shape[1]-355
            for seed in SEEDS:
                folder=output/'training'/condition/f'seed_{seed}'
                signature=dict(run_sha256=io.sha(output/'protocol.json'),condition=condition,seed=seed,
                    previous_checkpoint_sha256=io.sha(spec['previous']/f'seed_{seed}'/'model.pt'))
                io.freeze(folder/'protocol.json',signature)
                if (folder/'complete.json').exists():
                    done=json.loads((folder/'complete.json').read_text())
                    for n,h in done['files'].items():
                        if io.sha(folder/n)!=h:raise ValueError('Completed model changed')
                    results.append(done);continue
                torch.manual_seed(seed);np.random.seed(seed)
                model=models.ISCModel(num_objects=350,num_output=y.shape[1],num_tasks=36,
                    num_hub_hidden_units=64,num_task_context_units=16,num_context_dependent_hidden_units=128,
                    biases=True,lr=.05,device='cpu')
                model.metrics=[]
                epoch=0;history=[];start=time.monotonic()
                if (folder/'resume.pt').exists():epoch,history=restore_resume(folder/'resume.pt',model,signature)
                else:history.append(dict(epoch=0,**diagnostics(model,x,y,semantic_features)))
                print(json.dumps(dict(stage='train',condition=condition,seed=seed,resume_epoch=epoch,outputs=y.shape[1])),flush=True)
                with chdir(figures.SOURCE):
                    while epoch<70:
                        model.train(x,y,epochs=1,batch_size=64);epoch+=1
                        history.append(dict(epoch=epoch,**diagnostics(model,x,y,semantic_features)))
                        pd.DataFrame(history).to_csv(folder/'learning_curves.csv',index=False)
                        io.atomic_json(output/'status.json',dict(stage='training',condition=condition,seed=seed,
                            epoch=epoch,target_epochs=70,completed_models=len(results),expected_models=52,complete=False))
                        if epoch in EPOCHS:
                            _milestone(model,folder,condition,seed,epoch,trials,variants,objects,spec['previous']/f'seed_{seed}'/'model.pt')
                        if epoch%5==0:
                            save_resume(folder/'resume.pt',model,epoch,history,signature)
                            print(json.dumps(dict(condition=condition,seed=seed,**history[-1],elapsed_seconds=time.monotonic()-start)),flush=True)
                files=[folder/'learning_curves.csv',folder/'epoch30_parity.json',folder/'resume.pt']
                files += [p for e in EPOCHS for p in (folder/f'epoch_{e:03d}').iterdir() if p.is_file()]
                done=dict(condition=condition,seed=seed,epochs=70,complete=True,epoch30_parity=True,
                    elapsed_seconds_this_attempt=time.monotonic()-start,
                    files={str(p.relative_to(folder)):io.sha(p) for p in files})
                io.freeze(folder/'complete.json',done);results.append(done)
                del model
            del data,x,y
        v4._verify(json.loads((output/'source_hashes.json').read_text()))
        io.atomic_json(output/'training_summary.json',results)
        io.atomic_json(output/'status.json',dict(stage='semantic_training_complete',complete=False,models=len(results)))
        return results


def epoch_differences(predictions,conditions,epochs,repetitions=2000):
    frame=predictions.copy()
    frame['group']=frame.group+':epoch'+frame.epoch.astype(str)
    pairs=[(c+':epoch'+str(e),c+':epoch30') for c in conditions for e in epochs if e!=30]
    result=v4.paired_differences(frame,pairs,repetitions)
    result['epoch']=result.condition.str.rsplit(':epoch',n=1).str[-1].astype(int)
    result['condition']=result.condition.str.rsplit(':epoch',n=1).str[0]
    return result


def summarize(output=OUTPUT,destination=REPORT):
    from summarize_isc_training import rank_agreement
    output,destination=Path(output),Path(destination)
    if (destination/'semantic_manifest.json').exists():
        manifest=json.loads((destination/'semantic_manifest.json').read_text())
        for n,h in manifest['files'].items():
            if io.sha(destination/n)!=h:raise ValueError('Completed semantic report changed')
        return
    v4._verify(json.loads((output/'source_hashes.json').read_text()))
    destination.mkdir(parents=True,exist_ok=True)
    curves=[];rows=[];geometry=[];parity=[];distances={}
    old=pd.read_csv(v4.REPORT/'source_data/triplet_item_predictions.csv')
    for condition in registry():
        for seed in SEEDS:
            folder=output/'training'/condition/f'seed_{seed}'
            done=json.loads((folder/'complete.json').read_text())
            if not done['epoch30_parity']:raise ValueError('Epoch30 gate missing')
            for name,expected in done['files'].items():
                if io.sha(folder/name)!=expected:raise ValueError('Completed training export changed: '+str(folder/name))
            frame=pd.read_csv(folder/'learning_curves.csv');frame['condition']=condition;frame['seed']=seed;curves.append(frame)
            for epoch in EPOCHS:
                path=folder/f'epoch_{epoch:03d}'
                predictions=pd.read_csv(path/'triplet_predictions.csv.gz')
                if epoch==30:
                    keys=['group','seed','variant','item']
                    a=predictions.set_index(keys).sort_index();b=old.set_index(keys).loc[a.index]
                    if not np.array_equal(a.correct.values,b.correct.values) or not np.allclose(a.margin,b.margin,atol=1e-12,rtol=0):
                        raise ValueError('Epoch30 original human prediction parity failed')
                    parity.append(dict(condition=condition,seed=seed,passed=True,item_rows=len(a)))
                predictions['epoch']=epoch;rows.append(predictions)
                with np.load(path/'semantic_representations.npz') as saved:hub=saved['hub'].copy()
                distances[condition,seed,epoch]=pdist(hub,'cosine')
    all_curves=pd.concat(curves,ignore_index=True);predictions=pd.concat(rows,ignore_index=True)
    summaries=[]
    for epoch,part in predictions.groupby('epoch'):
        summary=figures.summarize_trials(part,2000);summary['epoch']=epoch;summaries.append(summary)
    summary=pd.concat(summaries,ignore_index=True)
    for (condition,seed,epoch),values in distances.items():
        ref=np.mean([distances[HUMAN,s,epoch] for s in SEEDS if condition!=HUMAN or s!=seed],axis=0)
        fixed=np.mean([distances[HUMAN,s,30] for s in SEEDS if condition!=HUMAN or s!=seed],axis=0)
        geometry.append(dict(condition=condition,seed=seed,epoch=epoch,
            matched_epoch_human_hub_rho=rank_agreement(values,ref)['rho'],
            fixed_epoch30_human_hub_rho=rank_agreement(values,fixed)['rho']))
    summary.to_csv(destination/'human_triplet_summary.csv',index=False)
    epoch_differences(predictions,list(registry()),EPOCHS).to_csv(destination/'paired_agreement_change_from_epoch30.csv',index=False)
    predictions.to_csv(destination/'human_triplet_predictions.csv.gz',index=False)
    all_curves.to_csv(destination/'learning_curves.csv',index=False)
    pd.DataFrame(geometry).to_csv(destination/'geometry_per_seed.csv',index=False)
    pd.DataFrame(parity).to_csv(destination/'epoch30_prediction_parity.csv',index=False)
    _plots(destination,all_curves,summary,pd.DataFrame(geometry))
    lines=['# ISC 70-Epoch Sensitivity Analysis','',
        '52 models: 13 conditions x four seeds. Only Stage 1 duration changed. All epoch-30 weights passed bitwise equality to the previous runs; original triplet choices and margins reproduced.',
        'Epoch 70 was specified before evaluation. Epochs 30/40/50/60 are descriptive checkpoints, not candidates selected on human outcomes.',
        'Paired changes from epoch30 use identical seed/item indices; these exploratory checkpoint comparisons are not multiplicity-adjusted or equivalence tests.',
        'Learning curves show optimized BCE and separate pooled/semantic/auxiliary recall and precision. Positive recall alone is not generalization.',
        'Human results reuse 234 original trials and all four frozen stimulus mappings; confidence intervals resample scalar item/seed predictions, never unaligned hidden units.','',
        '| Condition | Epoch 30 agreement range | Epoch 70 agreement range |','|---|---:|---:|']
    for c in registry():
        def span(epoch):
            p=summary[(summary.condition=='hub:'+c)&(summary.epoch==epoch)]
            return f'{p.agreement.min():.1%}-{p.agreement.max():.1%}'
        lines.append(f'| {label(c)} | {span(30)} | {span(70)} |')
    lines += ['', 'Ranges span the four mapping variants, not confidence intervals. Full per-mapping item/seed intervals are in human_triplet_summary.csv.',
        'Geometry is supplied against both a fixed epoch30 human reference and the human models at the matched epoch; human self-reference omits the same seed.',
        'The original control-learning comparisons at epoch 70 are exported separately under controls_70/; CONTROL_RESULTS_READABLE.md uses explicit threshold labels. No thresholds, feature judgments or task labels were changed.']
    (destination/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    v4._verify(json.loads((output/'source_hashes.json').read_text()))
    io.freeze(destination/'semantic_manifest.json',dict(complete=True,epoch30_weight_and_prediction_parity=True,
        files={str(p.relative_to(destination)):io.sha(p) for p in destination.rglob('*') if p.is_file()}))


def _plots(destination,curves,summary,geometry):
    sys.path.append(str(v4.VALIDATION/'artifacts/isc_cleanroom_20261122_v1/venv/lib/python3.11/site-packages'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={c:('#15191e' if c==HUMAN else plt.get_cmap('tab20')(i)) for i,c in enumerate(registry())}
    fig,axes=plt.subplots(2,3,figsize=(18,11),layout='constrained')
    for ax,metric,title in zip(axes.flat,['pooled_positive_recall','semantic_positive_recall','auxiliary_positive_recall',
        'pooled_positive_precision','semantic_positive_precision','true_bce'],
        ['Pooled positive recall','Semantic positive recall','Auxiliary positive recall','Pooled positive precision','Semantic positive precision','Optimized BCE']):
        for c in registry():
            g=curves[curves.condition==c].groupby('epoch')[metric]
            ax.plot(g.mean().index,g.mean(),label=label(c),color=colors[c],linewidth=1.5)
            ax.fill_between(g.mean().index,g.min(),g.max(),color=colors[c],alpha=.1)
        ax.axvline(30,color='.6',linestyle=':',linewidth=.8);ax.set(title=title,xlabel='Stage 1 epoch')
        if metric=='true_bce':ax.set_yscale('log')
        else:ax.set_ylim(0,1.02)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,fontsize=8)
    fig.suptitle('70-epoch sensitivity analysis; shading is the range over four seeds')
    for ext in ['png','pdf']:fig.savefig(destination/f'learning_to_70.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(15,11),layout='constrained')
    released=pd.read_csv(v4.REPORT/'source_data/triplet_summary.csv')
    for variant,ax in enumerate(axes.flat):
        for c in registry():
            part=summary[(summary.condition=='hub:'+c)&(summary.variant==variant)].sort_values('epoch')
            ax.plot(part.epoch,part.agreement,label=label(c),color=colors[c],marker='o',markersize=3)
            ax.fill_between(part.epoch,part.ci_low,part.ci_high,color=colors[c],alpha=.06)
        reference=released[(released.condition=='hub:'+figures.RELEASED)&(released.variant==variant)].iloc[0]
        ax.axhline(reference.agreement,color='#777777',linestyle='--',linewidth=1,label='Released ISC (fixed reference)')
        ax.set(title=f'Frozen stimulus mapping {variant}',xlabel='Stage 1 epoch',ylabel='Human-triplet majority agreement',xticks=EPOCHS)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,fontsize=8)
    fig.suptitle('Original 234 human trials; 95% paired item/seed intervals, no epoch selection')
    for ext in ['png','pdf']:fig.savefig(destination/f'human_agreement_to_70.{ext}',dpi=180)
    plt.close(fig)


def controls70(output=OUTPUT,destination=REPORT):
    from . import luna_control_learning as controls
    from relabel_threshold_figures import explicit_figure_labels
    sys.path.append(str(v4.VALIDATION/'artifacts/isc_cleanroom_20261122_v1/venv/lib/python3.11/site-packages'))
    paths={('human' if c==HUMAN else c):{s:Path(output)/'training'/c/f'seed_{s}'/'epoch_070/model.pt' for s in SEEDS}
           for c in registry()}
    paths['released']={s:figures.SOURCE/f'models/csc_model_{s}.torch' for s in SEEDS}
    control_output=Path(output)/'controls_70';control_report=Path(destination)/'controls_70'
    if (control_report/'manifest.json').exists():
        manifest=json.loads((control_report/'manifest.json').read_text())
        for n,h in manifest['output_hashes'].items():
            if io.sha(control_report/n)!=h:raise ValueError('Control report changed')
        (Path(destination)/'CONTROL_RESULTS_READABLE.md').write_text(report_text((control_report/'RESULTS.md').read_text()))
        return
    io.atomic_json(Path(output)/'status.json',dict(stage='controls_70',complete=False,semantic_models=52))
    # Reuse the frozen control runner verbatim; only substitute its checkpoint registry.
    with patch.object(controls,'registry',lambda:paths):
        controls.run(control_output)
        with explicit_figure_labels():controls.compare(control_output,control_report)
    (Path(destination)/'CONTROL_RESULTS_READABLE.md').write_text(report_text((control_report/'RESULTS.md').read_text()))


def run_all(output=OUTPUT,destination=REPORT):
    train(output);summarize(output,destination);controls70(output,destination)
    v4._verify(json.loads((Path(output)/'source_hashes.json').read_text()))
    io.atomic_json(Path(output)/'status.json',dict(stage='complete',complete=True,semantic_models=52,
        evaluation_epochs=EPOCHS,control_fits=168,report=str(destination)))
