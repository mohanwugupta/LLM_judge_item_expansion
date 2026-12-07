"""Single-seed ISC-only feature-source pilot; no collection or ISC-CI work."""
import numpy as np


def select_features(semantic, seed):
    if not np.isin(semantic.values,[0,1]).all() or not semantic.columns.is_unique:
        raise ValueError('Unique binary semantic features required')
    support=semantic.columns[semantic.sum(0)>=4].tolist()
    if not support:raise ValueError('No features pass the frozen four-object rule')
    indices=np.sort(np.random.default_rng(seed).choice(semantic.shape[1],len(support),replace=False))
    return {'support_ge4':support,'random_matched':semantic.columns[indices].tolist()}


def validate_selections(selections, semantic):
    if not selections or 'v3_B_existing_seed0' in selections or 'human_reference_seed0' in selections:
        raise ValueError('Selections must be nonempty and not replace references')
    for name, fields in selections.items():
        if not name.replace('_','').isalnum() or not fields or len(set(fields)) != len(fields):
            raise ValueError('Invalid condition name or duplicate/empty feature IDs')
        if any(f not in semantic.columns for f in fields):
            raise ValueError('Unknown selected feature')
        if fields != [f for f in semantic.columns if f in set(fields)]:
            raise ValueError('Selections must preserve original column order')
    return selections


def main():
    import argparse
    from contextlib import chdir
    import json
    from pathlib import Path
    import sys
    import time
    import pandas as pd
    import torch
    from scipy.spatial.distance import pdist
    from scipy.stats import spearmanr
    from leuven_expansion import luna_automated as auto
    from leuven_expansion import luna_automated_training as train
    from iscci_validation.provenance import sha256_file,write_json

    root=Path(__file__).resolve().parents[1];project=root.parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=root/'reports/isc_v3b_compact_pilot_20261201_v1')
    parser.add_argument('--plot-dependency-dir',type=Path,required=True)
    parser.add_argument('--selection-manifest',type=Path,help='Frozen outcome-blind feature selections for a new pilot')
    args=parser.parse_args()
    if args.output.exists():raise ValueError('Use a fresh output; previous results are immutable')
    args.output.mkdir(parents=True)
    run=project/'artifacts/isc_stage1_luna_automated_20261123_v2'
    source=root/'upstream/IntegratedSemanticsControl'
    models=train.original_models()
    torch.set_num_threads(1)
    objects=auto.canonical_objects();ids=[o['object_id'] for o in objects];names=[o['original_name'] for o in objects]
    handoff=json.loads((run/'semantic_matrices_manifest.json').read_text())
    recipe=handoff['training_recipe']
    assert recipe==auto.config()['training_recipe'] and recipe['epochs']==30 and recipe['batch_size']==64
    paths=[run/'semantic_matrices_manifest.json',run/'finalized/generate/v3_B_source_only.csv',
           run/'finalized/classify/task_labels.csv',project/'configs/stage1_luna_automated.json',
           source/'data/leuven_triplets_meanagree.csv']
    paths += [source/n for n in auto.config()['original_isc_sha256']]
    for c,seeds in [('v3_B',[0]),(train.HUMAN_CONDITION,range(4))]:
        for seed in seeds:
            folder=run/f'training/{c}/seed_{seed}'
            record=json.loads((folder/'complete.json').read_text())
            for n,h in record['files'].items():assert sha256_file(folder/n)==h
            paths += [folder/'complete.json',folder/'protocol.json',*[folder/n for n in record['files']]]
    for i in range(4):paths.append(source/f'models/csc_model_{i}.torch')
    for relative in ['finalized/generate/v3_B_source_only.csv','finalized/classify/task_labels.csv']:
        assert sha256_file(run/relative)==handoff['files'][relative]
    hashes={str(p.relative_to(project)):sha256_file(p) for p in paths}
    semantic=pd.read_csv(run/'finalized/generate/v3_B_source_only.csv',index_col='object_id')
    assert list(semantic.index)==ids and semantic.shape==(350,34376)
    labels=pd.read_csv(run/'finalized/classify/task_labels.csv')
    assignments={r.feature_id:int(r.task_id) for r in labels.itertuples()}
    assert set(semantic.columns).issubset(assignments)
    selections=select_features(semantic,20261201)
    if args.selection_manifest:
        supplied=json.loads(args.selection_manifest.read_text())
        selections=validate_selections(supplied['selections'],semantic)
        hashes[str(args.selection_manifest.resolve().relative_to(project))]=sha256_file(args.selection_manifest)
        if supplied['source_sha256'] != sha256_file(run/'finalized/generate/v3_B_source_only.csv'):
            raise ValueError('Selections belong to a different source matrix')
    protocol=dict(date='2026-12-01',authorization='User explicitly authorized minimal ISC-only V3-B pilot',
                  conditions=['v3_B_existing_seed0','support_ge4','random_matched'],training_seed=0,
                  selection_seed=20261201,support_rule='generated for >=4distinct objects',
                  architecture=recipe,training='Unedited upstream ISCModel.train, original initialization, Adam, schedule and full-target adapter',
                  targets='Same existing automated task labels; all original350objects and1050auxiliary patterns',
                  caveats='Filtered objects without semantic features remain aux-supervised; positive task pairs/output dimension change',
                  evaluation='Original human234triplets and all existing mapping variants; geometry against full-human and released ISC RDMs',
                  no_isc_ci=True,no_paid_calls=True,no_new_labels=True,no_outcome_based_tuning=True)
    if args.selection_manifest:
        protocol.update(conditions=['v3_B_existing_seed0',*selections],
            authorization='User authorized current-data filtering heuristic comparison',
            support_rule='See frozen selection manifest; no human-outcome selection',
            selection_manifest=str(args.selection_manifest),selection_protocol=supplied['protocol'],
            caveats='Single training seed; inventory changes affect output-loss proportions and update counts')
    write_json(args.output/'protocol.json',protocol);write_json(args.output/'input_hashes.json',hashes)
    write_json(args.output/'selected_feature_ids.json',selections)
    hubs={};coverage=[];fit=[]
    for condition,fields in {'v3_B_existing_seed0':list(semantic.columns),**selections}.items():
        frame=semantic.loc[:,fields]
        ds=train.dataset(frame,{f:assignments[f] for f in fields},objects)
        folder=args.output/condition;folder.mkdir()
        frame.to_csv(folder/'semantic_matrix.csv')
        labels.set_index('feature_id').loc[fields].reset_index().to_csv(folder/'task_labels.csv',index=False)
        exposure=ds.exposure();write_json(folder/'exposure.json',exposure)
        coverage.append(dict(condition=condition,semantic_features=len(fields),outputs=ds.values.shape[1],
            semantic_positive_cells=int(frame.values.sum()),semantic_empty_objects=int((frame.sum(1)==0).sum()),
            inactive_semantic_tasks=[t for t in ds.inactive_tasks if t<33],training_patterns=len(ds),
            auxiliary_features=355,auxiliary_patterns=sum(np.bincount(ds.pairs[:,1],minlength=36)[33:])))
        empty=[ids[i] for i in np.flatnonzero(frame.sum(1).to_numpy()==0)]
        write_json(folder/'semantic_empty_objects.json',empty)
        if condition=='v3_B_existing_seed0':
            state=torch.load(run/'training/v3_B/seed_0/model.pt',map_location='cpu',weights_only=True)
            model=models.ISCModel(num_objects=350,num_output=ds.values.shape[1],num_tasks=36,
                num_hub_hidden_units=64,num_task_context_units=16,num_context_dependent_hidden_units=128,
                biases=True,lr=.05,device='cpu')
            model.load_state_dict(state)
            elapsed=0
        else:
            torch.manual_seed(0);np.random.seed(0)
            model=models.ISCModel(num_objects=350,num_output=ds.values.shape[1],num_tasks=36,
                num_hub_hidden_units=64,num_task_context_units=16,num_context_dependent_hidden_units=128,
                biases=True,lr=.05,device='cpu')
            x=ds.inputs(np.arange(len(ds)));y=ds.targets(np.arange(len(ds)))
            print(json.dumps(dict(stage='train',condition=condition,features=len(fields),patterns=len(ds))),flush=True)
            started=time.monotonic()
            with chdir(source):model.train(x,y,epochs=30,batch_size=64)
            elapsed=time.monotonic()-started
            torch.save(model.state_dict(),folder/'model.pt')
            write_json(folder/'learning_curves.json',train.native_learning_curves(model))
            del x,y
        with torch.no_grad():
            with chdir(source):hub=model.get_context_independent_reps()
            assert hub.shape==(350,64) and np.isfinite(hub).all()
            hubs[condition]=hub
            np.savez_compressed(folder/'semantic_representations.npz',hub=hub,object_ids=ids,original_names=names)
            total_loss=0.;counts=np.zeros((2,3),dtype=np.int64)
            for start in range(0,len(ds),64):
                ix=np.arange(start,min(start+64,len(ds)));target=ds.targets(ix)
                logits=model(ds.inputs(ix),take_sigmoid=False)
                total_loss+=float(torch.nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='sum'))
                for j,sl in enumerate([slice(0,len(fields)),slice(len(fields),None)]):
                    truth=target[:,sl]>0;pred=logits[:,sl]>0
                    counts[j]+=[int((truth&pred).sum()),int(truth.sum()),int(pred.sum())]
            row=dict(condition=condition,elapsed_seconds=elapsed,final_bce=total_loss/(len(ds)*ds.values.shape[1]))
            for label,(tp,positive,predicted) in zip(['semantic','auxiliary'],counts):
                row[label+'_positive_recall']=tp/positive if positive else np.nan
                row[label+'_positive_precision']=tp/predicted if predicted else np.nan
            fit.append(row)
        print(json.dumps(dict(stage='complete',**row)),flush=True)
        del model
    pd.DataFrame(coverage).to_csv(args.output/'coverage.csv',index=False)
    pd.DataFrame(fit).to_csv(args.output/'training_fit.csv',index=False)
    # Only object RDMs are averaged across independent networks, never hidden units.
    human_rdms=[];released=[]
    for seed in range(4):
        p=run/f'training/{train.HUMAN_CONDITION}/seed_{seed}/semantic_representations.npz'
        with np.load(p,allow_pickle=False) as z:
            assert list(z['object_ids'])==ids
            human_rdms.append(pdist(z['hub'],'cosine'))
            if seed==0:hubs['human_reference_seed0']=z['hub'].copy()
        state=torch.load(source/f'models/csc_model_{seed}.torch',map_location='cpu',weights_only=True)
        rep=torch.sigmoid(torch.nn.functional.linear(torch.eye(350),state['item_input_to_hub_weights.weight'],state.get('item_input_to_hub_weights.bias'))).numpy()
        released.append(pdist(rep,'cosine'))
    human_norm=train.corrected_human_dataset().values[:,:2541]
    geometry=[]
    for c,hub in hubs.items():
        d=pdist(hub,'cosine');assert np.isfinite(d).all()
        ref=np.mean(human_rdms[1:] if c=='human_reference_seed0' else human_rdms,axis=0)
        geometry.append(dict(condition=c,human_hub_rho=float(spearmanr(d,ref).statistic),
                             released_hub_rho=float(spearmanr(d,np.mean(released,axis=0)).statistic),
                             human_norm_rho=float(spearmanr(d,pdist(human_norm,'cosine')).statistic)))
    pd.DataFrame(geometry).to_csv(args.output/'geometry.csv',index=False)
    from isc_cleanroom_independent_scoring import cosine_matrix,score_trials
    from .isc_remediation import mapping_variants,CONFIG
    from .luna_stage1_figures import original_trials,summarize_trials
    trial_path=source/'data/leuven_triplets_meanagree.csv';trials=original_trials(trial_path)
    metadata=pd.read_csv(source/'data/leuven_size.csv');assert metadata.name.tolist()==names
    variants={str(i):dict(label=label,indices=mapping) for i,(label,mapping) in enumerate(mapping_variants(metadata,set(trials[['head','O1','O2']].values.ravel())))}
    aliases=root/json.loads(CONFIG.read_text())['aliases']
    hashes[str(CONFIG.relative_to(project))]=sha256_file(CONFIG);hashes[str(aliases.relative_to(project))]=sha256_file(aliases)
    rows=[]
    for c,hub in hubs.items():rows.extend(score_trials(cosine_matrix(hub),trials.to_dict('records'),variants,c,0))
    predictions=pd.DataFrame(rows);predictions.to_csv(args.output/'human_triplet_predictions.csv',index=False)
    summarize_trials(predictions,repetitions=1000).to_csv(args.output/'human_triplet_summary.csv',index=False)
    write_json(args.output/'mapping_variants.json',variants)
    assert all(sha256_file(project/p)==h for p,h in hashes.items())
    sys.path.insert(0,str(args.plot_dependency_dir))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .report_results import save_figure
    g=pd.DataFrame(geometry).set_index('condition');summary=summarize_trials(predictions,repetitions=1000)
    fig,axes=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
    for ax,metric,title in zip(axes[:2],['human_hub_rho','released_hub_rho'],['Human-trained hub agreement','Released ISC hub agreement']):
        ax.bar(g.index,g[metric],color=[plt.get_cmap('tab10')(i) for i in range(len(g))]);ax.set(title=title,ylabel='RDM Spearman rho');ax.tick_params(axis='x',labelrotation=60)
    for c,group in summary.groupby('condition'):
        axes[2].plot(group.variant,group.agreement,'o-',label=c)
    axes[2].set(title='Original human triplets',xlabel='Frozen mapping variant',ylabel='Majority-choice agreement')
    axes[2].legend(fontsize=7,loc='upper left',bbox_to_anchor=(1.02,1))
    fig.suptitle('ISC V3-B compact pilot: one seed; 350 objects; no ISC-CI training',fontsize=12)
    save_figure(fig,'pilot_comparison',args.output/'figures')
    write_json(args.output/'manifest.json',dict(complete=True,protocol=protocol,source_hashes=hashes,
        source_preservation=True,new_models=len(selections),reused_v3_models=1,task_labels_reused=True,
        implementation_sha256=sha256_file(Path(__file__)),
        outputs={str(p.relative_to(args.output)):sha256_file(p) for p in args.output.rglob('*') if p.is_file()}))

