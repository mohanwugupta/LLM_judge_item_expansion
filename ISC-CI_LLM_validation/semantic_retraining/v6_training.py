"""V6 full-domain preparation and frozen ISC40 -> ISC-CI400 training."""
from contextlib import chdir
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

from leuven_expansion import stage1_collection as io
from leuven_expansion import luna_automated_training as native
from leuven_expansion import luna_automated as auto

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parent
CONFIG=ROOT/'configs/v6_training.json'
GEN=PROJECT/'artifacts/isc_stage1_luna_automated_20261123_v2'
V5=ROOT/'artifacts/semantic_retraining_v5_consolidation_20261207_v3/bidirectional_nli'
V6=ROOT/'artifacts/semantic_retraining_v6_k10_collection_20261208_v2'
COLLECTION=ROOT/'reports/semantic_retraining_v6_k10_collection_20261208_v2'
PARENT=ROOT/'artifacts/semantic_retraining_full_domain40_matched_iscci_20261207_v3'
PARENT_REPORT=ROOT/'reports/semantic_retraining_full_domain40_matched_iscci_20261207_v3'
RARE=ROOT/'artifacts/semantic_retraining_no_prevalence_20261207_v1'
RARE_REPORT=ROOT/'reports/semantic_retraining_no_prevalence_20261207_v1'
SOURCE=ROOT/'upstream/IntegratedSemanticsControl'
UPSTREAM=ROOT/'upstream/IntegratedSemanticsControlContextInference'


def config():
    c=json.loads(CONFIG.read_text())
    if (c['stage1_epochs'],c['stage2_epochs'],c['seeds'],c['stage2_minimum_prevalence'])!=(40,400,[0,1,2,3],[4,1]):
        raise ValueError('Only frozen ISC40/CI400 four-seed two-cutoff study authorized')
    return c


def locations():
    c=config();return ROOT/c['output_directory'],ROOT/c['report_directory']


def verify(hashes):
    for path,digest in hashes.items():
        if io.sha(Path(path))!=digest:raise ValueError('Protected source changed: '+path)


def canonical_tasks(assignments,labels,feature_order):
    if labels.feature_id.duplicated().any():raise ValueError('Repeated source label IDs')
    merged=assignments.merge(labels,left_on='original_feature_id',right_on='feature_id',how='left',validate='many_to_one')
    if merged.task_id.isna().any():raise ValueError('Missing original member task labels')
    if not merged.original_description.eq(merged.description).all():raise ValueError('Existing label text differs')
    canonical=merged[merged.original_description.eq(merged.canonical_original_description)].copy()
    if canonical.cluster_id.duplicated().any() or set(canonical.cluster_id)!=set(feature_order):
        raise ValueError('Exactly one previously labeled canonical member required')
    canonical=canonical.set_index('cluster_id').loc[feature_order]
    task=canonical.task_id.astype(int)
    if not task.between(0,32).all():raise ValueError('Existing33-class numeric tasks required')
    groups=merged.groupby('cluster_id')
    return pd.DataFrame(dict(feature_id=feature_order,description=canonical.canonical_original_description.values,
        canonical_original_feature_id=canonical.original_feature_id.values,task_id=task.values,
        canonical_uncertain=canonical.uncertain.values.astype(bool),canonical_out_of_inventory=canonical.out_of_inventory.values.astype(bool),
        member_task_conflict=groups.task_id.nunique().reindex(feature_order).gt(1).values,
        member_task_ids=groups.task_id.apply(lambda v:','.join(map(str,sorted(set(map(int,v)))))).reindex(feature_order).values,
        policy='exact_existing_canonical_label_no_new_classification'))


def random_completion(additions,pool,seed,swaps_per_edge,max_proposals,row_weights=None,column_groups=None):
    x=np.asarray(additions,dtype=bool).copy();pool=np.asarray(pool,dtype=bool)
    if x.shape!=pool.shape or (x&~pool).any():raise ValueError('All additions must be in frozen eligible K10 pool')
    before=x.copy();weights=np.ones(len(x),dtype=int) if row_weights is None else np.asarray(row_weights)
    groups=np.zeros(x.shape[1],dtype=int) if column_groups is None else np.asarray(column_groups)
    pairs=[];commons=[]
    for i in range(len(x)):
        for j in range(i+1,len(x)):
            if weights[i]!=weights[j]:continue
            common=np.flatnonzero(pool[i]&pool[j])
            for group in np.unique(groups):
                part=common[groups[common]==group]
                if len(part)>=2:pairs.append((i,j));commons.append(part)
    rng=np.random.default_rng(seed);target=int(x.sum())*swaps_per_edge;accepted=0;proposals=0;trace=[]
    while pairs and accepted<target and proposals<max_proposals:
        index=int(rng.integers(len(pairs)));i,j=pairs[index];common=commons[index]
        a=common[x[i,common]&~x[j,common]];b=common[x[j,common]&~x[i,common]];proposals+=1
        if not len(a) or not len(b):continue
        f=int(a[int(rng.integers(len(a)))]);g=int(b[int(rng.integers(len(b)))])
        x[i,f]=False;x[j,g]=False;x[i,g]=True;x[j,f]=True;accepted+=1
        if accepted%max(1,target//10)==0:
            trace.append(dict(accepted=accepted,proposals=proposals,edge_fraction_changed=float((before&~x).sum()/max(1,before.sum()))))
    if not np.array_equal(before.sum(0),x.sum(0)) or not np.array_equal(before.sum(1),x.sum(1)) or not np.array_equal(weights@before,weights@x):
        raise ValueError('Degree-preserving null changed marginal counts')
    if any(not np.array_equal(before[:,groups==g].sum(1),x[:,groups==g].sum(1)) for g in np.unique(groups)):
        raise ValueError('Null changed within-retention-set row counts')
    return x,dict(seed=seed,target_swaps=target,accepted_swaps=accepted,proposals=proposals,
        static_eligible_row_pairs=len(pairs),edge_fraction_changed=float((before&~x).sum()/max(1,before.sum())),
        exact_object_margins=True,exact_feature_margins=True,exact_projected_feature_margins=True,trace=trace,
        exact_retention_stratum_row_margins=True,
        method='Uniform static eligible row-pair/retention-stratum; uniform checkerboard endpoints; symmetric reversible swaps. Finite chain, structural zeros and irreducibility not guaranteed; no claim of uniform independent null draw.',
        uncertainty='One frozen randomized matrix; four training seeds do not quantify random-matrix variability.')


def project_contexts(source,indices,names,minimum):
    if minimum not in [1,4] or len(indices)!=len(names) or len(set(names))!=len(names):raise ValueError('Frozen projection/retention required')
    result=source.iloc[indices].copy();result.index=names
    return result.loc[:,result.sum(0).ge(minimum)].astype(np.int8)


def prepare():
    output,report=locations()
    if (output/'protocol.json').exists():verify(json.loads((output/'source_hashes.json').read_text()));return
    c=config();output.mkdir(parents=True,exist_ok=True);report.mkdir(parents=True,exist_ok=True)
    from .human_study import require_baseline
    require_baseline(ROOT/'artifacts/semantic_retraining_human_behavior_20261103')
    for directory in [output/'data',output/'task_labels',output/'contexts']:directory.mkdir(exist_ok=True)
    completed=json.loads((COLLECTION/'manifest.json').read_text());verify({**completed['sources'],**completed['files']})
    quality=json.loads((V6/'quality_report.json').read_text())
    if not quality['complete'] or quality['association_status_counts'].get('missing',0):raise ValueError('Complete frozen V6 collection required')
    original=pd.read_csv(V5/'presence_matrix.csv',index_col=0).astype(np.int8)
    completed_matrix=pd.read_csv(COLLECTION/'provisional_positive_presence.csv',index_col=0).astype(np.int8)
    states=pd.read_csv(COLLECTION/'association_state_codes.csv',index_col=0).astype(np.int8)
    if not original.index.equals(completed_matrix.index) or not original.columns.equals(completed_matrix.columns):raise ValueError('Feature inventory/order changed')
    if not original.index.equals(states.index) or not original.columns.equals(states.columns) or not np.isin(states.values,range(6)).all():raise ValueError('Association-state provenance mismatch')
    if not np.array_equal(completed_matrix.values,original.values|states.eq(2).to_numpy(np.int8)):raise ValueError('Only explicit V6 positives may add targets')
    projections=pd.read_csv(PARENT/'release_projection.csv');indices=projections.original_index.to_numpy(int)
    names=projections.current_object.tolist()
    if len(indices)!=293 or len(set(indices))!=280 or int(projections.independently_verified.sum())!=266:raise ValueError('Original release projection changed')
    z=np.load(ROOT/'artifacts/semantic_retraining_v6_feasibility_20261208_v2/bidirectional_nli/candidate_pairs_name_category_k10.npz')
    pool=np.unpackbits(z['packed'],axis=1)[:,:int(z['shape'][1])].astype(bool)
    if not np.array_equal(pool,states.ge(2).values):raise ValueError('State coverage differs from frozen K10 shortlist')
    additions=completed_matrix.to_numpy(bool)&~original.to_numpy(bool)
    if int(additions.sum())!=50495 or (pool&original.to_numpy(bool)).any():raise ValueError('Frozen candidate/positive provenance mismatch')
    projected_counts=completed_matrix.iloc[indices].sum(0).to_numpy()
    strata=np.where(projected_counts>=4,2,np.where(projected_counts>0,1,0))
    randomized,randomization=random_completion(additions,pool,c['randomization_seed'],c['randomization_swaps_per_edge'],c['randomization_max_proposals'],np.bincount(indices,minlength=350),strata)
    matrices=dict(v5_nli=original,v6_k10=completed_matrix,
        v6_k10_random=pd.DataFrame((original.to_numpy(bool)|randomized).astype(np.int8),index=original.index,columns=original.columns))
    labels=canonical_tasks(pd.read_csv(V5/'assignments.csv'),pd.read_csv(GEN/'finalized/classify/task_labels.csv'),list(original.columns))
    labels.to_csv(output/'task_labels/canonical_tasks.csv',index=False)
    io.freeze(output/'task_labels/audit.json',dict(features=len(labels),missing_labels=0,new_paid_calls_required=0,
        uncertain=int(labels.canonical_uncertain.sum()),out_of_inventory=int(labels.canonical_out_of_inventory.sum()),
        member_conflicts=int(labels.member_task_conflict.sum()),policy=c['classification_policy'],all_automated_not_human_validated=True))
    projections.to_csv(output/'release_projection.csv',index=False)
    io.freeze(output/'randomization.json',randomization)
    np.savez_compressed(output/'random_completion.npz',added=randomized,candidate_pool=pool)
    counts=[]
    for condition,matrix in matrices.items():
        if not np.isin(matrix.values,[0,1]).all() or matrix.sum(0).eq(0).any() or matrix.shape!=(350,12715):raise ValueError('All nonempty original350-domain features required')
        matrix.to_csv(output/'data'/f'{condition}.csv',chunksize=350)
        for minimum in c['stage2_minimum_prevalence']:
            contexts=project_contexts(matrix,indices,names,minimum)
            contexts.to_csv(output/'contexts'/f'{condition}_min{minimum}.csv',chunksize=293)
            counts.append(dict(condition=condition,minimum=minimum,features=contexts.shape[1],positive_cells=int(contexts.values.sum()),
                singleton_features=int(contexts.sum(0).eq(1).sum()),empty_objects=int(contexts.sum(1).eq(0).sum())))
    for minimum in [1,4]:
        a=project_contexts(matrices['v6_k10'],indices,names,minimum);b=project_contexts(matrices['v6_k10_random'],indices,names,minimum)
        if not a.columns.equals(b.columns) or not np.array_equal(a.sum(0),b.sum(0)) or not np.array_equal(a.sum(1),b.sum(1)):
            raise ValueError('Random control changed projected targets or cutoff inventory')
    pd.DataFrame(counts).to_csv(report/'context_inventory.csv',index=False)
    from v5_consolidation_comparison import human_reference,matrix_metrics
    metadata=pd.read_csv(io.ASSETS/'objects_template.csv');human=human_reference(original.index.tolist(),metadata)
    pd.DataFrame([matrix_metrics(m,human,n) for n,m in matrices.items()]).to_csv(report/'feature_geometry.csv',index=False)
    paths=[CONFIG,Path(__file__),ROOT/'semantic_retraining/v6_training_evaluation.py',ROOT/'run_v6_training.py',
        ROOT/'semantic_retraining/v6_training_report.py',ROOT/'semantic_retraining/v6_training_publication.py',ROOT/'run_v6_full_study.py',
        V5/'assignments.csv',V5/'presence_matrix.csv',COLLECTION/'manifest.json',COLLECTION/'provisional_positive_presence.csv',
        COLLECTION/'association_state_codes.csv',V6/'item_predictions.csv.gz',GEN/'finalized/classify/task_labels.csv',
        PARENT/'release_projection.csv',ROOT/'configs/v4_human_behavior_validation.json',
        ROOT/'semantic_retraining/training_adapter.py',PROJECT/'leuven_expansion/luna_automated_training.py',
        ROOT/'semantic_retraining/luna_epoch_extension.py',ROOT/'semantic_retraining/capacity_exposure.py',
        ROOT/'semantic_retraining/rare_feature_sensitivity.py',ROOT/'iscci_validation/modeling.py',ROOT/'iscci_validation/training.py',
        ROOT/'semantic_retraining/luna_control_learning.py',ROOT/'semantic_retraining/training_adapter.py',
        ROOT/'semantic_retraining/original_isc.py',ROOT/'semantic_retraining/human_evaluation.py',
        ROOT/'run_human_behavior_validation.py',ROOT/'iscci_validation/behavior.py',ROOT/'iscci_validation/simulations.py',
        ROOT/'iscci_validation/behavior_fidelity.py',ROOT/'iscci_validation/evaluation.py',
        SOURCE/'data/leuven_triplets_meanagree.csv',
        ROOT/'reports/luna_stage1_comparison_20261124_v2/source_data/mapping_variants.json']
    from iscci_validation.behavior import TASK_FILES
    paths += [UPSTREAM/'data'/name for name in TASK_FILES.values()]+[UPSTREAM/'data/leuven_dataset/leuven_singular_to_plural.csv']
    paths += [SOURCE/n for n in auto.config()['original_isc_sha256']]
    paths += list((output/'data').glob('*.csv'))+list((output/'contexts').glob('*.csv'))+[output/'task_labels/canonical_tasks.csv',output/'randomization.json',output/'release_projection.csv']
    io.freeze(output/'source_hashes.json',{str(p):io.sha(p) for p in paths})
    io.freeze(output/'protocol.json',dict(config=c,stage1_models=12,stage2_models=24,stage1_objects=350,stage2_objects=293,
        semantic_tasks=33,auxiliary_tasks=3,original_auxiliary_outputs=355,semantic_features=12715,
        labels=c['classification_policy'],targets=c['target_policy'],random_control=randomization,
        hidden_coordinate_alignment=False,no_paid_calls=True,publication_only_after_complete=True))
    io.atomic_json(output/'status.json',dict(stage='prepared',complete=False))


def stage1(condition,seed):
    from . import luna_epoch_extension as extension
    output,_=locations();prepare();torch.set_num_threads(1)
    if condition not in config()['conditions'] or seed not in config()['seeds']:raise ValueError('Unapproved training job')
    folder=output/'stage1'/condition/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():verify(json.loads((folder/'complete.json').read_text())['files']);return
    labels=pd.read_csv(output/'task_labels/canonical_tasks.csv');assignments=dict(zip(labels.feature_id,map(int,labels.task_id)))
    matrix=pd.read_csv(output/'data'/f'{condition}.csv',index_col=0).astype(np.int8)
    dataset=native.dataset(matrix,assignments,auto.canonical_objects())
    x=dataset.inputs(np.arange(len(dataset)));y=dataset.targets(np.arange(len(dataset)))
    io.freeze(folder/'exposure.json',dataset.exposure())
    models=native.original_models();torch.manual_seed(seed);np.random.seed(seed)
    model=models.ISCModel(num_objects=350,num_output=y.shape[1],num_tasks=36,num_hub_hidden_units=64,
        num_task_context_units=16,num_context_dependent_hidden_units=128,biases=True,lr=.05,device='cpu')
    model.metrics=[];signature=dict(protocol=io.sha(output/'protocol.json'),condition=condition,seed=seed)
    epoch=0;history=[];started=time.monotonic()
    if (folder/'resume.pt').exists():epoch,history=extension.restore_resume(folder/'resume.pt',model,signature)
    else:history=[dict(epoch=0,**extension.diagnostics(model,x,y,12715))]
    with chdir(SOURCE):
        while epoch<40:
            model.train(x,y,epochs=1,batch_size=64);epoch+=1
            history.append(dict(epoch=epoch,**extension.diagnostics(model,x,y,12715)))
            pd.DataFrame(history).to_csv(folder/'learning_curves.csv',index=False)
            extension.save_resume(folder/'resume.pt',model,epoch,history,signature)
            print(json.dumps(dict(stage='isc',condition=condition,seed=seed,seconds=time.monotonic()-started,**history[-1])),flush=True)
    extension._torch_save(folder/'model.pt',model.state_dict())
    with torch.no_grad():values=model.get_context_independent_reps()
    if values.shape!=(350,64) or values.dtype!=np.float32 or not np.isfinite(values).all():raise ValueError('Invalid frozen sigmoid hub')
    np.savez_compressed(folder/'semantic_representations.npz',hub=values,object_ids=matrix.index.tolist())
    io.freeze(folder/'complete.json',dict(condition=condition,seed=seed,epochs=40,complete=True,
        files={str(folder/n):io.sha(folder/n) for n in ['model.pt','semantic_representations.npz','learning_curves.csv','exposure.json','resume.pt']}))
    verify(json.loads((output/'source_hashes.json').read_text()))


def stage2(condition,minimum,seed):
    from . import capacity_exposure as fitter
    from .transfer_embeddings import frozen_embedding,SETTINGS
    from iscci_validation.training import save_checkpoint,load_trained_model
    output,_=locations();prepare();torch.set_num_threads(1)
    if condition not in config()['conditions'] or minimum not in [1,4] or seed not in range(4):raise ValueError('Unapproved downstream job')
    label=f'{condition}_min{minimum}';folder=output/'stage2'/label/f'seed_{seed}'
    if (folder/'complete.json').exists():verify(json.loads((folder/'complete.json').read_text())['files']);return
    stage1_folder=output/'stage1'/condition/f'seed_{seed}';verify(json.loads((stage1_folder/'complete.json').read_text())['files'])
    matrix=pd.read_csv(output/'contexts'/f'{label}.csv',index_col=0).astype(np.int8)
    indices=pd.read_csv(output/'release_projection.csv').original_index.to_numpy(int)
    values=np.load(stage1_folder/'semantic_representations.npz')['hub'][indices].copy()
    embedding=frozen_embedding(values,list(matrix.index),list(matrix.index))
    folder.mkdir(parents=True,exist_ok=True)
    np.save(folder/'frozen_embeddings.npy',values)
    saved=sorted(folder.glob('epoch_*/training_state.pt'))
    resume=saved[-1] if saved else None
    model,metrics=fitter.fit(matrix,embedding,seed,128,400,directory=folder,milestones=tuple(range(25,401,25)),resume=resume)
    save_checkpoint(folder/'checkpoint.pt',model,matrix,label,seed,400,SETTINGS,
        dict(stage1_sha256=io.sha(stage1_folder/'model.pt'),minimum_prevalence=minimum,
             sampler='Existing RareFeatureDataset, exact native parity on eligible tasks',protocol=io.sha(output/'protocol.json')))
    metrics.to_csv(folder/'training_metrics.csv',index=False)
    loaded,_=load_trained_model(folder/'checkpoint.pt')
    if not torch.equal(loaded.input_to_independent.weight,embedding):raise ValueError('Semantic embeddings changed')
    io.freeze(folder/'complete.json',dict(complete=True,condition=condition,minimum=minimum,seed=seed,epochs=400,
        files={str(folder/n):io.sha(folder/n) for n in ['checkpoint.pt','training_metrics.csv','frozen_embeddings.npy']}))
    verify(json.loads((output/'source_hashes.json').read_text()))
