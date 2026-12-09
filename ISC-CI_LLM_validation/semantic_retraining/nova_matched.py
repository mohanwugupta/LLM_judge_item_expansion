"""Matched NOVA/Leuven preparation, identity safeguards and coverage freezing."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import v6_training as previous
from . import v6_followup as followup
from .training_adapter import TaskDataset

ROOT = previous.ROOT
CONFIG = ROOT/'configs/nova_matched.json'
NOVA = followup.OUTPUT/'external/nova/verified_matrix_cogsci2025.csv'


def config(): return json.loads(CONFIG.read_text())


def locations():
    cfg = config()
    return ROOT/cfg['output_directory'], ROOT/cfg['report_directory']


def matched_projection(mapping, projection):
    selected = mapping[mapping.include_primary].sort_values('source_index')
    compact = {int(index): i for i, index in enumerate(selected.source_index)}
    result = projection[projection.independently_verified & projection.original_index.isin(compact)].copy()
    if result.original_index.duplicated().any() or result.current_object.duplicated().any():
        raise ValueError('Only unique independently verified original objects may project')
    result['matched_index'] = result.original_index.map(compact).astype(int)
    return result.reset_index(drop=True)


STIMULUS_COLUMNS = {'Premise 1', 'Premise 2', 'Premise 3', 'Conclusion', 'Conclusion 1',
    'Conclusion 2', 'Distractor 1', 'Distractor 2'} | {
    f'Argument {a}-{p}' for a in [1, 2] for p in ['Premise 1', 'Premise 2', 'Conclusion']}


def required_stimuli(row):
    return {str(row[key]) for key in STIMULUS_COLUMNS if key in row and pd.notna(row[key]) and str(row[key]).strip()}


def eligibility(row, names):
    missing = sorted(required_stimuli(row)-set(names))
    return not missing, missing


def reuse_labels(features, existing):
    if features.feature_id.duplicated().any() or features.description.duplicated().any():
        raise ValueError('Unique exact feature identities/descriptions required')
    groups = {description: part for description, part in existing.groupby('description', sort=False)}
    records = []
    for feature in features.itertuples():
        part = groups.get(feature.description)
        record = dict(feature_id=feature.feature_id, description=feature.description, task_id=None,
            reuse_status='unresolved', uncertain=None, out_of_inventory=None,
            human_validated=False, automated=True, original_numeric_correspondence=False)
        if part is not None:
            tasks = pd.to_numeric(part.task_id, errors='coerce')
            if tasks.notna().all() and tasks.between(0, 32).all() and (tasks % 1 == 0).all() and tasks.nunique() == 1:
                record.update(task_id=int(tasks.iloc[0]), reuse_status='exact_reuse',
                    uncertain=bool(part.uncertain.any()), out_of_inventory=bool(part.out_of_inventory.any()),
                    cache_rows=len(part), cache_feature_ids=','.join(map(str, part.feature_id)) if 'feature_id' in part else '')
            else: record['reuse_status'] = 'conflicting_cached_labels'
        records.append(record)
    return pd.DataFrame(records)


def matched_dataset(semantic, assignments, objects):
    if list(semantic.index) != objects.object_id.tolist() or not objects.object_id.is_unique:
        raise ValueError('Matched semantic and metadata order differ')
    n = len(objects); aux = np.zeros((n, 5+n), np.int8)
    for i, row in enumerate(objects.to_dict('records')):
        aux[i, int(bool(int(row['size'])))] = 1
        category = 0 if row['category'] in ['bird', 'fish', 'mammal', 'reptile'] else 1 if row['category'] == 'instrument' else 2
        aux[i, 2+category] = 1; aux[i, 5+i] = 1
    fields = [f'AUX:size:{i}' for i in range(2)] + [f'AUX:category:{i}' for i in range(3)] + ['AUX:name:'+i for i in objects.object_id]
    matrix = pd.concat([semantic, pd.DataFrame(aux, index=semantic.index, columns=fields)], axis=1)
    tasks = {**assignments, **dict(zip(fields, [33]*2+[34]*3+[35]*n))}
    return TaskDataset(matrix, tasks, 36)


def load_nova(path=NOVA):
    with Path(path).open(newline='') as handle: header = next(csv.reader(handle))
    if len(set(header[1:])) != len(header)-1: raise ValueError('Duplicate NOVA feature headers must not be silently mangled')
    frame = pd.read_csv(path, index_col=0)
    if frame.shape != (787, 8202) or not frame.index.is_unique or frame.isna().any().any() or not np.isin(frame.values, [0, 1]).all():
        raise ValueError('Pinned NOVA shape, names, binary or missing-data integrity changed')
    return frame.astype(np.int8)


def freeze_coverage(objects):
    from iscci_validation.behavior import load_tasks, item_table, cross_validated_mapping
    from run_human_behavior_validation import simple_metrics
    output, report = locations(); directory = output/'evaluation'; directory.mkdir(exist_ok=True)
    tasks = load_tasks(previous.UPSTREAM/'data'); available = set(objects)
    all_items = []; coverage = []; distributions = []; kept_ids = set(); sources = []
    for task, data in tasks.items():
        items, _ = item_table(task, data)
        eligible = [eligibility(row, available) for row in items.to_dict('records')]
        items['eligible'] = [a for a, _ in eligible]
        items['missing_stimuli_json'] = [json.dumps(b) for _, b in eligible]
        all_items.append(items)
        kept_ids.update(items.loc[items.eligible, 'item_id'])
        raw_mask = [eligibility(row, available)[0] for row in data.to_dict('records')]
        data.loc[raw_mask].to_csv(directory/f'{task}_trials.csv', index=False)
        for dataset, group in items.groupby('dataset', dropna=False):
            coverage.append(dict(task=task, dataset=dataset, original_items=len(group),
                retained=int(group.eligible.sum()), excluded=int((~group.eligible).sum()),
                excluded_fraction=float((~group.eligible).mean()), reason='At least one original stimulus is not in the verified common228-object projection'))
            for included, part in group.groupby('eligible'):
                values = part.human.dropna()
                distributions.append(dict(task=task, dataset=dataset, retained=bool(included), items=len(part),
                    observed_items=len(values), human_mean=float(values.mean()), human_sd=float(values.std()),
                    human_median=float(values.median()), human_min=float(values.min()), human_max=float(values.max())))
    pd.concat(all_items, ignore_index=True).to_csv(directory/'all_original_items_with_eligibility.csv.gz', index=False)
    pd.DataFrame(coverage).to_csv(report/'behavioral_coverage.csv', index=False)
    pd.DataFrame(distributions).to_csv(report/'retained_excluded_human_distributions.csv', index=False)
    # Freeze the subset BEFORE consulting historical model scores or making any new predictions.
    previous.io.freeze(directory/'frozen_subset.json', dict(object_names=objects,
        retained_item_ids=sorted(kept_ids), subset_policy='Every original support,conclusion,query and distractor must be in the verified common domain; no imputation',
        selected_without_new_model_results=True, task_files={k: previous.io.sha(directory/f'{k}_trials.csv') for k in tasks}))
    historical_path = previous.locations()[1]/'stage2/all_behavior_items.csv.gz'
    historical = pd.read_csv(historical_path, low_memory=False)
    historical = historical[historical.item_id.isin(kept_ids) & historical.task.ne('phenomena')].copy()
    mapped = []
    for _, group in historical.groupby(['condition', 'seed']): mapped.append(cross_validated_mapping(group, folds=5))
    restricted = pd.concat(mapped, ignore_index=True)
    restricted.to_csv(report/'historical_predictions_common_items.csv.gz', index=False)
    simple_metrics(restricted).to_csv(report/'historical_common_item_metrics.csv', index=False)
    previous.io.freeze(report/'historical_policy.json', dict(
        semantic_training_objects=350, context_training_objects=293, new_semantic_objects=277, new_context_objects=228,
        only_evaluation_items_matched=True, cv_measurement_mapping_refit_on_retained_items=True,
        underlying_model_predictions_unchanged=True, historical_not_matched_domain_training=True))
    return [historical_path]


def prepare():
    output, report = locations(); output.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    if (output/'prepared.json').exists():
        previous.verify(json.loads((output/'source_hashes.json').read_text())); return
    mapping_path = followup.REPORT/'experiment2_identity_sensitivity/sense_ambiguity_mapping.csv'
    mapping = pd.read_csv(mapping_path)
    metadata_path = previous.PROJECT/'configs/stage1_collection/objects_template.csv'
    metadata = pd.read_csv(metadata_path)
    from .v6_followup_identity import identity_flags
    from .v6_followup import exact_mapping
    nova = load_nova()
    repeated = exact_mapping(metadata.original_name, nova.index.tolist())
    repeated = identity_flags(repeated, metadata)
    if not np.array_equal(mapping.include_primary, repeated.include_primary) or int(mapping.include_primary.sum()) != 277:
        raise ValueError('Original277-object identity audit not independently recovered')
    selection = mapping[mapping.include_primary].sort_values('source_index')
    original_indices = selection.source_index.to_numpy(int)
    objects = metadata.iloc[original_indices].copy().reset_index(drop=True)
    objects['original_index'] = original_indices
    from .original_isc import original_dataset
    human = original_dataset(previous.SOURCE, corrected=True)
    if human.object_ids != metadata.original_name.tolist(): raise ValueError('Original human name order differs from metadata')
    probe = matched_dataset(pd.DataFrame(np.ones((277, 1), np.int8), index=objects.object_id, columns=['fixture']), {'fixture': 0}, objects)
    if not np.array_equal(probe.values[:, 1:6], human.values[original_indices, 2541:2546]):
        raise ValueError('Restricted original size/category auxiliary targets differ')
    if not np.array_equal(probe.values[:, 6:], np.eye(277)): raise ValueError('Compact name target identity mismatch')
    parent, _ = previous.locations()
    projection_path = parent/'release_projection.csv'
    projection = matched_projection(mapping, pd.read_csv(projection_path))
    if len(projection) != 228: raise ValueError('Verified matched CI domain changed')
    objects.to_csv(output/'objects.csv', index=False); projection.to_csv(output/'projection.csv', index=False)
    mapping.to_csv(output/'object_mapping.csv', index=False)
    directory = output/'stage1_matrices'; directory.mkdir(exist_ok=True)
    labeldir = output/'labels'; labeldir.mkdir(exist_ok=True)
    frames = {'human': pd.DataFrame(human.values[original_indices, :2541], index=objects.object_id,
        columns=[f'H{i:04d}' for i in range(2541)])}
    human_tasks = dict(zip(frames['human'].columns, map(int, human.feature_tasks[:2541])))
    aliases = {'v5': 'v5_nli', 'v6': 'v6_k10', 'v6_random': 'v6_k10_random'}
    sources = [CONFIG, NOVA, mapping_path, metadata_path, projection_path,
               previous.SOURCE/'data/leuven_rum_nozeroes.ex', previous.SOURCE/'data/leuven_size.csv']
    cached_path = parent/'task_labels/canonical_tasks.csv'
    cached = pd.read_csv(cached_path).set_index('feature_id')
    for condition, source in aliases.items():
        path = parent/'data'/f'{source}.csv'; sources.append(path)
        frame = pd.read_csv(path, index_col=0).iloc[original_indices].astype(np.int8)
        if frame.index.tolist() != objects.object_id.tolist(): raise ValueError('Source object identities differ')
        frames[condition] = frame
    nova_columns = nova.columns.tolist()
    nova_ids = ['N'+hashlib.sha256(description.encode()).hexdigest() for description in nova_columns]
    n = nova.iloc[selection.target_index.to_numpy(int)].copy(); n.index = objects.object_id; n.columns = nova_ids
    frames['nova'] = n
    catalog = pd.DataFrame(dict(feature_id=nova_ids, description=nova_columns))
    inventory = []
    for condition, matrix in frames.items():
        keep = matrix.sum(0).gt(0); removed = matrix.columns[~keep].tolist(); matrix = matrix.loc[:, keep]
        frames[condition] = matrix
        matrix.to_csv(directory/f'{condition}.csv')
        inventory.append(dict(condition=condition, objects=len(matrix), original_features=len(keep),
            nonempty_features=matrix.shape[1], excluded_zero_positive_features=len(removed), positive_cells=int(matrix.values.sum())))
        previous.io.freeze(output/f'{condition}_excluded_empty_features.json', removed)
        if condition == 'human':
            pd.DataFrame(dict(feature_id=matrix.columns, task_id=[human_tasks[f] for f in matrix.columns],
                             provenance='Original ISC numeric feature-task assignments, not a named-class reconstruction')).to_csv(labeldir/'human.csv', index=False)
        elif condition in aliases:
            labels = cached.loc[matrix.columns].reset_index(); labels.to_csv(labeldir/f'{condition}.csv', index=False)
    catalog = catalog[catalog.feature_id.isin(frames['nova'].columns)].copy()
    catalog.to_csv(output/'nova_feature_inventory.csv', index=False)
    global_labels = previous.PROJECT/'artifacts/isc_stage1_luna_automated_20261123_v2/finalized/classify/task_labels.csv'
    reuse_labels(catalog, pd.read_csv(global_labels)).to_csv(labeldir/'nova_reuse_audit.csv', index=False)
    pd.DataFrame(inventory).to_csv(report/'stage1_inventory.csv', index=False)
    contexts = output/'contexts'; contexts.mkdir(exist_ok=True); context_stats = []
    counts_path = previous.UPSTREAM/'data/leuven_dataset/leuven_combined_features_consolidated.csv'
    counts = pd.read_csv(counts_path, index_col=0, encoding='ISO-8859-1')
    names = projection.current_object.tolist(); rows = projection.matched_index.to_numpy(int)
    for condition, matrix in frames.items():
        if condition == 'human': raw = counts.loc[names].gt(3).astype(np.int8)
        else: raw = matrix.iloc[rows].copy(); raw.index = names
        for minimum in [4, 1]:
            context = raw.loc[:, raw.sum(0).ge(minimum)].astype(np.int8)
            context.to_csv(contexts/f'{condition}_min{minimum}.csv')
            prevalence = context.sum(0)
            context_stats.append(dict(condition=condition, minimum=minimum, objects=len(context),
                features=context.shape[1], singleton_features=int(prevalence.eq(1).sum()),
                positive_cells=int(context.values.sum()), empty_objects=int(context.sum(1).eq(0).sum()),
                episodes_per_feature=400*1024/context.shape[1],
                expected_one_shot_fraction=.5+.5*float(prevalence.eq(1).mean()),
                human_rater_cutoff_strictly_greater_than=3 if condition == 'human' else None))
    context_stats = pd.DataFrame(context_stats); context_stats.to_csv(report/'context_inventory.csv', index=False)
    human_filtered = int(context_stats[(context_stats.condition == 'human') & (context_stats.minimum == 4)].features.iloc[0])
    for minimum in [4, 1]:
        features = int(context_stats[(context_stats.condition == 'nova') & (context_stats.minimum == minimum)].features.iloc[0])
        previous.io.freeze(report/f'exposure_sensitivity_min{minimum}.json', dict(
            nova_context_features=features, human_filtered_context_features=human_filtered,
            equivalent_epochs=400*features/human_filtered, primary_epochs=400,
            proposed_checkpoints=[400, 800, 1600], automatic_extension_authorized=False,
            interpretation='Fixed epochs are not equal per-feature exposure; do not launch full equivalent-duration training automatically'))
    sources += freeze_coverage(names)
    sources += [counts_path, cached_path, global_labels, Path(__file__), ROOT/'semantic_retraining/training_adapter.py',
                ROOT/'iscci_validation/behavior.py', ROOT/'iscci_validation/simulations.py']
    from iscci_validation.behavior import TASK_FILES
    sources += [previous.UPSTREAM/'data'/name for name in TASK_FILES.values()]
    sources += list(directory.glob('*.csv'))+list(contexts.glob('*.csv'))+[output/'evaluation/frozen_subset.json']
    previous.io.freeze(output/'source_hashes.json', {str(p): previous.io.sha(p) for p in sources})
    previous.io.freeze(output/'prepared.json', dict(complete=True, stage1_objects=277, stage2_objects=228,
        feature_sources=5, new_stage1_models=20, new_stage2_models=40,
        classification_gate='No paid classification authorized. Complete validated task labels required before training ANY new primary condition.',
        architecture='Original ISC with object input/name outputs consistently restricted277;36 tasks,64D hub,16D task,128D dependent',
        stage2_human='Original human response-count>3 cell rule, then common228 objects and >=4 or >=1 context prevalence',
        target_parser='Existing approved full-target correction, not the historical dropped-last-feature bug',
        nova_rows=787, paper_concepts=786, mismatch_unresolved=True, no_imputed_stimuli=True))
