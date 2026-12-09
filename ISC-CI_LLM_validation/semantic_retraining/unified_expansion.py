"""Unified/expanded data preparation; native objectives and old outputs unchanged."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import nova_matched as previous
from .training_adapter import TaskDataset

ROOT = previous.ROOT
CONFIG = ROOT/'configs/unified_expanded.json'


def config(): return json.loads(CONFIG.read_text())


def locations():
    cfg = config()
    return ROOT/cfg['output_directory'], ROOT/cfg['report_directory']


def contexts(matrix, indices, names, minimum, locked_ids=None):
    if minimum not in [1, 4] or len(indices) != len(names) or len(set(names)) != len(names):
        raise ValueError('Explicit unique context row identities and established cutoff required')
    if any(str(f).startswith('AUX:') for f in matrix.columns): raise ValueError('Auxiliary outputs are not context features')
    result = matrix.iloc[list(indices)].copy(); result.index = list(names)
    if locked_ids is None: result = result.loc[:, result.sum(0).ge(minimum)]
    else:
        if len(set(locked_ids)) != len(locked_ids) or not set(locked_ids) <= set(result.columns):
            raise ValueError('Locked context IDs must be unchanged semantic columns')
        result = result.loc[:, locked_ids]
        if result.sum(0).eq(0).any(): raise ValueError('Locked vocabulary contains unsupported features')
    return result.astype(np.int8)


def auxiliary_dataset(matrix, assignments, auxiliary):
    if auxiliary.object_id.tolist() != list(matrix.index): raise ValueError('Auxiliary object identity/order mismatch')
    n = len(matrix); values = np.zeros((n, 5+n), np.int8)
    for i, row in auxiliary.reset_index(drop=True).iterrows():
        for field, count, offset in [('size_label', 2, 0), ('category_label', 3, 2)]:
            value = row[field]
            if pd.isna(value): continue
            if not np.isfinite(value) or int(value) != value or not 0 <= value < count:
                raise ValueError('Invalid original-compatible auxiliary target: '+field)
            values[i, offset+int(value)] = 1
        values[i, 5+i] = 1
    names = [f'AUX:size:{i}' for i in range(2)]+[f'AUX:category:{i}' for i in range(3)]+['AUX:name:'+str(o) for o in matrix.index]
    full = pd.concat([matrix, pd.DataFrame(values, index=matrix.index, columns=names)], axis=1)
    tasks = {**assignments, **dict(zip(names, [33]*2+[34]*3+[35]*n))}
    return TaskDataset(full, tasks, 36)


def encoder_fingerprint(dataset):
    # Literal text IDs do not enter one-hot learning; their audited crosswalk is recorded separately.
    return hashlib.sha256(dataset.values.tobytes()+dataset.feature_tasks.tobytes()+dataset.pairs.tobytes()).hexdigest()


def original_auxiliary(objects):
    category = objects.category.map({'bird': 0, 'fish': 0, 'mammal': 0, 'reptile': 0, 'instrument': 1}).fillna(2).astype(int)
    return pd.DataFrame(dict(object_id=objects.object_id, size_label=objects['size'].astype(int), category_label=category,
        provenance='original_ISC_source_metadata', uncertain=False, source_verified=True))


def prepare_core():
    from .original_isc import original_dataset
    output, report = locations(); output.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    marker = output/'core_prepared.json'
    if marker.exists(): previous.previous.verify(json.loads((output/'core_sources.json').read_text())); return
    old, _ = previous.locations(); previous.prepare()
    metadata_path = previous.previous.PROJECT/'configs/stage1_collection/objects_template.csv'
    metadata = pd.read_csv(metadata_path); original = original_dataset(previous.previous.SOURCE, corrected=True)
    aux = original_auxiliary(metadata)
    matrices = output/'semantic_matrices'; matrices.mkdir(exist_ok=True)
    assignments = output/'task_labels'; assignments.mkdir(exist_ok=True)
    objects_dir = output/'objects'; objects_dir.mkdir(exist_ok=True)
    sources = [CONFIG, Path(__file__), metadata_path, old/'source_hashes.json', old/'labels/final/nova.csv', old/'labels/final/manifest.json']
    full_human = pd.DataFrame(original.values[:, :2541], index=metadata.object_id,
        columns=[f'H{i:04d}' for i in range(2541)])
    full_human.to_csv(matrices/'human350.csv')
    pd.DataFrame(dict(feature_id=full_human.columns, task_id=original.feature_tasks[:2541])).to_csv(assignments/'human350.csv', index=False)
    metadata.to_csv(objects_dir/'original350.csv', index=False); aux.to_csv(objects_dir/'original350_aux.csv', index=False)
    previous.previous.io.freeze(output/'original_training_pair_audit.json', dict(
        original_pairs=len(original), native_original_pair_fingerprint=encoder_fingerprint(original),
        reconstructed_pair_fingerprint=encoder_fingerprint(auxiliary_dataset(full_human,
            dict(zip(full_human.columns, map(int, original.feature_tasks[:2541]))), aux)),
        exact_size_category_targets=np.array_equal(auxiliary_dataset(full_human,
            dict(zip(full_human.columns, map(int, original.feature_tasks[:2541]))), aux).values[:, 2541:], original.values[:, 2541:]),
        original_pair_order_preserved_for_original_references=True))
    parent, _ = previous.previous.locations()
    for condition, source in [('v5350', 'v5_nli'), ('v6350', 'v6_k10')]:
        path = parent/'data'/f'{source}.csv'; frame = pd.read_csv(path, index_col=0).astype(np.int8)
        if frame.index.tolist() != metadata.object_id.tolist(): raise ValueError('Original350 source row identities differ')
        frame.to_csv(matrices/f'{condition}.csv'); sources.append(path)
        labels_path = parent/'task_labels/canonical_tasks.csv'
        labels = pd.read_csv(labels_path).set_index('feature_id').loc[frame.columns].reset_index()
        labels.to_csv(assignments/f'{condition}.csv', index=False)
    matched = pd.read_csv(old/'objects.csv'); matched.to_csv(objects_dir/'matched277.csv', index=False)
    original_auxiliary(matched).to_csv(objects_dir/'matched277_aux.csv', index=False)
    pd.read_csv(old/'projection.csv').to_csv(objects_dir/'restricted228.csv', index=False)
    pd.read_csv(parent/'release_projection.csv').to_csv(objects_dir/'historical293.csv', index=False)
    for condition in ['human', 'v5', 'v6', 'nova']:
        path = old/'stage1_matrices'/f'{condition}.csv'; frame = pd.read_csv(path, index_col=0).astype(np.int8)
        frame.to_csv(matrices/f'{condition}277.csv'); sources.append(path)
        path = old/'labels'/f'{condition}.csv' if condition != 'nova' else old/'labels/final/nova.csv'
        labels = pd.read_csv(path)
        if 'feature_id' not in labels and 'index' in labels: labels = labels.rename(columns={'index': 'feature_id'})
        labels.to_csv(assignments/f'{condition}277.csv', index=False); sources.append(path)
    nova = previous.load_nova(); descriptions = nova.columns.tolist()
    ids = ['N'+hashlib.sha256(d.encode()).hexdigest() for d in descriptions]
    catalog = pd.DataFrame(dict(feature_id=ids, description=descriptions,
        original_column=np.arange(len(ids)), prevalence_full=nova.sum(0).to_numpy(int)))
    catalog.to_csv(output/'nova_feature_inventory_all.csv', index=False)
    catalog[catalog.prevalence_full.eq(0)].to_csv(output/'nova_globally_empty_features.csv', index=False)
    nonempty = catalog[catalog.prevalence_full.gt(0)].copy()
    nonempty.to_csv(output/'nova_feature_inventory_nonempty.csv', index=False)
    nova.columns = ids; nova.index = [f'NOVA{i:04d}' for i in range(len(nova))]
    nova.loc[:, nonempty.feature_id].to_csv(matrices/'nova787.csv')
    prior = pd.read_csv(old/'labels/final/nova.csv')
    nova.loc[:, prior.feature_id].to_csv(matrices/'nova787_matched_vocab.csv')
    remaining = nonempty[~nonempty.feature_id.isin(prior.feature_id)]
    cache_path = previous.previous.PROJECT/'artifacts/isc_stage1_luna_automated_20261123_v2/finalized/classify/task_labels.csv'
    cache = pd.read_csv(cache_path); reuse = previous.reuse_labels(remaining, cache)
    reuse.to_csv(assignments/'nova_additional_reuse_audit.csv', index=False)
    extra = reuse[reuse.reuse_status.eq('exact_reuse')].copy()
    explanations = cache.drop_duplicates('description').set_index('description').explanation
    extra['explanation'] = extra.description.map(explanations)
    extra['provenance'] = 'exact_existing_description_reuse'
    prior = prior.copy(); prior['provenance'] = 'previous_completed_NOVA_label_preserved'
    known = pd.concat([prior, extra], ignore_index=True)
    known.to_csv(assignments/'nova_full_reused.csv', index=False)
    reuse[reuse.reuse_status.ne('exact_reuse')][['feature_id', 'description']].to_csv(assignments/'nova_unresolved.csv', index=False)
    mapping = pd.read_csv(old/'object_mapping.csv'); selected = mapping[mapping.include_primary].sort_values('source_index')
    original_by_nova = {int(r.target_index): int(r.source_index) for r in selected.itertuples()}
    full_objects = pd.DataFrame(dict(object_id=nova.index, nova_index=np.arange(len(nova)),
        original_nova_name=previous.load_nova().index.tolist()))
    full_objects['verified_original_index'] = full_objects.nova_index.map(original_by_nova)
    full_objects.to_csv(objects_dir/'nova787.csv', index=False)
    reused = []
    for row in full_objects.dropna(subset=['verified_original_index']).itertuples():
        record = aux.iloc[int(row.verified_original_index)].to_dict()
        record['source_original_object_id'] = record['object_id']; record['object_id'] = row.object_id
        record['original_nova_name'] = row.original_nova_name; reused.append(record)
    pd.DataFrame(reused).to_csv(objects_dir/'nova787_aux_reused.csv', index=False)
    pending = full_objects[full_objects.verified_original_index.isna()]
    pending.to_csv(objects_dir/'nova787_aux_pending.csv', index=False)
    prevalence = nova.sum(0).to_numpy(); informative = np.log((len(nova)+1)/(prevalence+1)); profiles = []
    for row in pending.itertuples():
        columns = np.flatnonzero(nova.iloc[row.nova_index].to_numpy())
        columns = columns[np.lexsort((columns, -informative[columns]))][:32]
        profiles.append(dict(object_id=row.object_id, original_nova_name=row.original_nova_name,
            verified_original_target_available=False,
            source_features=[dict(feature_id=ids[j], description=descriptions[j]) for j in columns]))
    previous.previous.io.freeze(objects_dir/'nova787_aux_profiles.json', profiles)
    original_sizes = pd.read_csv(previous.previous.SOURCE/'data/leuven_size.csv')
    previous.previous.io.freeze(report/'auxiliary_source_audit.json', dict(
        size_field='size_for_animal_instrument_dataset', size_outputs=2, category_outputs=3,
        category_rule='Source categories bird/fish/mammal/reptile=>0,instrument=>1,all other source categories=>2; source folk categories include squid under fish',
        size_not_equal_to_dining_table_rule=int((original_sizes.size_for_animal_instrument_dataset != original_sizes.size_biggerthan_diningroom_table).sum()),
        original_examples=original_sizes[original_sizes.name.isin(['orca', 'whale', 'cello', 'trombone', 'saxophone'])].to_dict('records'),
        verified_original_targets_reusable=len(reused), novel_auxiliary_objects=len(pending),
        novel_auxiliary_policy_pending=True, no_unverified_original_targets_imported=True))
    summary = dict(published_objects=len(nova), published_columns=len(catalog), globally_empty_columns=int(catalog.prevalence_full.eq(0).sum()),
        full_nonempty_features=len(nonempty), prior_labels=len(prior), exact_additional_reuse=len(extra),
        new_semantic_labels=int(reuse.reuse_status.ne('exact_reuse').sum()), novel_auxiliary_objects=len(pending),
        zero_columns_excluded_without_api_calls=True, no_matrix_memberships_changed=True, no_training_started=True)
    previous.previous.io.freeze(report/'preparation_inventory.json', summary)
    sources += [cache_path, previous.NOVA, parent/'task_labels/canonical_tasks.csv',
        previous.previous.SOURCE/'data/leuven_rum_nozeroes.ex', previous.previous.SOURCE/'data/leuven_size.csv']
    sources += list(matrices.glob('*.csv'))+list(assignments.glob('*.csv'))+list(objects_dir.glob('*'))
    previous.previous.io.freeze(output/'core_sources.json', {str(p): previous.previous.io.sha(p) for p in sources})
    previous.previous.io.freeze(marker, summary)


if __name__ == '__main__': prepare_core()
