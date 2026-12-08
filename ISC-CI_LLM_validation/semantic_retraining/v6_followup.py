"""Frozen-design primitives for the V6 follow-up; no paid transport."""
import json
from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd

from . import v6_training as prior

ROOT = prior.ROOT
OUTPUT = ROOT / 'artifacts/v6_followup_20261208_v1'
REPORT = ROOT / 'reports/v6_followup_20261208_v1'
SEED = 20261209
NOVA_COMMIT = 'f79c0936fbdff695bf7d33d018b050603466b324'


def normalized_name(value):
    return ' '.join(unicodedata.normalize('NFC', str(value)).casefold().split())


def exact_mapping(source, target):
    lookup = {}
    for index, value in enumerate(target):
        lookup.setdefault(normalized_name(value), []).append(index)
    records = []
    for index, value in enumerate(source):
        found = lookup.get(normalized_name(value), [])
        records.append(dict(source_index=index, source_name=value,
                            status='exact' if len(found) == 1 else 'ambiguous' if found else 'missing',
                            target_index=found[0] if len(found) == 1 else None,
                            target_candidates=json.dumps([target[i] for i in found])))
    return pd.DataFrame(records)


def grouped_feature_ids(task):
    if task in [0, 1, 2, 3]: return 'taxonomic'
    if task in [5, 21, 24, 27]: return 'functional'
    if task in [15, 18, 19, 20, 22, 23, 25, 26, 28, 30, 31, 32]: return 'thematic_relational'
    if task in [6, 7, 8, 9, 10, 11, 12, 13, 14, 29]: return 'physical'
    return 'abstract_evaluative'


def nested_completion(base, added, strata, seed):
    base, added = np.asarray(base, bool), np.asarray(added, bool)
    if base.shape != added.shape or (base & added).any() or np.shape(strata) != base.shape:
        raise ValueError('Disjoint additions and aligned strata required')
    rng = np.random.default_rng(seed)
    cells = np.flatnonzero(added)
    keys = np.asarray(strata).ravel()[cells]
    # Interleave normalized within-stratum ranks: fixed ordering guarantees nesting.
    priority = np.empty(len(cells))
    for key in np.unique(keys):
        ids = np.flatnonzero(keys == key)
        priority[rng.permutation(ids)] = (np.arange(len(ids)) + .5) / len(ids)
    order = cells[np.lexsort((rng.random(len(cells)), priority))]
    result = {}
    for fraction in [0., .25, .5, .75, 1.]:
        matrix = base.copy()
        matrix.ravel()[order[:round(len(order) * fraction)]] = True
        result[fraction] = matrix
    return result


def random_additions(base, added, pool, mode, seed):
    base, added, pool = map(lambda x: np.asarray(x, bool), [base, added, pool])
    if base.shape != added.shape or base.shape != pool.shape or (added & base).any():
        raise ValueError('Aligned disjoint original/additional targets required')
    if mode not in ['global', 'k10']: raise ValueError('Unknown null mode')
    eligible = (~base) if mode == 'global' else (pool & ~base)
    cells = np.flatnonzero(eligible)
    if len(cells) < added.sum(): raise ValueError('Insufficient eligible null cells')
    result = np.zeros_like(base)
    result.flat[np.random.default_rng(seed).choice(cells, size=int(added.sum()), replace=False)] = True
    return result


def crossed_jobs():
    jobs = []
    for encoder, context in [('v5_nli', 'v6_k10'), ('v6_k10', 'v5_nli'),
                             ('human', 'v6_k10'), ('v6_k10', 'human')]:
        for minimum in ([4] if 'human' in [encoder, context] else [4, 1]):
            for seed in range(4):
                jobs.append(dict(encoder=encoder, context=context, minimum=minimum, seed=seed,
                                 condition=f'{encoder}__{context}_min{minimum}'))
    return jobs


def heldout_split(cells, seed):
    rng = np.random.default_rng(seed)
    result = cells.copy()
    assignments = []
    for column in ['object_id', 'feature_id']:
        ids = rng.permutation(sorted(set(cells[column])))
        n = len(ids)
        lookup = {value: 'train' if i < int(.5*n) else 'development' if i < int(.75*n) else 'test'
                  for i, value in enumerate(ids)}
        assignments.append(result[column].map(lookup))
    result['split'] = np.where(assignments[0] == assignments[1], assignments[0], 'cross_partition_excluded')
    result.loc[~result.state.isin([2, 3]), 'split'] = 'excluded'
    result.loc[result.state.eq(4), 'split'] = 'uncertain'
    return result


def stratified_feature_sample(frame, size, seed):
    if frame.feature_id.duplicated().any() or size < frame.stratum.nunique():
        raise ValueError('Unique feature IDs and at least one sample per stratum required')
    rng = np.random.default_rng(seed)
    groups = [(key, group) for key, group in frame.groupby('stratum', sort=True)]
    allocation = {key: 0 for key, _ in groups}
    for _ in range(min(size, len(frame))):
        eligible = [(key, group) for key, group in groups if allocation[key] < len(group)]
        key, _ = min(eligible, key=lambda pair: (allocation[pair[0]], str(pair[0])))
        allocation[key] += 1
    rows = []
    for key, group in groups:
        sample = group.iloc[rng.choice(len(group), allocation[key], replace=False)].copy()
        sample['stratum_population'] = len(group)
        sample['stratum_sample'] = allocation[key]
        sample['inclusion_probability'] = allocation[key] / len(group)
        rows.append(sample)
    return pd.concat(rows, ignore_index=True)


def inputs():
    out, report = prior.locations()
    prior.verify(json.loads((out / 'source_hashes.json').read_text()))
    matrices = {c: pd.read_csv(out / 'data' / f'{c}.csv', index_col=0).astype(np.int8)
                for c in prior.config()['conditions']}
    baseline = matrices['v5_nli']
    for matrix in matrices.values():
        if not matrix.index.equals(baseline.index) or not matrix.columns.equals(baseline.columns):
            raise ValueError('Original object/feature inventory changed')
    objects = pd.read_csv(prior.PROJECT / 'configs/stage1_collection/objects_template.csv')
    labels = pd.read_csv(out / 'task_labels/canonical_tasks.csv').set_index('feature_id').loc[baseline.columns].rename_axis('feature_id').reset_index()
    projection = pd.read_csv(out / 'release_projection.csv')
    if objects.object_id.tolist() != baseline.index.tolist(): raise ValueError('Object identity mismatch')
    return matrices, objects, labels, projection


def save_manifest(directory, sources=()):
    directory = Path(directory)
    prior.io.freeze(directory / 'manifest.json', dict(complete=True, no_paid_calls=True,
        sources={str(p): prior.io.sha(Path(p)) for p in sources},
        files={str(p): prior.io.sha(p) for p in directory.rglob('*') if p.is_file() and p.name != 'manifest.json'}))


def complete(directory):
    marker = Path(directory) / 'manifest.json'
    if not marker.exists():
        Path(directory).mkdir(parents=True, exist_ok=True)
        return False
    record = json.loads(marker.read_text())
    prior.verify({**record['sources'], **record['files']})
    return True
