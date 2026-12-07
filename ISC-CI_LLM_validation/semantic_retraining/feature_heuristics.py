"""Outcome-blind sampling of existing binary feature-generation records."""
import numpy as np
from scipy.sparse import csr_matrix

RULES = ('uniform', 'concise_uniform', 'concise_coverage', 'concise_coverage_soft')


def eligible_features(matrix, labels, concise=False):
    if not matrix.columns.is_unique or not labels.index.is_unique:
        raise ValueError('Feature IDs must be unique')
    if not np.isin(matrix.values, [0, 1]).all():
        raise ValueError('Expected binary source membership')
    aligned = labels.loc[matrix.columns]
    if aligned[['description', 'task_id']].isna().any().any():
        raise ValueError('Missing feature descriptions or task labels')
    # Only discard a lexical duplicate when task and every source membership agree.
    # Differing memberships or labels are retained, not silently merged/resolved.
    seen = set()
    result = []
    for i, (feature, row) in enumerate(aligned.iterrows()):
        text = ' '.join(str(row.description).lower().split())
        if not text or (concise and len(text.split()) > 8):
            continue
        key = (text, int(row.task_id), matrix.iloc[:, i].to_numpy().tobytes())
        if key not in seen:
            result.append(feature)
            seen.add(key)
    return result


def sample_features(matrix, labels, budget, seed, rule, object_quota=3, eligible=None):
    if rule not in RULES:
        raise ValueError('Unknown sampling rule')
    pool = eligible_features(matrix, labels, concise=rule != 'uniform') if eligible is None else list(eligible)
    if budget < 1 or budget > len(pool):
        raise ValueError('Feature budget outside eligible inventory')
    rng = np.random.default_rng(seed)
    values = matrix.loc[:, pool].to_numpy(dtype=np.int16)
    tasks = labels.loc[pool, 'task_id'].to_numpy(dtype=int)
    task_inventory = np.sort(labels.loc[matrix.columns, 'task_id'].unique())
    selected = np.zeros(len(pool), dtype=bool)
    coverage = np.zeros(len(matrix), dtype=int)
    represented = set()
    quota_selected = 0
    if 'coverage' in rule:
        sparse = csr_matrix(values.T)
        for _ in range(budget):
            deficits = (coverage < object_quota).astype(float)
            gain = np.asarray(sparse @ deficits).ravel()
            gain += np.array([t not in represented for t in tasks])
            gain[selected] = -1
            best = gain.max()
            if best <= 0:
                break
            j = int(rng.choice(np.flatnonzero(gain == best)))
            selected[j] = True
            coverage += values[:, j]
            represented.add(tasks[j])
            quota_selected += 1
    remaining = np.flatnonzero(~selected)
    n = budget - int(selected.sum())
    if n:
        weights = None
        if rule.endswith('_soft'):
            weights = 1 + np.log1p(values[:, remaining].sum(axis=0))
            weights = weights / weights.sum()
        selected[rng.choice(remaining, n, replace=False, p=weights)] = True
    selected_ids = set(np.array(pool)[selected])
    fields = [f for f in matrix.columns if f in selected_ids]
    final = matrix.loc[:, fields].sum(axis=1).to_numpy()
    retained_tasks = set(labels.loc[fields, 'task_id'])
    return fields, dict(eligible_features=len(pool), selected_features=len(fields),
        coverage_stage_features=quota_selected, object_quota=object_quota,
        empty_objects=int((final == 0).sum()), objects_below_quota=int((final < object_quota).sum()),
        min_object_features=int(final.min()), median_object_features=float(np.median(final)),
        missing_tasks=[int(t) for t in task_inventory if t not in retained_tasks])
