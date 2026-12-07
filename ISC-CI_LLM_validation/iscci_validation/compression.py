"""Offline column selection and geometry diagnostics; never alter judgments."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata


def cosine_geometry(values):
    x = np.asarray(values, dtype=np.float32)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('Expected a finite object-by-feature matrix')
    # Use the released scorer's pdist path: alternative dot-product arithmetic
    # can split exact binary-profile ties and subtly alter Spearman ranks.
    out = 1 - squareform(pdist(x, metric='cosine'))
    empty = np.einsum('ij,ij->i', x, x) == 0
    out[empty, :] = np.nan
    out[:, empty] = np.nan
    return out


def _rho(a, b):
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 3:
        return np.nan
    ar, br = rankdata(a[valid]), rankdata(b[valid])
    if np.ptp(ar) == 0 or np.ptp(br) == 0:
        return np.nan
    return float(np.corrcoef(ar, br)[0, 1])


def _neighbor_overlap(sim, reference, k=5):
    scores = []
    for i in range(len(sim)):
        valid = np.flatnonzero(np.isfinite(sim[i]) & np.isfinite(reference[i]))
        valid = valid[valid != i]
        if not len(valid):
            continue
        top = min(k, len(valid))
        a = valid[np.argsort(-sim[i, valid], kind='stable')[:top]]
        b = valid[np.argsort(-reference[i, valid], kind='stable')[:top]]
        scores.append(len(np.intersect1d(a, b)) / top)
    return float(np.mean(scores)) if scores else np.nan


def geometry_metrics(sim, human, complete, categories):
    i, j = np.triu_indices(len(sim), 1)
    a, h, c = sim[i, j], human[i, j], complete[i, j]
    valid = np.isfinite(a) & np.isfinite(h) & np.isfinite(c)
    within = np.asarray(categories)[i] == np.asarray(categories)[j]
    return dict(
        human_rho=_rho(a, h), v4_rho=_rho(a, c),
        delta_human_rho=_rho(a, h) - _rho(c, h),
        within_category_human_rho=_rho(a[within], h[within]),
        within_category_v4_rho=_rho(a[within], c[within]),
        v4_cosine_mae=float(np.mean(np.abs(a[valid] - c[valid]))) if valid.any() else np.nan,
        finite_pair_fraction=float(valid.mean()), finite_pairs=int(valid.sum()),
        zero_feature_objects=int(np.isnan(np.diag(sim)).sum()),
        human_neighbor_overlap=_neighbor_overlap(sim, human),
        v4_neighbor_overlap=_neighbor_overlap(sim, complete),
    )


def object_bootstrap(sim, human, complete, *, repetitions=200, seed=0):
    """Paired object bootstrap, excluding all copies of the same source object."""
    rng = np.random.default_rng(seed)
    i, j = np.triu_indices(len(sim), 1)
    rows = []
    for _ in range(repetitions):
        draw = rng.integers(0, len(sim), len(sim))
        left, right = draw[i], draw[j]
        distinct = left != right
        left, right = left[distinct], right[distinct]
        rho = _rho(sim[left, right], human[left, right])
        native = _rho(complete[left, right], human[left, right])
        rows.append((rho, rho - native))
    result = {}
    for col, name in enumerate(('human_rho', 'delta_human_rho')):
        values = np.asarray(rows)[:, col]
        values = values[np.isfinite(values)]
        bounds = np.quantile(values, [.025, .975]) if len(values) else [np.nan, np.nan]
        result.update({name + '_ci_low': float(bounds[0]),
                       name + '_ci_high': float(bounds[1])})
    return result


def ranked_order(score, ids):
    score = np.asarray(score, dtype=float)
    if not np.isfinite(score).all():
        raise ValueError('Ranking scores must be finite')
    return np.lexsort((np.asarray(ids).astype(str), -score))


def sample_order(count, seed, weights=None):
    rng = np.random.default_rng(seed)
    if weights is None:
        return rng.permutation(count)
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (count,) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('Invalid sampling weights')
    eligible = np.flatnonzero(weights > 0)
    keys = -np.log(np.maximum(rng.random(len(eligible)), np.finfo(float).tiny)) / weights[eligible]
    return eligible[np.argsort(keys, kind='stable')]


def balanced_order(priority, strata):
    groups = {}
    for i in priority:
        groups.setdefault(int(strata[i]), []).append(int(i))
    rows = []
    for position in range(max(map(len, groups.values()), default=0)):
        rows.extend(group[position] for group in groups.values() if position < len(group))
    return np.asarray(rows, dtype=np.int64)


def profile_representatives(training_values, priority):
    packed = np.packbits(np.asarray(training_values, dtype=np.uint8)[:, priority].T, axis=1)
    _, first = np.unique(packed, axis=0, return_index=True)
    return np.asarray(priority)[np.sort(first)]


def leverage_weights(training_values, rank=32):
    """Top-rank centered column leverage; only nonhuman training rows are used."""
    if rank < 1:
        raise ValueError('rank must be positive')
    x = np.asarray(training_values, dtype=np.float32)
    x = x - x.mean(axis=0, keepdims=True)
    eigenvalues, vectors = np.linalg.eigh((x @ x.T).astype(np.float64))
    positive = np.flatnonzero(eigenvalues > max(float(eigenvalues[-1]), 1) * 1e-8)[-rank:]
    if not len(positive):
        return np.zeros(x.shape[1])
    projected = vectors[:, positive].T @ x
    scores = np.sum(projected ** 2 / eigenvalues[positive, None], axis=0)
    return scores / scores.sum()


def selection_plan(values, metadata, categories, training_rows):
    """No human target argument; membership-based choices see only training rows."""
    x = np.asarray(values)[training_rows].astype(np.float32)
    ids = np.asarray(metadata['candidate_id']).astype(str)
    recurrence = np.asarray(metadata['n_independent_responses'], dtype=float)
    source_words = np.asarray(metadata['n_source_words'], dtype=float)
    priority = np.lexsort((ids, -source_words, -recurrence))
    short = priority[np.asarray(metadata['token_count'])[priority] <= 8]
    prevalence_bin = np.digitize(x.mean(0), [.02, .05, .1, .2, .4, .6, .8])
    groups = np.asarray(categories)[training_rows]
    names = np.unique(groups)
    rates = np.vstack([x[groups == name].mean(0) for name in names])
    dominant = rates.argmax(0)
    ties = (rates == rates.max(0)).sum(0) > 1
    dominant[ties] = len(names)
    strata = dominant * 8 + prevalence_bin
    leverage = leverage_weights(x, rank=32)
    # A fixed uniform mixture avoids excluding directions outside the low-rank basis.
    leverage = .9 * leverage + .1 / x.shape[1]
    return dict(recurrence=priority, short_recurrence=short,
                balanced_recurrence=balanced_order(priority, strata),
                representatives=profile_representatives(x, priority),
                concise_pool=np.flatnonzero((np.asarray(metadata['token_count']) <= 8) & (recurrence >= 2)),
                moderate_pool=np.flatnonzero((x.mean(0) >= .02) & (x.mean(0) <= .5)),
                leverage=leverage)
