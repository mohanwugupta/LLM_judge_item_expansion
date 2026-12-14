"""Functional-control metrics and train-only predictive identities."""
import numpy as np
from .experience_math import Experience


def error_decomposition(p, exact, x, z):
    p, exact, x, z = [np.asarray(v, dtype=float) for v in (p, exact, x, z)]
    context = (p-exact) @ x.T
    membership = p @ (z-x).T
    return dict(total=context+membership, context=context, membership=membership,
                squared=(context+membership)**2, context_squared=context**2,
                membership_squared=membership**2, cross=2*context*membership)


def error_moments(errors, rank=8, shrinkage=.5, weights=None):
    e = np.asarray(errors, dtype=float)
    if e.ndim != 2 or not len(e) or not np.isfinite(e).all():
        raise ValueError('Finite nonempty query-by-feature errors required')
    if not 0 <= shrinkage <= 1 or rank < 0:
        raise ValueError('Invalid covariance regularization')
    w=np.ones(len(e))/len(e) if weights is None else np.asarray(weights,float)
    if w.shape!=(len(e),) or not np.isfinite(w).all() or (w<0).any() or w.sum()<=0:
        raise ValueError('Nonnegative finite query weights required')
    w=w/w.sum(); bias=w@e; centered=e-bias
    # Query-space SVD avoids allocating a feature-by-feature covariance matrix.
    _, singular, axes = np.linalg.svd(centered*np.sqrt(w[:,None]), full_matrices=False)
    r = min(rank, len(singular))
    factor = axes[:r].T * singular[:r] * np.sqrt(shrinkage)
    return dict(bias=bias, diagonal=(1-shrinkage)*(w@(centered**2)),
                factor=factor, queries=len(e), rank=r, shrinkage=shrinkage,
                effective_queries=float(1/(w@w)))


def weighted_error_prediction(p, moments):
    p = np.asarray(p, dtype=float)
    return ((p @ moments['bias'])**2 + (p**2) @ moments['diagonal'] +
            np.sum((p @ moments['factor'])**2, axis=-1))


def training_error_moments(x, z, train_rows, rank=8):
    rows = np.asarray(train_rows, dtype=int)
    if not len(rows) or len(np.unique(rows)) != len(rows):
        raise ValueError('Unique nonempty training queries required')
    result = error_moments(np.asarray(z)[rows]-np.asarray(x)[rows], rank=rank)
    return dict(result, training_query_count=len(rows))


def control_metrics(prediction, target, feature_tasks, cues):
    prediction = np.asarray(prediction, dtype=float); target = np.asarray(target, dtype=float)
    relevant = np.asarray(cues)[:, None] == np.asarray(feature_tasks)[None, :]
    positive = relevant & (target > 0); negative = relevant & (target == 0)
    irrelevant = ~relevant; active = prediction >= .5
    mean = lambda a, mask: float(a[mask].mean()) if mask.any() else np.nan
    recall = mean(active, positive); false = mean(active, irrelevant)
    pos_brier = mean((prediction-target)**2, positive)
    neg_brier = mean((prediction-target)**2, negative)
    return dict(relevant_positive_recall=recall,
                relevant_balanced_brier=float(np.nanmean([pos_brier, neg_brier])),
                relevant_brier=mean((prediction-target)**2, relevant),
                irrelevant_false_activation=false,
                irrelevant_mean_activation=mean(prediction, irrelevant),
                trivial_suppression=bool(np.isfinite(recall) and recall == 0),
                retrieval_suppression_score=float(np.sqrt(recall*(1-false))))


def pair_holdout(pairs, fraction, seed):
    pairs = np.asarray(pairs, dtype=int)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or not 0 < fraction < 1:
        raise ValueError('Object/task pairs and a proper holdout fraction required')
    counts = [dict(zip(*np.unique(pairs[:, k], return_counts=True))) for k in range(2)]
    test = []; goal = round(fraction*len(pairs))
    for i in np.random.default_rng(seed).permutation(len(pairs)):
        if all(counts[k][pairs[i, k]] > 1 for k in range(2)):
            test.append(int(i))
            for k in range(2):
                counts[k][pairs[i, k]] -= 1
        if len(test) == goal:
            break
    if len(test) != goal:
        raise ValueError('Requested holdout cannot retain object/task training coverage')
    return dict(train=sorted(set(range(len(pairs)))-set(test)), test=sorted(test))


def premise_extension(x, a, b, query):
    if a == b:
        raise ValueError('Premises must be distinct')
    experience = Experience(x)
    one = experience.infer([a]); two = experience.infer([a, b])
    if one['status'] != 'defined' or two['status'] != 'defined':
        return dict(status='zero_joint_evidence', difference=np.nan,
                    covariance=np.nan, mean_reweighting=0.)
    n = experience.n
    ratio = np.divide(experience.size_mass[2], experience.size_mass[1],
                      out=np.zeros_like(n), where=experience.size_mass[1] > 0)
    reweight = np.divide(np.asarray(x)[b]*ratio, n-1,
                         out=np.zeros_like(n), where=n > 1)
    p = one['posterior']; v = np.asarray(x)[query]; mean = float(p @ reweight)
    covariance = float(p @ (v*reweight) - (p @ v)*mean)
    return dict(status='defined', difference=float((two['posterior']-p) @ v),
                covariance=covariance, mean_reweighting=mean,
                singleton_only_contexts_removed=int(np.sum((p > 0) & (n == 1))))
