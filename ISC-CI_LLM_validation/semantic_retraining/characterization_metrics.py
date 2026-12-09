"""Finite-matrix descriptors; no cognitive training or probabilistic inference engine."""
import itertools
import math

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.special import xlogy


CELLS = np.array(list(itertools.product([0, 1], repeat=3)))


def binary_matrix(values):
    x = np.asarray(values)
    if x.ndim != 2 or not np.isfinite(x).all() or not np.isin(x, [0, 1]).all():
        raise ValueError('Finite binary object-by-feature matrix required')
    return x.astype(np.float64)


def entropy(probabilities, axis=None):
    p = np.asarray(probabilities, float)
    return -np.sum(xlogy(p, p)/np.log(2), axis=axis)


def binary_entropy(p):
    p = np.clip(np.asarray(p, float), 0, 1)
    return -(xlogy(p, p)+xlogy(1-p, 1-p))/np.log(2)


def pairwise_maxent(probabilities, tolerance=1e-10, max_iterations=10000):
    p = np.asarray(probabilities, float).reshape(2, 2, 2)
    if (p < 0).any() or not np.isclose(p.sum(), 1): raise ValueError('Normalized binary triple distribution required')
    q = np.full((2, 2, 2), 1/8)
    targets = [p.sum(axis=i) for i in range(3)]
    error = 1.
    for _ in range(max_iterations):
        for omitted in range(3):
            current = q.sum(axis=omitted)
            ratio = np.divide(targets[omitted], current, out=np.zeros_like(current), where=current > 0)
            shape = [2, 2, 2]; shape[omitted] = 1
            q *= ratio.reshape(shape)
            q /= q.sum()
        error = max(float(np.abs(q.sum(axis=i)-targets[i]).max()) for i in range(3))
        if error < tolerance: break
    return q.ravel(), error


def triple_information(probabilities):
    p = np.asarray(probabilities, float).reshape(2, 2, 2); q, error = pairwise_maxent(p)
    positive = p.ravel() > 0
    connected = np.sum(p.ravel()[positive]*np.log2(p.ravel()[positive]/q[positive]))
    # I(A;B|C) = H(A,C)+H(B,C)-H(C)-H(A,B,C); it need not be irreducible.
    cmi = entropy(p.sum(axis=1))+entropy(p.sum(axis=0))-entropy(p.sum(axis=(0, 1)))-entropy(p)
    return dict(connected_bits=float(max(0, connected)) if error < 1e-8 else np.nan,
        conditional_mi_bits=float(max(0, cmi)), triple_positive=float(p[1, 1, 1]),
        pairwise_margin_error=error, pairwise_converged=bool(error < 1e-8))


def triple_distribution(x, columns, pseudocount=.5):
    values = np.asarray(x[:, columns], dtype=int)
    counts = np.bincount(values@np.array([4, 2, 1]), minlength=8)
    return (counts+pseudocount)/(len(x)+8*pseudocount)


def prevalence_bins(counts):
    return np.where(np.asarray(counts) <= 3, 0, np.where(np.asarray(counts) <= 15, 1, 2))


def feature_pairs(counts, per_stratum, seed):
    rng = np.random.default_rng(seed); bins = prevalence_bins(counts)
    parts = []; strata = []; weights = []; populations = []
    for a in range(3):
        for b in range(a, 3):
            ia = np.flatnonzero(bins == a); ib = np.flatnonzero(bins == b)
            population = math.comb(len(ia), 2) if a == b else len(ia)*len(ib)
            size = min(per_stratum, population)
            chosen = set()
            if population <= per_stratum:
                chosen = set(itertools.combinations(ia, 2)) if a == b else {tuple(sorted((i, j))) for i in ia for j in ib}
            while len(chosen) < size:
                if a == b: pair = rng.choice(ia, 2, replace=False)
                else: pair = [rng.choice(ia), rng.choice(ib)]
                chosen.add(tuple(sorted(map(int, pair))))
            for pair in sorted(chosen):
                parts.append(pair); strata.append(f'{a}:{b}'); weights.append(population/size); populations.append(population)
    return np.array(parts, int).reshape(-1, 2), np.array(strata), np.array(weights), np.array(populations)


def feature_triples(counts, per_stratum, seed):
    rng = np.random.default_rng(seed); bins = prevalence_bins(counts); result = []
    populations = [math.comb(int((bins == b).sum()), 3) for b in range(3)]
    mixed_population = math.comb(len(counts), 3)-sum(populations)
    for b, population in list(enumerate(populations))+[(3, mixed_population)]:
        pool = np.flatnonzero(bins == b) if b < 3 else np.arange(len(counts))
        count = min(population, per_stratum); chosen = set()
        while len(chosen) < count:
            sample = tuple(sorted(map(int, rng.choice(pool, 3, replace=False))))
            if b == 3 and len(set(bins[list(sample)])) == 1: continue
            chosen.add(sample)
        result.extend((sample, b, population, population/count) for sample in sorted(chosen))
    return result


def pair_statistics(x, pairs, categories):
    a = x[:, pairs[:, 0]]; b = x[:, pairs[:, 1]]
    pa = a.mean(0); pb = b.mean(0); joint = (a*b).mean(0)
    covariance = joint-pa*pb; scale = np.sqrt(pa*(1-pa)*pb*(1-pb))
    correlation = np.divide(covariance, scale, out=np.full_like(scale, np.nan), where=scale > 0)
    categories = np.asarray(categories, object)
    known = pd.notna(categories) & (categories != '')
    conditional = np.zeros(len(pairs)); conditional_n = int(known.sum())
    for category in pd.unique(categories[known]):
        mask = categories == category; aa = a[mask]; bb = b[mask]
        conditional += mask.sum()/conditional_n*((aa*bb).mean(0)-aa.mean(0)*bb.mean(0))
    return dict(joint=joint, covariance=covariance, correlation=correlation,
        category_covariance=conditional if conditional_n else np.full(len(pairs), np.nan),
        category_objects=conditional_n)


def object_geometry(x):
    x = np.asarray(x, float)
    overlap = x@x.T; counts = x.sum(1); norm = np.sqrt(counts[:, None]*counts[None, :]); union = counts[:, None]+counts[None, :]-overlap
    return dict(overlap=overlap,
        cosine=np.divide(overlap, norm, out=np.full_like(overlap, np.nan), where=norm > 0),
        jaccard=np.divide(overlap, union, out=np.full_like(overlap, np.nan), where=union > 0))


def global_structure(x):
    centered = x-x.mean(0); eigenvalues = np.maximum(np.linalg.eigvalsh(centered@centered.T), 0)[::-1]
    eigenvalues[eigenvalues < max(1., eigenvalues.max(initial=0))*1e-12] = 0
    total = eigenvalues.sum(); probability = eigenvalues/total if total else eigenvalues
    packed = np.packbits(x.T.astype(np.uint8), axis=1)
    _, inverse, counts = np.unique(packed, axis=0, return_inverse=True, return_counts=True)
    summary = dict(effective_dimension=float(total**2/(eigenvalues@eigenvalues)) if total else 0,
        entropy_dimension=float(2**entropy(probability)) if total else 0,
        duplicate_columns=int(len(inverse)-len(counts)), unique_membership_patterns=len(counts),
        rank=int((eigenvalues > 0).sum()), first_mode_fraction=float(probability[0]) if total else 0)
    spectrum = pd.DataFrame(dict(component=np.arange(len(eigenvalues)), singular_value=np.sqrt(eigenvalues), variance_fraction=probability))
    duplicates = [(j, int(group), int(counts[group])) for j, group in enumerate(inverse) if counts[group] > 1]
    return summary, spectrum, duplicates


def coherent_clusters(x, maximum, seed):
    rng = np.random.default_rng(seed); counts = x.sum(0); bins = prevalence_bins(counts)
    selected = []
    for b in range(3):
        pool = np.flatnonzero((bins == b) & (counts > 0) & (counts < len(x)))
        selected.extend(rng.choice(pool, min(len(pool), math.ceil(maximum/3)), replace=False).tolist())
    selected = np.array(sorted(selected)[:maximum], int)
    if len(selected) < 2: return pd.DataFrame(columns=['feature_index', 'cluster', 'cluster_size'])
    corr = np.corrcoef(x[:, selected], rowvar=False); distance = np.clip(1-corr, 0, 2); np.fill_diagonal(distance, 0)
    tree = linkage(squareform(distance, checks=False), method='complete')
    labels = fcluster(tree, .5, criterion='distance'); sizes = pd.Series(labels).value_counts()
    return pd.DataFrame(dict(feature_index=selected, cluster=labels, cluster_size=[int(sizes[c]) for c in labels]))


def feature_categories(x, categories):
    categories = np.asarray(categories, object); known = pd.notna(categories) & (categories != '')
    groups = list(pd.unique(categories[known])); counts = np.stack([x[categories == c].sum(0) for c in groups]) if groups else np.zeros((0, x.shape[1]))
    totals = counts.sum(0)
    p = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
    h = entropy(p, axis=0); h[totals == 0] = np.nan
    minority = 1-np.max(p, axis=0) if groups else np.full(x.shape[1], np.nan)
    minority[totals == 0] = np.nan
    return pd.DataFrame(dict(category_count=(counts > 0).sum(0), category_entropy_bits=h,
        known_memberships=totals, minority_category_fraction=minority,
        bridge=(counts > 0).sum(0) >= 2)), counts, groups


def context_samples(x, samples, seed):
    rng = np.random.default_rng(seed); counts = x.sum(0)
    eligible = np.flatnonzero(counts > 0)
    if not len(eligible): return pd.DataFrame()
    baseline = binary_entropy(x[:, eligible].mean(1)); records = []
    for i in range(samples):
        feature = int(rng.choice(eligible)); requested = 1+i % 2
        support = rng.choice(np.flatnonzero(x[:, feature]), min(requested, int(counts[feature])), replace=False)
        compatible = np.flatnonzero(x[support].all(0)); nonsupport = np.ones(len(x), bool); nonsupport[support] = False
        # Uniform compatibility is a descriptor, not a sampling-correct posterior.
        memberships = x[:, compatible].mean(1)
        h = binary_entropy(memberships[nonsupport])
        records.append(dict(generating_feature=feature, requested_support=requested, actual_support=len(support),
            support_indices=','.join(map(str, sorted(support))), compatible_contexts=len(compatible),
            log2_compatible_contexts=float(np.log2(len(compatible))),
            query_entropy_bits=float(h.mean()) if len(h) else np.nan,
            baseline_query_entropy_bits=float(baseline[nonsupport].mean()) if nonsupport.any() else np.nan,
            disagreement_fraction=float(((memberships[nonsupport] > 0) & (memberships[nonsupport] < 1)).mean()) if nonsupport.any() else np.nan))
    return pd.DataFrame(records)


def sampling_interval(values, weights, strata, draws, seed):
    values = np.asarray(values); weights = np.asarray(weights); strata = np.asarray(strata)
    valid = np.isfinite(values) & (weights > 0); values = values[valid]; weights = weights[valid]; strata = strata[valid]
    if not len(values): return dict(mean=np.nan, sampling_ci_low=np.nan, sampling_ci_high=np.nan)
    rng = np.random.default_rng(seed); groups = [np.flatnonzero(strata == s) for s in pd.unique(strata)]
    means = []
    for _ in range(draws):
        selected = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        means.append(np.average(values[selected], weights=weights[selected]))
    low, high = np.quantile(means, [.025, .975])
    return dict(mean=float(np.average(values, weights=weights)), sampling_ci_low=float(low), sampling_ci_high=float(high))
