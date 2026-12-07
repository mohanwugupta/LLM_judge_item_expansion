"""Discovery-only sampling and read-only raw-feature behavioral evaluation."""
import numpy as np

from .behavior import safe_correlation
from .compression import sample_order


def weighted_discovery(bank, seed):
    weights = np.sqrt(np.maximum(bank.n_independent_responses.to_numpy(float), 1))
    return sample_order(len(bank), seed, weights)


def predict_similarity(values, names, items):
    lookup = {name: i for i, name in enumerate(names)}
    a = values[[lookup[v] for v in items['Premise 1']]].astype(float)
    b = values[[lookup[v] for v in items['Conclusion']]].astype(float)
    denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide(np.sum(a * b, axis=1), denominator,
                     out=np.full(len(items), np.nan), where=denominator > 0)


def paired_intervals(items, reference, repetitions=200, seed=0):
    objects = sorted(set(items['Premise 1']) | set(items['Conclusion']))
    lookup = {name: i for i, name in enumerate(objects)}
    a = np.array([lookup[v] for v in items['Premise 1']])
    b = np.array([lookup[v] for v in items['Conclusion']])
    human, prediction = items.human.to_numpy(), items.prediction.to_numpy()
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(repetitions):
        counts = np.bincount(rng.integers(0, len(objects), len(objects)), minlength=len(objects))
        # Object-level resampling retains dependence across judgments sharing an object.
        idx = np.repeat(np.arange(len(items)), counts[a] * counts[b] * (a != b))
        r = safe_correlation(human[idx], prediction[idx])
        base = safe_correlation(human[idx], np.asarray(reference)[idx])
        if np.isfinite(r) and np.isfinite(base):
            draws.append([r, r - base])
    result = {'bootstrap_valid_draws': len(draws)}
    for i, label in enumerate(['r', 'delta_r']):
        lo, hi = np.quantile(np.asarray(draws)[:, i], [.025, .975]) if draws else [np.nan, np.nan]
        result[label + '_ci_low'], result[label + '_ci_high'] = float(lo), float(hi)
    return result
