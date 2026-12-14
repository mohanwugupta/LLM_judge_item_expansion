"""B: synthetic observation errors and training-only reliability correction."""
import numpy as np
from scipy.optimize import brentq
from .environment_interactions_controls import computational_bootstrap


def _matrix(x, binary=False):
    x = np.asarray(x, float)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all() or (x < 0).any() or (x > 1).any():
        raise ValueError('Finite object-by-feature probabilities required')
    if binary and not np.isin(x, [0, 1]).all():
        raise ValueError('Intact operational environment must be binary')
    return x


def balanced_error(x, z):
    error = (z-x)**2; pos = x.sum(0); neg = len(x)-pos
    a = np.divide((error*x).sum(0), pos, out=np.full(x.shape[1], np.nan), where=pos > 0)
    b = np.divide((error*(1-x)).sum(0), neg, out=np.full(x.shape[1], np.nan), where=neg > 0)
    values = (a+b)/2; valid = np.isfinite(values)
    return float(values[valid].mean()) if valid.any() else np.nan


def information_metrics(x, z, posterior=None):
    x = _matrix(x, True); z = _matrix(z)
    if x.shape != z.shape:
        raise ValueError('Membership observation dimensions disagree')
    p = x == 1; n = ~p; error = z-x
    result = dict(brier=float(np.mean(error**2)), balanced_brier=balanced_error(x, z),
        false_positive_rate=float((z[n] >= .5).mean()) if n.any() else np.nan,
        false_negative_rate=float((z[p] < .5).mean()) if p.any() else np.nan,
        calibration_bias=float(error.mean()), prevalence_distortion=float(abs(z.mean(0)-x.mean(0)).mean()))
    variance = x.mean(0)*(1-x.mean(0)); valid = variance > 0
    result['prevalence_normalized_brier'] = float(np.mean((error[:, valid]**2)/variance[valid])) if valid.any() else np.nan
    # Fixed, outcome-blind subset avoids a quadratic full-inventory correlation matrix.
    indices = np.linspace(0, x.shape[1]-1, min(64, x.shape[1]), dtype=int)
    e = error[:, indices]; varying = e.std(0) > 1e-12
    if varying.sum() >= 2:
        corr = np.corrcoef(e[:, varying].T)
        result['mean_absolute_feature_error_correlation'] = float(abs(corr[np.triu_indices(len(corr), 1)]).mean())
    else:
        result['mean_absolute_feature_error_correlation'] = np.nan
    e = error[:, indices]; varying = e.std(1) > 1e-12
    if varying.sum() >= 2:
        corr = np.corrcoef(e[varying])
        result['mean_absolute_object_error_correlation'] = float(abs(corr[np.triu_indices(len(corr), 1)]).mean())
    else:
        result['mean_absolute_object_error_correlation'] = np.nan
    result['correlation_feature_subset'] = len(indices)
    if posterior is not None:
        posterior = np.asarray(posterior, float)
        if posterior.ndim != 2 or posterior.shape[1] != x.shape[1]:
            raise ValueError('Posterior/membership dimensions disagree')
        result['posterior_weighted_membership_error'] = float(np.mean((posterior@error.T)**2))
    return result


def corrupt(x, family, level, seed, groups=None, residuals=None, donor_rows=None):
    """Levels are target balanced Brier, not comparable raw bit-flip rates."""
    x = _matrix(x, True)
    if family not in ['N0', 'N1', 'N2', 'N3', 'N4', 'N5', 'N6'] or not 0 <= level < .5:
        raise ValueError('Unknown family or invalid registered corruption level')
    rng = np.random.default_rng(seed); z = x.copy(); extra = {}
    if family == 'N0' or level == 0:
        pass
    elif family in ['N1', 'N2', 'N3', 'N5']:
        fp = 2*level if family == 'N1' else 0. if family == 'N2' else level
        fn = 2*level if family == 'N2' else 0. if family == 'N1' else level
        if family == 'N5':
            if groups is None or len(groups) != x.shape[1]:
                raise ValueError('Structured errors require aligned original task groups')
            _, inverse = np.unique(groups, return_inverse=True)
            u = rng.random((len(x), len(set(inverse))))[:, inverse]
            v = rng.random((len(x), len(set(inverse))))[:, inverse]
        else:
            u, v = rng.random(x.shape), rng.random(x.shape)
        z[(x == 0) & (u < fp)] = 1
        z[(x == 1) & (v < fn)] = 0
        extra.update(false_positive_probability=fp, false_negative_probability=fn)
    elif family == 'N4':
        prevalence = x.mean(0)
        maximum = balanced_error(x, np.broadcast_to(prevalence, x.shape))
        alpha = min(1., np.sqrt(level/maximum))
        z = (1-alpha)*x+alpha*prevalence
        extra.update(alpha=float(alpha), prevalence=prevalence.tolist(),
                     interpretation='confidence/prevalence mixing, not a bit flip')
    else:
        if residuals is None:
            raise ValueError('Empirical error condition requires frozen ISC reconstruction residuals')
        residuals = np.asarray(residuals, float)
        if residuals.shape != x.shape or not np.isfinite(residuals).all():
            raise ValueError('Empirical residual identities disagree')
        donors = np.arange(len(x)) if donor_rows is None else np.asarray(donor_rows, int)
        if not len(donors) or donors.min() < 0 or donors.max() >= len(x):
            raise ValueError('Invalid empirical training donor rows')
        noise = np.zeros_like(x); fallback = 0
        for truth in [0, 1]:
            pooled = residuals[donors][x[donors] == truth]
            if not len(pooled):
                raise ValueError('No empirical training residuals for a truth class')
            for feature in range(x.shape[1]):
                selected = x[:, feature] == truth
                pool = residuals[donors, feature][x[donors, feature] == truth]
                if not len(pool):
                    pool = pooled; fallback += 1
                noise[selected, feature] = rng.choice(pool, selected.sum(), replace=True)
        def target(scale):
            return balanced_error(x, np.clip(x+scale*noise, 0, 1))
        maximum = target(8.)
        scale = brentq(lambda a: target(a)-level, 0, 8) if maximum >= level else 8.
        z = np.clip(x+scale*noise, 0, 1)
        extra.update(scale=float(scale), conditional_pool_fallbacks=fallback,
                     donor_rows=donors.tolist(), interpretation='conditional empirical marginal residual resampling; not a full covariance match')
    stats = information_metrics(x, z)
    return z, dict(family=family, target_balanced_brier=float(level), seed=int(seed), **extra,
                   realized_brier=stats['brier'], realized_balanced_brier=stats['balanced_brier'],
                   target_match_error=float(stats['balanced_brier']-level), matrix_source_unchanged=True)


def bitflip_correction(z, prevalence, fp, fn):
    z = _matrix(z); pi = np.asarray(prevalence, float)
    if pi.shape != (z.shape[1],) or not np.isfinite(pi).all() or (pi < 0).any() or (pi > 1).any() or not 0 <= fp <= 1 or not 0 <= fn <= 1:
        raise ValueError('Invalid corruption-process parameters')
    if fp == fn == 0:
        return z.copy()
    a = pi*(1-fn); b = (1-pi)*fp; c = pi*fn; d = (1-pi)*(1-fp)
    positive = np.divide(a, a+b, out=pi.copy(), where=(a+b) > 0)
    negative = np.divide(c, c+d, out=pi.copy(), where=(c+d) > 0)
    return np.where(z >= .5, positive, negative)


def observed_cells(objects, features, supports, generating_features, query_train):
    supports = np.asarray(supports, int); generating = np.asarray(generating_features, int)
    allowed = np.asarray(query_train, int)
    if supports.ndim != 2 or len(supports) != len(generating) or (supports < 0).any() or (supports > objects).any():
        raise ValueError('Invalid sampler observations')
    if (generating < 0).any() or (generating >= features).any() or (allowed < 0).any() or (allowed >= objects).any():
        raise ValueError('Invalid training feature/query IDs')
    mask = np.zeros((objects, features), bool)
    for support, feature in zip(supports, generating):
        queries = allowed[~np.isin(allowed, support)]
        mask[queries, feature] = True
    return mask


def fit_reliability(x, z, observed, bins=10):
    """Bayesian histogram calibration fitted ONLY to observed sampler cells."""
    x, z = _matrix(x, True), _matrix(z); mask = np.asarray(observed, bool)
    if mask.shape != x.shape or z.shape != x.shape or not mask.any():
        raise ValueError('Observed training-cell mask required')
    count = mask.sum(0); positive = (x*mask).sum(0)
    global_prior = float((positive.sum()+.5)/(mask.sum()+1))
    pi = (positive+2*global_prior)/(count+2)
    assigned = np.minimum((z*bins).astype(int), bins-1)
    density = []
    for truth in [0, 1]:
        counts = np.bincount(assigned[mask & (x == truth)], minlength=bins)+.5
        density.append((counts/counts.sum()).tolist())
    return dict(bins=bins, negative_density=density[0], positive_density=density[1],
                prevalence=pi.tolist(), observed_cells=int(mask.sum()),
                observed_by_feature=count.tolist(), training_only=True,
                information='shared sampler feature IDs and query targets; no unobserved X cells')


def correct_reliability(z, record):
    z = _matrix(z); pi = np.asarray(record['prevalence'])
    if z.shape[1] != len(pi):
        raise ValueError('Reliability feature identities disagree')
    assigned = np.minimum((z*record['bins']).astype(int), record['bins']-1)
    positive = np.asarray(record['positive_density'])[assigned]*pi
    negative = np.asarray(record['negative_density'])[assigned]*(1-pi)
    return np.divide(positive, positive+negative, out=np.broadcast_to(pi, z.shape).copy(), where=positive+negative > 0)


def response_interaction(learned_zero, analytic_zero, learned_error, analytic_error, draws=2000):
    arrays = [np.asarray(a, float) for a in [learned_zero, analytic_zero, learned_error, analytic_error]]
    if arrays[0].ndim != 3 or any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError('Paired corruption-draw x seed x episode arrays required')
    result = computational_bootstrap((arrays[2]-arrays[3])-(arrays[0]-arrays[1]), draws=draws)
    result.update(independent_corruption_draws=arrays[0].shape[0], paired_model_seeds=arrays[0].shape[1],
                  estimand='(learned-analytic)_error - (learned-analytic)_zero; positive favors analytic',
                  seeds_are_not_environmental_replications=True)
    return result
