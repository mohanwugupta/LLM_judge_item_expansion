"""Paired seed/item statistics with separately crossed corruption realizations."""
import numpy as np
from .environment_interactions_controls import bootstrap_summary


def crossed_corruption_bootstrap(values, draws=2000, seed=202612201):
    x = np.asarray(values, float)
    if x.ndim != 4 or not all(x.shape) or draws < 1:
        raise ValueError('Training-draw x evaluation-draw x seed x episode array required')
    dt, dv, ns, ne = x.shape; rng = np.random.default_rng(seed); samples = []
    for _ in range(draws):
        ids = [rng.integers(n, size=n) for n in [dt, dv, ns, ne]]
        samples.append(float(x[np.ix_(*ids)].mean()))
    return dict(bootstrap_summary(float(x.mean()), samples), difference=float(x.mean()),
        training_corruption_draws=dt, evaluation_corruption_draws=dv, model_seeds=ns,
        episodes=ne, environmental_replications=1, undefined_observations=int((~np.isfinite(x)).sum()),
        corruption_axes='crossed; not flattened into independent environmental replicates')


def crossed_difference(a, b, draws=2000, seed=202612202, matched_draws=False,
                       paired_training=False, paired_evaluation=False):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.ndim != 4 or b.ndim != 4 or a.shape[2:] != b.shape[2:] or not all(a.shape+b.shape):
        raise ValueError('Shared seed/episode inventory required')
    if matched_draws:
        if a.shape != b.shape:
            raise ValueError('Matched noise draws require identical axes')
        return dict(crossed_corruption_bootstrap(a-b, draws, seed), noise_draw_pairing='same corruptions')
    if paired_training and a.shape[0] != b.shape[0]:
        raise ValueError('Paired training-corruption axes differ')
    if paired_evaluation and a.shape[1] != b.shape[1]:
        raise ValueError('Paired evaluation-corruption axes differ')
    rng = np.random.default_rng(seed); samples = []
    for _ in range(draws):
        ss = rng.integers(a.shape[2], size=a.shape[2]); ee = rng.integers(a.shape[3], size=a.shape[3])
        at = rng.integers(a.shape[0], size=a.shape[0]); avd = rng.integers(a.shape[1], size=a.shape[1])
        bt = at if paired_training else rng.integers(b.shape[0], size=b.shape[0])
        bvd = avd if paired_evaluation else rng.integers(b.shape[1], size=b.shape[1])
        av = a[np.ix_(at, avd, ss, ee)].mean()
        bv = b[np.ix_(bt, bvd, ss, ee)].mean()
        samples.append(float(av-bv))
    return dict(bootstrap_summary(float(a.mean()-b.mean()), samples), difference=float(a.mean()-b.mean()), model_seeds=a.shape[2],
        episodes=a.shape[3], environmental_replications=1, undefined_observations=int((~np.isfinite(a)).sum()+(~np.isfinite(b)).sum()),
        noise_draw_pairing='partially paired as recorded; seeds and episodes paired',
        paired_training=paired_training, paired_evaluation=paired_evaluation,
        training_draws_a=a.shape[0], training_draws_b=b.shape[0], evaluation_draws_a=a.shape[1], evaluation_draws_b=b.shape[1])


def crossover(levels, differences):
    x, y = np.asarray(levels, float), np.asarray(differences, float)
    if x.ndim != 1 or x.shape != y.shape or not np.isfinite(x).all() or len(x) < 2:
        raise ValueError('Aligned finite registered response levels required')
    order = np.argsort(x); x, y = x[order], y[order]
    if (np.diff(x) <= 0).any():
        raise ValueError('Distinct observed error levels required')
    roots = []
    for i in range(len(x)-1):
        if np.isfinite(y[i:i+2]).all() and y[i]*y[i+1] < 0:
            roots.append(float(x[i]-y[i]*(x[i+1]-x[i])/(y[i+1]-y[i])))
    if np.any(y == 0):
        roots += x[y == 0].tolist()
    return dict(status='observed_crossover' if roots else 'no_observed_crossover',
                locations=sorted(set(roots)), monotonicity_assumed=False,
                interpretation='piecewise-linear diagnostic; no extrapolation or forced crossing')
