"""Fixed-family probes with train-only selection and explicit gradient diagnostics."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .environment_interactions_heldout import _validate_splits


def _unpack(vector, shapes):
    result = []; start = 0
    for shape in shapes:
        size = int(np.prod(shape)); result.append(vector[start:start+size].reshape(shape)); start += size
    return result


def _pack(arrays):
    return np.concatenate([a.reshape(-1) for a in arrays])


def nonlinear_loss(a, target, weights, penalty):
    """Existing MLPRegressor objective value, with a finite-difference-checked gradient."""
    w1, b1, w2, b2 = weights; n, outputs = target.shape
    h = np.tanh(a@w1+b1); residual = h@w2+b2-target
    derivative = residual/(n*outputs); dh = (derivative@w2.T)*(1-h*h)
    value = .5*np.mean(residual**2)+penalty*(np.sum(w1*w1)+np.sum(w2*w2))/(2*n)
    gradient = [a.T@dh+penalty*w1/n, dh.sum(0), h.T@derivative+penalty*w2/n, derivative.sum(0)]
    return float(value), _pack(gradient)


@threadpool_limits.wrap(limits=1)
def fit_probe(x, y, test, family, penalty, seed=0, iterations=2000, hidden=16):
    x, y, test = [np.asarray(v, float) for v in [x, y, test]]
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or test.ndim != 2 or test.shape[1] != x.shape[1]:
        raise ValueError('Aligned train-only decoder arrays required')
    if not all(np.isfinite(a).all() for a in [x, y, test]) or not np.isin(y, [0, 1]).all() or penalty <= 0:
        raise ValueError('Invalid decoder data/regularization')
    if family not in ['linear', 'logistic', 'nonlinear']:
        raise ValueError('Unknown fixed decoder family')
    scaler = StandardScaler().fit(x); a, z = scaler.transform(x), scaler.transform(test)
    constant = np.ptp(y, axis=0) == 0; varying = np.flatnonzero(~constant)
    prediction = np.broadcast_to(y.mean(0), (len(test), y.shape[1])).copy()
    objective = 0.; gradient_norm = 0.; parameters = 0; fits = []
    if len(varying):
        target = y[:, varying]; n, outputs = target.shape; inputs = a.shape[1]
        if family == 'linear':
            bias = target.mean(0)
            weights = np.linalg.solve(a.T@a+penalty*np.eye(inputs), a.T@(target-bias))
            error = a@weights+bias-target
            g = 2*(a.T@error+penalty*weights)/(n*outputs)
            gradient_norm = max(float(abs(g).max()), float(abs(2*error.mean(0)/outputs).max()))
            objective = float(np.mean(error**2)+penalty*np.sum(weights**2)/(n*outputs))
            prediction[:, varying] = z@weights+bias; parameters = weights.size+bias.size
            fits = [dict(gradient_norm=gradient_norm, training_objective=objective, iterations=1, status='closed_form_ridge')]
        else:
            shapes = [(inputs, outputs), (outputs,)] if family == 'logistic' else [(inputs, hidden), (hidden,), (hidden, outputs), (outputs,)]
            def loss(vector):
                weights = _unpack(vector, shapes)
                if family == 'logistic':
                    w, b = weights; logits = a@w+b; residual = expit(logits)-target
                    value = np.mean(np.logaddexp(0, logits)-target*logits)+penalty*np.sum(w*w)/(2*n*outputs)
                    grad = [(a.T@residual+penalty*w)/(n*outputs), residual.sum(0)/(n*outputs)]
                else:
                    return nonlinear_loss(a, target, weights, penalty)
                return float(value), _pack(grad)
            best = None
            # Two fixed optimization starts, not an architecture or outer-test search.
            for start in range(2 if family == 'nonlinear' else 1):
                rng = np.random.default_rng(seed+104729*start)
                arrays = [rng.uniform(-np.sqrt(6/max(1, sum(shape))), np.sqrt(6/max(1, sum(shape))), shape)
                          if len(shape) == 2 else np.zeros(shape) for shape in shapes]
                initial = _pack(arrays) if family == 'nonlinear' else np.zeros(sum(int(np.prod(s)) for s in shapes))
                result = minimize(loss, initial, jac=True, method='L-BFGS-B',
                    options=dict(maxiter=iterations, maxfun=200000, gtol=1e-7, ftol=1e-12, maxls=50))
                value, grad = loss(result.x)
                info = dict(start=start, iterations=int(result.nit), training_objective=value,
                            gradient_norm=float(abs(grad).max()), optimizer_success=bool(result.success), status=str(result.message))
                fits.append(info)
                if best is None or value < best[0]:
                    best = value, result.x.copy(), info
            objective, weights, info = best; gradient_norm = info['gradient_norm']; parameters = len(weights)
            arrays = _unpack(weights, shapes)
            if family == 'logistic':
                prediction[:, varying] = expit(z@arrays[0]+arrays[1])
            else:
                prediction[:, varying] = np.tanh(z@arrays[0]+arrays[1])@arrays[2]+arrays[3]
    record = dict(family=family, penalty=float(penalty), hidden=hidden if family == 'nonlinear' else None,
        train_objects=len(x), target_features=y.shape[1], constant_features=int(constant.sum()),
        parameters=parameters, training_objective=objective, gradient_norm=gradient_norm,
        stationarity_tolerance=1e-4, converged=bool(np.isfinite(gradient_norm) and gradient_norm <= 1e-4),
        starts=fits, scaler_mean=scaler.mean_.tolist(),
        optimization_claim='first_order_stationarity_not_global_optimality', information_absence_established=False)
    record['nonlinear_loss_definition'] = '0.5*mean_squared_error + alpha*sum_weight_squares/(2*n_train); exact scalar objective and analytic gradient' if family == 'nonlinear' else None
    return np.clip(prediction, 0, 1), record


@threadpool_limits.wrap(limits=1)
def nested_probe(x, y, plan, family, penalties=(.1, 1., 10.), iterations=2000, hidden=16, budget=None):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if y.ndim == 1:
        y = y[:, None]
    _validate_splits(plan, len(x))
    oof = np.full(y.shape, np.nan); baseline = oof.copy(); folds = np.full(len(x), -1)
    selected = []; records = []
    def fit(a, z, penalty, seed, **metadata):
        if budget:
            budget()
        prediction, record = fit_probe(x[a], y[a], x[z], family, penalty, seed, iterations, hidden)
        records.append(dict(**record, **metadata))
        return prediction
    for fold_id, fold in enumerate(plan['folds']):
        train, test = np.asarray(fold['train']), np.asarray(fold['test'])
        scores = np.zeros(len(penalties)); count = 0
        for inner_id, inner in enumerate(fold['inner']):
            a, z = np.asarray(inner['train']), np.asarray(inner['test'])
            prevalence = (y[a].sum(0)+.5)/(len(a)+1); variance = prevalence*(1-prevalence)
            for k, penalty in enumerate(penalties):
                prediction = fit(a, z, penalty, plan['seed']+fold_id*100+inner_id,
                                 role='selection', outer=fold_id, inner=inner_id)
                scores[k] += np.sum(np.mean((prediction-y[z])**2/variance, axis=1))
            count += len(z)
        penalty = penalties[int(np.argmin(scores/count))]; selected.append(float(penalty))
        oof[test] = fit(train, test, penalty, plan['seed']+fold_id, role='outer', outer=fold_id)
        baseline[test] = y[train].mean(0); folds[test] = fold_id
    penalty = sorted(selected)[len(selected)//2]; all_rows = np.arange(len(x))
    known = fit(all_rows, all_rows, penalty, plan['seed'], role='known_object_reconstruction')
    return dict(oof=oof, known=known, baseline=baseline, fold=folds, fits=records,
                selected=selected, all_fits_stationary=all(r['converged'] for r in records),
                information_absence_established=False)
