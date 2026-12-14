import numpy as np
import pytest


@pytest.mark.parametrize('family', ['linear', 'logistic', 'nonlinear'])
def test_optimized_probe_records_gradient_stationarity_and_train_only_scaling(family):
    from semantic_retraining.mechanistic_decoders import fit_probe
    rng = np.random.default_rng(22)
    x = rng.normal(size=(60, 4)); y = np.column_stack([x[:, 0] > 0, x[:, 1]+x[:, 2] > 0]).astype(float)
    a, info = fit_probe(x[:45], y[:45], x[45:], family, .1, seed=2, iterations=2000)
    b, other = fit_probe(x[:45], y[:45], x[45:]+100, family, .1, seed=2, iterations=2000)
    assert np.array_equal(info['scaler_mean'], x[:45].mean(0))
    assert info['training_objective'] == other['training_objective']
    assert info['gradient_norm'] == other['gradient_norm']
    assert np.isfinite(a).all() and a.shape == (15, 2)
    assert info['stationarity_tolerance'] == 1e-4
    assert info['converged'] == (info['gradient_norm'] <= 1e-4)
    assert info['optimization_claim'] == 'first_order_stationarity_not_global_optimality'


def test_constant_targets_are_not_reported_as_failed_optimization():
    from semantic_retraining.mechanistic_decoders import fit_probe
    x = np.arange(30).reshape(10, 3).astype(float)
    y = np.tile([0., 1.], (10, 1))
    p, info = fit_probe(x, y, x[:3], 'nonlinear', 1.)
    assert np.array_equal(p, y[:3]) and info['constant_features'] == 2
    assert info['gradient_norm'] == 0 and info['converged']


def test_matched_nested_decoder_saves_independent_object_predictions():
    from semantic_retraining.mechanistic_decoders import nested_probe
    from semantic_retraining.environment_interactions_heldout import nested_splits
    rng = np.random.default_rng(9)
    x = rng.normal(size=(30, 5)); y = (x[:, :2] > 0).astype(float)
    plan = nested_splits(list(map(str, range(30))), outer=3, inner=2)
    result = nested_probe(x, y, plan, 'linear', penalties=(.1, 1.))
    assert np.isfinite(result['oof']).all() and np.isfinite(result['known']).all()
    assert sorted(set(result['fold'])) == [0, 1, 2]
    for fold, entry in enumerate(plan['folds']):
        assert np.array_equal(result['baseline'][entry['test']],
                              np.broadcast_to(y[entry['train']].mean(0), (len(entry['test']), 2)))
    assert all(f['converged'] for f in result['fits'])


def test_nonconverged_probes_do_not_establish_absent_information():
    from semantic_retraining.mechanistic_decoders import fit_probe
    rng = np.random.default_rng(99)
    x = rng.normal(size=(40, 5)); y = rng.binomial(1, .5, (40, 3)).astype(float)
    _, info = fit_probe(x, y, x, 'nonlinear', .1, iterations=1)
    assert not info['converged']
    assert not info['information_absence_established']


def test_nonlinear_probe_matches_existing_mlp_loss_scale_and_has_correct_gradient():
    from semantic_retraining.mechanistic_decoders import nonlinear_loss, _pack, _unpack
    from sklearn.neural_network._base import squared_loss
    from scipy.optimize._numdiff import approx_derivative
    rng = np.random.default_rng(77); x = rng.normal(size=(9, 4)); y = rng.binomial(1, .4, (9, 3)).astype(float)
    shapes = [(4, 2), (2,), (2, 3), (3,)]
    w = [rng.normal(size=s)*.1 for s in shapes]; vector = _pack(w)
    value, gradient = nonlinear_loss(x, y, w, .7)
    pred = np.tanh(x@w[0]+w[1])@w[2]+w[3]
    expected = squared_loss(y, pred)+.7*(np.sum(w[0]**2)+np.sum(w[2]**2))/(2*len(x))
    assert value == pytest.approx(expected)
    numeric = approx_derivative(lambda v: nonlinear_loss(x, y, _unpack(v, shapes), .7)[0], vector).reshape(-1)
    assert np.allclose(gradient, numeric, atol=1e-8)
