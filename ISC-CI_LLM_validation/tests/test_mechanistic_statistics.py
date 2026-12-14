import numpy as np
import pytest


def test_training_and_evaluation_corruption_draws_are_crossed_not_flattened():
    from semantic_retraining.mechanistic_statistics import crossed_corruption_bootstrap
    a = np.full((2, 2, 4, 20), -.03)
    r = crossed_corruption_bootstrap(a, draws=100)
    assert r['difference'] == pytest.approx(-.03)
    assert r['ci_low'] == pytest.approx(-.03)
    assert r['training_corruption_draws'] == 2 and r['evaluation_corruption_draws'] == 2
    assert r['model_seeds'] == 4 and r['environmental_replications'] == 1


def test_undefined_crossed_observation_has_no_inferential_interval():
    from semantic_retraining.mechanistic_statistics import crossed_corruption_bootstrap
    a = np.ones((2, 2, 4, 12)); a[0, 0, 0, 0] = np.nan
    r = crossed_corruption_bootstrap(a, draws=100)
    assert np.isnan(r['difference']) and np.isnan(r['ci_low']) and np.isnan(r['p_centered_bootstrap'])
    assert r['undefined_observations'] == 1


def test_crossover_is_not_forced_into_a_same_sign_response_function():
    from semantic_retraining.mechanistic_statistics import crossover
    assert crossover([0., .1, .2], [.01, .02, .03])['status'] == 'no_observed_crossover'
    r = crossover([0., .1, .2], [.01, -.01, -.02])
    assert r['locations'] == pytest.approx([.05])
    assert not r['monotonicity_assumed']


def test_transfer_contrasts_pair_reused_training_draws_but_not_new_noise():
    from semantic_retraining.mechanistic_statistics import crossed_difference
    a = np.broadcast_to(np.array([0., 10.])[:, None, None, None], (2, 2, 4, 12)).copy()
    b = a[:, :1]+.2
    result = crossed_difference(a, b, draws=100, paired_training=True)
    assert result['difference'] == pytest.approx(-.2)
    assert result['ci_low'] == pytest.approx(-.2)
    assert result['ci_high'] == pytest.approx(-.2)
