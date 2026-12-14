import numpy as np
import pytest


def test_zero_error_is_exact_explicit_information_not_a_noisy_reference():
    from semantic_retraining.mechanistic_information import corrupt
    x = np.random.default_rng(1).binomial(1, .2, (200, 9)).astype(float)
    for family in ['N0', 'N1', 'N2', 'N3', 'N4', 'N5', 'N6']:
        result, info = corrupt(x, family, 0, 4, groups=np.arange(9), residuals=.2-x*.4)
        assert np.array_equal(result, x)
        assert info['realized_brier'] == 0


def test_binary_corruption_recovers_expected_conditional_rates():
    from semantic_retraining.mechanistic_information import corrupt, information_metrics
    x = np.random.default_rng(5).binomial(1, .2, (20000, 8)).astype(float)
    for family, fp, fn in [('N1', .2, 0), ('N2', 0, .2), ('N3', .1, .1)]:
        z, _ = corrupt(x, family, .1, 7)
        stats = information_metrics(x, z)
        assert stats['false_positive_rate'] == pytest.approx(fp, abs=.006)
        assert stats['false_negative_rate'] == pytest.approx(fn, abs=.006)
        assert stats['balanced_brier'] == pytest.approx(.1, abs=.005)


def test_corruption_draws_are_reproducible_independent_and_do_not_mutate_inputs():
    from semantic_retraining.mechanistic_information import corrupt
    x = np.random.default_rng(5).binomial(1, .3, (100, 12)).astype(float); before = x.copy()
    a, _ = corrupt(x, 'N3', .1, 0); b, _ = corrupt(x, 'N3', .1, 0); c, _ = corrupt(x, 'N3', .1, 1)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert np.array_equal(x, before)


def test_structured_errors_share_task_group_draws_without_changing_expected_rates():
    from semantic_retraining.mechanistic_information import corrupt
    x = np.tile(np.arange(20000)[:, None] % 2, (1, 6)).astype(float)
    z, _ = corrupt(x, 'N5', .1, 2, groups=[0, 0, 1, 1, 2, 2])
    assert np.array_equal(z[:, 0], z[:, 1]) and np.array_equal(z[:, 2], z[:, 3])
    assert not np.array_equal(z[:, 0], z[:, 2])


def test_known_bitflip_correction_is_bayes_rule_not_label_replacement():
    from semantic_retraining.mechanistic_information import bitflip_correction
    z = np.array([[0., 1.], [1., 0.]])
    pi = np.array([.2, .6]); result = bitflip_correction(z, pi, .1, .2)
    assert result[0, 0] == pytest.approx(.2*.2/(.2*.2+.8*.9))
    assert result[0, 1] == pytest.approx(.6*.8/(.6*.8+.4*.1))
    assert np.array_equal(bitflip_correction(z, pi, 0, 0), z)


def test_reliability_fit_cannot_read_unobserved_test_cells():
    from semantic_retraining.mechanistic_information import fit_reliability, correct_reliability
    rng = np.random.default_rng(7)
    x = rng.binomial(1, .3, (120, 8)).astype(float); z = x.copy(); z[::4] = 1-z[::4]
    mask = np.zeros_like(x, bool); mask[:80] = True
    before = fit_reliability(x, z, mask)
    changed = x.copy(); changed[~mask] = 1-changed[~mask]
    assert fit_reliability(changed, z, mask) == before
    corrected = correct_reliability(z, before)
    assert corrected.shape == z.shape and np.isfinite(corrected).all()
    assert corrected.min() >= 0 and corrected.max() <= 1
    with pytest.raises(ValueError):
        fit_reliability(x, z, np.zeros_like(mask))


def test_observed_training_cells_exclude_supports_heldout_queries_and_unsampled_features():
    from semantic_retraining.mechanistic_information import observed_cells
    support = np.array([[0, 4], [1, 2]])
    mask = observed_cells(4, 3, support, [0, 2], query_train=[0, 1, 2])
    assert not mask[0, 0] and mask[1, 0] and mask[2, 0]
    assert mask[0, 2] and not mask[1, 2] and not mask[2, 2]
    assert not mask[3].any() and not mask[:, 1].any()


def test_direct_interaction_uses_paired_losses_not_significance_labels():
    from semantic_retraining.mechanistic_information import response_interaction
    from semantic_retraining.environment_interactions_controls import computational_bootstrap
    shape = (2, 4, 25)
    a0 = np.zeros(shape); l0 = np.full(shape, .01)
    a1 = np.full(shape, .05); l1 = np.full(shape, .03)
    result = response_interaction(l0, a0, l1, a1, draws=100)
    assert result['difference'] == pytest.approx(-.03)
    assert result['ci_low'] == pytest.approx(-.03)
    assert result['independent_corruption_draws'] == 2 and result['paired_model_seeds'] == 4
    with pytest.raises(ValueError):
        response_interaction(l0, a0[:, :3], l1, a1, draws=100)
