import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata

from iscci_validation.compression import (
    balanced_order, cosine_geometry, geometry_metrics, leverage_weights,
    profile_representatives, ranked_order, sample_order, object_bootstrap,
    selection_plan,
)


def test_cosines_match_original_scorer_and_leave_empty_objects_unknown():
    x = np.array([[1, 0, 1], [1, 1, 0], [0, 0, 0], [1, 0, 0]])
    original = x.copy()
    actual = cosine_geometry(x)
    expected = 1 - squareform(pdist(x, metric='cosine'))
    valid = np.outer(x.sum(1) > 0, x.sum(1) > 0)
    np.testing.assert_allclose(actual[valid], expected[valid], atol=1e-12)
    assert np.isnan(actual[2]).all()
    np.testing.assert_array_equal(x, original)


def test_identical_geometry_and_within_category_metrics():
    x = np.array([[1, 0, 1], [1, 1, 0], [0, 1, 1], [1, 1, 1], [1, 0, 0]])
    sim = cosine_geometry(x)
    out = geometry_metrics(sim, sim, sim, np.array(['a', 'a', 'a', 'b', 'b']))
    assert out['human_rho'] == pytest.approx(1)
    assert out['v4_rho'] == pytest.approx(1)
    assert out['v4_cosine_mae'] == pytest.approx(0)
    assert out['within_category_human_rho'] == pytest.approx(1)
    assert out['finite_pair_fraction'] == 1


def test_native_distance_ranks_preserve_floating_point_ties():
    x = np.zeros((4, 12))
    x[0, :2] = 1
    x[1, :8] = 1
    x[2, -1] = 1
    x[3, -4:] = 1
    tri = np.triu_indices(len(x), 1)
    expected = rankdata(pdist(x.astype(np.float32), metric='cosine'))
    actual = rankdata((1 - cosine_geometry(x))[tri])
    np.testing.assert_array_equal(actual, expected)


def test_unknown_pairs_are_not_scored_as_agreement():
    reference = cosine_geometry(np.eye(4) + np.ones((4, 4)))
    x = np.eye(4); x[0] = 0
    out = geometry_metrics(cosine_geometry(x), reference, reference, np.array(['a'] * 4))
    assert out['finite_pair_fraction'] == .5
    assert out['zero_feature_objects'] == 1


def test_deterministic_orders_are_nested_and_use_stable_ids_for_ties():
    ids = np.array(['z', 'b', 'a', 'c'])
    order = ranked_order(np.array([2, 3, 3, 1]), ids)
    assert ids[order].tolist() == ['a', 'b', 'z', 'c']
    a, b = sample_order(40, 9), sample_order(40, 9)
    np.testing.assert_array_equal(a, b)
    assert len(set(a)) == 40
    assert set(a[:10]).issubset(set(a[:20]))


def test_profile_deduplication_uses_training_objects_only():
    # Columns 0 and 1 differ only on the held-out last row.
    x = np.array([[1, 1, 0], [0, 0, 1], [1, 0, 1]])
    reps = profile_representatives(x[:2], np.array([2, 1, 0]))
    assert set(reps) == {1, 2}
    assert len(profile_representatives(x, np.arange(3))) == 3


def test_balanced_order_covers_all_features_without_duplicates():
    order = balanced_order(np.array([0, 1, 2, 3, 4]), np.array([0, 0, 0, 1, 1]))
    assert order[:4].tolist() == [0, 3, 1, 4]
    assert sorted(order) == list(range(5))


def test_leverage_weights_finite_and_input_preserved():
    x = np.array([[1, 1, 0, 1], [0, 0, 1, 1], [1, 1, 1, 1]], dtype=float)
    original = x.copy()
    w = leverage_weights(x, rank=2)
    assert np.isfinite(w).all() and (w >= 0).all() and w.sum() == pytest.approx(1)
    assert w[0] == pytest.approx(w[1])
    assert w[3] == pytest.approx(0)
    np.testing.assert_array_equal(x, original)
    with pytest.raises(ValueError):
        leverage_weights(x, rank=0)


def test_object_bootstrap_is_paired_reproducible_and_excludes_self_pairs():
    x = np.array([[1, 0], [1, 1], [0, 1], [1, 0], [0, 1]])
    sim = cosine_geometry(x)
    a = object_bootstrap(sim, sim, sim, repetitions=30, seed=7)
    b = object_bootstrap(sim, sim, sim, repetitions=30, seed=7)
    assert a == b
    assert a['delta_human_rho_ci_low'] == pytest.approx(0)
    assert a['delta_human_rho_ci_high'] == pytest.approx(0)


def test_weighted_sampling_never_repeats_or_chooses_zero_weight():
    out = sample_order(5, seed=11, weights=np.array([1, 0, 2, 0, 3]))
    assert set(out) == {0, 2, 4}
    assert len(out) == 3


def test_selection_never_uses_heldout_memberships_or_human_targets():
    x = np.random.default_rng(9).integers(0, 2, (10, 20))
    meta = dict(candidate_id=np.array([str(i) for i in range(20)]),
                n_independent_responses=np.arange(20),
                n_source_words=np.ones(20), token_count=np.repeat(4, 20))
    categories = np.array(['a'] * 5 + ['b'] * 5)
    a = selection_plan(x, meta, categories, np.arange(6))
    x[6:] = 1 - x[6:]
    b = selection_plan(x, meta, categories, np.arange(6))
    for key in a:
        np.testing.assert_allclose(a[key], b[key])


def test_quality_and_prevalence_pools_do_not_rewrite_memberships():
    x = np.array([[1, 1, 0, 1], [0, 1, 0, 1], [0, 1, 1, 0], [0, 1, 1, 0]])
    meta = dict(candidate_id=np.array(['a', 'b', 'c', 'd']),
                n_independent_responses=np.array([1, 2, 4, 5]),
                n_source_words=np.ones(4), token_count=np.array([3, 4, 9, 5]))
    before = x.copy()
    plan = selection_plan(x, meta, np.array(['a', 'a', 'b', 'b']), np.arange(4))
    assert set(plan['concise_pool']) == {1, 3}
    assert set(plan['moderate_pool']) == {0, 2, 3}
    np.testing.assert_array_equal(x, before)


def test_precompletion_sampling_uses_only_discovery_metadata():
    from audit_v4_precompletion_budget import candidate_order
    bank = pd.DataFrame(dict(candidate_id=['x', 'y', 'z'],
                             canonical_feature_text=['has fur', 'can fly', 'has wings'],
                             n_independent_responses=[1, 2, 3]))
    first = candidate_order(bank, 17)
    bank['hypothetical_completed_positives'] = [0, 293, 4]
    np.testing.assert_array_equal(first, candidate_order(bank, 17))
    assert set(candidate_order(bank, 17, concise=True)) == {1, 2}
