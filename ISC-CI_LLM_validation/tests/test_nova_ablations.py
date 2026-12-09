import numpy as np
from semantic_retraining.nova_ablations import nested_thinning, swap_edges, prevalence_match, cross_category_ablation


def test_density_thinning_is_nested_exact_and_preserves_original_memberships():
    x = np.asfortranarray(np.eye(5, 8, dtype=bool)); x[:, 5:] = True
    results = nested_thinning(x, [1., .75, .5, .25], 12)
    previous = x
    for fraction, matrix in results.items():
        assert matrix.sum() == round(x.sum()*fraction)
        assert (matrix <= previous).all()
        previous = matrix
    assert np.array_equal(results[1.], x)


def test_degree_and_category_constrained_swaps_preserve_achieved_constraints():
    x = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 0, 0, 1]], dtype=bool)
    for categories in [None, ['a', 'a', 'b', 'b']]:
        y, audit = swap_edges(x, 2, categories=categories, swaps_per_edge=4)
        assert np.array_equal(x.sum(0), y.sum(0)) and np.array_equal(x.sum(1), y.sum(1))
        assert audit['proposals'] >= audit['accepted_swaps']
        if categories:
            for group in ['a', 'b']:
                mask = np.asarray(categories) == group
                assert np.array_equal(x[mask].sum(0), y[mask].sum(0))


def test_prevalence_matching_only_removes_true_assignments():
    x = np.ones((8, 6), bool)
    y, target = prevalence_match(x, np.array([1, 1, 2, 2, 3, 3]), 1)
    assert (y <= x).all() and np.array_equal(y.sum(0), target)
    assert y.sum() < x.sum() and not (y.sum(0) == 0).any()


def test_cross_category_control_matches_removed_object_and_feature_counts():
    x = np.array([[1, 1, 0], [1, 1, 1], [1, 1, 0], [1, 0, 1]], bool)
    altered, control, audit = cross_category_ablation(x, ['a', 'a', 'b', 'b'], .5, 3)
    assert (altered <= x).all() and (control <= x).all()
    assert np.array_equal(altered.sum(0), control.sum(0))
    assert np.array_equal(altered.sum(1), control.sum(1))
