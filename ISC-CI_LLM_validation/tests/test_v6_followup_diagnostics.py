import numpy as np
from semantic_retraining.v6_followup_diagnostics import structural_metrics, argument_geometry


def test_structural_statistics_use_binary_presence_and_no_cross_unit_alignment():
    x = np.array([[1, 0, 1], [1, 1, 0], [0, 1, 0]], dtype=float)
    a, pairs = structural_metrics(x, ['a', 'a', 'b'], seed=2)
    assert a['positive_cells'] == 5 and a['singletons'] == 1
    assert 0 < a['effective_dimension'] <= 3
    assert np.isfinite(pairs['covariance']).all()


def test_argument_geometry_respects_each_premise_and_conclusion():
    x = np.eye(3)
    assert argument_geometry(x, [0, 1], 0)['mean_premise_conclusion_cosine'] == .5
    assert np.isclose(argument_geometry(x, [0, 1], 0)['centroid_conclusion_cosine'], 1 / np.sqrt(2))
