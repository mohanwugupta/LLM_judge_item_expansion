import itertools
import numpy as np
from semantic_retraining.characterization_analysis import reconstruct_feature, calibrate_triple, calibration_subset


def test_interaction_readout_detects_parity_beyond_additive_pairwise_model():
    x = np.tile(np.array(list(itertools.product([0, 1], repeat=2))), (200, 1))
    x = np.column_stack([x, np.logical_xor(x[:, 0], x[:, 1])]).astype(float)
    result = reconstruct_feature(x, 2, [0, 1], seed=17)
    assert result.interaction_logloss.mean() < result.additive_logloss.mean()-.3
    assert result.object_index.nunique() == len(x)


def test_independent_features_do_not_create_reliable_interaction_gain():
    x = np.tile(np.array(list(itertools.product([0, 1], repeat=3))), (100, 1)).astype(float)
    result = reconstruct_feature(x, 2, [0, 1], seed=17)
    assert abs(result.additive_logloss.mean()-result.interaction_logloss.mean()) < .02


def test_pairwise_null_calibration_reports_finite_sample_bias():
    x = np.tile(np.array(list(itertools.product([0, 1], repeat=3))), (32, 1)).astype(float)
    result = calibrate_triple(x, [0, 1, 2], draws=16, seed=17)
    assert result['null_mean_bits'] > 0
    assert result['residual_excess_bits'] < 0
    assert result['draws'] == 16 and result['exceedance_fraction'] == 1


def test_calibration_subset_is_random_within_strata_not_smallest_feature_ids():
    triples = [((i, i+1, i+2), i//64, 1000, 1.) for i in range(256)]
    selected = calibration_subset(triples, 24, 17)
    assert len(selected) == 24 and len(set(selected)) == 24
    assert all(sum(triples[i][1] == s for i in selected) == 6 for s in range(4))
    assert selected == calibration_subset(triples, 24, 17)
    assert set(selected[:6]) != set(range(6))
