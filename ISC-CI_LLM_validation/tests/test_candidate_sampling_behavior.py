import numpy as np
import pandas as pd

from iscci_validation.candidate_sampling import predict_similarity, weighted_discovery, paired_intervals


def test_predictions_keep_original_items_and_do_not_modify_values():
    x = np.array([[1, 0], [1, 1], [0, 0]])
    items = pd.DataFrame({'Premise 1': ['a', 'a'], 'Conclusion': ['b', 'c']})
    before = x.copy()
    out = predict_similarity(x, ['a', 'b', 'c'], items)
    assert np.isclose(out[0], 1 / np.sqrt(2)) and np.isnan(out[1])
    np.testing.assert_array_equal(x, before)


def test_discovery_weighting_cannot_use_human_or_completed_labels():
    bank = pd.DataFrame({'n_independent_responses': [1, 4, 9, 16]})
    first = weighted_discovery(bank, 19)
    bank['human'] = [1, 0, 0, 1]
    bank['completed_positive_count'] = [0, 293, 3, 16]
    np.testing.assert_array_equal(first, weighted_discovery(bank, 19))
    assert set(first) == set(range(4))


def test_paired_intervals_are_zero_for_identical_predictions():
    f = pd.DataFrame({'Premise 1': ['a','a','b','b','c','c'],
                      'Conclusion': ['b','c','a','c','a','b'],
                      'human': [.2,.4,.3,.6,.5,.7],
                      'prediction': [.1,.5,.2,.7,.4,.8]})
    a = paired_intervals(f, f.prediction.to_numpy(), 30, 11)
    b = paired_intervals(f, f.prediction.to_numpy(), 30, 11)
    assert a == b and a['delta_r_ci_low'] == 0 and a['delta_r_ci_high'] == 0
