import numpy as np
from semantic_retraining.v6_followup_structure import other_feature_prediction


def test_target_feature_does_not_select_its_own_neighbors():
    x = np.array([[0, 1, 1], [1, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=float)
    before = other_feature_prediction(x, 0, k=2)
    changed = x.copy(); changed[0, 0] = 1
    after = other_feature_prediction(changed, 0, k=2)
    assert before[0] == after[0]
    assert np.isfinite(before).all()
