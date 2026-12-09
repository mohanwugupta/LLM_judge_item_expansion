import numpy as np
import torch
from semantic_retraining.unified_controls import remap_original_trials


def test_control_trial_mapping_preserves_strengths_and_excludes_missing_objects():
    x = [torch.tensor([[1., .975, 0.], [0., 1., .975]]), torch.ones(2, 2)]
    y = torch.zeros(2, 2896); y[:, 2541] = 1
    xx, yy, mask = remap_original_trials(x, y, {0: 1, 1: 0}, 2, 7)
    assert mask.tolist() == [True, False]
    assert xx[0].tolist() == [[.9750000238418579, 1.]]
    assert yy.shape == (1, 14) and yy[0, 7] == 1
    assert torch.count_nonzero(yy) == 1
