from contextlib import chdir
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from semantic_retraining.v6_training_recovery import cpu_stimulus_device


def test_device_override_is_scoped_and_restored_even_on_failure():
    selector = lambda: torch.device('meta')
    data = SimpleNamespace(set_torch_device=selector)
    rng = torch.get_rng_state().clone()
    with pytest.raises(RuntimeError, match='fixture'):
        with cpu_stimulus_device(data):
            assert torch.zeros(2, device=data.set_torch_device()).device.type == 'cpu'
            raise RuntimeError('fixture')
    assert data.set_torch_device is selector
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize('factory', ['make_full_distractor_training_data',
                                   'make_behavioral_experiment_training_data'])
def test_original_stimulus_values_and_rng_are_identical_to_cpu_reference(factory):
    from leuven_expansion.luna_automated_training import original_models
    from semantic_retraining.luna_control_learning import SOURCE
    from unittest.mock import patch
    original_models()
    data = sys.modules['data']
    original_selector = data.set_torch_device
    with chdir(SOURCE):
        np.random.seed(19)
        torch.manual_seed(19)
        with patch.object(data, 'set_torch_device', lambda: torch.device('cpu')):
            expected = getattr(data, factory)()
        expected_rng = torch.get_rng_state().clone()
        expected_numpy = np.random.get_state()
        np.random.seed(19)
        torch.manual_seed(19)
        with patch.object(data, 'set_torch_device', lambda: torch.device('meta')):
            with cpu_stimulus_device(data):
                actual = getattr(data, factory)()
        assert torch.equal(expected_rng, torch.get_rng_state())
        actual_numpy = np.random.get_state()
        assert np.array_equal(expected_numpy[1], actual_numpy[1])
        assert expected_numpy[2:] == actual_numpy[2:]
    assert data.set_torch_device is original_selector
    for a, b in zip(actual, expected):
        if isinstance(a, list) and a and isinstance(a[0], torch.Tensor):
            assert all(x.device.type == 'cpu' and torch.equal(x, y) for x, y in zip(a, b))
        elif isinstance(a, torch.Tensor):
            assert a.device.type == 'cpu' and torch.equal(a, b)
        else:
            assert np.array_equal(a, b)
