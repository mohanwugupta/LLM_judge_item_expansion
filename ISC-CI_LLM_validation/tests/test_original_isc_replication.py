from pathlib import Path

import numpy as np
import pytest
import torch

from semantic_retraining.original_isc import original_dataset, upstream_symbols
from semantic_retraining.train_isc import TrainingConfig, fit
from semantic_retraining.training_adapter import TaskDataset

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "upstream/IntegratedSemanticsControl"


def test_original_dataset_preserves_historical_and_corrected_rows():
    legacy = original_dataset(SOURCE, corrected=False)
    fixed = original_dataset(SOURCE, corrected=True)
    assert legacy.values.shape == fixed.values.shape == (350, 2896)
    assert len(legacy) == len(fixed) == 7057
    assert legacy.task_count == fixed.task_count == 36
    assert np.array_equal(legacy.pairs, fixed.pairs)
    assert legacy.exposure()["zero_target_patterns"] == 1532
    assert fixed.exposure()["zero_target_patterns"] == 0
    assert fixed.values.sum() > legacy.values.sum()


def test_our_historical_adapter_matches_the_unedited_released_loader(monkeypatch):
    original = upstream_symbols(
        SOURCE / "data.py",
        ["load_leuven", "make_ohe", "make_input", "make_training_data"],
    )
    monkeypatch.chdir(SOURCE)
    x, y = original["make_training_data"](device="cpu")
    dataset = original_dataset(SOURCE)
    for start in range(0, len(dataset), 256):
        indices = np.arange(start, min(start + 256, len(dataset)))
        actual = dataset.inputs(indices)
        assert torch.equal(actual[0], x[0][indices])
        assert torch.equal(actual[1], x[1][indices])
        assert torch.equal(dataset.targets(indices), y[indices])


@pytest.mark.parametrize("biases", [False, True])
def test_our_training_updates_match_upstream_with_the_same_batches(biases):
    import pandas as pd

    dataset = TaskDataset(
        pd.DataFrame([[1, 0], [0, 1]], index=["a", "b"], columns=["f", "g"]),
        {"f": 0, "g": 1},
        2,
    )
    config = TrainingConfig(
        max_epochs=2,
        batch_size=1,
        learning_rate=0.05,
        stopping="fixed_budget",
        biases=biases,
        max_seconds=30,
    )
    actual, _, _ = fit(dataset, 7, config)
    symbols = upstream_symbols(SOURCE / "models.py", ["ISCModel"])
    torch.manual_seed(7)
    expected = symbols["ISCModel"](
        num_objects=2, num_output=2, num_tasks=2, device="cpu", biases=biases
    )
    expected.metrics = []
    np.random.seed(7)
    expected.train(
        dataset.inputs(np.arange(len(dataset))),
        dataset.targets(np.arange(len(dataset))),
        epochs=2,
        batch_size=1,
    )
    for name, value in expected.state_dict().items():
        torch.testing.assert_close(
            value, actual.state_dict()[name], rtol=1e-5, atol=1e-7
        )
