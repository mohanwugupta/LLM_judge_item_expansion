import numpy as np
import pandas as pd
import torch

from semantic_retraining import isc_remediation as remedy
from semantic_retraining.isc_paper import source_modules, SOURCE


def test_transfer_preserves_size_rep_and_freezes_every_noncontrol_parameter():
    _, _, models = source_modules()
    base = models.ISCModel(num_objects=2, num_output=4, device="cpu")
    tuned = remedy.task_only_model(base, 2)
    with torch.no_grad():
        original = torch.sigmoid(
            base.context_input_to_task_context_rep_weights(torch.eye(36)[[33, 33]])
        )
        transferred = torch.sigmoid(
            tuned.context_input_to_task_context_rep_weights(torch.eye(2))
        )
    torch.testing.assert_close(original, transferred, atol=1e-7, rtol=1e-6)
    assert [n for n, p in tuned.named_parameters() if p.requires_grad] == [
        "context_input_to_task_context_rep_weights.weight"
    ]
    assert remedy.control_parameter_count(tuned) == 32
    frozen = remedy.frozen_state(tuned)
    x = [torch.eye(2), torch.eye(2)]
    tuned.train(x, torch.tensor([[1.0, 0, 0, 0], [0, 1.0, 0, 0]]), epochs=1)
    assert remedy.same_state(frozen, remedy.frozen_state(tuned))


def test_aliases_cover_all_original_items_and_preserve_both_ambiguous_choices():
    meta = pd.read_csv(SOURCE / "data/leuven_size.csv")
    trials = pd.read_csv(SOURCE / "data/leuven_triplets_meanagree.csv")
    variants = remedy.mapping_variants(
        meta, set(trials[["head", "O1", "O2"]].values.flatten())
    )
    assert len(variants) == 4
    for _, mapping in variants:
        assert all(
            row[k] in mapping
            for _, row in trials.iterrows()
            for k in ["head", "O1", "O2"]
        )
    assert len({mapping["prybar"] for _, mapping in variants}) == 2
    assert len({mapping["sweat shirt"] for _, mapping in variants}) == 2


def test_comparison_matches_reference_bias_and_explicit_schedule():
    cfg = remedy.load_config()
    assert cfg["comparison"] == dict(
        epochs=30,
        biases=True,
        learning_rate=0.05,
        batch_size=64,
        target_policy="literal historical targets matched to main reference",
    )
    assert cfg["task_control"]["analysis5_epochs"] == 5
    assert cfg["seeds"] == list(range(10))


def test_size_metric_does_not_change_training_rng(monkeypatch):
    from types import SimpleNamespace

    def metric(*args, **kwargs):
        return np.random.random(3), np.random.random(3)

    monkeypatch.setattr(
        remedy,
        "source_modules",
        lambda: (SimpleNamespace(cosine_splithalf=metric), None, None),
    )
    model = SimpleNamespace(get_context_dependent_reps=lambda: np.zeros((2, 4, 3)))
    np.random.seed(42)
    before = np.random.get_state()
    remedy.isolated_size_metric(model, [[0], [1], [2], [3]], 700)
    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
