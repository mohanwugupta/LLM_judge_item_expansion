import numpy as np
import pandas as pd
import pytest
import torch

from iscci_validation.modeling import initialize_model
from iscci_validation.simulations import _paired_arguments, score_arguments
from semantic_retraining.inventory import sha256
from semantic_retraining.mean_neutral_padding import (
    context_intervention,
    item_intervention,
    probe_intervention,
    summarize_items,
)


def fixture():
    embedding = torch.tensor([[0.2, 0.7], [0.8, 0.3], [0.4, 0.9], [0.0, 0.0]])
    model = initialize_model(3, embedding, 0)
    items = pd.DataFrame(
        {
            "Argument 1-Premise 1": ["a", "b"],
            "Argument 1-Premise 2": ["b", "a"],
            "Argument 1-Conclusion": ["q", "q"],
            "Argument 2-Premise 1": ["a", "b"],
            "Argument 2-Premise 2": [np.nan, np.nan],
            "Argument 2-Conclusion": ["q", "q"],
            "item_id": ["one", "two"],
        }
    )
    return model, ["a", "b", "q"], items


def test_mean_is_model_specific_excludes_padding_and_changes_only_singleton_context():
    model, names, _ = fixture()
    support = torch.tensor([[0, 3], [0, 1]])
    saved = {k: v.clone() for k, v in model.state_dict().items()}
    result = context_intervention(model, support, len(names))
    mu = model.input_to_independent.weight[:3].mean(0)
    torch.testing.assert_close(result["mu"], mu, rtol=0, atol=0)
    torch.testing.assert_close(
        result["native_context"], model.get_context_rep(support), rtol=0, atol=0
    )
    expected = model.nonlinearity(
        model.independent_to_context((saved["input_to_independent.weight"][0] + mu) / 2)
    )
    torch.testing.assert_close(result["neutral_context"][0], expected)
    torch.testing.assert_close(
        result["native_context"][1], result["neutral_context"][1], rtol=0, atol=0
    )
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, saved[k], rtol=0, atol=0)
    other, _, _ = fixture()
    with torch.no_grad():
        other.input_to_independent.weight[1].fill_(0.1)
    changed = context_intervention(other, support, 3)
    assert not torch.equal(result["mu"], changed["mu"])


def test_invalid_padding_or_support_is_rejected():
    model, _, _ = fixture()
    with pytest.raises(ValueError):
        context_intervention(model, torch.tensor([[3, 3]]), 3)
    with pytest.raises(ValueError):
        context_intervention(model, torch.tensor([[0]]), 3)
    with torch.no_grad():
        model.input_to_independent.weight[3, 0] = 0.1
    with pytest.raises(ValueError):
        context_intervention(model, torch.tensor([[0, 3]]), 3)


def test_items_preserve_native_predictions_pairs_queries_and_exact_decomposition(
    tmp_path,
):
    model, names, items = fixture()
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(model.state_dict(), checkpoint)
    original_hash = sha256(checkpoint)
    saved = {k: v.clone() for k, v in model.state_dict().items()}
    result, arrays = item_intervention(model, items, names)
    first, second = _paired_arguments(items)
    np.testing.assert_array_equal(
        result.pair_logit, score_arguments(model, first, names)
    )
    np.testing.assert_array_equal(
        result.native_singleton_logit, score_arguments(model, second, names)
    )
    np.testing.assert_array_equal(
        arrays["pair_logits_native"], arrays["pair_logits_neutral"]
    )
    np.testing.assert_array_equal(
        arrays["query_hub_native"], arrays["query_hub_neutral"]
    )
    np.testing.assert_allclose(
        result.native_margin,
        result.neutral_margin + result.mean_shift_component,
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        result.mean_shift_component,
        result.native_singleton_logit - result.neutral_singleton_logit,
        rtol=0,
        atol=1e-12,
    )
    assert result.context_gate_switch.between(0, 1).all()
    assert result.dependent_gate_switch.between(0, 1).all()
    assert original_hash == sha256(checkpoint)
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, saved[k], rtol=0, atol=0)


def test_nonmatching_original_argument_structure_is_rejected():
    model, names, items = fixture()
    with pytest.raises(ValueError):
        item_intervention(model, items.assign(**{"Argument 2-Conclusion": "a"}), names)


def test_probe_preserves_pair_scores_and_excludes_in_support_queries():
    model, _, _ = fixture()
    contexts = np.array([[0, 3], [1, 3], [2, 3], [0, 1], [1, 2]])
    frame, arrays, summary = probe_intervention(model, contexts, np.arange(3), 3)
    assert arrays["native_logits"].shape == (5, 3)
    np.testing.assert_array_equal(
        arrays["native_logits"][3:], arrays["neutral_logits"][3:]
    )
    assert arrays["out_of_support"].sum() == 8
    assert summary["singleton_supports"] == 3 and summary["pair_supports"] == 2
    assert frame["support_size"].tolist() == [1, 1, 1, 2, 2]
    np.testing.assert_array_equal(frame.loc[3:, "mean_logit_change"], 0)


def test_summary_uses_paired_item_seed_differences_and_rejects_missing_seeds():
    rows = []
    for condition in ["released_reference", "human__human"]:
        for seed in range(4):
            for item in ["a", "b"]:
                good = condition == "released_reference"
                rows.append(
                    dict(
                        condition=condition,
                        seed=seed,
                        item_id=item,
                        native_preference=float(good),
                        neutral_preference=1.0,
                        native_margin=1.0 if good else -1.0,
                        neutral_margin=1.0,
                        mean_shift_component=0.0 if good else -2.0,
                        ranking_changed=float(not good),
                        context_change_norm=1.0,
                        dependent_change_norm=1.0,
                        context_gate_switch=0.0,
                        dependent_gate_switch=0.0,
                    )
                )
    frame = pd.DataFrame(rows)
    summary, paired, gaps, per_seed = summarize_items(frame, repetitions=100)
    gap = gaps.set_index("metric")
    assert gap.loc["native_preference_gap", "mean"] == 1
    assert gap.loc["neutral_preference_gap", "mean"] == 0
    assert gap.loc["preference_gap_change", "mean"] == -1
    assert gap.loc["preference_gap_change", "ci_low"] == -1
    assert len(per_seed) == 8 and len(paired) > 0 and len(summary) > 0
    with pytest.raises(ValueError):
        summarize_items(
            frame[~((frame.condition == "human__human") & (frame.seed == 3))],
            repetitions=100,
        )


def test_probe_uncertainty_pairs_intervention_and_resamples_both_support_sizes():
    from semantic_retraining.mean_neutral_padding import summarize_probes

    rows = []
    for seed in range(4):
        for i, size in enumerate([1, 1, 2, 2, 2]):
            rows.append(
                dict(
                    condition="test",
                    seed=seed,
                    support_id=i,
                    support_size=size,
                    native_mean_logit=1.0 if size == 1 else 2.0,
                    neutral_mean_logit=3.0 if size == 1 else 2.0,
                    mean_logit_change=2.0 if size == 1 else 0.0,
                    context_change_norm=1.0,
                    dependent_change_norm=1.0,
                    context_gate_switch=0.0,
                    dependent_gate_switch=0.0,
                )
            )
    result = summarize_probes(pd.DataFrame(rows), repetitions=100).set_index("metric")
    assert result.loc["native_single_minus_pair", "mean"] == -1
    assert result.loc["neutral_single_minus_pair", "mean"] == 1
    assert result.loc["count_gap_change", "ci_low"] == 2


def test_probe_native_contexts_replay_the_original_chunking_exactly():
    rng = np.random.default_rng(24)
    embedding = torch.from_numpy(
        np.vstack(
            [
                rng.uniform(size=(20, 64)).astype(np.float32),
                np.zeros((1, 64), np.float32),
            ]
        )
    )
    model = initialize_model(3, embedding, 4)
    contexts = np.array([[i % 20, 20 if i % 3 else (i + 1) % 20] for i in range(67)])
    _, arrays, _ = probe_intervention(model, contexts, np.arange(20), 20)
    expected = torch.cat(
        [
            model.get_context_rep(torch.from_numpy(contexts[i : i + 32]).long())
            for i in range(0, len(contexts), 32)
        ]
    )
    np.testing.assert_array_equal(arrays["native_context"], expected.detach().numpy())


def test_report_preserves_missing_or_corrupted_source_guard(tmp_path):
    from semantic_retraining.mean_neutral_padding import verify_outputs, VERSION
    import json

    file = tmp_path / "source.pt"
    file.write_bytes(b"original")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            dict(
                version=VERSION,
                complete=True,
                outputs={},
                sources={str(file): sha256(file)},
            )
        )
    )
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="source changed"):
        verify_outputs(tmp_path)


def test_report_requires_verified_completed_data_before_creating_figures(tmp_path):
    from semantic_retraining.mean_neutral_padding import report

    destination = tmp_path / "report"
    with pytest.raises(FileNotFoundError):
        report(tmp_path / "missing", destination)
    assert not destination.exists()
