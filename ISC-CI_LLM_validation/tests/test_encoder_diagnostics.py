import numpy as np
import pandas as pd
import pytest
import torch

from iscci_validation.modeling import initialize_model
from iscci_validation.simulations import score_arguments
from semantic_retraining.encoder_diagnostics import (
    trace_arguments,
    paired_trace,
    choice_from_scores,
    activation_statistics,
    geometry_contrast,
    compare_rankings,
)


def fixture_model():
    values = torch.tensor([[0.2, 0.7], [0.8, 0.3], [0.4, 0.9], [0.0, 0.0]])
    return initialize_model(3, values, 0), ["a", "b", "q"]


def test_trace_reconstructs_original_graph_and_padding():
    model, names = fixture_model()
    data = pd.DataFrame(
        {
            "Premise 1": ["a", "a"],
            "Premise 2": [None, "b"],
            "Premise 3": [None, None],
            "Conclusion": ["q", "q"],
        }
    )
    trace = trace_arguments(model, data, names)
    np.testing.assert_allclose(
        trace["logits"], score_arguments(model, data, names), atol=1e-6
    )
    assert trace["supports"].tolist() == [[0, 3], [0, 1]]
    assert np.count_nonzero(trace["support_hub"][0, 1]) == 0
    with pytest.raises(ValueError):
        trace_arguments(model, data.assign(Conclusion="missing"), names)


def test_context_swap_reverses_nonmonotonicity_scores_and_constant_ties():
    model, names = fixture_model()
    items = pd.DataFrame(
        {
            "Argument 1-Premise 1": ["a"],
            "Argument 1-Premise 2": ["b"],
            "Argument 1-Conclusion": ["q"],
            "Argument 2-Premise 1": ["a"],
            "Argument 2-Premise 2": [None],
            "Argument 2-Conclusion": ["q"],
        }
    )
    native = paired_trace(model, items, names)
    swapped = paired_trace(model, items, names, mode="swapped")
    constant = paired_trace(
        model, items, names, mode="constant", constant_context=torch.zeros(1, 128)
    )
    np.testing.assert_allclose(swapped["delta"], -native["delta"], atol=1e-6)
    np.testing.assert_array_equal(constant["delta"], [0.0])
    assert not choice_from_scores(
        constant["first"]["logits"], constant["second"]["logits"]
    )[0]
    np.testing.assert_allclose(
        native["unit_contributions"].sum(axis=1), native["delta"], atol=1e-6
    )
    np.testing.assert_allclose(
        native["fixed_second_gate_delta"] + native["second_gate_residual"],
        native["delta"],
        atol=1e-6,
    )


def test_native_choice_is_logit_rank_not_lca_and_is_scale_invariant():
    a = np.array([-3.0, 1.0, 2.0])
    b = np.array([-1.0, 1.0, 0.0])
    expected = np.array([True, False, False])
    for scale in [0.01, 1.0, 100.0]:
        np.testing.assert_array_equal(
            choice_from_scores(scale * a + 7, scale * b + 7), expected
        )
    with pytest.raises(ValueError):
        choice_from_scores(a, np.array([np.nan, 1, 0]))


def test_semantic_diagnostics_are_hidden_unit_permutation_invariant():
    values = np.array([[0.1, 0.2, 0.9], [0.7, 0.8, 0.4], [0.2, 0.5, 0.1]])
    assert activation_statistics(values) == activation_statistics(values[:, [2, 0, 1]])
    a = geometry_contrast(values, ["a", "b", "q"], "a", "b", "q")
    b = geometry_contrast(values[:, [2, 0, 1]], ["a", "b", "q"], "a", "b", "q")
    for key in a:
        assert a[key] == pytest.approx(b[key])


def test_disagreement_is_counted_before_native_choice_and_ties_are_explicit():
    comparison = compare_rankings(
        np.array([1.0, -1.0, 0.0, 2.0]), np.array([-1.0, -2.0, 0.0, 1.0])
    )
    assert comparison["rank_disagreements"] == 1
    assert comparison["post_choice_only_disagreements"] == 0
    assert comparison["reference_ties"] == 1


def test_contextual_similarity_trace_preserves_original_lca_seed_and_parameters():
    from semantic_retraining.encoder_diagnostics import context_choice_trace
    from iscci_validation.simulations import model_similarity_context_predictions

    model, names = fixture_model()
    row = pd.Series(
        {
            "Premise 1": "a",
            "Conclusion 1": "b",
            "Conclusion 2": "q",
            "Distractor 1": "a",
            "Distractor 2": "b",
        },
        name=3,
    )
    expected = model_similarity_context_predictions(row, model, names, 20260804)
    result, arrays = context_choice_trace(row, model, names, 20260804)
    for key in expected:
        assert result[key] == pytest.approx(expected[key], abs=1e-12)
    assert arrays["Distractor 1_drift_rates"].shape == (3, 3)
    np.testing.assert_allclose(
        arrays["Distractor 1_drift_rates"].sum(axis=1), 1, atol=1e-6
    )


def test_mechanism_uncertainty_resamples_items_and_seeds_without_averaging_vectors():
    from semantic_retraining.encoder_report import mean_interval

    result = mean_interval(np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]), 100, 20261103)
    assert result["mean"] == 0.5 and result["seed_count"] == 2 and result["items"] == 3
    assert 0 <= result["ci_low"] <= 0.5 <= result["ci_high"] <= 1
    with pytest.raises(ValueError):
        mean_interval(np.array([1.0, 2.0]), 100, 1)


def test_actual_lca_stage_comparison_separates_preexisting_and_decision_stage_changes():
    from semantic_retraining.encoder_diagnostics import lca_rank_categories

    record = lca_rank_categories(
        np.array([-1, 1, 1]),
        np.array([1, 1, 1]),
        np.array([-1, 1, 1]),
        np.array([1, -1, 1]),
    )
    assert record["pre_lca_rank_changes"] == 1
    assert record["post_lca_only_rank_changes"] == 1
    assert record["post_lca_changes_with_preexisting_difference"] == 1


def test_prior_human_source_hashes_cannot_silently_change(tmp_path):
    from semantic_retraining.encoder_diagnostics import check_source_hashes
    from semantic_retraining.inventory import sha256

    path = tmp_path / "observations.csv"
    path.write_text("value\n1\n")
    record = {"observations.csv": sha256(path)}
    check_source_hashes(tmp_path, record)
    path.write_text("value\n2\n")
    with pytest.raises(ValueError):
        check_source_hashes(tmp_path, record)


def test_support_count_probe_excludes_support_objects_and_uses_no_human_ratings():
    from semantic_retraining.encoder_count_probe import count_baseline

    contexts = np.array([[0, 3], [0, 1]])
    logits = np.array([[99.0, 1.0, 3.0], [99.0, 99.0, -2.0]])
    record = count_baseline(logits, contexts, 3)
    assert record["single_mean"] == 2 and record["pair_mean"] == -2
    assert record["single_minus_pair_bias"] == 4
    assert record["single_query_cells"] == 2 and record["pair_query_cells"] == 1
    with pytest.raises(ValueError):
        count_baseline(logits[:, :2], contexts, 3)


def test_ablation_report_includes_blocked_taxonomy_without_fake_score():
    from semantic_retraining.encoder_report import ablation_order

    assert "A1_requires_review" in ablation_order()
    assert "A0_current" in ablation_order()
    assert len(ablation_order()) == 7
