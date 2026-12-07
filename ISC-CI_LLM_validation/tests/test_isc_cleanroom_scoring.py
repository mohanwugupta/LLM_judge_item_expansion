"""Tests for the standalone audit, without importing historical evaluators."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.distance import pdist, squareform
from scipy.special import expit


SCRIPT = Path(__file__).resolve().parents[1] / "isc_cleanroom_independent_scoring.py"
spec = importlib.util.spec_from_file_location("isc_cleanroom", SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def state(biases=True):
    rng = np.random.default_rng(19)
    shapes = {
        "item_input_to_hub_weights": (2, 3),
        "context_input_to_task_context_rep_weights": (2, 2),
        "task_context_rep_to_context_dependent_rep_weights": (4, 2),
        "hub_to_context_dependent_rep_weights": (4, 2),
        "context_dependent_rep_to_output_weights": (5, 4),
        "hub_to_output_weights": (5, 2),
    }
    result = {}
    for name, shape in shapes.items():
        result[name + ".weight"] = torch.tensor(
            rng.normal(size=shape), dtype=torch.float32
        )
        if biases or name == "hub_to_output_weights":
            result[name + ".bias"] = torch.tensor(
                rng.normal(size=shape[0]), dtype=torch.float32
            )
    return result


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("biases", [False, True])
def test_raw_loading_biases_and_object_order(tmp_path, wrapped, biases):
    raw = state(biases)
    payload = {"state_dict": raw, "object_ids": ["a", "b", "c"]} if wrapped else raw
    path = tmp_path / "checkpoint.pt"
    torch.save(payload, path)
    loaded, info = audit.load_checkpoint(path, ["a", "b", "c"])
    assert info["wrapped_state_dict"] == wrapped
    assert info["object_order_basis"] == (
        "checkpoint_exact" if wrapped else "external_source_order_assumed"
    )
    assert len(info["bias_keys"]) == (6 if biases else 1)
    assert info["dimensions"]["objects"] == 3
    hub, task, controlled = audit.activations(loaded, [0, 1])
    expected_hub = expit(
        raw["item_input_to_hub_weights.weight"].numpy().T
        + (raw["item_input_to_hub_weights.bias"].numpy() if biases else 0)
    )
    np.testing.assert_allclose(hub, expected_hub, atol=1e-7)
    assert task.shape == (2, 2)
    assert controlled.shape == (2, 3, 4)
    _, _, numpy_controlled = audit.activations(loaded, [0, 1], backend="numpy64")
    np.testing.assert_allclose(controlled, numpy_controlled, atol=2e-7)


def test_rejects_wrong_order_or_architecture(tmp_path):
    path = tmp_path / "checkpoint.pt"
    torch.save({"state_dict": state(), "object_ids": ["b", "a", "c"]}, path)
    with pytest.raises(ValueError, match="object order"):
        audit.load_checkpoint(path, ["a", "b", "c"])
    raw = state()
    raw["hub_to_output_weights.weight"] = torch.zeros(5, 7)
    torch.save(raw, path)
    with pytest.raises(ValueError, match="architecture"):
        audit.load_checkpoint(path, ["a", "b", "c"])


def test_cosine_direct_math_matches_scipy_and_rejects_zero():
    x = np.random.default_rng(6).normal(size=(8, 7)).astype(np.float32)
    actual = audit.cosine_matrix(x)
    np.testing.assert_allclose(actual, 1 - squareform(pdist(x, "cosine")), atol=1e-15)
    with pytest.raises(ValueError, match="zero"):
        audit.cosine_matrix(np.zeros((2, 3)))


def trials():
    return [
        {
            "tname": "a_b_c",
            "head": "a",
            "O1": "b",
            "O2": "c",
            "Winner": "c",
            "pChoseO1": "0.2",
            "ttype": "CC",
        }
    ]


def test_margin_orientation_tie_and_mapping_collisions():
    variants = {
        "0": {"label": "collision", "indices": {"a": 0, "b": 1, "c": 1}},
        "3": {"label": "bijective", "indices": {"a": 0, "b": 1, "c": 2}},
    }
    identity = audit.audit_mappings(variants, trials(), ["a", "b", "c"])
    assert not identity[0]["one_to_one"]
    assert identity[0]["collapsed_trials"] == 1
    assert identity[1]["one_to_one"]
    similarity = np.array([[1, 0.1, 0.6], [0.1, 1, 0.5], [0.6, 0.5, 1]])
    rows = audit.score_trials(similarity, trials(), variants, "g", 0)
    assert rows[0]["margin"] == 0
    assert rows[0]["prediction"] == "c"
    assert rows[1]["margin"] == pytest.approx(-0.5)
    assert rows[1]["correct"] == 1


def test_ensemble_is_similarity_average_not_coordinate_average():
    x = np.array([[1.0, 0], [0, 1], [1, 1]])
    y = np.array([[0.0, 1], [1, 0], [1, 1]])
    matrices = [audit.cosine_matrix(z) for z in [x, y]]
    np.testing.assert_allclose(audit.mean_similarity(matrices), matrices[0], atol=1e-15)
    assert not np.allclose(
        audit.mean_similarity(matrices), audit.cosine_matrix((x + y) / 2)
    )


def test_trace_comparison_requires_exact_keys_and_reports_disagreements():
    variants = {"3": {"label": "v", "indices": {"a": 0, "b": 1, "c": 2}}}
    rows = audit.score_trials(np.eye(3), trials(), variants, "released", 0)
    prior = [{k: str(v) for k, v in rows[0].items()}]
    assert audit.compare_traces(rows, prior)["binary_disagreements"] == 0
    prior[0]["margin"] = "0.125"
    prior[0]["prediction"] = "b"
    prior[0]["correct"] = "0"
    result = audit.compare_traces(rows, prior)
    assert result["max_abs_margin_difference"] == 0.125
    assert result["binary_disagreements"] == 1
    with pytest.raises(ValueError, match="keys"):
        audit.compare_traces(rows, [])
    with pytest.raises(ValueError, match="duplicate"):
        audit.compare_traces(rows, prior + prior)
    prior[0]["margin"] = "nan"
    with pytest.raises(ValueError, match="finite"):
        audit.compare_traces(rows, prior)


def test_saved_csv_rederived_without_trusting_modacc():
    rows = [
        dict(trials()[0], ircosPred="c", modAcc="0"),
        dict(trials()[0], ircosPred="b", modAcc="1"),
    ]
    result = audit.saved_csv_agreement(rows)
    assert result["items"] == 2
    assert result["correct"] == 1
    assert result["saved_modAcc_disagreements"] == 2


def test_source_order_accounts_for_excluded_historical_object(tmp_path):
    path = tmp_path / "patterns.ex"
    path.write_text(
        "name: aC1 i: 0 351 t: 1;\nname: omittedC1 i: 1 351 t: 2;\nname: bC1 i: 2 351 t: 3;\n"
    )
    result = audit.check_source_order(path, ["a", "b"])
    assert result["excluded_pattern_names"] == ["omitted"]
    assert result["retained_pattern_sequence_matches_metadata"]
    with pytest.raises(ValueError, match="order"):
        audit.check_source_order(path, ["b", "a"])


def test_core_rsa_excludes_null_context_and_uses_upper_triangle():
    rng = np.random.default_rng(8)
    features = [
        rng.uniform(0.1, 1, (5, 4)),
        np.zeros((5, 2)),
        rng.uniform(0.1, 1, (5, 3)),
        rng.uniform(0.1, 1, (5, 6)),
    ]
    task = audit.cosine_matrix(rng.normal(size=(4, 7))) - 1
    contexts, reference, predicted = audit.core_task_rsa(features, task)
    assert contexts == [0, 2, 3]
    expected = task[np.ix_(contexts, contexts)][np.triu_indices(3, 1)]
    np.testing.assert_array_equal(predicted, expected)
    first = np.corrcoef(features[0])[np.triu_indices(5, 1)]
    second = np.corrcoef(features[2])[np.triu_indices(5, 1)]
    assert reference[0] == pytest.approx(np.corrcoef(first, second)[0, 1])


@pytest.mark.parametrize(
    "path,expected",
    [
        ("/native/seed_7/checkpoint.pt", 7),
        ("/isc_cleanroom_20261122_v2/fresh/csc_model_9.torch", 9),
        ("/isc_cleanroom_20261122_v2/fresh/comparison_model_3.torch", 3),
        ("/released/csc_model_1-nobias.torch", 1),
    ],
)
def test_extra_groups_accept_native_and_raw_original_names(path, expected):
    assert audit.checkpoint_seed(Path(path)) == expected


def test_extra_group_does_not_invent_seed_from_arbitrary_filename():
    with pytest.raises(ValueError, match="seed"):
        audit.checkpoint_seed(Path("/run/20261122/checkpoint.pt"))


def test_archive_choice_comparison_uses_predictions_not_human_accuracy():
    trial_rows = [dict(trials()[0], ircosPred="b")]
    predictions = audit.score_trials(
        np.eye(3),
        trial_rows,
        {"3": {"label": "v", "indices": {"a": 0, "b": 1, "c": 2}}},
        "released",
        0,
    )
    assert predictions[0]["correct"] == 1
    result = audit.archive_choice_comparison(predictions, trial_rows)
    assert result[0]["archive_prediction_matches"] == 0
    assert result[0]["archive_prediction_agreement"] == 0
    assert not result[0]["archive_predictions_exact_match"]
    with pytest.raises(ValueError, match="coverage"):
        audit.archive_choice_comparison(predictions + predictions, trial_rows)
