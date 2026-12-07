import numpy as np
import pandas as pd
import pytest

from semantic_retraining.human_registry import validate_activations
from semantic_retraining.human_semantics import similarity_items, rsa_correspondence
from semantic_retraining.human_study import planned_pairs, require_baseline


def test_common_view_refits_cv_and_retains_unmapped_items():
    from semantic_retraining.human_semantics import restrict_common, attach_trials

    data = pd.DataFrame(
        {
            "source_row": range(4),
            "participant_id": [0, 1, 0, 1],
            "Premise 1": ["a", "a", "a", "a"],
            "Conclusion": ["b", "b", "c", "c"],
            "Domain": ["Birds"] * 4,
            "Normalized Similarity": [0.1, 0.3, 0.8, 1.0],
        }
    )
    result = similarity_items(np.eye(3), ["a", "b", "c"], data, "fixture", 0, "raw")
    common = restrict_common(result, {"a", "b"}, 5)
    assert len(common) == 2 and common.prediction.notna().sum() == 1
    assert (
        common.loc[common.Conclusion == "c", "prediction_status"].iloc[0]
        == "outside_common_inventory"
    )
    trials = attach_trials(common, data)
    assert len(trials) == len(data) and trials.source_row.tolist() == list(range(4))
    assert trials.loc[trials.Conclusion == "c", "prediction"].isna().all()
    np.testing.assert_array_equal(trials.observed, data["Normalized Similarity"])


def test_human_domain_item_counts_are_original():
    from semantic_retraining.human_registry import DATA
    from iscci_validation.behavior import load_tasks
    from iscci_validation.behavior import item_table

    data = load_tasks(DATA)["similarity"]
    actual = item_table("similarity", data)[0].groupby("dataset").size().to_dict()
    assert len(data) == 54888
    assert actual == {
        "Birds": 435,
        "Clothing": 406,
        "Fish": 253,
        "Insects": 325,
        "Mammals": 435,
        "Reptiles": 190,
        "Tools": 351,
        "Vehicles": 351,
        "Weapons": 171,
    }


def test_task_cues_do_not_change_hub_but_change_controlled_representation():
    from semantic_retraining.human_semantics import task_activations
    from semantic_retraining.modeling import ISCModel

    model = ISCModel(4, 3, 2)
    a, ca = task_activations(model, 0)
    b, cb = task_activations(model, 1)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(ca, cb)
    with pytest.raises(ValueError):
        task_activations(model, 2)


def test_unplanned_cross_and_unpaired_seed_are_rejected():
    from semantic_retraining.human_study import check_request

    assert check_request("human", "human", 2) == "matched"
    assert check_request("v2", "human", 3) == "crossed"
    with pytest.raises(ValueError):
        check_request("v3_A", "v2", 0)
    with pytest.raises(ValueError):
        check_request("human", "human", 4)


def test_identity_validation_never_fills_missing_or_duplicates():
    values = np.full((3, 64), 0.5, dtype=np.float32)
    validate_activations(values, ["a", "b", "c"], ["a", "b", "c"])
    for names in [["a", "a", "c"], ["a", "c", "b"], ["a", "b"]]:
        with pytest.raises(ValueError):
            validate_activations(values, names, ["a", "b", "c"])


def test_cosine_predictions_keep_original_items_and_missingness():
    data = pd.DataFrame(
        {
            "Premise 1": ["a", "a", "a"],
            "Conclusion": ["a", "b", "missing"],
            "Domain": ["Birds"] * 3,
            "Normalized Similarity": [1.0, 0.5, 0.2],
        }
    )
    values = np.array([[1.0, 0.0], [0.0, 1.0]])
    result = similarity_items(values, ["a", "b"], data, "fixture", 0, "semantic_hub")
    by_pair = result.set_index(["Premise 1", "Conclusion"])
    assert by_pair.loc[("a", "a"), "prediction"] == 1
    assert by_pair.loc[("a", "b"), "prediction"] == 0
    assert np.isnan(by_pair.loc[("a", "missing"), "prediction"])
    assert len(result) == 3 and result["item_id"].is_unique


def test_rsa_uses_feature_correlation_and_representation_cosine_not_substituted_tasks():
    values = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 1]], float)
    hub = np.array([[1, 2], [3, 1], [2, 4], [4, 2]], float)
    controlled = np.array([[2, 1], [1, 3], [4, 2], [2, 4]], float)
    result = rsa_correspondence(values, hub, controlled)
    from scipy.spatial.distance import pdist
    from scipy.stats import pearsonr

    i, j = np.triu_indices(4, 1)
    reference = np.corrcoef(values)[i, j]
    assert result["independent_pearson"] == pytest.approx(
        pearsonr(reference, -pdist(hub, "cosine")).statistic
    )
    assert result["dependent_pearson"] == pytest.approx(
        pearsonr(reference, -pdist(controlled, "cosine")).statistic
    )
    assert result["valid_pairs"] == 6


def test_study_has_only_twelve_diagonals_and_six_focused_crosses():
    pairs = planned_pairs()
    assert len(pairs["matched"]) == 12 and len(pairs["crossed"]) == 6
    assert all(a == b for a, b in pairs["matched"])
    assert ("random_human", "human") in pairs["crossed"]
    assert ("human", "v4_b_calibrated") in pairs["crossed"]
    assert not any("ensemble_calibrated" in p for v in pairs.values() for p in v)


def test_failed_or_missing_original_baseline_blocks_new_behavior(tmp_path):
    with pytest.raises((ValueError, FileNotFoundError)):
        require_baseline(tmp_path)


def test_job_selection_is_paired_and_never_expands_factorial():
    from semantic_retraining.human_study import select_jobs

    jobs = select_jobs("matched")
    assert len(jobs) == 48 and len(set(jobs)) == 48
    assert len(select_jobs("crossed")) == 24
    assert select_jobs("matched", condition="human", seed=2) == [("human", "human", 2)]
    assert select_jobs(
        "crossed", semantic_source="v2", context_source="human", seed=1
    ) == [("v2", "human", 1)]
    with pytest.raises(ValueError):
        select_jobs("matched", semantic_source="v2", context_source="human")
    with pytest.raises(ValueError):
        select_jobs("matched", seed=5)


def test_training_requires_transfer_smoke_not_just_baseline(tmp_path):
    from semantic_retraining.human_study import require_transfer_gate

    with pytest.raises((ValueError, FileNotFoundError)):
        require_transfer_gate(tmp_path)


def test_behavior_metadata_keeps_both_seed_identities():
    from semantic_retraining.human_evaluation import prediction_identity

    result = prediction_identity(
        pd.DataFrame({"prediction": [0.2, 0.7]}), "v2", "human", 2, "abc", "def"
    )
    assert result.semantic_seed.tolist() == [
        2,
        2,
    ] and result.downstream_seed.tolist() == [2, 2]
    assert set(result.semantic_source) == {"v2"} and set(result.context_source) == {
        "human"
    }
    assert set(result.stage1_checkpoint_sha256) == {"abc"} and set(
        result.stage2_checkpoint_sha256
    ) == {"def"}


def test_focused_grid_does_not_impute_unscheduled_cells():
    from semantic_retraining.human_reporting import focused_grid

    table = pd.DataFrame(
        {"condition": ["human__human", "v2__human"], "mean": [0.6, 0.3]}
    )
    grid = focused_grid(table)
    assert grid.loc["human", "human"] == 0.6 and grid.loc["v2", "human"] == 0.3
    assert pd.isna(grid.loc["v2", "v2"]) and pd.isna(grid.loc["random_human", "v2"])


def test_statistics_keep_seed_means_not_average_activations():
    from semantic_retraining.human_evaluation import summary_job
    from iscci_validation.behavior import metrics_for_items

    data = pd.DataFrame(
        {
            "Premise 1": ["a", "a", "b", "b"],
            "Conclusion": ["b", "c", "c", "a"],
            "Domain": ["Birds"] * 4,
            "Normalized Similarity": [0.1, 0.5, 0.9, 0.2],
        }
    )
    a = similarity_items(
        np.array([[1.0, 0], [0, 1], [1, 1]]), ["a", "b", "c"], data, "fixture", 0, "hub"
    )
    b = similarity_items(
        np.array([[1.0, 2], [3, 1], [2, 1]]), ["a", "b", "c"], data, "fixture", 1, "hub"
    )
    per_seed, summary = summary_job(pd.concat([a, b]), 10, 12)
    expected = (
        metrics_for_items(a)["paper_statistic"]
        + metrics_for_items(b)["paper_statistic"]
    ) / 2
    assert summary.loc[summary.metric == "paper_statistic", "mean"].iloc[
        0
    ] == pytest.approx(expected)
    assert per_seed.seed.nunique() == 2


def test_summary_inventory_includes_missing_runs_and_no_196_factorial():
    from semantic_retraining.human_reporting import summary_inventory

    table = summary_inventory([])
    assert len(table) == 20
    assert set(table.status) == {"not_evaluated"}
    assert set(table.query("condition=='v2__human'").semantic_source) == {"v2"}
    assert table.completed_seeds.eq(0).all()


def test_summary_inventory_rejects_duplicate_seed_records():
    from semantic_retraining.human_reporting import summary_inventory

    record = {
        "condition": "human__human",
        "semantic_source": "human",
        "context_source": "human",
        "downstream_seed": 0,
    }
    with pytest.raises(ValueError):
        summary_inventory([record, record])


def test_paired_raw_hub_comparison_uses_common_defined_items():
    from semantic_retraining.human_evaluation import common_defined_pair

    data = pd.DataFrame(
        {
            "Premise 1": ["a", "a", "b"],
            "Conclusion": ["b", "c", "c"],
            "Domain": ["Birds"] * 3,
            "Normalized Similarity": [0.2, 0.5, 0.8],
        }
    )
    a = similarity_items(np.eye(3), ["a", "b", "c"], data, "hub", 0, "hub")
    b = a.assign(condition="raw").copy()
    b.loc[0, "prediction"] = np.nan
    result = common_defined_pair(pd.concat([a, b]), ("hub", "raw"))
    assert len(result) == 6
    assert result.groupby("condition").prediction.count().to_dict() == {
        "hub": 2,
        "raw": 2,
    }
    assert result[result.item_id == a.item_id.iloc[0]].cv_fold.eq(-1).all()


def test_passed_baseline_rejects_modified_evidence(tmp_path):
    import json
    from semantic_retraining.human_study import settings
    from semantic_retraining.inventory import sha256
    from semantic_retraining.provenance import digest

    (tmp_path / "model_registry.json").write_text("{}")
    directory = tmp_path / "original_baseline"
    directory.mkdir()
    evidence = directory / "statistics.csv"
    evidence.write_text("value\n1\n")
    gate = {
        "passed": True,
        "study_signature": {
            "registry_sha256": sha256(tmp_path / "model_registry.json"),
            "protocol_sha256": digest(settings()),
        },
        "output_sha256": {"statistics.csv": sha256(evidence)},
    }
    (directory / "fidelity_gate.json").write_text(json.dumps(gate))
    assert require_baseline(tmp_path)["passed"]
    evidence.write_text("value\n2\n")
    with pytest.raises(ValueError, match="evidence changed"):
        require_baseline(tmp_path)


def test_saved_prediction_copy_cannot_drop_or_change_human_items():
    from semantic_retraining.human_evaluation import check_prediction_copy

    a = pd.DataFrame(
        {
            "condition": ["human", "human"],
            "seed": [0, 0],
            "task": ["similarity"] * 2,
            "item_id": ["b", "a"],
            "prediction": [0.3, 0.4],
            "human": [0.4, 0.5],
            "cv_prediction": [0.2, 0.7],
        }
    )
    check_prediction_copy(a, a.iloc[::-1])
    with pytest.raises(ValueError):
        check_prediction_copy(a, a.iloc[:1])
    changed = a.copy()
    changed.loc[0, "human"] = 0.1
    with pytest.raises(ValueError):
        check_prediction_copy(a, changed)


def test_transfer_rejects_changed_context_matrix_before_training(tmp_path, monkeypatch):
    import json
    import semantic_retraining.human_study as study

    (tmp_path / "model_registry.json").write_text(
        json.dumps(
            {
                "semantic_models": [
                    {
                        "kind": "new_semantic",
                        "condition": "human",
                        "matrix_file_sha256": "original",
                    }
                ]
            }
        )
    )
    monkeypatch.setattr(study, "sha256", lambda path: "changed")
    with pytest.raises(ValueError, match="matrix changed"):
        study.frozen_matrix(tmp_path, "human")


def test_coverage_observation_denominators_are_dataset_specific():
    from semantic_retraining.human_evaluation import behavior_coverage

    data = pd.DataFrame(
        {
            "Premise 1": ["a", "a", "a", "b"],
            "Conclusion": ["b", "b", "c", "c"],
            "Domain": ["Birds", "Birds", "Birds", "Fish"],
            "Normalized Similarity": [0.2, 0.4, 0.5, 0.8],
        }
    )
    items = similarity_items(np.eye(3), ["a", "b", "c"], data, "fixture", 0, "hub")
    coverage = behavior_coverage(items, {"similarity": data}).set_index("dataset")
    assert coverage.original_observations.to_dict() == {"Birds": 3, "Fish": 1}


def test_complete_behavior_requires_every_original_item_and_no_duplicates():
    from semantic_retraining.human_evaluation import behavior_coverage

    data = pd.DataFrame(
        {
            "Premise 1": ["a", "a", "b"],
            "Conclusion": ["b", "c", "c"],
            "Domain": ["Birds"] * 3,
            "Normalized Similarity": [0.2, 0.5, 0.8],
        }
    )
    items = similarity_items(np.eye(3), ["a", "b", "c"], data, "fixture", 0, "hub")
    result = behavior_coverage(items, {"similarity": data})
    assert result.original_items.iloc[0] == 3 and result.predicted_items.iloc[0] == 3
    with pytest.raises(ValueError):
        behavior_coverage(items.iloc[:2], {"similarity": data})
    with pytest.raises(ValueError):
        behavior_coverage(pd.concat([items, items.iloc[:1]]), {"similarity": data})
