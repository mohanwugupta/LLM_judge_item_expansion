import numpy as np
import pandas as pd
import pytest

from semantic_retraining.encoder_ablation import (
    auxiliary_dataset,
    condition_settings,
    check_taxonomy_permission,
)


def fixture():
    matrix = pd.DataFrame(
        [[1, 0], [0, 1], [1, 1]], index=["a", "b", "c"], columns=["f0", "f1"]
    )
    assignments = {"f0": 0, "f1": 1}
    crosswalk = pd.DataFrame(
        {
            "current_object": ["a", "b", "c"],
            "current_index": [0, 1, 2],
            "original_index": [1, np.nan, 0],
            "matched": [True, False, True],
        }
    )
    aux = np.array([[1, 0, 1, 0, 0], [0, 1, 0, 1, 0]], dtype=np.int8)
    return matrix, assignments, crosswalk, aux


def test_auxiliary_targets_use_only_verified_objects_and_preserve_semantics():
    matrix, assignments, crosswalk, aux = fixture()
    dataset, evidence = auxiliary_dataset(matrix, assignments, crosswalk, aux)
    np.testing.assert_array_equal(dataset.values[:, :2], matrix.values)
    assert dataset.task_count == 35 and len(dataset.feature_ids) == 10
    assert not dataset.values[1, 2:].any()
    assert sorted(dataset.pairs[dataset.pairs[:, 1] >= 32, 0].tolist()) == [
        0,
        0,
        0,
        2,
        2,
        2,
    ]
    assert evidence["unverified_objects_without_auxiliary_targets"] == ["b"]
    assert dataset.values[0, -3:].tolist() == [1, 0, 0]
    assert dataset.values[2, -3:].tolist() == [0, 0, 1]


def test_shuffled_size_category_control_preserves_capacity_density_identity_and_exposure():
    matrix, assignments, crosswalk, aux = fixture()
    a, _ = auxiliary_dataset(matrix, assignments, crosswalk, aux)
    b, _ = auxiliary_dataset(matrix, assignments, crosswalk, aux, shuffle=True)
    np.testing.assert_array_equal(a.pairs, b.pairs)
    np.testing.assert_array_equal(a.values.sum(axis=0), b.values.sum(axis=0))
    np.testing.assert_array_equal(a.values[:, -3:], b.values[:, -3:])
    np.testing.assert_array_equal(a.values[:, :2], b.values[:, :2])


def test_ablation_settings_are_training_only_and_budget_controls_require_primary_epochs():
    baseline = {
        "max_epochs": 1000,
        "batch_size": 64,
        "learning_rate": 0.01,
        "max_seconds": 900,
        "biases": False,
    }
    assert condition_settings("A3_original_biases", baseline).biases
    assert condition_settings("A2_verified_aux", baseline).learning_rate == 0.01
    with pytest.raises(ValueError):
        condition_settings("A0_aux_semantic_exposure", baseline)
    control = condition_settings(
        "A0_aux_semantic_exposure", baseline, primary_epochs=127
    )
    assert control.max_epochs == 127 and control.stopping == "fixed_budget"
    with pytest.raises(ValueError):
        condition_settings("unknown", baseline)


def test_auxiliary_coverage_strata_use_all_original_roles_and_keep_every_item():
    from semantic_retraining.encoder_evaluation import auxiliary_coverage_labels

    items = pd.DataFrame(
        {
            "Argument 2-Premise 1": ["a", "a"],
            "Argument 1-Premise 2": ["b", "missing"],
            "Argument 2-Conclusion": ["q", "q"],
        }
    )
    assert auxiliary_coverage_labels(items, {"a", "b", "q"}).tolist() == [
        "all_roles_verified",
        "some_role_unverified",
    ]


def test_existing_schedule_probe_changes_no_data_labels_architecture_or_objects():
    from semantic_retraining.encoder_schedule_probe import validate_schedule_equivalence

    reference = {
        "signature": {
            k: "same"
            for k in [
                "matrix_sha256",
                "feature_tasks_sha256",
                "pairs_sha256",
                "taxonomy_sha256",
                "classification_sha256",
            ]
        },
        "object_ids": ["a"],
        "model_params": {"num_objects": 1},
        "result": {"converged": False},
    }
    import copy

    current = copy.deepcopy(reference)
    validate_schedule_equivalence(reference, current)
    current["signature"]["feature_tasks_sha256"] = "changed"
    with pytest.raises(ValueError):
        validate_schedule_equivalence(reference, current)
    assert reference["result"]["converged"] is False


def test_full_taxonomy_cannot_be_enabled_by_unreviewed_or_missing_labels():
    with pytest.raises(ValueError):
        check_taxonomy_permission(None)
    with pytest.raises(ValueError):
        check_taxonomy_permission({"independent_review_complete": False})
