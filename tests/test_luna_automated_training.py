import numpy as np
import pandas as pd
import pytest

from leuven_expansion import luna_automated as auto
from leuven_expansion import luna_automated_training as training


def test_original_auxiliary_targets_and_all_350_identities():
    objects = auto.canonical_objects()
    semantic = pd.DataFrame(
        np.ones((350, 2), dtype=np.int8),
        index=[o["object_id"] for o in objects],
        columns=["f1", "f2"],
    )
    data = training.dataset(semantic, {"f1": 6, "f2": 32}, objects)
    assert data.task_count == 36 and data.values.shape == (350, 357)
    assert np.bincount(data.pairs[:, 1], minlength=36)[33:].tolist() == [350] * 3
    np.testing.assert_array_equal(data.values[:, -350:], np.eye(350))
    assert data.values[:, 2:4].sum() == data.values[:, 4:7].sum() == 350
    insect = next(i for i, o in enumerate(objects) if o["category"] == "insect")
    assert data.values[insect, 6] == 1  # Original code: insects map to OTHER.
    assert data.exposure()["target_policy"].startswith("full-vector")


def test_refuses_incomplete_collection_before_importing_trainer(tmp_path):
    auto.prepare(tmp_path)
    with pytest.raises(ValueError, match="Complete"):
        training.verify_inputs(tmp_path)


def test_trainer_is_the_hash_pinned_original_class():
    models = training.original_models()
    assert models.__file__.endswith("upstream/IntegratedSemanticsControl/models.py")
    assert models.ISCModel.__module__ == "models"
    assert (
        auto.task.sha(models.__file__)
        == auto.config()["original_isc_sha256"]["models.py"]
    )


def test_all_auxiliary_patterns_equal_original_loader():
    from contextlib import chdir
    import sys

    training.original_models()
    with chdir(auto.ROOT / auto.config()["original_isc_source"]):
        original = sys.modules["data"].load_leuven()
    objects = auto.canonical_objects()
    semantic = pd.DataFrame(
        np.ones((350, 1), dtype=np.int8),
        index=[o["object_id"] for o in objects],
        columns=["f"],
    )
    data = training.dataset(semantic, {"f": 6}, objects)
    matched = 0
    for i, obj in enumerate(objects):
        patterns = original[obj["original_name"]]
        for context, positive in zip(patterns["context"], patterns["out_pat"]):
            if context[0] < 33:
                continue
            expected = np.zeros(355, dtype=np.int8)
            expected[np.array(positive) - 2541] = 1
            mask = data.feature_tasks[1:] == context[0]
            np.testing.assert_array_equal(data.values[i, 1:] * mask, expected)
            matched += 1
    assert matched == 1050


def test_matched_human_baseline_uses_full_original_targets_tasks_and_objects():
    data = training.corrected_human_dataset()
    objects = auto.canonical_objects()
    assert data.values.shape == (350, 2896)
    assert data.task_count == 36 and len(data) == 7057
    assert data.object_ids == [o['original_name'] for o in objects]
    assert int(data.values[:, :2541].sum()) == 37683
    assert int(data.values[:, 2541:].sum()) == 1050
    assert data.exposure()['zero_target_patterns'] == 0
    assert set(data.feature_tasks[:2541]) == set(range(33))
    semantic = pd.DataFrame(data.values[:, :2541],
                            index=[o['object_id'] for o in objects],
                            columns=[str(i) for i in range(2541)])
    adapted = training.dataset(semantic,
        {str(i): int(data.feature_tasks[i]) for i in range(2541)}, objects)
    np.testing.assert_array_equal(data.values[:, -355:], adapted.values[:, -355:])
    np.testing.assert_array_equal(data.feature_tasks, adapted.feature_tasks)


def test_training_plan_adds_only_new_matched_human_not_reduced_or_literal_reruns():
    manifest = dict(conditions=['v3_A', 'v3_B', 'v3_C', 'v3_1_A', 'v3_1_B', 'v3_1_C'])
    conditions = training.training_conditions(manifest)
    assert conditions == ['human_stage1_350_original_tasks_fulltargets', *manifest['conditions']]
    assert len(conditions) * len(auto.config()['training_recipe']['seeds']) == 28


def test_native_learning_curves_disclose_reversed_logged_bce():
    from types import SimpleNamespace
    model = SimpleNamespace(metrics=[
        SimpleNamespace(name='bce', values=[np.array(1.0), np.array(.2)]),
        SimpleNamespace(name='tpr', values=[np.array(.1), np.array(.9)]),
    ])
    curves = training.native_learning_curves(model)
    assert curves['epochs'] == [0, 1]
    assert curves['released_logged_bce_reversed_arguments'] == [1.0, .2]
    assert curves['all_output_positive_recall_at_0_5'] == [.1, .9]
