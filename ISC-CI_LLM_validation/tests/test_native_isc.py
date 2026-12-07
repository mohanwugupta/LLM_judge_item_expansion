import json

import numpy as np
import pandas as pd
import pytest
import torch

from semantic_retraining import native_isc as native
from semantic_retraining.original_isc import upstream_symbols
from semantic_retraining.training_adapter import TaskDataset


def test_default_entrypoint_is_isc_only(monkeypatch):
    import run_semantic_retraining

    seen = []
    import isc_training

    monkeypatch.setattr(isc_training, "main", lambda argv: seen.extend(argv) or 0)
    assert run_semantic_retraining.main(["--stage", "plan"]) == 0
    assert seen == ["--stage", "plan"]


def test_native_training_matches_unedited_original_updates():
    matrix = pd.DataFrame([[1, 0], [0, 1]], index=["a", "b"], columns=["f", "g"])
    data = TaskDataset(matrix, {"f": 0, "g": 1}, 2)
    rows = np.arange(len(data))
    x, y = data.inputs(rows), data.targets(rows)
    actual = native.fit_native(x, y, seed=7, epochs=2)
    symbols = upstream_symbols(
        native.SOURCE / "models.py", ["BCEMetric", "TPRMetric", "ISCModel"]
    )
    torch.manual_seed(7)
    np.random.seed(7)
    expected = symbols["ISCModel"](
        num_objects=2, num_output=2, num_tasks=2, device="cpu"
    )
    expected.train(x, y, epochs=2, batch_size=64)
    for name, value in expected.state_dict().items():
        torch.testing.assert_close(actual.state_dict()[name], value, atol=0, rtol=0)
    assert actual.optimizer.param_groups[0]["lr"] == 0.05
    assert len(actual.metrics[0].values) == 3


def test_data_adapter_preserves_complete_targets_and_verified_auxiliaries():
    matrix = pd.DataFrame([[1, 1], [0, 1]], index=["a", "b"], columns=["f", "g"])
    crosswalk = pd.DataFrame(
        dict(
            current_index=[0, 1],
            original_index=[0, np.nan],
            current_object=["a", "b"],
            matched=[True, False],
        )
    )
    auxiliary = np.array([[1, 0, 1, 0, 0]], dtype=np.int8)
    data = native.adapted_patterns(matrix, {"f": 0, "g": 0}, crosswalk, auxiliary)
    assert data.task_count == 35
    np.testing.assert_array_equal(data.values[:, :2], matrix.values)
    assert set(map(tuple, data.pairs)) == {
        (0, 0),
        (1, 0),
        (0, 32),
        (0, 33),
        (0, 34),
        (1, 34),
    }
    target = data.targets([np.where((data.pairs == [0, 0]).all(1))[0][0]])
    assert target[0, :2].tolist() == [1, 1]


def test_labels_are_exact_and_missing_or_invalid_labels_block_training():
    catalog = {"human": {"1": "has wings"}, "v2": {"2": "has a tail"}}
    row = dict(
        description="has wings",
        task_id=6,
        uncertain=False,
        out_of_inventory=False,
        explanation="An external part.",
    )
    coverage = native.label_coverage(catalog, {"has wings": row})
    assert coverage["human"]["complete"]
    assert coverage["v2"]["missing_descriptions"] == ["has a tail"]
    bad = {"has wings": {**row, "task_id": True}}
    with pytest.raises(ValueError, match="task"):
        native.label_coverage(catalog, bad)


def test_deferred_ensembles_are_not_enabled(tmp_path):
    original = json.loads(native.CONFIG.read_text())
    original["output_directory"] = str(tmp_path / "run")
    path = tmp_path / "config.json"
    path.write_text(json.dumps(original))
    config = native.load_config(path)
    assert not any(c in config["conditions"] for c in native.DEFERRED)
    assert set(config["conditions"]) | set(native.DEFERRED) == set(native.CONDITIONS)
    assert config["reference_seeds"] == list(range(10))
    assert config["seeds"] == list(range(4))


def test_isc_gate_is_independent_of_downstream(tmp_path):
    with pytest.raises((FileNotFoundError, ValueError)):
        native.require_replication(tmp_path)
    gate = dict(
        passed=True, scope="original ISC core RSA", checkpoint_hashes={}, sources={}
    )
    (tmp_path / "replication.json").write_text(json.dumps(gate))
    assert native.require_replication(tmp_path)["passed"]
    gate["passed"] = False
    (tmp_path / "replication.json").write_text(json.dumps(gate))
    with pytest.raises(ValueError, match="ISC replication"):
        native.require_replication(tmp_path)


def test_native_runner_has_no_downstream_training_or_behavioral_gate_dependency():
    source = native.__file__
    text = open(source).read()
    for forbidden in [
        "train_context",
        "require_reference",
        "human_study",
        "upstream_faithful",
    ]:
        assert forbidden not in text


def test_completed_native_resume_verifies_hashes(tmp_path):
    from semantic_retraining.provenance import atomic_json
    from semantic_retraining.inventory import sha256

    (tmp_path / "weights").write_bytes(b"a")
    atomic_json(
        tmp_path / "manifest.json",
        dict(
            complete=True,
            signature={"a": 1},
            outputs={"weights": sha256(tmp_path / "weights")},
        ),
    )
    assert native.completed(tmp_path, {"a": 1})
    with pytest.raises(ValueError):
        native.completed(tmp_path, {"a": 2})
    (tmp_path / "weights").write_bytes(b"changed")
    with pytest.raises(ValueError):
        native.completed(tmp_path, {"a": 1})


def test_reference_preparation_does_not_read_qwen_or_current_matrices(
    tmp_path, monkeypatch
):
    original = json.loads(native.CONFIG.read_text())
    original["output_directory"] = str(tmp_path)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(original))
    config = native.load_config(path)

    def forbidden(*args, **kwargs):
        raise AssertionError("Original reference must not need Qwen/current matrices")

    monkeypatch.setattr(native, "classified_records", forbidden)
    monkeypatch.setattr(native, "load_matrix", forbidden)
    native.prepare_reference(config)
    assert (tmp_path / "reference_prepared.json").exists()


def test_actual_fit_metrics_use_logits_not_reversed_native_logger():
    class Zero:
        def __call__(self, inputs, take_sigmoid):
            assert not take_sigmoid
            return torch.zeros(len(inputs[0]), 2)

    result = native.training_fit_metrics(
        Zero(), [torch.eye(2), torch.eye(2)], torch.eye(2)
    )
    assert result["bce"] == pytest.approx(np.log(2))
    assert result["max_absolute_error"] == 0.5
    assert result["positive_recall"] == 0


def test_geometry_reports_undefined_cosine_pairs_instead_of_dropping_whole_condition():
    from semantic_retraining.native_isc_report import rdm_agreement

    result = rdm_agreement(
        np.array([np.nan, 1.0, 2.0, 3.0]), np.array([0.0, 1.0, 2.0, 3.0])
    )
    assert result == {"spearman": 1.0, "valid_pairs": 3, "undefined_pairs": 1}


def test_cluster_launchers_keep_native_and_archived_profiles_explicit():
    import subprocess

    root = native.ROOT
    new = (root / "run_native_isc.sh").read_text()
    assert (
        "#SBATCH --gres" not in new and "PIPELINE_STAGE=${PIPELINE_STAGE:-plan}" in new
    )
    assert "--allow-unreviewed" in new and "run_semantic_inputs.py --install" in new
    for name in [
        "run_native_isc.sh",
        "run_semantic_classification.sh",
        "run_semantic_stage.sh",
    ]:
        assert (
            subprocess.run(
                ["bash", "-n", str(root / name)], capture_output=True
            ).returncode
            == 0
        )
    for name in ["run_semantic_classification.sh", "run_semantic_stage.sh"]:
        assert "--profile legacy" in (root / name).read_text()
