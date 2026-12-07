"""Tests for the primary direct-import ISC workflow, not the historical trainer."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import isc_training as training


def test_explicit_historical_entrypoint_uses_direct_original_pipeline(monkeypatch):
    import run_semantic_retraining

    calls = []
    monkeypatch.setattr(training, "main", lambda args: calls.extend(args) or 0)
    assert run_semantic_retraining.main(["--profile", "native-isc", "--stage", "plan"]) == 0
    assert calls == ["--stage", "plan"]


def test_direct_source_class_and_training_updates_are_not_reimplemented():
    modules = training.original_modules()
    assert Path(modules.models.__file__).resolve() == training.SOURCE / "models.py"
    assert modules.models.ISCModel.train.__code__.co_filename == str(
        training.SOURCE / "models.py"
    )
    x = [torch.eye(2), torch.eye(2)]
    y = torch.eye(2)
    actual = training.fit(x, y, 7, epochs=2)
    torch.manual_seed(7)
    np.random.seed(7)
    expected = modules.models.ISCModel(
        device="cpu", num_objects=2, num_output=2, num_tasks=2
    )
    expected.train(x, y, epochs=2, batch_size=64)
    for key, value in actual.state_dict().items():
        torch.testing.assert_close(value, expected.state_dict()[key], atol=0, rtol=0)
    assert actual.optimizer.param_groups[0]["lr"] == 0.05


def test_primary_train_requires_own_reference_not_full_paper_gate(tmp_path):
    with pytest.raises((ValueError, FileNotFoundError)):
        training.require_reference(tmp_path)


def test_deferred_ensembles_and_architecture_are_frozen():
    config = training.load_config()
    assert config["reference_seeds"] == list(range(10))
    assert config["seeds"] == list(range(4))
    assert not set(config["conditions"]) & {
        "v4_ensemble_locked_v2",
        "v4_ensemble_calibrated",
    }
    assert training.RECIPE == dict(
        epochs=30,
        batch_size=64,
        learning_rate=0.05,
        biases=True,
        hub=64,
        task=16,
        dependent=128,
    )


def test_failed_or_modified_run_is_not_treated_as_complete(tmp_path):
    path = tmp_path / "weights"
    path.write_bytes(b"first")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            dict(complete=True, signature="a", outputs={"weights": training.sha(path)})
        )
    )
    assert training.completed(tmp_path, "a")
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        training.completed(tmp_path, "a")


def test_reference_preparation_does_not_require_llm_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(
        training,
        "classified_records",
        lambda *args: (_ for _ in ()).throw(AssertionError("LLM labels read")),
    )
    training.prepare_reference(tmp_path)
    assert (tmp_path / "reference_protocol.json").exists()


def test_all_with_one_feature_seed_still_replicates_full_original_reference(
    tmp_path, monkeypatch
):
    calls = []
    monkeypatch.setattr(training, "prepare_reference", lambda path: None)
    monkeypatch.setattr(
        training,
        "train_one",
        lambda path, condition, seed: calls.append((condition, seed)),
    )
    monkeypatch.setattr(
        training,
        "replicate",
        lambda path: calls.append("replicate") or {"passed": True},
    )
    monkeypatch.setattr(training, "prepare", lambda path: None)
    monkeypatch.setattr(training, "require_reference", lambda path: None)
    monkeypatch.setattr(training, "report", lambda path: None)
    assert (
        training.main(
            [
                "--stage",
                "all",
                "--seed",
                "0",
                "--conditions",
                "human",
                "--allow-unreviewed",
                "--output-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert [("original_human", s) for s in range(10)] == calls[:10]
    assert calls[10:] == ["replicate", ("human", 0)]
