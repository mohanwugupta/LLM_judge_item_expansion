import numpy as np
import pandas as pd
import pytest
import torch

from semantic_retraining import isc_paper as paper


def test_original_transfer_does_not_actually_freeze_live_parameters():
    _, _, models = paper.source_modules()
    original = models.ISCModel(num_objects=2, num_output=2, device="cpu")
    tuned = models.ISCModel(num_objects=2, num_output=2, num_tasks=2, device="cpu")
    tuned.load_old_model_weights(original.state_dict())
    assert all(p.requires_grad for p in tuned.parameters())


def test_numeric_only_compatibility_keeps_original_grouped_numeric_values():
    ns = {"pd": pd, "x": pd.DataFrame(dict(g=[0, 0], a=[1.0, 3.0], text=["a", "b"]))}
    paper.execute_cell("result=x.groupby('g',as_index=False).mean()", ns)
    assert ns["result"].a.tolist() == [2.0]
    assert "text" not in ns["result"]


def test_missing_object_mapping_cannot_silently_drop_trials():
    mapping, missing = paper.exact_object_mapping(["a", "b_b"], ["a", "b b", "unknown"])
    assert mapping == {"a": 0, "b b": 1}
    assert missing == ["unknown"]


def test_classical_mds_preserves_euclidean_distances_without_unit_alignment():
    from scipy.spatial.distance import pdist, squareform

    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    result = paper.classical_mds(squareform(pdist(x)))
    np.testing.assert_allclose(pdist(result), pdist(x), atol=1e-10)


def test_full_replication_gate_fails_closed(tmp_path):
    with pytest.raises((FileNotFoundError, ValueError)):
        paper.require_full_replication(tmp_path)


def test_native_adaptation_is_blocked_before_full_paper_replication(monkeypatch):
    import run_semantic_retraining
    from semantic_retraining import native_isc

    called = []
    monkeypatch.setattr(native_isc, "main", lambda argv: called.append(argv))
    monkeypatch.setattr(
        paper,
        "require_full_replication",
        lambda *args: (_ for _ in ()).throw(ValueError("ISC paper unfinished")),
    )
    with pytest.raises(ValueError, match="ISC paper unfinished"):
        run_semantic_retraining.main(
            ["--profile", "archived-native", "--stage", "train", "--allow-unreviewed"]
        )
    assert not called
