import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from semantic_retraining.upstream_faithful import (
    original_symbols,
    original_tensors,
    recover_transfer_indices,
    adapted_dataset,
    faithful_settings,
    require_reference,
    source_signature,
)
from semantic_retraining.training_adapter import TaskDataset
from semantic_retraining.modeling import ISCModel
from semantic_retraining.train_isc import TrainingConfig, fit


def test_native_source_keeps_original_metrics_graph_optimizer_and_update():
    symbols = original_symbols()
    data = TaskDataset(
        pd.DataFrame([[1, 0], [0, 1]], index=["a", "b"], columns=["f", "g"]),
        {"f": 0, "g": 1},
        2,
    )
    torch.manual_seed(7)
    np.random.seed(7)
    model = symbols["ISCModel"](num_objects=2, num_output=2, num_tasks=2, device="cpu")
    assert type(model.metrics[0]).__name__ == "BCEMetric"
    assert model.optimizer.param_groups[0]["lr"] == 0.05
    model.train(
        data.inputs(np.arange(2)), data.targets(np.arange(2)), epochs=2, batch_size=1
    )
    other, _, _ = fit(
        data,
        7,
        TrainingConfig(
            max_epochs=2, batch_size=1, biases=True, stopping="fixed_budget"
        ),
    )
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, other.state_dict()[key], atol=1e-7, rtol=1e-5)
    assert len(model.metrics[0].values) == 3


def test_original_tensors_use_literal_loader_including_empty_targets():
    x, y, names = original_tensors()
    assert [tuple(a.shape) for a in x] == [(7057, 350), (7057, 36)]
    assert y.shape == (7057, 2896) and len(names) == 350
    assert int((y.sum(1) == 0).sum()) == 1532


def test_transfer_uses_unique_numeric_source_match_but_allows_reused_object_rows():
    full = np.array([[0.1, 0.2], [0.3, 0.5], [0.9, 0.4]], dtype=np.float32)
    indices, errors = recover_transfer_indices(full, full[[2, 0, 0]])
    assert indices.tolist() == [2, 0, 0]
    np.testing.assert_array_equal(errors, 0)
    with pytest.raises(ValueError):
        recover_transfer_indices(full, full + 0.01)
    with pytest.raises(ValueError):
        recover_transfer_indices(np.vstack([full, full[0]]), full[:1])


def test_adaptation_retains_labels_full_targets_and_verified_auxiliary_only():
    matrix = pd.DataFrame(
        [[1, 0], [0, 1], [1, 1]], index=["a", "b", "c"], columns=["f", "g"]
    )
    mapping = {"f": 0, "g": 1}
    crosswalk = pd.DataFrame(
        dict(
            current_index=[0, 1, 2],
            original_index=[0, 1, np.nan],
            current_object=["a", "b", "c"],
            matched=[True, True, False],
        )
    )
    aux = np.array([[1, 0, 1, 0, 0], [0, 1, 0, 1, 0]])
    data, evidence = adapted_dataset(matrix, mapping, crosswalk, aux)
    assert data.task_count == 35
    np.testing.assert_array_equal(data.values[:, :2], matrix.values)
    assert not any(o == 2 and t >= 32 for o, t in data.pairs)
    assert evidence["verified_objects"] == 2
    settings = faithful_settings()
    assert settings.biases and settings.learning_rate == 0.05
    assert settings.max_epochs == 30 and settings.stopping == "fixed_budget"


def test_reference_gate_never_accepts_unfinished_or_failed_replication(tmp_path):
    with pytest.raises((ValueError, FileNotFoundError)):
        require_reference(tmp_path)
    (tmp_path / "gates").mkdir()
    (tmp_path / "gates/reference.json").write_text(json.dumps({"passed": False}))
    with pytest.raises(ValueError):
        require_reference(tmp_path)


def test_source_signature_rejects_original_or_label_mutations(tmp_path):
    p = tmp_path / "labels.json"
    p.write_text("{}")
    first = source_signature([p])
    p.write_text('{"changed":true}')
    assert source_signature([p]) != first


def test_original_cico_fit_updates_match_our_downstream_loss_and_initialization():
    from semantic_retraining.original_isc import upstream_symbols
    from semantic_retraining.upstream_faithful import UPSTREAM
    from iscci_validation.modeling import initialize_model
    import torch.nn.functional as F

    symbols = upstream_symbols(UPSTREAM / "models.py", ["CICOModel"])
    symbols["F"] = F
    embedding = torch.tensor([[0.2, 0.7], [0.8, 0.3], [0.4, 0.9], [0.0, 0.0]])
    torch.manual_seed(5)
    native = symbols["CICOModel"](input_d=4, task_output_d=2, embedding_d=2)
    with torch.no_grad():
        native.input_to_independent.weight.copy_(embedding)
    native.input_to_independent.weight.requires_grad_(False)
    ours = initialize_model(2, embedding, 5)
    batch = dict(
        support_x=torch.tensor([[0, 3], [0, 1]]),
        support_y=torch.tensor([[1.0, 0.0], [1.0, 1.0]]),
        support_c=torch.tensor([[0, 0], [1, 1]]),
        query_x=torch.tensor([[1, 2, 3], [2, 3, 3]]),
        query_y=torch.zeros(2, 3),
    )
    native.fit([batch], 2)
    optimizer = torch.optim.Adam(ours.parameters(), lr=0.001)
    for _ in range(2):
        a, b, c, *_ = ours.losses(**batch)
        optimizer.zero_grad()
        (0.5 * a + 0.5 * (b + c)).backward()
        optimizer.step()
    for key, v in native.state_dict().items():
        torch.testing.assert_close(v, ours.state_dict()[key], atol=0, rtol=0)


def test_new_profile_routes_existing_entrypoint_without_starting_training(capsys):
    import run_semantic_retraining

    assert (
        run_semantic_retraining.main(["--profile", "upstream-faithful", "--dry-run"])
        == 0
    )
    output = json.loads(capsys.readouterr().out)
    assert output["original_semantic_fits"] == 10 and not output["training_executed"]


def test_strict_original_downstream_seeds_share_fresh_semantic_model_zero(monkeypatch):
    import semantic_retraining.upstream_faithful as module

    calls = []
    monkeypatch.setattr(
        module,
        "load_native",
        lambda output, seed: calls.append(seed) or ("model", {"seed": seed}),
    )
    for seed in range(4):
        _, record = module.reference_semantics(Path("/tmp/example"), seed)
        assert record["seed"] == 0
    assert calls == [0, 0, 0, 0]


def test_portable_profile_does_not_depend_on_draft_fit_cache():
    from semantic_retraining.upstream_faithful import load_config, ROOT

    c = load_config(ROOT / "configs/upstream_faithful_fresh.json")
    assert c["native_fit_source"] is None
    assert c["reference_semantic_seed"] == 0


def test_profile_defaults_to_portable_fresh_config(monkeypatch):
    import run_semantic_retraining
    import semantic_retraining.upstream_faithful as module

    seen = []
    monkeypatch.setattr(module, "main", lambda args: seen.extend(args) or 0)
    run_semantic_retraining.main(["--profile", "upstream-faithful", "--dry-run"])
    assert "--config" in seen and seen[seen.index("--config") + 1].endswith(
        "upstream_faithful_fresh.json"
    )


def test_failed_gate_stops_adapted_jobs_before_training(tmp_path, monkeypatch):
    import semantic_retraining.upstream_faithful as module

    c = module.load_config()
    c["output_directory"] = str(tmp_path)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(c))
    (tmp_path / "gates").mkdir()
    (tmp_path / "gates/reference.json").write_text(
        json.dumps(dict(passed=False, version=module.VERSION))
    )
    jobs = []
    monkeypatch.setattr(module, "pool_jobs", lambda *args: jobs.append(args))
    with pytest.raises(ValueError, match="replication gate failed"):
        module.main(
            ["--config", str(config), "--stage", "adapted", "--conditions", "v2"]
        )
    assert jobs == []
