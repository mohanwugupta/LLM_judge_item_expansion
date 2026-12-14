import numpy as np
import pandas as pd
import pytest
import torch
from semantic_retraining.training_adapter import TaskDataset


def data():
    frame = pd.DataFrame([[1, 1, 0], [0, 1, 1], [1, 0, 1]],
                         index=list('abc'), columns=['f', 'g', 'AUX:size:0'])
    return TaskDataset(frame, {'f': 0, 'g': 1, 'AUX:size:0': 33}, 36)


def test_task_balance_preserves_total_semantic_mass_and_auxiliary_weights():
    from semantic_retraining.mechanistic_learning import task_weights
    d = data(); weights = task_weights(d)
    counts = np.bincount(d.pairs[:, 1], minlength=36)
    masses = counts*weights
    assert masses[0] == pytest.approx(masses[1])
    assert weights[33] == 1
    assert masses[:33].sum() == counts[:33].sum()


def test_semantic_only_removes_both_auxiliary_rows_and_output_gradients():
    from semantic_retraining.mechanistic_learning import objective_loss
    d = data(); z = torch.randn(len(d), 3, requires_grad=True)
    loss = objective_loss(z, d, np.arange(len(d)), 'R1_semantic_only')
    loss.backward()
    assert torch.count_nonzero(z.grad[:, 2]) == 0
    assert torch.count_nonzero(z.grad[d.pairs[:, 1] >= 33]) == 0
    assert torch.count_nonzero(z.grad[d.pairs[:, 1] < 33, :2]) > 0


def test_joint_native_expectation_exactly_matches_task_masked_semantic_objective():
    from semantic_retraining.mechanistic_learning import objective_loss
    d = data(); torch.manual_seed(9)
    object_logits = torch.randn(3, 3)
    rows = np.arange(len(d)); z = object_logits[d.pairs[:, 0].copy()]
    native = objective_loss(z, d, rows, 'R1_semantic_only')
    joint = objective_loss(z, d, rows, 'R3w_native_expectation')
    assert torch.allclose(native, joint, atol=1e-7, rtol=0)
    assert not torch.isclose(joint, objective_loss(z, d, rows, 'R3_joint'))


def test_native_objective_is_the_original_full_output_bce():
    from semantic_retraining.mechanistic_learning import objective_loss
    d = data(); rows = np.arange(len(d)); z = torch.randn(len(d), 3)
    expected = torch.nn.functional.binary_cross_entropy_with_logits(z, d.targets(rows))
    assert torch.equal(objective_loss(z, d, rows, 'R0'), expected)


def test_linear_control_removes_hidden_sigmoids_but_not_the_logit_loss():
    from semantic_retraining.mechanistic_learning import ObjectiveModel
    d = data(); m = ObjectiveModel(d, 4, 'R4_linear')
    a = [torch.rand(2, 3), torch.rand(2, 36)]
    b = [torch.rand(2, 3), torch.rand(2, 36)]
    midpoint = [(x+y)/2 for x, y in zip(a, b)]
    assert torch.allclose(m(midpoint), (m(a)+m(b))/2, atol=1e-7, rtol=0)
    assert m.hub().shape == (3, 64)


def test_native_training_prefix_matches_released_trainer_exactly():
    from semantic_retraining.mechanistic_learning import ObjectiveModel, train_epoch
    d = data(); native = ObjectiveModel(d, 6, 'R0')
    x = d.inputs(np.arange(len(d))); y = d.targets(np.arange(len(d)))
    native.base.metrics = []
    np.random.seed(6); native.base.train(x, y, epochs=1, batch_size=64)
    expected = {k: v.clone() for k, v in native.state_dict().items()}
    adapted = ObjectiveModel(d, 6, 'R0')
    np.random.seed(6); train_epoch(adapted, d)
    assert all(torch.equal(v, adapted.state_dict()[k]) for k, v in expected.items())


def test_resume_preserves_optimizer_and_rng_without_retraining_prefix(tmp_path):
    from semantic_retraining.mechanistic_learning import fit
    d = data()
    full, _ = fit(d, 'R2_task_balanced', 7, tmp_path/'full', epochs=3, milestones=(1, 2, 3))
    fit(d, 'R2_task_balanced', 7, tmp_path/'resume', epochs=1, milestones=(1,))
    resumed, info = fit(d, 'R2_task_balanced', 7, tmp_path/'resume', epochs=3, milestones=(1, 2, 3))
    assert all(torch.equal(v, resumed.state_dict()[k]) for k, v in full.state_dict().items())
    assert info[-1]['epoch'] == 3
    with pytest.raises(ValueError):
        fit(d, 'R1_semantic_only', 7, tmp_path/'resume', epochs=3)


def test_intermediate_hubs_preserve_trajectories_without_all_optimizer_copies(tmp_path):
    from semantic_retraining.mechanistic_learning import fit
    d = data(); model, _ = fit(d, 'R1_semantic_only', 8, tmp_path, epochs=5, milestones=(1,))
    with np.load(tmp_path/'hub_epochs/epoch_005.npz') as z:
        assert np.array_equal(z['hub'], model.hub())
        assert z['object_ids'].tolist() == d.object_ids
