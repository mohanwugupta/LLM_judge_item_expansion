import numpy as np
import torch


def test_common_controller_freezes_inputs_and_masks_only_direct_family():
    from semantic_retraining.functional_control import Controller
    h = np.arange(24, dtype=np.float32).reshape(6, 4)/24
    tasks = np.array([0, 0, 1, 1])
    direct = Controller(h, tasks, 2, 'direct', 3)
    learned = Controller(h, tasks, 2, 'learned', 3)
    assert not direct.hub.requires_grad
    assert not any(p.data_ptr() == direct.hub.data_ptr() for p in direct.parameters())
    objects = torch.tensor([0, 2]); cues = torch.tensor([0, 1])
    p = direct.predict(objects, cues)
    assert torch.equal(p[0, 2:], torch.zeros(2))
    assert torch.equal(p[1, :2], torch.zeros(2))
    assert (learned.predict(objects, cues) > 0).all()
    assert np.array_equal(direct.hub.numpy(), h)


def test_control_resume_has_exact_prefix_parity_and_preserves_frozen_hub(tmp_path):
    from semantic_retraining.functional_control import fit_controller
    rng = np.random.default_rng(4)
    h = rng.normal(size=(10, 4)).astype(np.float32)
    x = np.array([[i%2, 1-i%2, 1, 0] for i in range(10)], dtype=np.float32)
    tasks = np.array([0, 0, 1, 1]); pairs = np.array([(i,t) for i in range(10) for t in range(2)])
    train = np.arange(15)
    fit_controller(h, x, tasks, pairs, train, 'learned', 1, tmp_path/'resume', epochs=1)
    a, _ = fit_controller(h, x, tasks, pairs, train, 'learned', 1, tmp_path/'resume', epochs=3)
    b, _ = fit_controller(h, x, tasks, pairs, train, 'learned', 1, tmp_path/'fresh', epochs=3)
    assert all(torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in a.state_dict())
    assert np.array_equal(a.hub.numpy(), h)


def test_direct_unobserved_task_targets_do_not_enter_loss():
    from semantic_retraining.functional_control import Controller, controller_loss
    h = np.eye(3, dtype=np.float32); tasks = np.array([0, 0, 1])
    m = Controller(h, tasks, 2, 'direct', 2)
    target = torch.tensor([[1., 0., 0.]])
    logits = m(torch.tensor([0]), torch.tensor([0]))
    a = controller_loss(logits, target, torch.tensor([0]), m)
    changed = target.clone(); changed[0,2] = 1
    assert torch.equal(a, controller_loss(logits, changed, torch.tensor([0]), m))


def test_planned_control_inventory_is_bounded_and_pairs_analytic_seeds():
    from semantic_retraining.functional_control import planned_jobs
    jobs = planned_jobs(['human_unified', 'v6'], range(4), range(2))
    assert len(jobs) == 192
    assert {j['family'] for j in jobs} == {'direct', 'learned'}
    assert all(j['encoder_training'] is False for j in jobs)
