import numpy as np
import pytest
import torch


def arrays():
    rng = np.random.default_rng(66)
    cp = rng.dirichlet(np.ones(5), 24).astype(np.float32)
    x = rng.binomial(1, .4, (9, 5)).astype(np.float32)
    y = rng.binomial(1, cp@x.T).astype(np.float32); y[:, 0] = np.nan
    return dict(context=cp, membership=x, labels=y, validation_context=cp[:8], validation_labels=y[:8])


def test_posterior_readout_prefix_matches_existing_implementation(tmp_path):
    from semantic_retraining.environment_interactions_controls import fit_readout
    from semantic_retraining.mechanistic_readouts import fit_application
    a = arrays()
    old, _ = fit_readout(**a, directory=tmp_path/'old', seed=5, passes=3)
    new, info = fit_application(**a, directory=tmp_path/'new', seed=5, passes=3, maximum_passes=3)
    assert all(torch.equal(v, new.state_dict()[k]) for k, v in old.state_dict().items())
    assert info['completed_passes'] == 3 and info['no_analytical_initialization']


def test_readout_resume_has_exact_long_run_prefix_parity(tmp_path):
    from semantic_retraining.mechanistic_readouts import fit_application
    a = arrays()
    full, _ = fit_application(**a, directory=tmp_path/'full', seed=7, passes=4, maximum_passes=4)
    fit_application(**a, directory=tmp_path/'resumed', seed=7, passes=2, maximum_passes=4)
    resumed, _ = fit_application(**a, directory=tmp_path/'resumed', seed=7, passes=4, maximum_passes=4)
    assert all(torch.equal(v, resumed.state_dict()[k]) for k, v in full.state_dict().items())
    bad = dict(a, membership=1-a['membership'])
    with pytest.raises(ValueError):
        fit_application(**bad, directory=tmp_path/'resumed', seed=7, passes=4, maximum_passes=4)


def test_validation_corruption_does_not_enter_training_updates(tmp_path):
    from semantic_retraining.mechanistic_readouts import fit_application
    a = arrays()
    m, info = fit_application(**a, directory=tmp_path/'a', seed=9, passes=3, maximum_passes=3,
                              validation_membership=a['membership'])
    n, other = fit_application(**a, directory=tmp_path/'b', seed=9, passes=3, maximum_passes=3,
                              validation_membership=1-a['membership'])
    assert all(torch.equal(v, n.state_dict()[k]) for k, v in m.state_dict().items())
    assert info['validation_curve'] != other['validation_curve']


def test_context_and_label_readouts_accept_same_query_information_without_unit_alignment(tmp_path):
    from semantic_retraining.mechanistic_readouts import fit_application
    a = arrays(); a['context'] = np.pad(a['context'], ((0, 0), (0, 2)))
    a['validation_context'] = a['context'][:8]
    model, info = fit_application(**a, directory=tmp_path, kind='hidden', seed=1, passes=2, maximum_passes=2)
    assert model(torch.tensor(a['context']), torch.tensor(a['membership'])).shape == (24, 9)
    assert info['context_dimension'] == 7 and info['query_dimension'] == 5
    assert not info['hidden_units_aligned_across_models']
