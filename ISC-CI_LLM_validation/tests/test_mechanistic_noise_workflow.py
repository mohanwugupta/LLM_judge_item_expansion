import numpy as np
import pytest


def refs():
    return [dict(id=f'{e}_seed{s}', environment=e, representation='ISC64', seed=s)
            for e in ['human_original', 'human_unified', 'v6', 'nova'] for s in range(4)]


def test_noise_fit_plan_is_bounded_and_does_not_retrain_encoders(tmp_path):
    from semantic_retraining.mechanistic_noise import planned_jobs
    from semantic_retraining.mechanistic_study import config
    jobs = planned_jobs(refs(), config(), tmp_path)
    assert len(jobs) == 376
    assert len({j['id'] for j in jobs}) == len(jobs)
    assert all(j['kind'] == 'readout' and j['new_isc_fits'] == j['new_ci_fits'] == 0 for j in jobs)
    exact = [j for j in jobs if j['posterior'] == 'exact']
    assert len(exact) == 40
    assert all(j['family'] in ['N0', 'N3', 'N6'] for j in exact)
    assert sum(j['budget_sensitivity'] for j in jobs) == 32


def test_corruption_seed_ignores_network_seed_and_training_draw_for_test_realizations():
    from semantic_retraining.mechanistic_noise import corruption_seed
    assert corruption_seed('v6', 'N3', 1, 0, 'test') == corruption_seed('v6', 'N3', 1, 0, 'test')
    assert corruption_seed('v6', 'N3', 1, 0, 'test') != corruption_seed('v6', 'N3', 1, 0, 'train')
    assert corruption_seed('v6', 'N3', 1, 0, 'test') != corruption_seed('v6', 'N3', 1, 1, 'test')


def test_query_holdouts_and_sampler_targets_are_excluded_from_readout_training():
    from semantic_retraining.mechanistic_noise import query_split, mask_queries
    train, test = query_split(100)
    assert len(test) == 20 and not set(train) & set(test)
    y = np.ones((12, 100))
    masked = mask_queries(y, train)
    assert np.isnan(masked[:, test]).all() and np.isfinite(masked[:, train]).all()
    assert np.isfinite(y).all()


def test_evaluation_losses_share_support_and_query_masks_across_mechanisms():
    from semantic_retraining.mechanistic_noise import episode_losses
    truth = np.array([[.1, .3, .7, .9], [.1, .3, .7, .9]])
    support = np.array([[0, 4], [1, 2]])
    good = episode_losses(truth, truth, support, [0, 1, 2, 3])
    assert np.allclose(good['excess_brier'], 0)
    changed = truth.copy(); changed[0, 0] = 1; changed[1, 1:3] = 0
    same = episode_losses(changed, truth, support, [0, 1, 2, 3])
    assert np.array_equal(good['excess_brier'], same['excess_brier'])
    assert np.isfinite(good['log_loss']).all()


def test_known_process_correction_and_training_only_estimation():
    from semantic_retraining.mechanistic_noise import estimate_process, correct_process
    x = np.tile([[0., 1.], [1., 0.]], (3000, 1))
    rng = np.random.default_rng(41); z = x.copy()
    z[(x == 0) & (rng.random(x.shape) < .1)] = 1
    z[(x == 1) & (rng.random(x.shape) < .2)] = 0
    mask = np.zeros_like(x, bool); mask[:4000] = True
    r = estimate_process(x, z, mask, 'N3')
    assert r['fp'] == pytest.approx(.1, abs=.02)
    assert r['fn'] == pytest.approx(.2, abs=.02)
    changed = x.copy(); changed[4000:] = 1-changed[4000:]
    assert estimate_process(changed, z, mask, 'N3') == r
    out = correct_process(z, r)
    assert np.mean((out-x)**2) < np.mean((z-x)**2)
    assert np.array_equal(correct_process(x, dict(family='N0')), x)
    pi = x.mean(0); mixed = .6*x+.4*pi
    out = correct_process(mixed, dict(family='N4', alpha=.4, prevalence=pi.tolist()))
    assert np.allclose(out, x)


def test_sensitivity_fork_preserves_complete_baseline_and_prefix(tmp_path):
    from semantic_retraining.mechanistic_noise import fork_sensitivity
    import torch
    from leuven_expansion.stage1_collection import sha
    base = tmp_path/'base'; base.mkdir()
    torch.save(dict(completed_passes=80, model={'a': torch.ones(2)}), base/'epoch_0080.pt')
    (base/'complete.json').write_text('{"files": {}}')
    before = {p.name: sha(p) for p in base.iterdir()}
    dest = tmp_path/'sensitivity'
    fork_sensitivity(base, dest)
    assert sha(dest/'optimizer.pt') == sha(base/'epoch_0080.pt')
    assert not (dest/'complete.json').exists()
    assert {p.name: sha(p) for p in base.iterdir()} == before


def test_matched_mechanisms_share_observations_and_leave_native_anchor_unchanged():
    from semantic_retraining.mechanistic_noise import application_predictions
    from semantic_retraining.environment_interactions_controls import LearnedQueryReadout
    import torch
    cp = np.array([[.2, .8], [.7, .3]], np.float32)
    z = np.array([[1., 0.], [0., 1.], [1., 1.]], np.float32)
    native = np.full((2, 3), .42)
    readout = LearnedQueryReadout(2)
    p = application_predictions(cp, z, native, readout, [1., 0., 0.],
                                dict(family='N0'), dict(family='N0'))
    assert set(p) == {'M0', 'M1', 'M2', 'M3', 'M4', 'M5'}
    assert np.array_equal(p['M0'], native)
    assert np.allclose(p['M1'], cp@z.T)
    assert np.allclose(p['M2'], p['M1'], atol=1e-7)
    assert np.array_equal(p['M4'], p['M1']) and np.array_equal(p['M5'], p['M1'])
    assert np.array_equal(z, [[1., 0.], [0., 1.], [1., 1.]])


def test_transfer_zero_reference_retains_both_independent_training_draws():
    from semantic_retraining.mechanistic_noise import transfer_jobs
    original = dict(id='zero', family='N0', corruption_draw=-1)
    jobs = transfer_jobs(original)
    assert [j['corruption_draw'] for j in jobs] == [0, 1]
    assert len({j['id'] for j in jobs}) == 2
    assert original['corruption_draw'] == -1
