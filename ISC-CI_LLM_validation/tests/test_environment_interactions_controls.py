"""Workstream E: regressions must not modify frozen hybrid implementations."""
import inspect
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from semantic_retraining import environment_interactions_controls as controls


def test_red_reproduces_historical_114_failure():
    observed = np.nan
    samples = np.full(2000, np.nan)
    old_p = (1 + np.count_nonzero(abs(samples - observed) >= abs(observed))) / 2001
    assert old_p == 1 / 2001
    result = controls.bootstrap_summary(observed, samples)
    assert np.isnan(result['p_centered_bootstrap'])
    assert np.isnan(result['ci_low'])
    assert result['valid_bootstrap_draws'] == 0
    assert result['invalid_bootstrap_draws'] == 2000


@pytest.mark.parametrize('observed', [np.nan, np.inf, -np.inf])
def test_undefined_observed_suppresses_all_inference(observed):
    result = controls.bootstrap_summary(observed, [0, 1, 2])
    assert all(np.isnan(result[k]) for k in ['ci_low', 'ci_high', 'p_centered_bootstrap'])
    assert result['valid_bootstrap_draws'] == 3
    assert result['status'] == 'undefined_observed'


def test_bootstrap_denominator_uses_only_finite_replicates():
    result = controls.bootstrap_summary(1, [0, 1, 2, np.nan, np.inf])
    assert result['valid_bootstrap_draws'] == 3
    assert result['p_denominator'] == 4
    assert result['p_centered_bootstrap'] == 3 / 4
    assert result['status'] == 'partial_bootstrap'
    empty = controls.bootstrap_summary(1, [np.nan, np.inf])
    assert np.isnan(empty['p_centered_bootstrap'])


def test_holm_finite_only_keeps_family_and_missing_members():
    frame = pd.DataFrame(dict(experiment=['a']*4 + ['b'], metric=['loss']*5,
                              p_centered_bootstrap=[.01, np.nan, .04, np.inf, .01]))
    result = controls.correct_families(frame, ['experiment', 'metric'])
    np.testing.assert_allclose(result.holm_p, [.02, np.nan, .04, np.nan, .01], equal_nan=True)
    assert result.family_tests.tolist() == [4, 4, 4, 4, 1]
    assert result.family_defined_tests.tolist() == [2, 2, 2, 2, 1]
    with pytest.raises(ValueError):
        controls.holm_finite([1.1])


def test_stable_logloss_roundoff_zero_and_support_mask():
    truth = np.array([[1 + 4e-16, 0, 1, .5]])
    pred = np.array([[1, 0, np.nan, .5]])
    frame, audit = controls.query_diagnostics(pred, truth, np.array([[2, 4]]))
    assert frame.excess_logloss.iloc[0] < 1e-6
    assert frame.excess_brier.iloc[0] < 1e-12
    assert frame.valid_queries.iloc[0] == 3
    assert audit['target_roundoff_clipped'] == 1
    assert audit['prediction_exact_zero'] == 1
    assert audit['prediction_exact_one'] == 1


def test_invalid_probabilities_and_unsupported_context_not_silently_dropped():
    frame, audit = controls.query_diagnostics(
        [[.5, .5], [.5, .5], [np.nan, .5]],
        [[np.nan, np.nan], [1.1, .3], [.5, .5]], np.full((3, 2), 2))
    assert frame.excess_logloss.isna().all()
    assert frame.status.tolist() == ['unsupported_context', 'invalid_target', 'nonfinite_prediction']
    assert audit['target_gross_invalid'] == 1


def test_episode_alignment_is_by_identity_not_sorted_array_position():
    f = pd.DataFrame(dict(mechanism=['a', 'a', 'b', 'b'], episode=[1, 0, 0, 1],
                          excess_brier=[3., 2., 1., 1.]))
    np.testing.assert_equal(controls.paired_episodes(f, 'a', 'b', 'excess_brier'), [1, 2])
    with pytest.raises(ValueError, match='episode'):
        controls.paired_episodes(f.iloc[:-1], 'a', 'b', 'excess_brier')
    with pytest.raises(ValueError, match='Duplicate'):
        controls.paired_episodes(pd.concat([f, f.iloc[:1]]), 'a', 'b', 'excess_brier')


def test_hierarchical_computational_bootstrap_never_drops_observed_missingness():
    result = controls.computational_bootstrap(np.array([[[1., np.nan]], [[2., 3.]]]), draws=20)
    assert np.isnan(result['difference']) and np.isnan(result['p_centered_bootstrap'])
    assert result['undefined_observations'] == 1
    good = controls.computational_bootstrap(np.ones((3, 4, 8)), draws=40)
    assert good['difference'] == 1 and good['valid_bootstrap_draws'] == 40


def _inventory():
    return pd.DataFrame(dict(task=['similarity']*10, dataset=['original']*10,
                             item_id=[f'i{i}' for i in range(10)], cluster_id=[f'c{i}' for i in range(10)],
                             human=np.arange(10.), paper_selected=True))


def _behavior(shared=True):
    rows = []
    for family in ['a', 'b']:
        for seed in range(4):
            frame = _inventory().assign(family=family, draw=-1, seed=seed, prediction=np.arange(10.))
            if not shared:
                frame.loc[0 if family == 'a' else 1, 'prediction'] = np.nan
            rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def test_complete_inventory_comes_from_original_tasks_not_available_contrasts():
    inventory = controls.outcome_inventory({'similarity': pd.DataFrame({
        'Premise 1': ['a', 'a'], 'Conclusion': ['b', 'c'], 'Domain': ['original']*2,
        'Normalized Similarity': [.1, .3]})})
    assert set(inventory.dataset) == {'original'}
    assert len(inventory) == 2


def test_shared_coverage_is_intersection_across_mechanisms_and_four_seeds():
    result = controls.behavioral_audit(_behavior(False), _inventory(), 'a', 'b', draws=30)
    assert result.shared_items.eq(8).all()
    assert result.shared_coverage.eq(.8).all()
    assert result.coverage_pass.eq(False).all()


def test_missing_original_outcome_and_seed_cannot_pass_gate():
    missing = _inventory().assign(dataset='absent')
    result = controls.behavioral_audit(_behavior(), pd.concat([_inventory(), missing]), 'a', 'b', draws=20)
    assert result[result.dataset.eq('absent')].status.eq('missing_outcome').all()
    partial = controls.behavioral_audit(_behavior().query('seed != 3'), _inventory(), 'a', 'b', draws=20)
    assert not partial.coverage_pass.any()
    assert partial.status.eq('missing_paired_seed').all()


@pytest.mark.parametrize('low,high,expected', [(-.1, -.06, 'reliable_deterioration'),
                                              (-.1, .03, 'inconclusive_precision'),
                                              (-.04, .03, 'noninferior'),
                                              (np.nan, np.nan, 'undefined_comparison')])
def test_gate_failure_classification_preserves_strict_margin(low, high, expected):
    assert controls.classify_behavior(low, high) == expected
    assert controls.classify_behavior(-.05, .1) == 'inconclusive_precision'


def test_gate_checks_every_original_dataset_and_does_not_use_nonsignificance():
    outcomes = pd.DataFrame(dict(task=['similarity']*2, dataset=['ok', 'omitted'],
                                 metric=['pearson_r']*2, coverage_pass=[True, False],
                                 classification=['noninferior', 'undefined_comparison']))
    result = controls.adoption_decision({'difference': -.002, 'ci_high': -.001}, outcomes)
    assert not result['eligible']
    assert result['failed_datasets'] == ['similarity/omitted']


def test_readout_has_independent_parameters_and_two_vector_inputs():
    torch.manual_seed(4)
    model = controls.LearnedQueryReadout(5, rank=2)
    cp = torch.softmax(torch.randn(3, 5), -1).requires_grad_()
    membership = torch.rand(7, 5, requires_grad=True)
    logits = model(cp, membership)
    assert logits.shape == (3, 7)
    assert model.parameter_count == 2*5*2 + 3*5 + 1
    logits.sum().backward()
    assert cp.grad.abs().sum() > 0 and membership.grad.abs().sum() > 0
    assert not torch.allclose(logits.sigmoid(), cp @ membership.T)
    assert list(inspect.signature(model.forward).parameters) == ['context_probability', 'membership']


def test_readout_adapter_freezes_network_and_preserves_query_padding():
    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.context_to_task_output = torch.nn.Linear(2, 3)
        def get_context_rep(self, support):
            return support.float()
    net = Network()
    readout = controls.LearnedQueryReadout(3)
    adapter = controls.LearnedQueryAdapter(net, np.eye(3), readout)
    result = adapter.get_ft_output(torch.tensor([[0, 3]]), torch.tensor([[1., 0.]]))
    assert result.shape == (1, 2, 1) and torch.isfinite(result).all()
    assert not any(p.requires_grad for p in net.parameters())


def test_convergence_is_validation_only_and_does_not_assert_analytical_superiority():
    flat = controls.validation_convergence([.4]*80)
    falling = controls.validation_convergence(np.linspace(.6, .1, 80))
    assert flat['converged'] and not falling['converged']
    assert falling['interpretation'] == 'optimization_inconclusive_no_analytical_superiority_claim'


def test_resume_reproduces_uninterrupted_fit_and_rejects_changed_inputs(tmp_path):
    rng = np.random.default_rng(7)
    cp = rng.dirichlet(np.ones(3), 16).astype('float32')
    x = rng.integers(0, 2, (5, 3)).astype('float32')
    y = rng.integers(0, 2, (16, 5)).astype('float32')
    data = dict(context=cp, membership=x, labels=y, validation_context=cp[:4], validation_labels=y[:4])
    full, _ = controls.fit_readout(**data, directory=tmp_path/'full', seed=2, passes=4)
    controls.fit_readout(**data, directory=tmp_path/'resume', seed=2, passes=4, stop_after=2)
    resumed, info = controls.fit_readout(**data, directory=tmp_path/'resume', seed=2, passes=4)
    for a, b in zip(full.parameters(), resumed.parameters()):
        assert torch.equal(a, b)
    assert info['completed_passes'] == 4
    assert info['training_query_label_presentations'] == 16*5*4
    data['labels'] = 1 - y
    with pytest.raises(ValueError, match='identity'):
        controls.fit_readout(**data, directory=tmp_path/'resume', seed=2, passes=4)


def test_primary_readout_manifest_is_separate_from_native_training(monkeypatch, tmp_path):
    references = [dict(id=f'{env}_{seed}', environment=env, representation='ISC64', seed=seed,
                       checkpoint='frozen.pt', matrix='matrix.csv')
                  for env in ['human_original', 'human_unified', 'v6', 'nova'] for seed in range(4)]
    monkeypatch.setattr(controls.study, 'references', lambda: references)
    monkeypatch.setattr(controls.study, 'OUTPUT', tmp_path)
    manifest = controls.readout_jobs()
    assert len(manifest) == 24
    assert controls.jobs() == []
    assert {j['environment'] for j in manifest} == {'human_unified', 'v6'}
    assert all(j['kind'] == 'readout' and j['train_episodes'] == 2048 for j in manifest)


def test_run_defaults_to_cheap_work_and_never_starts_readout_training(monkeypatch):
    calls = []
    for name in ['prepare', 'repair_statistics', 'audit_adoption']:
        monkeypatch.setattr(controls, name, lambda name=name: calls.append(name))
    monkeypatch.setattr(controls.study, 'budget', lambda: {})
    monkeypatch.setattr(controls, 'readout_report', lambda: None)
    monkeypatch.setattr(controls, 'run_readout', lambda *_: pytest.fail('Long fit without preflight'))
    controls.run(allow_training=False)
    assert calls == ['prepare', 'repair_statistics', 'audit_adoption']


def test_stable_diagnostic_is_drop_in_and_keeps_unsupported_rows():
    frame, cal = controls.stable_diagnostic(np.array([[1, 0], [.5, .5]], np.float32),
                                           [[1+4e-16, 0], [np.nan, np.nan]], [[2, 2], [2, 2]],
                                           posterior=[[1, 0], [1, 0]], exact=[[1, 0], [np.nan, np.nan]])
    assert np.isfinite(frame.excess_logloss.iloc[0])
    assert np.isnan(frame.excess_logloss.iloc[1]) and np.isnan(frame.context_kl.iloc[1])
    assert frame.attrs['numerical_audit']['target_roundoff_clipped'] == 1
    assert set(cal.columns) == {'episode', 'bin', 'n', 'prediction', 'target'}


def test_earlier_statistical_audit_executes_original_boundary_cases():
    audit = controls.audit_earlier_statistics().set_index('implementation')
    assert audit.loc['causal_evaluation.hierarchical_difference', 'defect']
    assert not audit.loc['foundations_completion_math.paired_difference', 'defect']
    assert not audit.loc['foundations_math.factorial_bootstrap', 'defect']


def test_readout_training_requires_successful_parent_preflight(monkeypatch, tmp_path):
    monkeypatch.setattr(controls.study, 'OUTPUT', tmp_path)
    with pytest.raises(ValueError, match='preflight'):
        controls.run_readout({'directory': str(tmp_path/'fit')})


def test_primary_readout_inference_requires_all_four_seeds_and_convergence():
    partial = controls.primary_readout_comparison({s: np.ones(8) for s in range(3)}, {s: True for s in range(3)})
    assert partial['status'] == 'missing_paired_seed'
    assert np.isnan(partial['p_centered_bootstrap'])
    complete = controls.primary_readout_comparison({s: np.full(8, -.1) for s in range(4)}, {s: True for s in range(4)})
    assert complete['model_seeds'] == 4 and complete['convergence_pass']
    assert complete['difference'] == pytest.approx(-.1)
    unconv = controls.primary_readout_comparison({s: np.full(8, .1) for s in range(4)}, {s: False for s in range(4)})
    assert not unconv['analytical_superiority_interpretable']
