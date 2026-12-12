"""Outcome-blind Workstream C contracts and paired interaction regression tests."""
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from semantic_retraining import environment_interactions_mechanisms as c


def factorial():
    rows = []
    for cell, offset in [('actual_native', 1), ('null_native', 4),
                         ('actual_pca', 2), ('null_pca', 7)]:
        for draw in ([-1] if cell.startswith('actual') else [3, 8]):
            for seed in [2, 9]:
                for item in range(6):
                    rows.append(dict(cell=cell, draw=draw, seed=seed,
                                     item_id=f'i{item}', cluster_id=f'k{item // 2}',
                                     task='induction', dataset='synthetic',
                                     human=float(item), paper_selected=True,
                                     prediction=float(item + offset)))
    return pd.DataFrame(rows)


COEFFICIENTS = {'null_pca': 1, 'actual_pca': -1,
                'null_native': -1, 'actual_native': 1}


def test_direct_difference_in_differences_and_order_invariance():
    frame = factorial()
    a, samples = c.interaction(frame, COEFFICIENTS, metric='mean_prediction', draws=127)
    b, reordered = c.interaction(frame.sample(frac=1, random_state=3), COEFFICIENTS,
                                metric='mean_prediction', draws=127)
    assert a['estimate'] == pytest.approx(2)
    assert a['ci_low'] == pytest.approx(2)
    assert a['environment_draw_ids'] == [3, 8]
    assert a['network_seed_ids'] == [2, 9]
    assert a['finite_replicates'] == 127
    np.testing.assert_allclose(samples, reordered)
    assert b == a


def test_seed_ids_are_not_matched_by_position():
    frame = factorial()
    frame.loc[frame.cell.eq('null_pca') & frame.seed.eq(9), 'seed'] = 10
    with pytest.raises(ValueError, match='seed'):
        c.interaction(frame, COEFFICIENTS)


def test_missing_matrix_seed_pair_rejected():
    frame = factorial()
    frame = frame[~(frame.cell.eq('null_pca') & frame.draw.eq(8) & frame.seed.eq(9))]
    with pytest.raises(ValueError, match='seed'):
        c.interaction(frame, COEFFICIENTS)


def test_shared_defined_coverage_and_human_identity():
    frame = factorial()
    frame.loc[frame.cell.eq('null_pca') & frame.item_id.eq('i0'), 'prediction'] = np.nan
    result, _ = c.interaction(frame, COEFFICIENTS, metric='mean_prediction', draws=31)
    assert result['shared_items'] == 5
    assert result['maximum_available_items']['actual_native'] == 6
    frame.loc[frame.cell.eq('null_pca'), 'human'] += 1
    with pytest.raises(ValueError, match='human'):
        c.interaction(frame, COEFFICIENTS)


def test_duplicate_rows_and_mixed_tasks_rejected():
    frame = factorial()
    with pytest.raises(ValueError, match='Duplicate'):
        c.interaction(pd.concat([frame, frame.iloc[:1]]), COEFFICIENTS)
    frame.loc[0, 'task'] = 'similarity'
    with pytest.raises(ValueError, match='task'):
        c.interaction(frame, COEFFICIENTS)


def test_undefined_observed_statistic_has_no_inference():
    frame = factorial()
    frame.loc[frame.cell.eq('null_pca'), 'prediction'] = 1.
    result, samples = c.interaction(frame, COEFFICIENTS, draws=47)
    assert np.isnan(result['estimate'])
    assert np.isnan(result['p_centered_bootstrap'])
    assert np.isnan(result['ci_low'])
    assert result['finite_replicates'] == int(np.isfinite(samples).sum())
    assert result['requested_replicates'] == 47


def test_deterministic_reference_not_counted_as_environment_replication():
    frame = factorial()
    frame = frame[~(frame.cell.eq('actual_pca') & frame.seed.eq(9))].copy()
    frame.loc[frame.cell.eq('actual_pca'), 'seed'] = -1
    result, _ = c.interaction(frame, COEFFICIENTS, metric='mean_prediction', draws=31)
    assert result['environment_draw_ids'] == [3, 8]
    assert result['network_seed_ids'] == [2, 9]


def test_paired_seed_sampling_cancels_shared_seed_effects():
    frame = factorial()
    frame['prediction'] += frame.seed * 100
    result, samples = c.interaction(frame, COEFFICIENTS, metric='mean_prediction', draws=73)
    assert result['estimate'] == pytest.approx(2)
    np.testing.assert_allclose(samples, 2)


def test_targeted_plan_not_environment_wide_factorial(tmp_path):
    environments = [dict(id='B0', family='B0', draw=-1, valid=True, primary=True,
                         context={'path': str(tmp_path / 'B0.csv')})]
    environments += [dict(id=f'{f}_draw{d}', family=f, draw=d, valid=True, primary=True,
                          context={'path': str(tmp_path / f'{f}{d}.csv')})
                     for f in ['B1', 'B2'] for d in range(3)]
    refs = [dict(id=f'B0_{r}_{s}', environment='B0', representation=r, seed=s,
                 checkpoint=str(tmp_path / f'{r}{s}.pt'), matrix=str(tmp_path / 'B0.csv'),
                 embedding=str(tmp_path / f'{r}{s}.npy'))
            for r in ['PCA64', 'SVD64'] for s in range(4)]
    plan = c.targeted_jobs(environments, refs, tmp_path)
    assert len(plan) == 96
    assert {j['environment'].split('_')[0] for j in plan} == {'B1', 'B2'}
    assert {j['stage'] for j in plan} == {'ISC', 'CI', 'BOTH'}
    assert {j['stage'] for j in plan if j['representation'] == 'SVD64'} == {'CI'}
    assert sum(j['representation'] == 'PCA64' for j in plan) == 72
    assert len({j['id'] for j in plan}) == len(plan)
    for job in plan:
        assert (job['epochs'], job['episodes_per_epoch']) == (400, 1024)
        if job['stage'] == 'ISC':
            assert job['matrix'] == str(tmp_path / 'B0.csv')
        if job['stage'] == 'CI':
            assert job['embedding_source_environment'] == 'v6277'


def test_stage_alignment_checks_named_objects_features_and_matrix():
    matrix = pd.DataFrame([[1, 0], [0, 1]], index=['a', 'b'], columns=['x', 'y'])
    metadata = dict(object_names=['b', 'a'], task_names=['x', 'y'], seed=0)
    with pytest.raises(ValueError, match='identit'):
        c.validate_checkpoint(matrix, metadata, 0)


def test_run_default_never_fits(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(c, 'prepare', lambda: {'jobs': [{'id': 'pending'}]})
    monkeypatch.setattr(c, 'offline', lambda record: calls.append('offline'))
    monkeypatch.setattr(c, 'analyze', lambda record: calls.append('analysis'))
    monkeypatch.setattr(c, 'fit', lambda job: pytest.fail('training launched'))
    assert c.run()['training_launched'] is False
    assert calls == ['offline', 'analysis']


def test_prepare_resumes_verified_manifest_without_reselection(monkeypatch, tmp_path):
    output = tmp_path / 'artifacts'
    output.mkdir()
    manifest = {'jobs': [], 'sources': {}, 'selection_frozen_before_human_outcomes': True}
    (output / 'manifest.json').write_text(json.dumps(manifest))
    fake = SimpleNamespace(OUTPUT=tmp_path, REPORT=tmp_path / 'reports',
                           read=lambda p: json.loads(Path(p).read_text()),
                           config=lambda: {}, budget=lambda: None)
    monkeypatch.setattr(c, '_study', lambda: fake)
    monkeypatch.setattr(c, '_locations', lambda: (output, tmp_path / 'reports'))
    monkeypatch.setattr(c, '_inventory', lambda: pytest.fail('reselected frozen design'))
    assert c.prepare() == manifest


def test_resumption_rejects_changed_source(monkeypatch, tmp_path):
    source = tmp_path / 'source'
    source.write_text('changed')
    with pytest.raises(ValueError, match='source'):
        c.verify_sources({str(source): 'not-a-real-hash'})


def test_training_gate_fails_closed():
    with pytest.raises(ValueError, match='validation'):
        c.training_gate({'validation_passed': False, 'resource_forecast': {}})
    with pytest.raises(ValueError, match='budget'):
        c.training_gate({'validation_passed': True,
                         'resource_forecast': {'estimated_cpu_hours': 49,
                                               'estimated_disk_bytes': 1}})


def test_analytic_helper_preserves_static_context_incompatibility():
    matrix = pd.DataFrame([[1, 1], [1, 0], [0, 1], [1, 1]],
                          index=['a', 'b', 'c', 'd'], columns=['f', 'g'])
    data = pd.DataFrame({'Premise 1': ['a'], 'Premise 2': [np.nan],
                         'Premise 3': [np.nan], 'Conclusion': ['b'],
                         'Dataset': ['synthetic'], 'Human': [0.5]})
    actual = c.analytic_predictions('induction', data, matrix, 'raw_overlap')
    from semantic_retraining.experience_evaluation import static_items
    expected = static_items('induction', data, matrix, 'raw_overlap')
    pd.testing.assert_frame_equal(actual, expected)


def test_query_metrics_use_common_support_ids_and_stable_logloss():
    support = np.array([[0, 3], [1, 3]])
    prediction = np.array([[0., 1., .5], [1., 0., .5]])
    truth = prediction.copy()
    metrics = c.query_metrics(prediction, truth, support)
    assert np.isfinite(metrics['log_loss']).all()
    np.testing.assert_allclose(metrics['brier_excess'], 0)
    assert metrics.item_id.tolist() == ['episode0', 'episode1']
    assert metrics.query_count.tolist() == [2, 2]


def test_query_metrics_do_not_silently_skip_undefined_queries():
    metrics = c.query_metrics(np.array([[1., np.nan, .5]]),
                              np.array([[1., .5, .5]]), np.array([[0, 3]]))
    assert np.isnan(metrics.brier_excess.iloc[0])
    assert metrics.undefined_queries.iloc[0] == 1


def test_coverage_separates_all_three_stages_and_readouts():
    record = dict(environments=[dict(id='B1_draw0', family='B1', draw=0)],
                  models=[dict(environment='B1_draw0', representation='PCA64', stage='CI')],
                  jobs=[])
    table = c.coverage_table(record)
    pca = table[table.mechanism.eq('PCA64CI')].iloc[0]
    assert pca.stages == 'CI'
    assert pca.checkpoints == 1
    assert len(table) == 7


def test_coverage_labels_authorized_missing_cells_as_planned():
    record = dict(environments=[dict(id='B2_draw0', family='B2', draw=0)], models=[],
                  jobs=[dict(environment='B2_draw0', representation='PCA64')])
    table = c.coverage_table(record)
    assert table.loc[table.mechanism.eq('PCA64CI'), 'status'].iloc[0] == 'missing_planned'
    assert table.loc[table.mechanism.eq('SVD64CI'), 'status'].iloc[0] == 'missing_not_authorized'


def test_inference_summary_undefined_observed_even_with_finite_bootstrap():
    result = c.uncertainty(np.nan, np.array([0., 1., np.nan]))
    assert np.isnan(result['p_centered_bootstrap'])
    assert result['finite_replicates'] == 2


def test_compact_retained_milestones():
    assert c.MILESTONES == (2, 100, 400)


def test_numerical_results_fragment_uses_completed_estimates(monkeypatch, tmp_path):
    monkeypatch.setattr(c, '_locations', lambda: (tmp_path / 'output', tmp_path))
    pd.DataFrame([dict(outcome='behavioral', contrast='B1_PCA64CI_CI',
                       interaction_family='environment_x_mechanism', family='B1',
                       mechanism='PCA64CI', stage='CI', task='similarity', dataset='test',
                       metric='paper_statistic', estimate=.12345, ci_low=.01, ci_high=.2,
                       shared_items=8, finite_replicates=31, requested_replicates=31)]).to_csv(
                           tmp_path / 'interaction_estimates.csv', index=False)
    pd.DataFrame([dict(reason='Missing cell')]).to_csv(tmp_path / 'pending_contrasts.csv', index=False)
    record = dict(resource_forecast=dict(new_ci_fits=84, reused_ci_cells=12,
                                         estimated_cpu_hours=9.7, estimated_disk_bytes=4_400_000_000))
    c.write_results(record)
    text = (tmp_path / 'RESULTS.md').read_text()
    assert '0.12345' in text
    assert 'Missing cell' in text
    assert '84' in text
    assert 'interaction_estimates.csv' in text


def test_report_pipeline_roundtrip_preserves_direct_estimate(monkeypatch, tmp_path):
    output, report = tmp_path / 'output', tmp_path / 'report'
    leaf = output / 'evaluation' / 'synthetic'
    leaf.mkdir(parents=True)
    report.mkdir()
    frame = factorial()
    frame['family'] = np.where(frame.cell.str.startswith('actual'), 'B0', 'B1')
    frame['stage'] = np.where(frame.family.eq('B0'), 'reference', 'CI')
    frame['mechanism'] = np.where(frame.cell.str.endswith('native'), 'ISC64CI', 'PCA64CI')
    frame.to_csv(leaf / 'native_items.csv.gz', index=False)
    (leaf / 'complete.json').write_text('{}')
    fake = SimpleNamespace(done=lambda p: True, read=lambda p: {'sources': {}},
                           config=lambda: {'bootstrap_draws': 31})
    monkeypatch.setattr(c, '_study', lambda: fake)
    monkeypatch.setattr(c, '_locations', lambda: (output, report))
    coefficients = {c._cell('B1', 'PCA64CI', 'CI'): 1,
                    c._cell('B0', 'PCA64CI', 'reference'): -1,
                    c._cell('B1', 'ISC64CI', 'CI'): -1,
                    c._cell('B0', 'ISC64CI', 'reference'): 1}
    monkeypatch.setattr(c, 'planned_contrasts', lambda: [dict(
        contrast='B1_PCA64CI_CI', interaction_family='environment_x_mechanism',
        family='B1', mechanism='PCA64CI', stage='CI', coefficients=coefficients)])
    record = dict(matrix_draws=[3, 8], seeds=[2, 9],
                  resource_forecast=dict(new_ci_fits=84, reused_ci_cells=12,
                                         estimated_cpu_hours=9.7, estimated_disk_bytes=4_400_000_000))
    c.analyze(record)
    table = pd.read_csv(report / 'interaction_estimates.csv')
    assert table.loc[table.metric.eq('mean_prediction'), 'estimate'].iloc[0] == pytest.approx(2)
    assert (report / 'RESULTS.md').exists()
