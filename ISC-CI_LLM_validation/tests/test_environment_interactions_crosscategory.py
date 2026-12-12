"""Workstream D contracts, using only synthetic matrices and temporary artifacts."""
from contextlib import contextmanager
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import pytest

from semantic_retraining import environment_interactions_crosscategory as d


@pytest.fixture
def matrix():
    rng = np.random.default_rng(40)
    cats = np.repeat(['a', 'b', 'c'], 12)
    x = rng.random((36, 24)) < .2
    for f in range(24):
        x[cats == ['a', 'b', 'c'][f % 3], f] = rng.random(12) < .85
    return pd.DataFrame(x.astype(np.int8), index=[f'o{i}' for i in range(36)],
                        columns=[f'f{i}' for i in range(24)]), cats


def test_policy_is_frozen_and_native_only():
    p = d.policy()
    assert p['draws'] == [0, 1, 2] and p['seeds'] == [0, 1, 2, 3]
    assert p['minimum_context_size'] == 4 and p['removal_fraction'] == .1
    assert p['minimum_bridge_drop'] > 0 and p['minimum_control_separation'] > 0
    assert p['neural_conditions'] == ['D1cross', 'D2matchedrandom']
    p['draws'].append(99)
    assert d.policy()['draws'] == [0, 1, 2]


def test_prevalence_adjustment_and_unknown_categories():
    x = np.array([[1, 1], [1, 1], [1, 0], [1, 0], [0, 1], [0, 1]])
    b = d.bridge_structure(x, ['a'] * 4 + ['b'] * 2)
    assert b['dominant'].tolist() == ['a', 'b']
    assert b['adjusted_bridge'] == pytest.approx(.625)
    with pytest.raises(ValueError, match='categor'):
        d.bridge_structure(x, ['a'] * 5 + [None])
    with pytest.raises(ValueError, match='binary'):
        d.bridge_structure(x + .1, ['a'] * 4 + ['b'] * 2)


def test_three_draws_repeatable_and_independent(matrix):
    x, cats = matrix
    a = [d.construct_draw(x, cats, seed=700 + i) for i in range(3)]
    again = d.construct_draw(x, cats, seed=700)
    assert len({r['D1cross'].to_csv() for r, _ in a}) == 3
    for name in d.CONDITIONS:
        pd.testing.assert_frame_equal(a[0][0][name], again[0][name])
    pd.testing.assert_frame_equal(x, a[0][0]['D0'])


def test_removal_control_exact_margins_and_nonidentity(matrix):
    x, cats = matrix
    result, audit = d.construct_draw(x, cats, seed=8)
    removed = {k: x.values - result[k].values for k in ['D1cross', 'D2matchedrandom']}
    assert removed['D1cross'].sum() == audit['target_displacement'] > 0
    np.testing.assert_array_equal(removed['D1cross'].sum(0), removed['D2matchedrandom'].sum(0))
    np.testing.assert_array_equal(removed['D1cross'].sum(1), removed['D2matchedrandom'].sum(1))
    assert not np.array_equal(removed['D1cross'], removed['D2matchedrandom'])
    assert (result['D1cross'].sum(0) >= 4).all()
    assert audit['D2matchedrandom']['accepted_swaps'] > 0


def test_d3_within_and_d4_concentration_are_not_aliases(matrix):
    x, cats = matrix
    result, audit = d.construct_draw(x, cats, seed=12)
    b = d.bridge_structure(x.values, cats)
    lost = (x.values > 0) & (result['D3within'].values == 0)
    assert not (lost & (cats[:, None] != b['dominant'][None, :])).any()
    y = result['D4categoryconcentration']
    np.testing.assert_array_equal(x.sum(0), y.sum(0))
    np.testing.assert_array_equal(x.sum(1), y.sum(1))
    assert ((x.values > 0) & (y.values == 0)).sum() == audit['target_displacement']
    assert d.bridge_structure(y.values, cats)['adjusted_bridge'] < b['adjusted_bridge']


def test_source_k10_constraints_and_impossible_stops(matrix):
    x, cats = matrix
    fixed = x.values.astype(bool)
    result, audit = d.construct_draw(x, cats, seed=1, fixed=fixed, allowed=fixed)
    for y in result.values():
        np.testing.assert_array_equal(y.values, x.values)
    gate = d.validate_draw(x, result, cats, audit, fixed=fixed, allowed=fixed)
    assert not gate['primary_valid']
    assert gate['stop_reasons'] and gate['conditions']['D1cross']['source_preserved']


def test_validation_rejects_target_identity_and_bad_matching(matrix):
    x, cats = matrix
    result, audit = d.construct_draw(x, cats, seed=4)
    result['D2matchedrandom'] = result['D1cross'].copy()
    v = d.validate_draw(x, result, cats, audit)
    assert not v['primary_valid'] and 'control_not_separated' in v['stop_reasons']
    result['D2matchedrandom'] = x.copy()
    v = d.validate_draw(x, result, cats, audit)
    assert not v['primary_valid'] and 'removal_margins_unmatched' in v['stop_reasons']


def test_diagnostics_report_residuals_without_dense_feature_covariance(matrix):
    x, cats = matrix
    result, _ = d.construct_draw(x, cats, seed=11)
    report = d.matrix_diagnostics(x, result['D1cross'], cats)
    for name in ['density', 'row_delta', 'column_delta', 'category_prevalence',
                 'covariance_rms_change', 'comembership_rms_change', 'effective_dimension',
                 'context_entropy_bits', 'query_entropy_bits', 'net_displacement', 'hamming']:
        assert name in report
    assert report['net_displacement'] == report['hamming'] > 0
    assert report['covariance_sample_size'] <= 384


def test_exact_inference_matches_experience_and_keeps_undefined():
    from semantic_retraining.experience_math import Experience
    x = pd.DataFrame([[1, 0], [1, 0], [1, 1], [1, 1], [0, 1], [0, 1]])
    supports = [[0, 6], [0, 1], [0, 4], [0, 0]]
    rows = d.exact_probes(x, ['a'] * 3 + ['b'] * 3, supports)
    e = Experience(x.values)
    for i, s in enumerate(supports):
        z = e.infer(s)
        assert rows.iloc[i].status == z['status']
        assert rows.iloc[i].context_entropy_bits == pytest.approx(z['entropy_bits'], nan_ok=True)
    assert np.isnan(rows.iloc[-1].query_entropy_bits)
    assert rows.iloc[2].support_stratum == 'cross_category'
    assert rows.iloc[1].support_stratum == 'within_category'


def test_task_strata_use_categories_and_original_datasets():
    f = pd.DataFrame({'task': ['induction', 'induction', 'similarity', 'phenomena', 'context', 'thematic'],
                      'dataset': ['x', 'x', 'x', 'Nonmonotonicity', 'x', 'x'],
                      'Premise 1': ['a'] * 6, 'Premise 2': [None] * 6,
                      'Conclusion': ['b', 'c', 'b', 'c', None, None]})
    out = d.task_strata(f, {'a': 'A', 'b': 'A', 'c': 'B'})
    assert out.analysis_stratum.tolist() == ['within_category_induction', 'cross_category_induction',
        'within_category_similarity', 'nonmonotonicity', 'context_effects', 'thematic']


def statistical_frame(constant=False):
    rows = []
    for family in ['D1cross', 'D2matchedrandom']:
        for draw in range(3):
            for seed in range(4):
                for i in range(8):
                    rows.append(dict(family=family, draw=draw, seed=seed, item_id=str(i),
                        cluster_id=str(i // 2), human=float(i), prediction=1. if constant else
                        float(i + (family == 'D1cross') * .1), task='induction', paper_selected=True))
    return pd.DataFrame(rows)


def test_paired_statistics_require_balanced_real_draw_seed_cells():
    f = statistical_frame()
    r, samples = d.paired_contrast(f, 'D1cross', 'D2matchedrandom', 'mean_prediction', draws=40)
    assert r['difference'] == pytest.approx(.1)
    assert r['matrix_draws'] == 3 and r['network_seeds'] == 4
    assert r['valid_bootstrap_draws'] == 40 and len(samples) == 40
    broken = f[~(f.family.eq('D1cross') & f.draw.eq(0) & f.seed.eq(0))]
    with pytest.raises(ValueError, match='paired'):
        d.paired_contrast(broken, 'D1cross', 'D2matchedrandom', draws=40)


def test_undefined_statistics_have_no_p_value():
    r, samples = d.paired_contrast(statistical_frame(True), 'D1cross', 'D2matchedrandom', draws=40)
    assert np.isnan(r['difference']) and np.isnan(r['p_centered_bootstrap'])
    assert r['valid_bootstrap_draws'] == 0 and np.isnan(samples).all()


def test_job_manifest_only_valid_primary_ci400_pairs_and_reference_reuse(tmp_path, monkeypatch):
    s = SimpleNamespace(OUTPUT=tmp_path, REPORT=tmp_path/'report')
    monkeypatch.setattr(d, '_study', lambda: s)
    entries = [dict(id=f'v6_{name}_draw0', environment='v6', family=name,
                    draw=0, matrix='matrix.csv', primary_valid=True, variant='source_k10')
               for name in d.CONDITIONS]
    entries.append(dict(entries[1], id='invalid', draw=1, primary_valid=False))
    monkeypatch.setattr(d, 'prepare', lambda: dict(environments=entries, sources={}))
    monkeypatch.setattr(d, '_references', lambda: [dict(environment='v6', representation='ISC64',
        seed=i, checkpoint=f'old{i}.pt', matrix='old.csv') for i in range(4)])
    jobs = d.jobs()
    assert isinstance(jobs, list) and len(jobs) == 8
    assert {j['family'] for j in jobs} == {'D1cross', 'D2matchedrandom'}
    assert all(j['kind'] == 'CI' and j['epochs'] == 400 and j['episodes'] == 1024 for j in jobs)
    assert len({j['id'] for j in jobs}) == 8
    assert all(j['draw'] == 0 and j['reference'].startswith('old') for j in jobs)


def test_fit_uses_parent_lock_budget_native_resume_and_frozen_embedding(tmp_path, monkeypatch):
    import torch
    from semantic_retraining import capacity_exposure
    from iscci_validation import training
    x = pd.DataFrame(np.ones((6, 2), np.int8))
    embedding = torch.zeros(7, 64)
    events = []
    @contextmanager
    def lock():
        events.append('lock')
        yield
        events.append('unlock')
    s = SimpleNamespace(done=lambda p: False, training_lock=lock, budget=lambda: events.append('budget'),
                        finish=lambda *a, **kw: events.append('finish'))
    monkeypatch.setattr(d, '_study', lambda: s)
    monkeypatch.setattr(d, '_fit_inputs', lambda j: (x, embedding))
    monkeypatch.setattr(d, '_verify_job', lambda j: None)
    folder = tmp_path/'fit'
    state = folder/'epoch_0025/training_state.pt'
    state.parent.mkdir(parents=True); state.touch()
    model = SimpleNamespace(input_to_independent=SimpleNamespace(weight=embedding))
    def fit(matrix, emb, seed, width, epochs, **kw):
        assert events[-1] == 'budget' and 'lock' in events
        assert (seed, width, epochs, kw['episodes']) == (2, 128, 400, 1024)
        assert kw['resume'] == state
        kw['epoch_hook'](26, model, pd.DataFrame())
        return model, pd.DataFrame({'loss': [1.]})
    monkeypatch.setattr(capacity_exposure, 'fit', fit)
    monkeypatch.setattr(training, 'save_checkpoint', lambda *a, **k: events.append('save'))
    d.fit_job(dict(id='v6_D1cross_draw0_seed2', seed=2, directory=str(folder), reference='old',
                   matrix='matrix', environment='v6', family='D1cross', draw=0))
    assert events.count('budget') >= 2 and events[-1] == 'unlock'
    assert 'finish' in events


def test_run_with_no_valid_draws_exposes_stop_without_training(tmp_path, monkeypatch):
    events = []
    s = SimpleNamespace(OUTPUT=tmp_path, REPORT=tmp_path/'report', budget=lambda: None)
    monkeypatch.setattr(d, '_study', lambda: s)
    monkeypatch.setattr(d, 'prepare', lambda: dict(environments=[], scientific_stops=['v6: no valid pairs']))
    monkeypatch.setattr(d, 'jobs', lambda: [])
    monkeypatch.setattr(d, 'offline', lambda: events.append('offline'))
    monkeypatch.setattr(d, 'analyse', lambda: events.append('analyse'))
    monkeypatch.setattr(d, 'fit_job', lambda j: pytest.fail('Invalid fits forbidden'))
    out = d.run()
    assert out['status'] == 'scientific_stop' and not out['trained_fits']
    assert out['scientific_stops']


def test_prepare_freezes_invalid_and_separately_named_relaxed_candidates(tmp_path, matrix, monkeypatch):
    from leuven_expansion import stage1_collection as io
    x, cats = matrix
    doc = tmp_path/'doc'; doc.mkdir(); (doc/'CROSSCATEGORY_SPECIFICATION.md').touch()
    def done(folder):
        folder.mkdir(parents=True, exist_ok=True)
        if (folder/'complete.json').exists():
            d._verify(json.loads((folder/'complete.json').read_text())['files'])
            return True
        return False
    def finish(folder, extra_files=()):
        files = [p for p in folder.iterdir() if p.is_file()] + list(extra_files)
        io.freeze(folder/'complete.json', dict(files={str(p): io.sha(p) for p in files}))
    s = SimpleNamespace(OUTPUT=tmp_path/'out', REPORT=tmp_path/'report', DOC=doc,
        config=lambda: dict(matrix_draws=[0, 1, 2], seeds=[0, 1, 2, 3]),
        read=lambda p: json.loads(p.read_text()), done=done, finish=finish, budget=lambda: None)
    monkeypatch.setattr(d, '_study', lambda: s)
    monkeypatch.setattr(d, '_source_environments', lambda: ([dict(environment='v6', matrix=x,
        categories=cats, fixed=x.values.astype(bool), allowed=x.values.astype(bool))], []))
    r = d.prepare()
    assert r['scientific_stops'] and not any(e['primary_valid'] for e in r['environments'])
    assert any(e['variant'] == 'relaxed_source_k10' for e in r['environments'])
    assert d.prepare() == r
    p = next(e['matrix'] for e in r['environments'])
    with open(p, 'a') as handle:
        handle.write('\n')
    with pytest.raises(ValueError, match='changed'):
        d.prepare()


def test_run_default_never_fits_even_with_valid_jobs(tmp_path, monkeypatch):
    s = SimpleNamespace(OUTPUT=tmp_path, REPORT=tmp_path/'report', budget=lambda: None)
    monkeypatch.setattr(d, '_study', lambda: s)
    monkeypatch.setattr(d, 'prepare', lambda: dict(environments=[], scientific_stops=[]))
    monkeypatch.setattr(d, 'jobs', lambda: [dict(id='pending')])
    monkeypatch.setattr(d, 'offline', lambda: None)
    monkeypatch.setattr(d, 'analyse', lambda: None)
    monkeypatch.setattr(d, 'fit_job', lambda j: pytest.fail('Default must not train'))
    assert d.run()['status'] == 'prepared_not_trained'


def test_missing_context_drift_support_is_not_fabricated(monkeypatch):
    from iscci_validation import simulations
    x = pd.DataFrame([[1, 0], [1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1], [0, 1]],
                     index=list('abcdefgh'))
    adapter = d.InferenceAdapter(d.Experience(x.values), 'actual')
    item = dict(zip(['Premise 1', 'Conclusion 1', 'Conclusion 2', 'Distractor 1', 'Distractor 2'], 'abcef'))
    monkeypatch.setattr(simulations, 'model_similarity_context_predictions',
                        lambda *a, **kw: pytest.fail('Undefined drift must not run LCA'))
    result = d.exact_context_item(item, adapter, x.index.tolist())
    assert np.isnan(result['model_effect']) and result['prediction_status'] != 'defined'


def test_direct_interaction_undefined_is_not_significant():
    r = d.bootstrap_summary(np.nan, np.full(30, np.nan))
    assert r['valid_bootstrap_draws'] == 0 and np.isnan(r['p_centered_bootstrap'])
    r = d.bootstrap_summary(.2, np.array([.1, .2, .3, np.nan]))
    assert r['valid_bootstrap_draws'] == 3 and r['p_centered_bootstrap'] == pytest.approx(.25)


def test_reporting_end_to_end_balanced_task_interaction_and_empty_resume(tmp_path, monkeypatch):
    s = SimpleNamespace(OUTPUT=tmp_path/'out', REPORT=tmp_path/'report',
                        config=lambda: dict(bootstrap_draws=50))
    def done(folder):
        return (folder/'complete.json').exists()
    s.done = done
    monkeypatch.setattr(d, '_study', lambda: s)
    entries = []
    for family in ['D1cross', 'D2matchedrandom']:
        for draw in range(3):
            entries.append(dict(id=f'{family}{draw}', family=family, environment='v6',
                                variant='source_k10', draw=draw, valid=True, primary_valid=True))
    monkeypatch.setattr(d, 'prepare', lambda: dict(environments=entries))
    for draw in range(3):
        for seed in range(4):
            for family in ['D1cross', 'D2matchedrandom']:
                folder = s.REPORT/'D/neural'/f'{family}{draw}_seed{seed}'
                (folder/'native').mkdir(parents=True)
                (folder/'complete.json').touch(); (folder/'native/complete.json').touch()
                f = statistical_frame()
                f = f[f.family.eq(family) & f.draw.eq(draw) & f.seed.eq(seed)].copy()
                f['analysis_stratum'] = 'cross_category_induction'; f['dataset'] = 'test'
                g = f.copy(); g['analysis_stratum'] = 'within_category_similarity'; g['task'] = 'similarity'
                g['prediction'] = g.human
                f = pd.concat([f, g], ignore_index=True)
                f['environment'] = 'v6'; f['variant'] = 'source_k10'; f['mechanism'] = 'native'
                f['environment_id'] = f'{family}{draw}'
                f.to_csv(folder/'native/items.csv.gz', index=False)
    table = d.analyse()
    assert len(table) == 6 and table.replication_complete.all()
    interaction = pd.read_csv(s.REPORT/'D/task_interactions.csv')
    assert not interaction.empty and interaction.valid_bootstrap_draws.eq(50).all()
    assert pd.read_csv(s.REPORT/'D/coverage.csv').total_items.eq(8).all()
    assert set(d.CONTRAST_REPORT_COLUMNS) <= set(table)


def test_runtime_cost_uses_actual_native_width_and_feature_counts():
    small = d.fit_cost(228, 3758)
    large = d.fit_cost(228, 4872)
    assert large['trainable_parameters'] > small['trainable_parameters'] > 0
    assert small['frozen_parameters'] == 229*64
    assert small['checkpoint_milestones'] == [2, 400]
    assert large['estimated_retained_fit_bytes'] < 35000000


def test_default_training_scope_does_not_accept_relaxed_jobs(matrix):
    x, cats = matrix
    # Construction may be outcome-blind, but public fitting still rejects jobs
    # not authorized by a valid primary manifest.
    with pytest.raises(ValueError, match='primary'):
        d._verify_job(dict(id='fake', matrix='fake', family='D3within', sources={}))


def test_partial_undefined_bootstrap_denominator_is_recorded(monkeypatch):
    from semantic_retraining import foundations_completion_math
    def fake(*args, **kwargs):
        return dict(difference=.5, paired_items=8, ci_low=.4, ci_high=.6,
                    p_centered_bootstrap=.25), np.array([.4, .5, .6, np.nan])
    monkeypatch.setattr(foundations_completion_math, 'paired_difference', fake)
    f = statistical_frame()
    f.loc[f.item_id.eq('7') & f.family.eq('D1cross'), 'prediction'] = np.nan
    result, _ = d.paired_contrast(f, 'D1cross', 'D2matchedrandom', draws=4)
    assert result['valid_bootstrap_draws'] == 3
    assert result['maximum_available_a'] == 7 and result['maximum_available_b'] == 8


def test_analytic_context_preserves_original_trial_rows(tmp_path, monkeypatch):
    from semantic_retraining import unified_evaluation, hybrid_improvements_application
    from iscci_validation import behavior
    x = pd.DataFrame(np.ones((6, 1)), index=list('abcdef'))
    keys = ['Premise 1', 'Conclusion 1', 'Conclusion 2', 'Distractor 1', 'Distractor 2']
    trial = pd.DataFrame([dict(zip(keys, 'abcde'))] * 3)
    trial['Participant Group'] = ['Distractor 1', 'Distractor 2', 'Distractor 1']
    item = trial.iloc[:1][keys].copy(); item['human'] = .1; item['task'] = 'context'
    item['dataset'] = 'context'; item['item_id'] = 'i'; item['cluster_id'] = 'i'; item['paper_selected'] = True
    monkeypatch.setattr(unified_evaluation, '_tasks', lambda scope: dict(context=trial))
    monkeypatch.setattr(behavior, 'item_table', lambda *a: (item.copy(), keys))
    monkeypatch.setattr(d, 'exact_context_item', lambda *a: dict(model_effect=.2, prediction_status='defined',
        **{'c1-Distractor 1': .3, 'c2-Distractor 1': .5, 'c1-Distractor 2': .4, 'c2-Distractor 2': .6}))
    monkeypatch.setattr(hybrid_improvements_application, 'scorer_parity', lambda *a: pd.DataFrame(dict(passed=[True])))
    def done(folder):
        folder.mkdir(parents=True, exist_ok=True)
        return False
    monkeypatch.setattr(d, '_study', lambda: SimpleNamespace(done=done, finish=lambda *a, **k: None, budget=lambda: None))
    d.behavior_items(d.InferenceAdapter(d.Experience(x.values), 'actual'), x, ['a']*3+['b']*3,
        tmp_path, dict(environment='v6', family='D0', variant='source_k10', draw=-1, id='v6_D0'), -1, 'exact')
    out = pd.read_csv(tmp_path/'trials.csv.gz')
    assert len(out) == 3 and out['Participant Group'].tolist() == trial['Participant Group'].tolist()
    assert out.predicted_c1.tolist() == [.3, .4, .3]


def test_results_fragment_reports_actual_numbers_and_scientific_stops(tmp_path, monkeypatch):
    s = SimpleNamespace(REPORT=tmp_path)
    monkeypatch.setattr(d, '_study', lambda: s)
    (tmp_path/'D').mkdir()
    pd.DataFrame([dict(environment='v6', family='D1cross', variant='source_k10', draw=0,
        valid=False, primary_valid=False, bridge_drop=.031, net_displacement=102)]).to_csv(tmp_path/'D/validity.csv', index=False)
    d.write_results(dict(scientific_stops=[dict(environment='v6', draw=0, reasons=['target_gate'])], environments=[]),
        dict(status='scientific_stop', planned_fits=0, trained_fits=[], allow_training=False))
    text = (tmp_path/'D/RESULTS.md').read_text()
    assert '0.031' in text and '102' in text and 'target_gate' in text
    assert 'No evaluated primary task contrasts' in text
    assert 'not' in text.lower() and 'trained' in text.lower()
