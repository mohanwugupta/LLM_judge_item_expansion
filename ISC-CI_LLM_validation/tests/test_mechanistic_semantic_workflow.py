from pathlib import Path
import pandas as pd


def test_initial_semantic_inventory_is_targeted_and_reuses_native_models(tmp_path):
    from semantic_retraining.mechanistic_semantic import planned_jobs
    from semantic_retraining.mechanistic_study import config
    environments = [dict(id=e, checkpoints=[str(tmp_path/f'{e}_{s}.pt') for s in range(4)],
                         partitions=[dict(id=f'stratified_draw{d}', family='stratified', draw=d) for d in [0, 1]])
                    for e in ['human_unified', 'v6']]
    jobs = planned_jobs(environments, config(), tmp_path)
    new = [j for j in jobs if not j['reuse']]
    assert len(new) == 120 and len([j for j in jobs if j['reuse']]) == 24
    assert {j['partition'] for j in new} == {'full', 'stratified_draw0', 'stratified_draw1'}
    assert all(j['epochs'] == 40 and j['width'] == 64 for j in new)
    assert len({j['id'] for j in jobs}) == len(jobs)


def test_integrated_selection_is_nonhuman_paired_and_limited_to_two():
    from semantic_retraining.mechanistic_semantic import select_interventions
    rows = [dict(environment=e, condition=r, difference=d, ci_low=d-.002, ci_high=d+.002,
                 model_seeds=4, feature_draws=2, adequate_fraction=1., human_r=h)
            for e in ['human_unified', 'v6'] for r, d, h in [('R1', -.03, -.8), ('R2', -.02, -.5), ('R3', -.015, .9)]]
    table = pd.DataFrame(rows)
    result = select_interventions(table)
    assert result == ['R1', 'R2']
    table['human_r'] = 1-table.human_r
    assert select_interventions(table) == result
    table.loc[table.condition.eq('R1'), 'adequate_fraction'] = .5
    assert select_interventions(table) == ['R2', 'R3']


def test_pending_contrasts_remain_distinct_from_completed_fits():
    from semantic_retraining.mechanistic_semantic import reconcile_previous_coverage
    frame = pd.DataFrame([dict(outcome='computational', reason='One task/dataset per matched interaction required'),
                          dict(outcome='behavioral', reason='Fewer than three shared-defined items')])
    result = reconcile_previous_coverage(frame)
    assert result.status.tolist() == ['deferred', 'unavailable']
    assert not result.repaired.any()


def test_statistical_controls_are_information_matched_and_not_retrained(tmp_path):
    from semantic_retraining.mechanistic_semantic import planned_jobs, probe_jobs
    from semantic_retraining.mechanistic_study import config
    e = dict(id='human_unified', checkpoints=[str(tmp_path/f'{s}.pt') for s in range(4)],
             partitions=[dict(id=f'stratified_draw{d}', family='stratified', draw=d) for d in [0, 1]])
    record = dict(environments=[e], jobs=planned_jobs([e], config(), tmp_path))
    probes = probe_jobs(record)
    controls = [j for j in probes if j['condition'].startswith(('R5_', 'R6_', 'R7_'))]
    assert controls and all(j['new_native_fits'] == 0 for j in controls)
    assert {j['information_control'] for j in controls} == {'PCA64_matched', 'SVD64', 'RP64_matched'}
    assert all(j['seed'] == -1 for j in controls if j['condition'].startswith(('R5_', 'R6_')))


def test_capacity_sensitivity_requires_a_converged_residual_deficit():
    from semantic_retraining.mechanistic_semantic import capacity_gate
    f = pd.DataFrame([dict(environment=e, condition='R6_SVD64', decoder='nonlinear', mode='oof',
                           scope='heldout', metric='balanced_brier', difference=-.03, ci_high=-.01,
                           adequate_fraction=.99, model_seeds=4, feature_draws=2)
                      for e in ['human_unified', 'v6']])
    assert capacity_gate(f)
    f['adequate_fraction'] = .5
    assert not capacity_gate(f)


def test_representation_geometry_uses_object_relations_not_hidden_axis_alignment():
    import numpy as np
    from semantic_retraining.mechanistic_semantic import representation_metrics
    x = np.eye(5); h = np.arange(20, dtype=float).reshape(5, 4)+1
    a = representation_metrics(h, x, ['a', 'a', 'b', 'b', 'b'])
    b = representation_metrics(h[:, ::-1], x, ['a', 'a', 'b', 'b', 'b'])
    assert a['mean_norm'] == b['mean_norm']
    assert a['effective_dimension'] == b['effective_dimension']
    assert np.isnan(a['raw_geometry_spearman'])
    assert a['within_category_pairs'] == 4 and a['cross_category_pairs'] == 6


def test_conditional_followup_is_one_strongest_intervention_not_a_full_sweep(tmp_path):
    from semantic_retraining.mechanistic_semantic import conditional_primary_jobs
    environments = [dict(id=e, checkpoints=['x']*4,
        partitions=[dict(id=f'{f}_draw{d}', family=f, draw=d)
                    for f in ['coherent', 'matched_random', 'stratified'] for d in [0, 1]])
        for e in ['human_unified', 'v6']]
    jobs = conditional_primary_jobs(['R1_semantic_only', 'R2_task_balanced'], environments, tmp_path)
    assert sum(not j['reuse'] for j in jobs) == 32
    assert {j['condition'] for j in jobs} == {'R0', 'R1_semantic_only'}
    assert all(j['scope'] == 'heldout' for j in jobs)
    assert not conditional_primary_jobs([], environments, tmp_path)
