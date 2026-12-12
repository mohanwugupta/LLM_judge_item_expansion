"""RED-first tests for the read-only A/E3 statistics sidecar."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from semantic_retraining import environment_interactions_sampling_statistics as stats


def inventory():
    return pd.DataFrame(dict(task='similarity', dataset='toy', item_id=[f'i{i}' for i in range(6)],
                             cluster_id=[f'c{i//2}' for i in range(6)], human=np.arange(6.), paper_selected=True))


def manifest(shuffled=False):
    jobs = []
    for draw in ([0, 1, 2] if shuffled else [-1]):
        policy = 'A2_specificity'+(f'_shuffled{draw}' if shuffled else '')
        for seed in range(4):
            jobs.append(dict(id=f'{policy}_seed{seed}', environment='v6', policy=policy,
                             draw=draw, seed=seed))
    return dict(jobs=jobs)


def diagnostics(job, missing=False):
    rows = []
    for distribution in ['own', 'common_uniform']:
        for mechanism, value in [('native', .2), ('uniform_native', .3), ('explicit', .1),
                                 ('uniform_explicit', .15), ('uniform_posterior_reweighted', .12)]:
            for episode in range(8):
                rows.append(dict(evaluation_distribution=distribution, mechanism=mechanism, episode=episode,
                                 excess_brier=value+episode*.001, excess_logloss=value,
                                 context_kl=value, own_prior_excess_brier=value, own_prior_excess_logloss=value,
                                 generating_feature=episode % 2, support_count=1))
    frame = pd.DataFrame(rows)
    if missing:
        frame.loc[(frame.mechanism == 'native') & (frame.episode == 0), 'excess_logloss'] = np.nan
    return frame


def test_pair_by_episode_and_distribution_not_row_position():
    frame = diagnostics({}).sample(frac=1, random_state=2)
    ids, values = stats.episode_difference(frame, 'native', 'uniform_native', 'excess_brier', 'own')
    np.testing.assert_equal(ids, np.arange(8))
    np.testing.assert_allclose(values, -.1)
    with pytest.raises(ValueError, match='Duplicate'):
        stats.episode_difference(pd.concat([frame, frame.iloc[:1]]), 'native', 'uniform_native', 'excess_brier', frame.iloc[0].evaluation_distribution)
    frame = frame[~((frame.mechanism == 'native') & (frame.episode == 0) & (frame.evaluation_distribution == 'own'))]
    with pytest.raises(ValueError, match='episode'):
        stats.episode_difference(frame, 'native', 'uniform_native', 'excess_brier', 'own')


def test_manifest_not_directory_name_defines_draw_seed_and_policy():
    record = manifest(True)
    groups = stats.sampling_groups(record)
    assert len(groups) == 1 and groups[0]['policy'] == 'A2_specificity_shuffled'
    assert groups[0]['draw_ids'] == [0, 1, 2]
    assert groups[0]['seed_ids'] == [0, 1, 2, 3]
    record['jobs'][0]['draw'] = -1
    with pytest.raises(ValueError, match='draw'):
        stats.sampling_groups(record)


@pytest.mark.parametrize('shuffled,expected', [(False, 1), (True, 3)])
def test_prior_and_seed_hierarchy_and_exact_paired_cancellation(shuffled, expected):
    record = manifest(shuffled)
    loaded = {j['id']: diagnostics(j) for j in record['jobs']}
    table = stats.computational_intervals(record, loaded, draws=37)
    row = table.query("a == 'native' and b == 'uniform_native' and metric == 'excess_brier' and evaluation_distribution == 'own'").iloc[0]
    assert row.difference == pytest.approx(-.1)
    assert row.ci_low == pytest.approx(-.1)
    assert row.matrix_draws == expected and row.model_seeds == 4
    assert row.independent_prior_draws == (3 if shuffled else 0)
    assert row.valid_bootstrap_draws == 37
    reordered = stats.computational_intervals(record, {k: v.sample(frac=1, random_state=8) for k, v in loaded.items()}, draws=37)
    pd.testing.assert_frame_equal(table, reordered)


def test_incomplete_seed_is_reported_without_three_seed_primary_inference():
    record = manifest()
    table = stats.computational_intervals(record, {j['id']: diagnostics(j) for j in record['jobs'][:-1]}, draws=11)
    assert table.status.eq('missing_job').all()
    assert table.p_centered_bootstrap.isna().all()
    assert table.expected_models.eq(4).all() and table.available_models.eq(3).all()
    assert table.family_tests.gt(0).all() and table.family_defined_tests.eq(0).all()


def test_nonfinite_observed_never_yields_nominal_p():
    record = manifest()
    loaded = {j['id']: diagnostics(j, missing=True) for j in record['jobs']}
    result = stats.computational_intervals(record, loaded, draws=17)
    bad = result.query("a == 'native' and metric == 'excess_logloss'")
    assert bad.difference.isna().all() and bad.p_centered_bootstrap.isna().all()
    assert bad.holm_p.isna().all()


def test_cross_seed_episode_inventory_and_generating_identity_must_match():
    record = manifest()
    loaded = {j['id']: diagnostics(j) for j in record['jobs']}
    loaded[record['jobs'][0]['id']]['episode'] += 10
    with pytest.raises(ValueError, match='episode'):
        stats.computational_intervals(record, loaded, draws=5)
    loaded = {j['id']: diagnostics(j) for j in record['jobs']}
    loaded[record['jobs'][0]['id']]['generating_feature'] += 1
    with pytest.raises(ValueError, match='identity'):
        stats.computational_intervals(record, loaded, draws=5)


def behavior_frame(shuffled=False):
    rows = []
    for family, offset, learned, manipulated in [
        ('A_v6_A2_specificity'+('_shuffled' if shuffled else '')+'_native', 5, True, True),
        ('A_v6_A0_uniform_native', 1, True, False),
        ('A_exact_v6_A2_specificity'+('_shuffled' if shuffled else ''), 2, False, True),
        ('A_exact_v6_A0_uniform', 0, False, False),
    ]:
        for draw in ([0, 1, 2] if shuffled and manipulated else [-1]):
            for seed in (range(4) if learned else [-1]):
                rows.append(inventory().assign(family=family, draw=draw, seed=seed,
                                               prediction=np.arange(6.)+offset+(seed*100 if learned else 0)))
    return pd.concat(rows, ignore_index=True)


@pytest.mark.parametrize('shuffled', [False, True])
def test_direct_prior_by_mechanism_interaction_uses_shared_bootstrap(shuffled):
    result = stats.prior_mechanism_interactions(behavior_frame(shuffled), manifest(shuffled), inventory(), draws=41)
    row = result[result.metric.eq('mean_prediction')].iloc[0]
    assert row.difference == pytest.approx(2)
    assert row.ci_low == pytest.approx(2) and row.ci_high == pytest.approx(2)
    assert row.shared_items == 6 and row.model_seeds == 4
    assert json.loads(row.environment_draw_ids) == ([0, 1, 2] if shuffled else [])


def test_behavior_shared_defined_coverage_undefined_stats_and_missing_original_outcome():
    frame = behavior_frame()
    frame.loc[frame.family.eq('A_exact_v6_A2_specificity') & frame.item_id.eq('i0'), 'prediction'] = np.nan
    extra = inventory().assign(dataset='not_available')
    result = stats.prior_mechanism_interactions(frame, manifest(), pd.concat([inventory(), extra]), draws=13)
    assert result[result.dataset.eq('toy')].shared_items.eq(5).all()
    assert result[result.dataset.eq('not_available')].status.eq('missing_cell').all()
    frame['prediction'] = 1.
    result = stats.prior_mechanism_interactions(frame, manifest(), inventory(), draws=13)
    assert result[result.metric.eq('pearson_r')].p_centered_bootstrap.isna().all()


def test_missing_paired_seed_never_passes_behavioral_primary():
    frame = behavior_frame().query('seed != 3')
    result = stats.prior_mechanism_interactions(frame, manifest(), inventory(), draws=7)
    assert result.status.eq('missing_paired_unit').all()
    assert result.p_centered_bootstrap.isna().all()


def test_original_human_metadata_is_canonical_across_csv_roundtrips():
    frame = behavior_frame()
    mask = frame.family.eq('A_exact_v6_A2_specificity')
    frame.loc[mask, 'human'] += 1e-15
    result = stats.prior_mechanism_interactions(frame, manifest(), inventory(), draws=7)
    assert result.difference.notna().all()
    frame.loc[mask, 'human'] += .01
    with pytest.raises(ValueError, match='human'):
        stats.prior_mechanism_interactions(frame, manifest(), inventory(), draws=7)


def test_no_models_or_fits_are_called_and_run_keeps_all_A_inputs_unchanged(tmp_path, monkeypatch):
    from iscci_validation import training
    from semantic_retraining import environment_interactions_sampling as sampling
    def forbidden(*args, **kwargs):
        pytest.fail('Statistics sidecar must not load, evaluate or train models')
    monkeypatch.setattr(training, 'load_trained_model', forbidden)
    monkeypatch.setattr(sampling, 'fit', forbidden)
    monkeypatch.setattr(sampling, 'evaluate', forbidden)
    output, report = tmp_path/'output', tmp_path/'report'
    monkeypatch.setattr(stats.study, 'OUTPUT', output)
    monkeypatch.setattr(stats.study, 'REPORT', report)
    monkeypatch.setattr(stats.study, 'budget', lambda: {})
    monkeypatch.setattr(stats, 'outcome_inventory', inventory)
    (output/'A').mkdir(parents=True)
    path = output/'A/manifest.json'
    path.write_text(json.dumps(manifest()))
    before = path.read_bytes()
    result = stats.run()
    assert path.read_bytes() == before
    assert not (output/'A/statistics').exists()
    assert not (output/'A/evaluation').exists()
    assert result['status'] == 'awaiting_sampling_outputs'
    assert (report/'A/paired_computational_intervals.csv').exists()
    assert (report/'A/prior_mechanism_interactions.csv').exists()
    assert any(p.endswith('environment_interactions_controls.py') for p in result['sources'])
    assert any(p.endswith('environment_interactions_mechanisms.py') for p in result['sources'])


def test_E3_summary_waits_for_all24_and_does_not_call_training(tmp_path, monkeypatch):
    monkeypatch.setattr(stats.study, 'REPORT', tmp_path/'report')
    monkeypatch.setattr(stats, 'readout_jobs', lambda: [dict(id=str(i), directory=str(tmp_path/str(i))) for i in range(24)])
    result = stats.independent_query_summary()
    assert result['status'] == 'awaiting_all_24_readouts'
    assert result['completed_jobs'] == 0
    assert not (tmp_path/'report/E/independent_query_computational.csv').exists()


def test_E3_aggregation_uses_four_seeds_and_flags_unconverged_controls():
    record = manifest()
    jobs = [dict(j, environment='v6', membership='explicit', directory='/unused') for j in record['jobs']]
    frames = {}
    for job in jobs:
        f = diagnostics(job).query("evaluation_distribution == 'own'").copy()
        f['mechanism'] = f.mechanism.replace({'native': 'E3_explicit', 'uniform_native': 'Q0_native',
                                             'explicit': 'Q1_explicit', 'uniform_explicit': 'Q3_explicit'})
        frames[job['id']] = f
    table = stats.independent_computational_intervals(jobs, frames, {j['id']: False for j in jobs}, draws=19)
    assert table.model_seeds.eq(4).all()
    assert not table.analytical_superiority_interpretable.any()
    assert table.valid_bootstrap_draws.eq(19).all()


def test_E3_behavior_is_paired_with_old_reference_on_shared_items():
    frames = []
    for family, offset in [('v6_ISC64_E3_explicit', 2), ('v6_ISC64_Q0_native', 1),
                           ('v6_ISC64_Q1_explicit', 0), ('v6_ISC64_Q3_explicit', 0)]:
        for seed in range(4):
            frames.append(inventory().assign(family=family, seed=seed, draw=-1, prediction=np.arange(6.)+offset+100*seed))
    jobs = [dict(id=f's{s}', environment='v6', membership='explicit', seed=s) for s in range(4)]
    table = stats.independent_behavior_intervals(pd.concat(frames), jobs, inventory(), {j['id']: True for j in jobs}, draws=23)
    row = table.query("b == 'Q0_native' and metric == 'mean_prediction'").iloc[0]
    assert row.difference == pytest.approx(1) and row.ci_low == pytest.approx(1)
    assert row.model_seeds == 4 and row.shared_coverage == 1


def test_diagnostic_episode_ids_and_labels_must_match_saved_trace(tmp_path):
    path = tmp_path/'trace.npz'
    np.savez_compressed(path, support=np.tile([0, 6], (8, 1)), generating=np.arange(8) % 2,
                        truth=np.zeros((8, 6)))
    frame = diagnostics({})
    stats._trace_identity(path, frame=frame, distribution='own')
    frame.loc[frame.episode.eq(0), 'generating_feature'] = 9
    with pytest.raises(ValueError, match='generating'):
        stats._trace_identity(path, frame=frame, distribution='own')
    frame = diagnostics({})
    frame['episode'] += 10
    with pytest.raises(ValueError, match='episode'):
        stats._trace_identity(path, frame=frame, distribution='own')


def _complete(folder):
    folder = Path(folder)
    stats.io.atomic_json(folder/'complete.json', dict(files={str(p): stats.io.sha(p) for p in folder.iterdir()
                                                            if p.is_file() and p.name != 'complete.json'}))


def test_final_E3_all24_integration_aggregates_without_changing_inputs(tmp_path, monkeypatch):
    from semantic_retraining import hybrid_improvements_study as historical
    monkeypatch.setattr(stats.study, 'OUTPUT', tmp_path/'output')
    monkeypatch.setattr(stats.study, 'REPORT', tmp_path/'report')
    monkeypatch.setattr(stats.study, 'budget', lambda: {})
    monkeypatch.setattr(stats.study, 'config', lambda: dict(bootstrap_draws=7))
    monkeypatch.setattr(stats, 'outcome_inventory', inventory)
    monkeypatch.setattr(historical, 'OUTPUT', tmp_path/'historical')
    jobs, old = [], []
    for environment in ['human_unified', 'v6']:
        for membership in ['explicit', 'known', 'oof']:
            for seed in range(4):
                ident = f'{environment}_{membership}_{seed}'
                folder = tmp_path/'output/E/readouts'/ident
                folder.mkdir(parents=True)
                jobs.append(dict(id=ident, environment=environment, membership=membership, seed=seed, directory=str(folder)))
                rows = []
                for mechanism, value in [('E3_'+membership, .1)]+[(b, .2) for b in stats._baselines(membership)]:
                    for episode in range(8):
                        rows.append(dict(mechanism=mechanism, episode=episode, excess_brier=value, excess_logloss=value, support_count=1))
                pd.DataFrame(rows).to_csv(folder/'query_diagnostics.csv', index=False)
                np.savez_compressed(folder/'query_predictions.npz', support=np.tile([0, 6], (8, 1)))
                (folder/'fit_information.json').write_text(json.dumps(dict(converged=True)))
                (folder/'sources.json').write_text('{}')
                behavior = folder/'behavior'
                behavior.mkdir()
                inventory().assign(family=environment+'_ISC64_E3_'+membership, seed=seed, draw=-1,
                                   prediction=np.arange(6.)+2).to_csv(behavior/'items.csv.gz', index=False)
                _complete(behavior)
                _complete(folder)
        for baseline in ['Q0_native', 'Q1_explicit', 'Q3_explicit', 'Q2_known', 'Q2_oof', 'Q4_known', 'Q4_oof']:
            for seed in range(4):
                old.append(inventory().assign(family=environment+'_ISC64_'+baseline, seed=seed, draw=-1,
                                              prediction=np.arange(6.)+1))
    (tmp_path/'historical/statistics').mkdir(parents=True)
    oldpath = tmp_path/'historical/statistics/all_items.csv.gz'
    pd.concat(old, ignore_index=True).to_csv(oldpath, index=False)
    monkeypatch.setattr(stats, 'readout_jobs', lambda: jobs)
    with pytest.raises(ValueError, match='reference statistics incomplete'):
        stats.independent_query_summary()
    _complete(oldpath.parent)
    source_paths = list((tmp_path/'output').rglob('*'))+[oldpath]
    before = {p: stats.io.sha(p) for p in source_paths if p.is_file()}
    result = stats.independent_query_summary()
    assert result['status'] == 'complete'
    assert result['computational_rows'] == 36
    assert result['behavioral_rows'] == 54
    assert all(stats.io.sha(p) == digest for p, digest in before.items())
    table = pd.read_csv(tmp_path/'report/E/independent_query_behavior.csv')
    assert table.model_seeds.eq(4).all() and table.shared_items.eq(6).all()
