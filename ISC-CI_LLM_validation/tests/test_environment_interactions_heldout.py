"""Workstream B: offline scientific and orchestration regression tests."""
import contextlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semantic_retraining import environment_interactions_heldout as b


def fixture_matrix(n=60, f=40):
    rng = np.random.default_rng(41)
    values = rng.random((n, f)) < np.linspace(.12, .75, f)
    matrix = pd.DataFrame(values.astype(np.int8), columns=[f'f{i}' for i in range(f)],
                          index=[f'o{i}' for i in range(n)])
    tasks = {c: i // 10 for i, c in enumerate(matrix.columns)}
    aux = pd.DataFrame(dict(object_id=matrix.index, size_label=np.arange(n) % 2,
                            category_label=np.arange(n) % 3))
    return matrix, tasks, aux


def fake_study(tmp_path):
    calls = []
    @contextlib.contextmanager
    def lock():
        calls.append('lock_enter')
        yield
        calls.append('lock_exit')
    root = tmp_path / 'validation'
    return SimpleNamespace(ROOT=root, OUTPUT=tmp_path / 'output', REPORT=tmp_path / 'report',
                           DOC=tmp_path / 'doc', budget=lambda: calls.append('budget'),
                           training_lock=lock, done=b.study.done, finish=b.study.finish), calls


def test_leakage_excludes_exact_near_complement_and_not_zero_agreement():
    target = np.r_[np.ones(20), np.zeros(80)]
    near = target.copy(); near[20] = 1
    rare = np.r_[np.zeros(99), 1]
    values = np.column_stack([target, target, near, 1-target, rare])
    audit = b.leakage_audit(values, [0], ['target', 'copy', 'near', 'inverse', 'rare'])
    assert audit['excluded'] == [0, 1, 2, 3]
    assert audit['keep'] == [4]
    assert {r['reason'] for r in audit['links']} >= {'heldout', 'exact', 'near', 'complement'}
    assert audit['residual'][0]['max_jaccard'] < .9


def test_exclusion_masks_auxiliary_duplicates_and_rebuilds_pairs():
    matrix, tasks, aux = fixture_matrix()
    matrix['f0'] = (aux.size_label == 0).astype(np.int8).values
    matrix['f1'] = matrix.f0
    dataset, audit = b.excluded_dataset(matrix, tasks, aux, ['f0'])
    assert 'f0' not in dataset.feature_ids and 'f1' not in dataset.feature_ids
    assert set(audit['auxiliary_masked']) >= {'AUX:size:0', 'AUX:size:1'}
    for name in audit['auxiliary_masked']:
        assert not dataset.values[:, dataset.feature_ids.index(name)].any()
    assert dataset.values.shape[1] == len(audit['semantic_retained']) + 5 + len(matrix)
    assert set(dataset.pairs[:, 1]) <= set(range(36))
    with pytest.raises(ValueError, match='Unknown'):
        b.excluded_dataset(matrix, tasks, aux, ['not-a-feature'])


def test_retained_data_do_not_depend_on_excluded_columns_after_plan():
    matrix, tasks, aux = fixture_matrix()
    dataset, audit = b.excluded_dataset(matrix, tasks, aux, ['f0'])
    assert np.array_equal(dataset.values[:, :len(audit['semantic_retained'])],
                          matrix[audit['semantic_retained']].values)
    assert not set(audit['semantic_excluded']) & set(dataset.feature_ids)


def test_partitions_independent_deterministic_and_prevalence_matched():
    matrix, tasks, _ = fixture_matrix()
    categories = np.arange(len(matrix)) % 4
    first = b.feature_partitions(matrix, tasks, categories, draws=(0, 1), size=4)
    assert first == b.feature_partitions(matrix, tasks, categories, draws=(0, 1), size=4)
    assert len(first) == 8
    for draw in (0, 1):
        lookup = {r['family']: r for r in first if r['draw'] == draw}
        assert set(lookup) == {'stratified', 'coherent', 'cross_category', 'matched_random'}
        assert not set(lookup['coherent']['features']) & set(lookup['matched_random']['features'])
        assert lookup['coherent']['prevalence_bins'] == lookup['matched_random']['prevalence_bins']
    assert first[0]['features'] != first[4]['features']


def test_nested_splits_are_object_disjoint_and_validate_every_index():
    plan = b.nested_splits([f'object{i}' for i in range(30)], outer=5, inner=3)
    tests = []
    for fold in plan['folds']:
        train, test = set(fold['train']), set(fold['test'])
        assert not train & test
        tests.extend(test)
        for inner in fold['inner']:
            assert not set(inner['train']) & set(inner['test'])
            assert set(inner['train']) | set(inner['test']) == train
            assert not set(inner['train']) & test
    assert sorted(tests) == list(range(30))
    invalid = b.nested_splits(list(range(30)))
    invalid['folds'][0]['inner'][0]['train'].append(invalid['folds'][0]['test'][0])
    with pytest.raises(ValueError, match='split'):
        b.nested_decode(np.ones((30, 2)), np.zeros((30, 1)), invalid, 'linear')
    with pytest.raises(ValueError, match='unique'):
        b.nested_splits(['same'] * 30)


@pytest.mark.parametrize('family', ['linear', 'logistic', 'nonlinear'])
def test_common_nested_decoders_and_constant_targets(family):
    rng = np.random.default_rng(2)
    x = rng.normal(size=(30, 4))
    y = np.column_stack([x[:, 0] > 0, np.zeros(30), np.ones(30)]).astype(float)
    plan = b.nested_splits(list(range(30)), outer=3, inner=2)
    result = b.nested_decode(x, y, plan, family, penalties=(.1, 1.), nonlinear_epochs=12)
    assert result['oof'].shape == y.shape
    assert np.isfinite(result['oof']).all()
    assert ((result['oof'] >= 0) & (result['oof'] <= 1)).all()
    np.testing.assert_allclose(result['oof'][:, 1:], y[:, 1:])
    assert len(result['fits']) > 0
    assert all(fit['family'] == family for fit in result['fits'])
    assert result['known'].shape == y.shape


def test_outer_predictions_invariant_to_outer_test_labels_and_other_mechanisms():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(30, 4)); y = (rng.random((30, 2)) < .4).astype(float)
    plan = b.nested_splits(list(range(30)), outer=3, inner=2)
    a = b.nested_decode(x, y, plan, 'logistic', penalties=(.1, 1.))
    test = plan['folds'][0]['test']; changed = y.copy(); changed[test] = 1 - changed[test]
    z = b.nested_decode(x, changed, plan, 'logistic', penalties=(.1, 1.))
    np.testing.assert_array_equal(a['oof'][test], z['oof'][test])
    expected = x[plan['folds'][0]['train']].mean(0)
    np.testing.assert_allclose(a['outer_scaler_mean'][0], expected)


def test_balanced_prevalence_metrics_and_calibration_include_one_predictions():
    y = np.array([[1, 0], [0, 0], [0, 0], [0, 0]], float)
    baseline = np.full_like(y, .1)
    frame, bins = b.reconstruction_metrics(y, np.zeros_like(y), baseline, ['rare', 'constant'])
    assert frame.loc[0, 'balanced_accuracy'] == .5
    assert frame.loc[0, 'balanced_brier'] == .5
    assert np.isnan(frame.loc[1, 'balanced_accuracy'])
    assert np.isnan(frame.loc[1, 'prevalence_normalized_brier'])
    assert np.isfinite(frame.loc[0, 'brier_skill'])
    _, perfect_bins = b.reconstruction_metrics(y, y, baseline, ['rare', 'constant'])
    assert perfect_bins['n'].sum() == y.size


def test_information_matched_compressions_use_identical_permitted_targets():
    matrix, tasks, aux = fixture_matrix()
    dataset, audit = b.excluded_dataset(matrix, tasks, aux, ['f0'])
    reps, provenance = b.compression_controls(dataset, audit, seed=0)
    assert set(reps) == {'PCA64', 'SVD64', 'RP64', 'PCA64_matched', 'RP64_matched'}
    assert all(x.shape == (60, 64) and np.isfinite(x).all() for x in reps.values())
    assert provenance['SVD64'] == provenance['PCA64_matched'] == provenance['RP64_matched']
    from semantic_retraining.foundations_math import gram_embedding, target_gram
    expected = gram_embedding(target_gram(dataset.values, dataset.feature_tasks, dataset.pairs))
    np.testing.assert_allclose(reps['SVD64'] @ reps['SVD64'].T, expected @ expected.T, atol=1e-5)


def test_query_application_exact_reconstructed_separated_and_support_masked():
    x = np.array([[1, 0], [1, 1], [0, 1], [0, 1]], float)
    result = b.query_application(x, x, [[0], [1]], [2, 3])
    np.testing.assert_allclose(result['exact'], result['reconstructed'])
    assert result['exact'][0, 0] == 0
    assert result['defined'].all()
    undefined = b.query_application(x, x, [[0, 2]], [1, 3])
    assert not undefined['defined'].any()
    assert np.isnan(undefined['exact']).all()


def test_geometry_diagnostics_detect_rank_and_preserve_checkpoint_inventory(tmp_path):
    x = np.outer(np.arange(10), [1, 2, 3])
    diagnostics = b.geometry(x)
    assert diagnostics['effective_dimension'] == pytest.approx(1.)
    base = tmp_path / 'seed_0'
    for epoch in (5, 20, 40, 70):
        folder = base / f'epoch_{epoch:03d}'; folder.mkdir(parents=True)
        (folder / 'model.pt').touch()
    inventory = b.checkpoint_inventory(base / 'epoch_040/model.pt')
    assert [r['epoch'] for r in inventory] == [5, 20, 40]


def test_training_is_external_locked_budgeted_and_resumable(tmp_path, monkeypatch):
    study, calls = fake_study(tmp_path)
    monkeypatch.setattr(b, 'study', study)
    matrix, tasks, aux = fixture_matrix()
    dataset, audit = b.excluded_dataset(matrix, tasks, aux, ['f0'])
    folder = study.OUTPUT / 'B' / 'fits' / 'job'
    job = dict(id='job', kind='ISC40', directory=str(folder), seed=0)
    monkeypatch.setattr(b, '_job_dataset', lambda j: (dataset, audit))
    from semantic_retraining import nova_training
    def fit(data, seed, epochs, directory, milestones):
        assert calls[-1] == 'budget'
        assert 'lock_enter' in calls and 'lock_exit' not in calls
        assert epochs == 40 and seed == 0 and milestones == (5, 10, 20, 30, 40)
        calls.append('fit')
        return None, pd.DataFrame(dict(epoch=[0, 40], true_bce=[.7, .01]))
    monkeypatch.setattr(nova_training, 'fit_semantic', fit)
    b.fit_job(job)
    assert calls.index('lock_enter') < calls.index('fit') < calls.index('lock_exit')
    count = calls.count('fit'); b.fit_job(job)
    assert calls.count('fit') == count


def test_cost_estimate_is_explicit_and_missing_profiles_not_free():
    record = b.cost_estimate(64, objects=350, outputs=3000, patterns=7000)
    assert record['new_isc40_fits'] == 64
    assert record['estimated_peak_bytes'] > 0
    assert record['estimated_disk_bytes'] > 0
    assert record['estimated_cpu_hours'] is None
    assert record['requires_measured_profile_before_full_fit']


def test_prepare_and_jobs_do_not_call_trainer_and_freeze_before_outcomes(tmp_path, monkeypatch):
    study, _ = fake_study(tmp_path)
    monkeypatch.setattr(b, 'study', study)
    matrix, tasks, aux = fixture_matrix()
    def sources():
        return [dict(id=env, matrix=matrix, assignments=tasks, auxiliary=aux,
                     categories=np.arange(len(matrix)) % 4, common_indices=list(range(30)),
                     source_paths=[], checkpoints=[], references=[])
                for env in ['human_unified', 'v6']]
    monkeypatch.setattr(b, '_source_environments', sources)
    from semantic_retraining import nova_training
    monkeypatch.setattr(nova_training, 'fit_semantic', lambda *a, **k: pytest.fail('prepare trained'))
    record = b.prepare()
    assert record['new_isc40_fits'] == 64
    entries = b.jobs()
    assert len({j['id'] for j in entries}) == len(entries)
    assert sum(j['kind'] == 'ISC40' for j in entries) == 64
    assert (study.OUTPUT / 'B/manifest.json').exists()
    assert not list((study.OUTPUT / 'B').rglob('model.pt'))
    assert b.prepare() == record


def test_complete_execution_contract_is_implemented():
    for name in ['frozen_diagnostics', 'trajectory', 'heldout_diagnostics', 'collate', '_training_cost_gate']:
        assert callable(getattr(b, name, None)), name


def test_diagnostic_bundle_resumes_and_writes_figure_contracts(tmp_path, monkeypatch):
    study, _ = fake_study(tmp_path); monkeypatch.setattr(b, 'study', study)
    matrix, tasks, _ = fixture_matrix(n=30)
    source = tmp_path/'inputs'; source.mkdir()
    matrix.to_csv(source/'semantic.csv')
    b._json(source/'categories.json', dict(categories=(np.arange(30) % 4).tolist(), common_indices=list(range(30))))
    b._json(source/'splits.json', b.nested_splits(matrix.index.tolist(), outer=3, inner=2))
    e = dict(id='toy', directory=str(source), common_indices=list(range(30)), task_label_status='fixture')
    pd.DataFrame(dict(feature_id=list(tasks), task_id=list(tasks.values()))).to_csv(source/'labels.csv', index=False)
    job = dict(id='toy_job', kind='frozen_diagnostics', seed=0, environment='toy', directory=str(tmp_path/'job'))
    rng = np.random.default_rng(3); reps = {'ISC64': rng.normal(size=(30, 64))}
    # Integration tests exercise actual fits with a short decoder budget only.
    native_decode = b.nested_decode
    monkeypatch.setattr(b, 'nested_decode', lambda *a, **k: native_decode(*a, **k, nonlinear_epochs=3, penalties=(1.,)))
    b._diagnostic_bundle(job, e, reps, ['f0', 'f1'], scope='frozen', partition='diagnostic', draw=-1)
    assert study.done(Path(job['directory']))
    for name in ['reconstruction.csv', 'calibration.csv', 'query_diagnostics.csv']:
        assert (Path(job['directory'])/name).exists()
    before = (Path(job['directory'])/'reconstruction.csv').read_bytes()
    b._diagnostic_bundle(job, e, reps, ['f0', 'f1'], scope='frozen', partition='diagnostic', draw=-1)
    assert (Path(job['directory'])/'reconstruction.csv').read_bytes() == before
    frame = pd.read_csv(Path(job['directory'])/'reconstruction.csv')
    assert set(frame.decoder) == set(b.DECODERS) | {'prevalence'}
    assert set(frame['mode']) == {'oof', 'known'}


def test_native_profile_is_locked_and_prefix_retained(tmp_path, monkeypatch):
    study, calls = fake_study(tmp_path)
    study.config = lambda: dict(resource_limits=dict(rss_bytes=6_000_000_000, disk_bytes=25_000_000_000, cpu_hours=48))
    # Accounting returns the parent record in production.
    study.budget = lambda: dict(cpu_seconds=0., disk_bytes=0)
    monkeypatch.setattr(b, 'study', study)
    matrix, tasks, aux = fixture_matrix(); dataset, audit = b.excluded_dataset(matrix, tasks, aux, ['f0'])
    monkeypatch.setattr(b, '_job_dataset', lambda j: (dataset, audit))
    folder = tmp_path/'fit'; job = dict(id='one', kind='ISC40', seed=0, environment='toy', directory=str(folder))
    from semantic_retraining import nova_training
    def fit(data, seed, epochs, directory, milestones):
        assert epochs == 1 and milestones == (1,)
        assert calls[-1] == 'lock_enter'
        checkpoint = Path(directory)/'epoch_001'; checkpoint.mkdir(parents=True)
        (checkpoint/'resume.pt').touch(); calls.append('pilot')
        return None, pd.DataFrame(dict(epoch=[0, 1], true_bce=[.7, .1]))
    monkeypatch.setattr(nova_training, 'fit_semantic', fit)
    record = dict(new_isc40_fits=1, environments=[])
    b._training_cost_gate(job, record)
    assert (folder/'epoch_001/resume.pt').exists()
    assert (folder/'resource_profile.json').exists()
    assert calls == ['lock_enter', 'pilot', 'lock_exit']


def test_exact_query_helper_matches_native_without_replacement_posterior():
    from semantic_retraining.hybrid_improvements_readouts import exact_probabilities
    x = np.array([[1, 1], [1, 1], [1, 0], [0, 1], [0, 1]], float)
    supports = [[0, 1], [1]]
    result = b.query_application(x, x, supports, list(range(5)))
    padded = np.array([[0, 1], [1, 5]])
    expected = exact_probabilities(x, padded)
    np.testing.assert_allclose(result['posterior'], expected)


def test_full_run_paths_complete_every_job_without_real_native_training(tmp_path, monkeypatch):
    import torch
    study, calls = fake_study(tmp_path)
    study.verify = lambda: calls.append('verified')
    study.config = lambda: dict(readout_test_episodes=8, bootstrap_draws=20)
    monkeypatch.setattr(b, 'study', study)
    matrix, tasks, aux = fixture_matrix()
    original = tmp_path/'historical'
    state = {'item_input_to_hub_weights.weight': torch.randn(64, len(matrix))}
    for epoch in [5, 40]:
        folder = original/f'epoch_{epoch:03d}'; folder.mkdir(parents=True)
        torch.save(state, folder/'model.pt')
    pd.DataFrame(dict(epoch=[5, 40], true_bce=[.1, .01])).to_csv(original/'learning_curves.csv', index=False)
    monkeypatch.setattr(b, '_source_environments', lambda: [dict(id='toy', matrix=matrix, assignments=tasks,
        auxiliary=aux, categories=np.arange(len(matrix)) % 4, common_indices=list(range(30)),
        source_paths=[], checkpoints=[str(original/'epoch_040/model.pt')], references=[])])
    record = b.prepare(); all_jobs = b.jobs(record)
    picked = [j for j in all_jobs if j['seed'] == 0 and (
        j['kind'] in ['frozen_diagnostics', 'trajectory'] or j.get('partition') == 'stratified_draw0')]
    monkeypatch.setattr(b, 'jobs', lambda record=None: picked)
    native_decode = b.nested_decode
    monkeypatch.setattr(b, 'nested_decode', lambda *a, **k: native_decode(*a, **k, nonlinear_epochs=2, penalties=(1.,)))
    monkeypatch.setattr(b, '_training_cost_gate', lambda *a: calls.append('cost_gate'))
    from semantic_retraining import nova_training
    def fit(data, seed, epochs, directory, milestones):
        assert 'lock_enter' in calls
        folder = Path(directory)/'epoch_040'; folder.mkdir(parents=True)
        torch.save(state, folder/'model.pt')
        return None, pd.DataFrame(dict(epoch=[0, 40], true_bce=[.7, .1]))
    monkeypatch.setattr(nova_training, 'fit_semantic', fit)
    b.run(allow_training=True)
    assert calls[0] == 'verified'
    assert all(study.done(j['directory']) for j in picked)
    assert (study.REPORT/'B/RESULTS.md').exists()
    results = pd.read_csv(study.REPORT/'B/reconstruction.csv')
    assert set(results.scope) == {'frozen', 'trajectory', 'heldout'}
    assert b._read(study.OUTPUT/'B/progress.json')['pending'] == []
    assert (study.REPORT/'B/stratified_reconstruction.csv').exists()
    assert (study.REPORT/'B/decoder_convergence.csv').exists()


def test_stratified_reconstruction_metadata_bins_counts_and_missing_metrics():
    rows = []
    for seed in (0, 1):
        for draw in (0, 1):
            for feature, prevalence, score in [('rare', .04, .2), ('common', .35, .4)]:
                rows.append(dict(scope='heldout', environment='v6', partition=f'coherent_draw{draw}',
                    draw=draw, seed=seed, representation='ISC64', decoder='linear', mode='oof',
                    feature=feature, prevalence=prevalence, task_id=7,
                    semantic_task_category='Taxonomic Category', task_label_status='reconstructed_33class',
                    taxonomic_task=True, cross_category=True, feature_redundancy=.9,
                    context_information_bits=4., downstream_relevance=.15,
                    balanced_brier=score, brier_skill=np.nan if feature == 'rare' else -.5))
    result = b.stratified_reconstruction(pd.DataFrame(rows))
    assert set(result.stratum) >= {'prevalence', 'semantic_task_category', 'semantic_task_id',
        'taxonomic_vs_cross_category', 'redundancy', 'context_information', 'downstream_relevance'}
    group = result[result.stratum.eq('semantic_task_category')].iloc[0]
    assert group.mean_balanced_brier == pytest.approx(.3)
    assert group.mean_brier_skill == -.5
    assert (group.feature_count, group.seed_count, group.draw_count, group.feature_draw_count) == (2, 2, 2, 4)
    assert group.score_rows == 8 and group.defined_skill_rows == 4
    assert group.partition_family == 'coherent'
    rare = result[result.stratum.eq('prevalence') & result.stratum_bin.eq('[0,0.05)')].iloc[0]
    assert np.isnan(rare.mean_brier_skill) and rare.feature_count == 1
    assert 'taxonomic_cross_category' in set(result.stratum_bin)
    assert '[0.9,1]' in set(result.loc[result.stratum.eq('redundancy'), 'stratum_bin'])


def test_stratified_reconstruction_does_not_choose_bins_from_performance():
    frame = pd.DataFrame([dict(scope='frozen', environment='human_unified', partition='diagnostic',
        draw=-1, seed=0, representation='ISC64', decoder='nonlinear', mode='oof', feature='f',
        prevalence=.15, task_id=3, semantic_task_category='original_numeric_unnamed',
        taxonomic_task=None, cross_category=False, feature_redundancy=np.nan,
        context_information_bits=2., downstream_relevance=.225, balanced_brier=.2, brier_skill=.1)])
    first = b.stratified_reconstruction(frame)
    frame['balanced_brier'] = 100.; frame['brier_skill'] = -99.
    second = b.stratified_reconstruction(frame)
    pd.testing.assert_frame_equal(first[['stratum', 'stratum_bin']], second[['stratum', 'stratum_bin']])
    assert 'unknown_task_within_category' in set(first.stratum_bin)
    assert 'missing' in set(first[first.stratum.eq('redundancy')].stratum_bin)
    assert (first.draw_count == 0).all()  # -1 is not an environmental replication.
    empty = b.stratified_reconstruction(pd.DataFrame())
    assert empty.empty and 'mean_balanced_brier' in empty


def test_decoder_convergence_keeps_warnings_and_does_not_certify_fixed_mlp():
    records = [dict(environment='v6', partition='coherent_draw0', draw=0, seed=0,
        representation='ISC64', decoder='nonlinear', fits=[dict(family='nonlinear', role='outer',
            outer=0, penalty=1., parameters=1170, train_objects=20, target_features=2,
            constant_features=0, iterations=[200], warnings=['Maximum iterations (200) reached'])]),
        dict(environment='v6', partition='coherent_draw0', draw=0, seed=0,
            representation='PCA64_matched', decoder='logistic', fits=[dict(family='logistic',
                role='outer', iterations=[8, 9], warnings=[], constant_features=0, target_features=2)])]
    result = b.decoder_convergence(records)
    assert len(result) == 2
    mlp = result[result.decoder.eq('nonlinear')].iloc[0]
    assert mlp.iterations_max == 200 and mlp.warning_count == 1
    assert 'Maximum iterations' in mlp.warnings
    assert mlp.optimization_status == 'fixed_budget_convergence_unverified'
    assert 'undertraining' in mlp.interpretation
    assert result[result.decoder.eq('logistic')].iloc[0].optimization_status == 'optimizer_stopped_before_cap'
