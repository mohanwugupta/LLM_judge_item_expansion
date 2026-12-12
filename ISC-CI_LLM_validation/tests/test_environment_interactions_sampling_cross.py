"""Frozen C6 selection, matched IDs, conditional execution and fail-closed gates."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from semantic_retraining import environment_interactions_sampling_cross as cross


def gate_table(**updates):
    row = dict(environment='v6', policy='A5_cross_category', evaluation_distribution='common_uniform',
               target_prior='evaluation_distribution_prior', a='native', b='uniform_native', metric='excess_brier',
               difference=.002, ci_low=.001, ci_high=.003, model_seeds=4, expected_models=4,
               available_models=4, valid_bootstrap_draws=2000, undefined_observations=0, status='defined')
    row.update(updates)
    return pd.DataFrame([row])


def test_exact_frozen_nonhuman_gate_boundaries_and_direction():
    assert cross.selection_gate(6.2, 6., gate_table())['triggered']
    assert cross.selection_gate(6., 6.2, gate_table(difference=-.002, ci_low=-.003, ci_high=-.001))['triggered']
    assert not cross.selection_gate(6.09, 6., gate_table())['triggered']
    assert not cross.selection_gate(6.2, 6., gate_table(difference=.00099))['triggered']
    assert not cross.selection_gate(6.2, 6., gate_table(ci_low=0.))['triggered']


@pytest.mark.parametrize('updates', [dict(model_seeds=3), dict(available_models=3),
                                   dict(difference=np.nan), dict(ci_high=np.nan),
                                   dict(undefined_observations=1), dict(valid_bootstrap_draws=0),
                                   dict(evaluation_distribution='own')])
def test_missing_undefined_or_wrong_distribution_cannot_trigger(updates):
    assert not cross.selection_gate(6.2, 6., gate_table(**updates))['triggered']


def test_duplicate_gate_rows_are_not_selected_opportunistically():
    with pytest.raises(ValueError, match='Duplicate'):
        cross.selection_gate(6.2, 6., pd.concat([gate_table(), gate_table()]))


def test_identical_feature_ids_and_locked_prior_required():
    x = pd.DataFrame(np.ones((4, 3)), index=list('abcd'), columns=list('xyz'))
    cross.validate_inventory(x, x.copy(), [.2, .3, .5])
    with pytest.raises(ValueError, match='identit'):
        cross.validate_inventory(x, x[['y', 'x', 'z']], [.2, .3, .5])
    with pytest.raises(ValueError, match='prior'):
        cross.validate_inventory(x, x, [.2, 0, .8])


def test_exactly_twelve_jobs_no_new_policies_or_representations(tmp_path):
    refs = [dict(draw=d, seed=s, matrix=f'B1_{d}.csv', checkpoint=f'uniform_{d}_{s}.pt')
            for d in range(3) for s in range(4)]
    prior = dict(prior='actual_A5.npy', prior_sha256='locked')
    jobs = cross.cross_jobs(refs, prior, tmp_path)
    assert len(jobs) == len({j['id'] for j in jobs}) == 12
    assert {j['reference'] for j in jobs} == {r['checkpoint'] for r in refs}
    assert {j['prior'] for j in jobs} == {'actual_A5.npy'}
    assert {j['policy'] for j in jobs} == {'A5_cross_category'}
    assert {j['environment'] for j in jobs} == {'v6'}
    assert all(Path(j['directory']).is_relative_to(tmp_path) for j in jobs)


def test_cross_jobs_reject_incomplete_draw_seed_inventory(tmp_path):
    with pytest.raises(ValueError, match='draw/seed'):
        cross.cross_jobs([], {'prior': 'p', 'prior_sha256': 'h'}, tmp_path)


def test_common_bank_uses_same_supports_for_different_environments(monkeypatch):
    matrix = pd.DataFrame([[1, 1], [1, 0], [0, 1], [1, 1]])
    supports, truth = cross.common_bank(matrix, 19)
    again, target = cross.common_bank(matrix, 19)
    np.testing.assert_array_equal(supports, again)
    np.testing.assert_allclose(truth, target)
    assert supports.shape == (19, 2) and truth.shape == (19, 4)


def test_direct_four_cell_estimator_with_shared_draw_seed_ids():
    rows = []
    for cell, offset in [('actual_uniform', 0), ('actual_A5', 2), ('B1_uniform', 3), ('B1_A5', 8)]:
        for draw in ([-1] if cell.startswith('actual') else [0, 1, 2]):
            for seed in range(4):
                for item in range(5):
                    rows.append(dict(family=cell, draw=draw, seed=seed, item_id=str(item), cluster_id=str(item),
                                     task='computational', dataset='excess_brier', human=0., paper_selected=True,
                                     prediction=float(item + offset + seed)))
    result = cross.contrast(pd.DataFrame(rows), 'mean_prediction', 53)
    assert result['difference'] == pytest.approx(3)
    assert result['shared_items'] == 5
    assert result['environment_draw_ids'] == '[0, 1, 2]'
    assert result['network_seed_ids'] == '[0, 1, 2, 3]'
    assert result['valid_bootstrap_draws'] == 53


def test_incomplete_cell_reports_missing_not_fake_effect():
    frame = pd.DataFrame(columns=['family', 'draw', 'seed', 'human', 'prediction', 'item_id'])
    result = cross.contrast(frame, 'mean_prediction', 11)
    assert result['status'] == 'missing_cell' and np.isnan(result['difference'])


def test_not_triggered_never_fits_or_reads_behavior(monkeypatch, tmp_path):
    fake = SimpleNamespace(OUTPUT=tmp_path, REPORT=tmp_path, budget=lambda: {},
                           read=lambda p: json.loads(Path(p).read_text()), finish=lambda *args, **kwargs: None)
    monkeypatch.setattr(cross, 'study', fake)
    monkeypatch.setattr(cross, 'prepare', lambda: {'sources': {}, 'jobs': []})
    monkeypatch.setattr(cross, 'decision', lambda r: {'triggered': False, 'sources': {}})
    monkeypatch.setattr(cross, 'analyze', lambda r: pytest.fail('human evaluation before gate'))
    monkeypatch.setattr(cross.a, 'fit', lambda *args, **kwargs: pytest.fail('unexpected fit'))
    assert cross.run(allow_training=True)['status'] == 'not_triggered'


def test_pending_default_never_trains(monkeypatch, tmp_path):
    monkeypatch.setattr(cross, 'study', SimpleNamespace(OUTPUT=tmp_path, REPORT=tmp_path, budget=lambda: {}))
    monkeypatch.setattr(cross, 'prepare', lambda: {'sources': {}, 'jobs': []})
    monkeypatch.setattr(cross, 'decision', lambda r: {'triggered': True, 'sources': {}})
    monkeypatch.setattr(cross.a, 'fit', lambda *args, **kwargs: pytest.fail('unexpected fit'))
    assert cross.run()['status'] == 'triggered_pending_fits'


def test_failed_global_gates_cannot_be_bypassed(monkeypatch, tmp_path):
    monkeypatch.setattr(cross, 'study', SimpleNamespace(OUTPUT=tmp_path, verify=lambda: None,
                                                     read=lambda p: {'passed': False}))
    with pytest.raises(ValueError, match='gate'):
        cross.require_training_gates()


def test_saved_bank_is_verified_and_never_rewritten(monkeypatch, tmp_path):
    fake = SimpleNamespace(OUTPUT=tmp_path, REPORT=tmp_path, read=lambda p: json.loads(Path(p).read_text()))
    monkeypatch.setattr(cross, 'study', fake)
    base = pd.DataFrame([[1, 1], [1, 0], [0, 1], [1, 1]])
    first = cross.saved_bank(base, 19)
    monkeypatch.setattr(cross.np, 'savez_compressed', lambda *args, **kwargs: pytest.fail('rewrote frozen bank'))
    again = cross.saved_bank(base, 19)
    for a, b in zip(first, again):np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match='bank'):
        cross.saved_bank(base.iloc[::-1], 19)


def test_completion_follows_status_and_pending_is_not_complete(monkeypatch, tmp_path):
    fake = SimpleNamespace(OUTPUT=tmp_path, REPORT=tmp_path, budget=lambda: {})
    monkeypatch.setattr(cross, 'study', fake)
    monkeypatch.setattr(cross, 'prepare', lambda: {'sources': {}, 'jobs': []})
    monkeypatch.setattr(cross, 'decision', lambda r: {'triggered': True})
    monkeypatch.setattr(cross, 'require_training_gates', lambda: None)
    monkeypatch.setattr(cross, 'profile', lambda r: None)
    output, report = cross.locations(); output.mkdir(); report.mkdir(exist_ok=True)
    def analyze(record):
        assert not (output/'complete.json').exists()
        (report/'interaction_estimates.csv').write_text('difference\n1\n')
        (report/'RESULTS.md').write_text('result')
    finished = []
    def finish(folder, extra_files):
        status = report/'status.json'
        assert status in extra_files and json.loads(status.read_text())['status']=='evaluated'
        finished.append(True)
    monkeypatch.setattr(cross, 'analyze', analyze)
    fake.finish = finish
    assert cross.run(allow_training=True)['status']=='evaluated'
    assert finished==[True]


def test_two_epoch_profile_is_retained_and_journal_verified(monkeypatch, tmp_path):
    job = dict(id='test', directory=str(tmp_path/'model'))
    fake = SimpleNamespace(OUTPUT=tmp_path, REPORT=tmp_path,
                           read=lambda p: json.loads(Path(p).read_text()),
                           budget=lambda: {'cpu_seconds':0, 'disk_bytes':0},
                           config=lambda: {'resource_limits':{'cpu_hours':48, 'disk_bytes':25_000_000_000}})
    monkeypatch.setattr(cross, 'study', fake)
    verified = []
    def fit(job, epochs):
        assert epochs==2
        folder = Path(job['directory'])/'epoch_0002'; folder.mkdir(parents=True)
        (folder/'training_state.pt').write_bytes(b'state')
        (folder/'sampling_binding.json').write_text('{}')
    monkeypatch.setattr(cross.a, 'fit', fit)
    monkeypatch.setattr(cross.a, 'verify_prior_binding', lambda j, p: verified.append(str(p)))
    record = dict(jobs=[job], estimated_disk_bytes=1)
    cross.profile(record)
    assert len(verified)==1
    monkeypatch.setattr(cross.a, 'fit', lambda *args, **kwargs: pytest.fail('reprofiled retained state'))
    cross.profile(record)


def test_all_exit_paths_account_cpu(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(cross, 'study', SimpleNamespace(budget=lambda: calls.append('budget')))
    monkeypatch.setattr(cross, 'prepare', lambda: (_ for _ in ()).throw(ValueError('failure')))
    with pytest.raises(ValueError):cross.run()
    assert calls==['budget']


def test_completed_cache_still_verifies_frozen_gate_evidence(monkeypatch, tmp_path):
    output = tmp_path/'C_sampling_cross'; output.mkdir()
    (output/'complete.json').write_text('{}')
    fake = SimpleNamespace(OUTPUT=tmp_path, REPORT=tmp_path, budget=lambda: {}, done=lambda p: True,
                           read=lambda p: {'status':'evaluated'})
    monkeypatch.setattr(cross, 'study', fake)
    monkeypatch.setattr(cross, 'prepare', lambda: {'sources': {}, 'jobs': []})
    monkeypatch.setattr(cross, 'decision', lambda r: (_ for _ in ()).throw(ValueError('gate evidence changed')))
    with pytest.raises(ValueError, match='gate evidence'):cross.run()


def test_bank_tamper_rejected_without_replacement(monkeypatch, tmp_path):
    fake = SimpleNamespace(OUTPUT=tmp_path, REPORT=tmp_path, read=lambda p: json.loads(Path(p).read_text()))
    monkeypatch.setattr(cross, 'study', fake)
    base = pd.DataFrame([[1, 1], [1, 0], [0, 1], [1, 1]])
    cross.saved_bank(base, 5)
    bank = cross.locations()[0]/'common_bank.npz'; bank.write_bytes(b'tampered')
    with pytest.raises(ValueError, match='source'):cross.saved_bank(base, 5)


def test_analysis_roundtrip_reuses_sources_and_preserves_partial_coverage(monkeypatch, tmp_path):
    from leuven_expansion import stage1_collection as io
    from semantic_retraining import hybrid_improvements_readouts as readouts
    from semantic_retraining import environment_interactions_controls as controls
    read = lambda p: json.loads(Path(p).read_text())
    def done(folder):
        p = Path(folder)/'complete.json'
        if p.exists():cross.c.verify_sources(read(p)['files']); return True
        Path(folder).mkdir(parents=True,exist_ok=True); return False
    def finish(folder):
        folder = Path(folder)
        io.freeze(folder/'complete.json',dict(files={str(p):io.sha(p) for p in folder.iterdir() if p.is_file()}))
    fake = SimpleNamespace(OUTPUT=tmp_path/'out', REPORT=tmp_path/'reports',read=read,done=done,finish=finish,
                           config=lambda:dict(readout_test_episodes=7,bootstrap_draws=19),budget=lambda: {})
    monkeypatch.setattr(cross,'study',fake)
    output,report = cross.locations(); output.mkdir(parents=True); report.mkdir(parents=True)
    matrix = pd.DataFrame([[1,1],[1,0],[0,1],[1,1]],index=list('abcd'),columns=list('xy'))
    mp = tmp_path/'matrix.csv'; matrix.to_csv(mp); pp = tmp_path/'prior.npy'; np.save(pp,[.5,.5])
    original = pd.DataFrame(dict(task='induction',dataset='tiny',item_id=list('12345'),cluster_id=list('12345'),
                                 human=np.arange(5,dtype=float),paper_selected=True))
    cells = []
    for cell in cross.COEFFICIENTS:
        for draw in ([-1] if cell.startswith('actual') else range(3)):
            for seed in range(4):
                leaf=tmp_path/f'{cell}_{draw}_{seed}'; leaf.mkdir()
                items=original.assign(prediction=np.arange(5,dtype=float),family=cell,draw=draw,seed=seed)
                if cell=='B1_A5' and draw==0 and seed==0:items.loc[0,'prediction']=np.nan
                items.to_csv(leaf/'items.csv.gz',index=False); (leaf/'checkpoint.pt').write_bytes(b'checkpoint'); finish(leaf)
                cells.append(dict(cell=cell,draw=draw,seed=seed,matrix=str(mp),checkpoint=str(leaf/'checkpoint.pt'),native_items=str(leaf/'items.csv.gz')))
    monkeypatch.setattr(cross,'_validated_cell_model',lambda m,r:(SimpleNamespace(cell=m['cell']),matrix))
    def probabilities(model,support,x):
        value={'actual_uniform':.2,'actual_A5':.3,'B1_uniform':.4,'B1_A5':.6}[model.cell]
        return None,None,np.full((len(support),len(x)),value)
    monkeypatch.setattr(readouts,'probabilities',probabilities)
    monkeypatch.setattr(controls,'outcome_inventory',lambda:original)
    record=dict(prior=dict(matrix=str(mp),prior=str(pp)),cells=cells)
    cross.analyze(record)
    table=pd.read_csv(report/'interaction_estimates.csv')
    assert table.loc[table.outcome.eq('behavioral'),'shared_items'].eq(4).all()
    before=io.sha(output/'common_bank.npz')
    monkeypatch.setattr(readouts,'probabilities',lambda *args:pytest.fail('rescored cached model'))
    cross.analyze(record)
    assert io.sha(output/'common_bank.npz')==before
    assert not (output/'complete.json').exists()


@pytest.fixture
def int64_checkpoint(tmp_path):
    import torch
    from iscci_validation.modeling import initialize_model
    from iscci_validation.training import save_checkpoint
    from semantic_retraining.transfer_embeddings import SETTINGS
    matrix=pd.DataFrame([[1,1],[1,0],[0,1],[1,1]],index=list('abcd'),columns=list('xy'),dtype=np.int64)
    path=tmp_path/'matrix.csv'; matrix.to_csv(path)
    embedding=torch.full((5,64),.25); embedding[-1]=0
    model=initialize_model(2,embedding,0)
    uniform=dict(id='uniform',cell='actual_uniform',matrix=str(path),seed=0,checkpoint=str(tmp_path/'uniform.pt'))
    save_checkpoint(Path(uniform['checkpoint']),model,matrix.astype(np.int8),'uniform',0,400,SETTINGS)
    cell=dict(id='A5',cell='actual_A5',matrix=str(path),seed=0,checkpoint=str(tmp_path/'A5.pt'))
    save_checkpoint(Path(cell['checkpoint']),model,matrix,'A5',0,400,SETTINGS,dict(prior_sha256='locked'))
    return matrix,cell,dict(cells=[uniform],prior=dict(prior_sha256='locked'))


def test_real_int64_checkpoint_hash_contract_not_int8(int64_checkpoint):
    from iscci_validation.dataio import matrix_sha256
    from leuven_expansion import stage1_collection as io
    matrix,cell,record=int64_checkpoint
    assert matrix_sha256(matrix)!=matrix_sha256(matrix.astype(np.int8))
    with pytest.raises(ValueError,match='matrix'):cross.c._validated_model(cell)
    before={m['checkpoint']:io.sha(Path(m['checkpoint'])) for m in [cell]+record['cells']}
    model,loaded=cross._validated_cell_model(cell,record)
    assert loaded.values.dtype==np.dtype('int64')
    assert not model.input_to_independent.weight.requires_grad
    assert before=={p:io.sha(Path(p)) for p in before}


@pytest.mark.parametrize('field,value', [('seed',1),('epoch',2),('object_names',list('dcba')),
                                        ('task_names',list('yx')),('matrix_sha256','wrong'),
                                        ('training_parameters',{}),('condition','other'),
                                        ('provenance',dict(prior_sha256='other'))])
def test_a5_checkpoint_rejects_wrong_saved_contract(int64_checkpoint,field,value):
    import torch
    _,cell,record=int64_checkpoint
    state=torch.load(cell['checkpoint'],map_location='cpu',weights_only=False)
    state[field]=value; torch.save(state,cell['checkpoint'])
    with pytest.raises(ValueError):cross._validated_cell_model(cell,record)


def test_a5_checkpoint_rejects_wrong_frozen_embedding(int64_checkpoint):
    import torch
    _,cell,record=int64_checkpoint
    state=torch.load(cell['checkpoint'],map_location='cpu',weights_only=False)
    state['state_dict']['input_to_independent.weight'][0,0]+=.125
    torch.save(state,cell['checkpoint'])
    with pytest.raises(ValueError,match='embedding'):cross._validated_cell_model(cell,record)


def test_uniform_cells_keep_existing_int8_validator(monkeypatch):
    sentinel=object(); m=dict(cell='B1_uniform')
    monkeypatch.setattr(cross.c,'_validated_model',lambda cell:sentinel)
    assert cross._validated_cell_model(m,{}) is sentinel
