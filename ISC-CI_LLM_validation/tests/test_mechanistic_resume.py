from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from leuven_expansion import stage1_collection as io


def _summary_inputs(monkeypatch, tmp_path, seeds=range(4)):
    from semantic_retraining import mechanistic_study as study
    monkeypatch.setattr(study, 'OUTPUT', tmp_path/'artifacts')
    monkeypatch.setattr(study, 'REPORT', tmp_path/'reports')
    config = dict(study.config(), bootstrap_draws=32)
    monkeypatch.setattr(study, 'config', lambda: config)
    rows = []
    for environment in ['human_unified', 'v6']:
        for draw in [0, 1]:
            for condition, selected_seeds, error in [('R0', seeds, .12), ('R6_SVD64', [-1], .1)]:
                for seed in selected_seeds:
                    for f in range(8):
                        rows.append(dict(environment=environment, scope='heldout', decoder='nonlinear',
                            mode='oof', condition=condition, seed=seed, draw=draw, feature=f'f{f}',
                            brier=error, balanced_brier=error, prevalence_normalized_brier=error,
                            adequate_fraction=1.))
    folder = study.OUTPUT/'A/probes/cached'; folder.mkdir(parents=True)
    frame = pd.DataFrame(rows); frame.to_csv(folder/'reconstruction.csv', index=False)
    study.finish(folder)
    (study.REPORT/'A').mkdir(parents=True)
    return folder


def test_saved_probe_summary_accepts_bootstrap_metadata_without_refitting(monkeypatch, tmp_path):
    from semantic_retraining import mechanistic_semantic as semantic, mechanistic_study as study
    folder = _summary_inputs(monkeypatch, tmp_path)
    before = {str(p): io.sha(p) for p in folder.iterdir() if p.is_file()}
    result = semantic.summarize(final=False)
    assert len(result) == 6
    assert np.allclose(result.difference, -.02)
    assert result.model_seeds.eq(4).all() and result.feature_draws.eq(2).all()
    assert result.reference_is_fixed.all()
    assert study.read(study.OUTPUT/'A/initial_probe_statistics/capacity_gate.json')['triggered']
    pd.testing.assert_frame_equal(semantic.summarize(final=False), result, check_dtype=False)
    assert {str(p): io.sha(p) for p in folder.iterdir() if p.is_file()} == before


def test_incomplete_probe_summary_is_not_promoted_to_four_seeds(monkeypatch, tmp_path):
    from semantic_retraining import mechanistic_semantic as semantic
    _summary_inputs(monkeypatch, tmp_path, seeds=range(3))
    result = semantic.summarize(final=False)
    assert result.model_seeds.eq(3).all() and result.difference.isna().all()
    assert not semantic.capacity_gate(result)


def _parent_registry(monkeypatch, tmp_path):
    from semantic_retraining import mechanistic_study as study
    monkeypatch.setattr(study, 'OUTPUT', tmp_path/'artifacts')
    monkeypatch.setattr(study, 'REPORT', tmp_path/'reports')
    study.OUTPUT.mkdir(); study.REPORT.mkdir()
    source = tmp_path/'source.py'; source.write_text('original')
    data = tmp_path/'data.csv'; data.write_text('original data')
    io.freeze(study.OUTPUT/'source_registry.json', dict(sources={str(data): io.sha(data)}))
    io.freeze(study.OUTPUT/'code_registry.json', dict(files={str(source): io.sha(source)},
        source_registry_sha256=io.sha(study.OUTPUT/'source_registry.json'), executed_source_snapshot_hashes={}))
    io.atomic_json(study.OUTPUT/'resource_progress.json', dict(cpu_seconds=1000.))
    folder = study.OUTPUT/'completed'; folder.mkdir()
    checkpoint = folder/'checkpoint.pt'; checkpoint.write_bytes(b'verified complete weights')
    study.finish(folder)
    prefix = study.OUTPUT/'prefix.pt'; prefix.write_bytes(b'resumable partial weights')
    return source, checkpoint, prefix


def test_active_revision_preserves_original_registry_outputs_and_cumulative_budget(monkeypatch, tmp_path):
    from semantic_retraining import mechanistic_study as study, mechanistic_recovery as recovery
    source, checkpoint, prefix = _parent_registry(monkeypatch, tmp_path)
    registry_hash = io.sha(study.OUTPUT/'code_registry.json'); checkpoint_hash = io.sha(checkpoint)
    record = recovery.snapshot()
    source.write_text('repaired summary metadata')
    gate = dict(passed=True, validation_source_hashes={str(source): io.sha(source)})
    io.atomic_json(study.OUTPUT/'preflight.json', gate)
    recovery.activate()
    assert study.active_code_registry_path() != study.OUTPUT/'code_registry.json'
    assert io.sha(study.OUTPUT/'code_registry.json') == registry_hash
    assert io.sha(checkpoint) == checkpoint_hash
    assert study.read(study.OUTPUT/'resource_progress.json')['cpu_seconds'] >= 1000
    study.verify()
    assert study.freeze_code()['engineering_revision'] == recovery.REVISION
    prefix.write_bytes(b'legitimate resumed training')
    study.verify()
    checkpoint.write_bytes(b'tampered completed weights')
    with pytest.raises(ValueError):
        study.verify()


def test_recovery_refuses_unvalidated_source_changes(monkeypatch, tmp_path):
    from semantic_retraining import mechanistic_study as study, mechanistic_recovery as recovery
    source, _, _ = _parent_registry(monkeypatch, tmp_path)
    recovery.snapshot(); source.write_text('repaired')
    io.atomic_json(study.OUTPUT/'preflight.json', dict(passed=True,
        validation_source_hashes={str(source): io.sha(source)}))
    source.write_text('changed after testing')
    with pytest.raises(ValueError):
        recovery.activate()


def test_active_registry_pointer_cannot_escape_engineering_revisions(monkeypatch, tmp_path):
    from semantic_retraining import mechanistic_study as study
    monkeypatch.setattr(study, 'OUTPUT', tmp_path)
    io.atomic_json(tmp_path/'active_code_revision.json', dict(path='../outside.json', sha256='x'))
    with pytest.raises(ValueError, match='revision'):
        study.active_code_registry_path()
