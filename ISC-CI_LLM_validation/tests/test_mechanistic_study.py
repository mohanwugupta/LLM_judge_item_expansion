from pathlib import Path
import pytest
from leuven_expansion import stage1_collection as io


def test_reference_configuration_is_frozen():
    from semantic_retraining import mechanistic_study as s
    c = s.config()
    assert c['reference_commit'] == 'e78936b9ebdeb40e7b516bded0a145f97faa3029'
    assert c['seeds'] == [0, 1, 2, 3]
    assert c['isc_epochs'] == 40 and c['ci_epochs'] == 400 and c['hub'] == 64
    assert c['resource_limits'] == dict(cpu_hours=48, rss_bytes=6000000000, disk_bytes=25000000000)
    with pytest.raises(ValueError):
        s.validate_config(dict(c, isc_epochs=41))
    with pytest.raises(ValueError):
        s.validate_config(dict(c, no_paid_calls=False))


def test_atomic_completion_verifies_contents_and_refuses_rewrite(monkeypatch, tmp_path):
    from semantic_retraining import mechanistic_study as s
    result = tmp_path/'prediction.csv'; result.write_text('data')
    s.finish(tmp_path, count=1)
    assert s.done(tmp_path)
    result.write_text('tampered')
    with pytest.raises(ValueError):
        s.done(tmp_path)
    with pytest.raises(ValueError):
        s.finish(tmp_path, count=1)


def test_freeze_requires_current_source_bound_gate(monkeypatch, tmp_path):
    from semantic_retraining import mechanistic_study as s
    monkeypatch.setattr(s, 'OUTPUT', tmp_path)
    source = tmp_path/'new.py'; source.write_text('validated')
    with pytest.raises((ValueError, FileNotFoundError)):
        s.freeze_code()
    io.atomic_json(tmp_path/'preflight.json', dict(passed=True, validation_source_hashes={str(source): io.sha(source)}))
    source.write_text('changed after test')
    with pytest.raises(ValueError):
        s.freeze_code()


def test_budget_is_cumulative_and_cannot_be_reset_by_resume(monkeypatch, tmp_path):
    from semantic_retraining import mechanistic_study as s
    monkeypatch.setattr(s, 'OUTPUT', tmp_path)
    io.atomic_json(tmp_path/'resource_progress.json', dict(cpu_seconds=48*3600+1))
    with pytest.raises(ValueError, match='resource'):
        s.budget()
    assert s.read(tmp_path/'resource_progress.json')['cpu_seconds'] > 48*3600


def test_coverage_reconciliation_is_not_a_scientific_completion_claim():
    from semantic_retraining.mechanistic_study import classify_previous_pending
    assert classify_previous_pending('Fewer than three shared-defined items') == 'unavailable'
    assert classify_previous_pending('One task/dataset per matched interaction required', 'computational') == 'deferred'
    assert classify_previous_pending('One task/dataset per matched interaction required') == 'unresolved'
    assert classify_previous_pending('Untrained SVD ISC-only cell') == 'deferred'
    assert classify_previous_pending('unknown cause') == 'unresolved'


def test_waited_validation_subprocess_cpu_is_added_without_resetting_spend(monkeypatch, tmp_path):
    from semantic_retraining import mechanistic_study as s
    monkeypatch.setattr(s, 'OUTPUT', tmp_path)
    io.atomic_json(tmp_path/'resource_progress.json', dict(cpu_seconds=125., max_observed_rss_bytes=0))
    s.charge_subprocess_cpu(2.5, 'test-validation')
    assert s.read(tmp_path/'resource_progress.json')['cpu_seconds'] == pytest.approx(127.5)
    assert s.read(tmp_path/'subprocess_cpu_ledger.json')['events'][0]['purpose'] == 'test-validation'
