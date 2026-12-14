import pytest


def test_resource_forecast_counts_all_primary_fits_and_bounded_conditional_work():
    from semantic_retraining.mechanistic_pipeline import resource_forecast
    r = resource_forecast(isc_epoch_seconds=1., readout_pass_seconds=.1, nested_probe_seconds=2.,
                          new_isc=120, new_readouts=392, probes=576, ci_epoch_seconds=.2)
    assert r['primary_isc_seconds'] == 4800
    assert r['primary_readout_seconds'] == pytest.approx(3136)
    assert r['conditional_ci_seconds'] == 1280
    assert r['readout_sensitivity_seconds'] == 256
    assert r['conditional_representations_included']
    assert r['conservative_total_cpu_seconds'] > r['expected_total_cpu_seconds']


def test_study_completion_requires_scientific_stages_not_only_fit_markers(tmp_path, monkeypatch):
    from semantic_retraining import mechanistic_pipeline as p
    from semantic_retraining import mechanistic_study as s
    monkeypatch.setattr(s, 'OUTPUT', tmp_path)
    with pytest.raises(ValueError, match='A'):
        p.require_workstreams()


def test_independent_worker_failure_is_recorded_without_canceling_other_workers(monkeypatch):
    import sys
    from semantic_retraining import mechanistic_pipeline as p
    monkeypatch.setattr(p, 'workstream', lambda *args: False)
    monkeypatch.setattr(sys, 'argv', ['run', '--stage', 'workstream', '--workstream', 'A', '--independent-worker'])
    p.main()
    monkeypatch.setattr(sys, 'argv', ['run', '--stage', 'workstream', '--workstream', 'A'])
    with pytest.raises(SystemExit) as failure:
        p.main()
    assert failure.value.code == 1
