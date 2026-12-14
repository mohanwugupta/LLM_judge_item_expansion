import numpy as np
import pandas as pd
import pytest


def test_integration_predictions_interpolate_without_silent_extrapolation():
    from semantic_retraining.mechanistic_integration import response_prediction
    r = response_prediction(.15, [.0, .1, .2], [.02, .01, -.01])
    assert r['predicted_learned_minus_analytic'] == pytest.approx(0.)
    assert r['status'] == 'interpolated_nonhuman_response'
    assert np.isnan(response_prediction(.4, [.0, .1, .2], [.02, .01, -.01])['predicted_learned_minus_analytic'])


def test_integration_plan_caps_modified_encoders_and_reuses_references(tmp_path):
    from semantic_retraining.mechanistic_integration import planned_jobs
    refs = [dict(id=f'{e}_ISC64_seed{s}', environment=e, representation='ISC64', seed=s)
            for e in ['human_unified', 'v6'] for s in range(4)]
    jobs = planned_jobs(['R1', 'R2'], refs, tmp_path)
    assert len(jobs) == 40
    assert sum(j['new_ci_fit'] for j in jobs) == 16
    assert all(j['new_ci_fit'] == (j['condition'] in ['R1', 'R2']) for j in jobs)
    with pytest.raises(ValueError, match='two'):
        planned_jobs(['R1', 'R2', 'R3'], refs, tmp_path)
