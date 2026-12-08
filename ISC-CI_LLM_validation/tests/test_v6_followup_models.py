from semantic_retraining.v6_followup_models import training_jobs, checked_encoder
import numpy as np
import pytest


def test_frozen_followup_job_count_and_nonadaptive_random_selection():
    jobs = training_jobs()
    assert len(jobs) == 30
    pilot = [j for j in jobs if j['encoder'] == j['context']]
    assert len(pilot) == 6 and all(j['seed'] == 0 and j['minimum'] == 4 for j in pilot)
    assert {j['encoder'] for j in pilot if j['encoder'].startswith('null_')} == {
        'null_global_draw0', 'null_k10_draw0', 'null_margin_k10_draw0'}


def test_encoder_projection_checks_identity_shape_and_preserves_exact_values(tmp_path):
    path = tmp_path / 'hub.npz'
    values = np.linspace(.1, .9, 350*64, dtype=np.float32).reshape(350, 64)
    ids = [f'ISC{i:04d}' for i in range(350)]
    np.savez(path, hub=values, object_ids=ids)
    indices = [0, 1, 0, 349]
    assert np.array_equal(checked_encoder(path, ids, indices), values[indices])
    with pytest.raises(ValueError): checked_encoder(path, ids[::-1], indices)
