import pytest
from semantic_retraining import environment_interactions_study as study


def test_scope_rejects_changed_native_schedule():
    c=study.config();assert c['seeds']==[0,1,2,3]
    assert (c['isc_epochs'],c['ci_epochs'],c['episodes_per_epoch'])==(40,400,1024)
    with pytest.raises(ValueError):study.validate_config(dict(c,ci_epochs=401))


def test_atomic_completion_detects_tampering(tmp_path):
    (tmp_path/'result.txt').write_text('complete')
    study.finish(tmp_path)
    assert study.done(tmp_path)
    (tmp_path/'result.txt').write_text('changed')
    with pytest.raises(ValueError):study.done(tmp_path)


def test_manifest_never_reuses_a_fit_by_shape_alone():
    assert study.fit_identity({'seed':0,'matrix_sha':'x','prior_sha':'p'})!=study.fit_identity({'seed':0,'matrix_sha':'y','prior_sha':'p'})
    assert study.fit_identity({'seed':0,'matrix_sha':'x','prior_sha':'p'})!=study.fit_identity({'seed':0,'matrix_sha':'x','prior_sha':'q'})
