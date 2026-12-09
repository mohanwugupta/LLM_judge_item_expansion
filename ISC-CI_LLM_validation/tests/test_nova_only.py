import json
import pytest

from semantic_retraining.nova_only_training import phases, validate_gate


def test_scope_trains_only_four_nova_encoders_and_eight_nova_context_models():
    plan = phases()
    jobs = [job for _, group in plan for job in group]
    assert sum(job[0] == 'stage1' for job in jobs) == 4
    assert sum(job[0] == 'stage2' for job in jobs) == 8
    assert {job[1] for job in jobs if job[0] in ['stage1', 'stage2']} == {0, 1, 2, 3}
    assert [name for name, _ in plan] == ['seed0_stage1', 'seed0_stage2', 'nova_smoke_gate', 'remaining_stage1', 'remaining_stage2']


def test_nova_gate_never_impersonates_the_old_all_source_gate(tmp_path):
    path = tmp_path/'gate.json'
    path.write_text(json.dumps(dict(passed=True, condition='human', semantic_models=5, context_models=10, files={})))
    with pytest.raises(ValueError, match='NOVA'): validate_gate(path)
    checkpoint = tmp_path/'weights'; checkpoint.write_bytes(b'weights')
    from semantic_retraining import nova_only_training as only
    path.write_text(json.dumps(dict(passed=True, condition='nova', semantic_models=1, context_models=2,
        files={str(checkpoint): only.study.previous.io.sha(checkpoint)})))
    validate_gate(path)
    checkpoint.write_bytes(b'changed')
    with pytest.raises(ValueError): validate_gate(path)
