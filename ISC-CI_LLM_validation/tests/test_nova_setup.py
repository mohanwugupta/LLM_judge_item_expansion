import json

import numpy as np
import pandas as pd
import pytest

from semantic_retraining.nova_setup import (
    inventory_metrics, margin_audit, source_signature, validate_preflight, validate_smoke,
)


def test_random_control_audit_does_not_claim_restricted_feature_margin_parity():
    source = pd.DataFrame([[1, 1, 0], [0, 0, 1]], columns=['a', 'b', 'c'])
    control = pd.DataFrame([[0, 1, 1], [0, 1, 0]], columns=source.columns)
    audit = margin_audit(source, control)
    assert audit['row_margins_equal']
    assert not audit['column_margins_equal']
    assert audit['column_count_l1_difference'] == 2
    with pytest.raises(ValueError, match='object'):
        margin_audit(source, control.iloc[::-1])


def test_raw_geometry_uses_rdms_and_reports_zero_rows():
    x = np.array([[1, 0, 1], [1, 1, 0], [0, 1, 0]], dtype=np.int8)
    metrics, prevalence = inventory_metrics(x, ['a', 'a', 'b'], x)
    assert metrics['human_rdm_spearman'] == pytest.approx(1)
    assert metrics['empty_objects'] == 0
    assert prevalence.tolist() == [2, 2, 1]


def test_stale_or_failed_preflight_cannot_authorize_training(tmp_path):
    source = tmp_path/'code.py'
    source.write_text('original')
    signature = source_signature([source])
    record = {'passed': True, 'source_hashes': signature}
    gate = tmp_path/'preflight.json'
    gate.write_text(json.dumps(record))
    validate_preflight(gate, [source])
    source.write_text('changed')
    with pytest.raises(ValueError, match='stale'):
        validate_preflight(gate, [source])
    source.write_text('original')
    record['passed'] = False
    gate.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='passed'):
        validate_preflight(gate, [source])


def test_smoke_gate_requires_verified_all_source_checkpoints_not_just_a_file(tmp_path):
    checkpoint = tmp_path/'checkpoint.pt'; checkpoint.write_bytes(b'weights')
    gate = tmp_path/'smoke_gate.json'
    gate.write_text(json.dumps({'passed': False, 'files': source_signature([checkpoint])}))
    with pytest.raises(ValueError, match='smoke'):
        validate_smoke(gate)
    record = {'passed': True, 'semantic_models': 5, 'context_models': 10,
              'files': source_signature([checkpoint])}
    gate.write_text(json.dumps(record)); validate_smoke(gate)
    checkpoint.write_bytes(b'other weights')
    with pytest.raises(ValueError): validate_smoke(gate)
