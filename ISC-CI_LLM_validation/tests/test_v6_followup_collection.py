import json
from pathlib import Path
from types import SimpleNamespace
import pytest

from semantic_retraining.v6_followup_collection import feature_phase, select_units


def test_feature_first_phase_validates_explicit_object_ids_and_reuses_payload():
    ids = ['ISC0001', 'ISC0002']
    body = dict(input=[dict(role='user', content=json.dumps(dict(feature='has legs', objects=[])))],
                max_output_tokens=100)
    unit = dict(key='fixture', object_ids=ids, payload=body)
    calls = []
    def one(unit, phase, payload, attempt):
        calls.append((payload, attempt))
        values = [{'id': ids[0], 'status': 'positive'}] if attempt == 0 else [
            {'id': key, 'status': 'uncertain'} for key in ids]
        return dict(metadata=dict(finish_reason='stop'), raw_text=json.dumps(dict(judgments=values)))
    caller = SimpleNamespace(one=one)
    assert feature_phase(caller, unit, 'primary', None, {}) == {key: 'uncertain' for key in ids}
    assert len(calls) == 2 and all(payload is body for payload, _ in calls)


def test_prespecified_order_checks_precede_main_without_duplicating_main():
    units = [dict(key='a', check='main'), dict(key='b', check='check_25_forward'), dict(key='c', check='main')]
    checks, main = select_units(units)
    assert [u['key'] for u in checks] == ['b']
    assert [u['key'] for u in main] == ['a', 'c']
