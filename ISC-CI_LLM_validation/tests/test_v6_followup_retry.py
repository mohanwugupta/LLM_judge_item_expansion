import json
from types import SimpleNamespace
import pandas as pd
import pytest

from semantic_retraining.v6_followup_retry import retry_once, combine_predictions


def test_one_authorized_retry_never_implicitly_retries_or_adjudicates():
    calls = []
    unit = dict(key='failed', object_ids=['ISC0001'], payload={'frozen': True})
    caller = SimpleNamespace(one=lambda *args: calls.append(args) or None)
    assert retry_once(caller, unit) is None
    assert len(calls) == 1 and calls[0][2] is unit['payload']
    assert calls[0][1:] == ('authorized_third_primary_20261208', unit['payload'], 0)


def test_retry_checks_exact_ids_and_preserves_uncertainty():
    def response(ids):
        return dict(metadata=dict(finish_reason='stop'), raw_text=json.dumps(dict(
            judgments=[dict(id=i, status='uncertain') for i in ids])))
    unit = dict(key='failed', object_ids=['ISC0001', 'ISC0002'], payload={})
    assert retry_once(SimpleNamespace(one=lambda *args: response(['ISC0001'])), unit) is None
    assert retry_once(SimpleNamespace(one=lambda *args: response(unit['object_ids'])), unit) == {
        'ISC0001': 'uncertain', 'ISC0002': 'uncertain'}


def test_combination_updates_only_previously_missing_cells_without_touching_source():
    old = pd.DataFrame(dict(unit=['ok', 'failed', 'failed'], object_id=['a', 'b', 'c'],
                           final_status=['negative', 'missing', 'missing']))
    before = old.copy(deep=True)
    new = combine_predictions(old, {'failed': {'b': 'positive', 'c': 'uncertain'}})
    assert new.final_status.tolist() == ['negative', 'positive', 'uncertain']
    assert old.equals(before)
    with pytest.raises(ValueError): combine_predictions(old, {'ok': {'a': 'positive'}})
