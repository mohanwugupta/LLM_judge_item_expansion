import json
import pytest

from semantic_retraining.nova_collection import resolve_batch, validate_receipt, call_phase, existing, RUN_ID


def label(feature, task=6, uncertain=False):
    return dict(feature_id=feature, task_id=task, uncertain=uncertain,
                out_of_inventory=False, explanation='An external part.')


def test_exact_ids_required_without_guessing_duplicate_labels():
    unit = dict(key='batch', features=[dict(feature_id='a', description='tail'),
                                     dict(feature_id='b', description='wing')])
    receipt = dict(raw_text=json.dumps(dict(labels=[label('a'), label('a')])),
                   metadata={'finish_reason': 'stop'})
    assert validate_receipt(unit, receipt) is None
    receipt['raw_text'] = json.dumps(dict(labels=[label('b'), label('a')]))
    assert set(validate_receipt(unit, receipt)) == {'a', 'b'}


def test_only_uncertain_labels_are_adjudicated_and_disagreements_stay_uncertain():
    unit = dict(key='batch', features=[dict(feature_id='a', description='tail'),
                                     dict(feature_id='b', description='wing')])
    calls = []
    def phase(part, name, prior):
        calls.append((name, [f['feature_id'] for f in part['features']]))
        if name == 'primary': return {'a': label('a'), 'b': label('b', uncertain=True)}
        return {'b': label('b', task=8)}
    result = resolve_batch(unit, phase)
    assert calls == [('primary', ['a', 'b']), ('adjudication', ['b'])]
    final = {r['feature_id']: r for r in result['labels']}
    assert not final['a']['uncertain'] and final['b']['uncertain']
    assert final['b']['initial_task_id'] == 6 and final['b']['adjudicated_task_id'] == 8
    assert all(r['automated'] and not r['human_validated'] for r in final.values())


def test_failed_primary_stays_missing_and_failed_adjudication_keeps_uncertainty():
    unit = dict(key='batch', features=[dict(feature_id='a', description='tail')])
    assert resolve_batch(unit, lambda *args: None)['status'] == 'missing'
    result = resolve_batch(unit, lambda part, name, prior: {'a': label('a', uncertain=True)} if name == 'primary' else None)
    assert result['status'] == 'complete'
    assert result['labels'][0]['uncertain']
    assert result['labels'][0]['adjudication_error']


def test_scoped_ten_dollar_limit_preserves_shared_cap_and_prior_liability(tmp_path):
    ledger = tmp_path/'ledger.sqlite3'
    prior = existing.ScopedJournal(ledger, cap=20, run_id='prior', run_cap=10)
    prior.reserve('prior_unknown', 2, {'payload': 'previous'})
    run = existing.ScopedJournal(ledger, cap=20, run_id=RUN_ID, run_cap=10)
    run.reserve('nova_a', 9.99, {'payload': 'nova'})
    with pytest.raises(existing.BudgetStop): run.reserve('nova_b', .02, {'payload': 'extra'})
    assert prior.run_report()['accounted_usd'] == 2
    assert run.run_report()['accounted_usd'] == 9.99
    with run._db() as db:
        assert int(db.execute("SELECT value FROM metadata WHERE key='cap'").fetchone()[0]) == 20*10**12


def test_invalid_receipts_have_only_two_bounded_attempts():
    calls = []
    class Caller:
        def one(self, unit, phase, body, attempt):
            calls.append(attempt)
            return {'raw_text': '{}', 'metadata': {'finish_reason': 'stop'}}
    cfg = dict(model_id='offline', max_output_tokens=2048, api_format='responses',
               supports_structured_outputs=True, reasoning_effort='minimal')
    unit = dict(key='batch', features=[dict(feature_id='a', description='tail')])
    assert call_phase(Caller(), unit, 'primary', None, cfg) is None
    assert calls == [0, 1]
