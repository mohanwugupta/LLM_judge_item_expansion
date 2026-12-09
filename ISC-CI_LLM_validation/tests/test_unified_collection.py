import pytest
from semantic_retraining.unified_collection import resolve_unit


def test_feature_fallback_is_bounded_and_never_manufactures_missing_labels():
    unit = {'key': 'batch', 'features': [{'feature_id': 'N1', 'description': 'HAS WINGS'}]}
    calls = []
    def failed(part, phase, prior, single=False):
        calls.append((part['key'], single)); return None
    result = resolve_unit('features', unit, failed)
    assert result['status'] == 'missing' and result['labels'] == []
    assert len(calls) == 2 and calls[-1][1]


def test_auxiliary_labels_remain_numeric_when_adjudication_is_unavailable():
    obj = {'object_id': 'N1', 'original_nova_name': 'bird', 'source_features': []}
    unit = {'key': 'aux', 'objects': [obj]}
    record = dict(object_id='N1', category_label=0, size_label=0, category_uncertain=False,
        size_uncertain=True, confidence=.5, inferred_meaning='A bird', anchor_ids=[], evidence_feature_ids=[], explanation='Original birds are small')
    def phase(part, name, prior, single=False): return {'N1': record} if name == 'primary' else None
    result = resolve_unit('auxiliary', unit, phase)
    assert result['status'] == 'complete'
    assert result['labels'][0]['size_label'] == 0 and result['labels'][0]['size_uncertain']


def test_new_twenty_dollar_scope_preserves_prior_uncertain_liability(tmp_path):
    from v6_completion_collection import ScopedJournal, BudgetStop
    old = ScopedJournal(tmp_path/'ledger.sqlite3', cap=30, run_id='prior', run_cap=10)
    old.reserve('old', 3, {'payload': 'prior'})
    new = ScopedJournal(tmp_path/'ledger.sqlite3', cap=30, run_id='unified', run_cap=20)
    new.reserve('new', 19.99, {'payload': 'new'})
    with pytest.raises(BudgetStop): new.reserve('excess', .02, {'payload': 'excess'})
    assert old.run_report()['reserved_usd'] == 3
