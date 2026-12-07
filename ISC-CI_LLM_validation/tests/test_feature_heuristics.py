import numpy as np
import pandas as pd
import pytest

from semantic_retraining.feature_heuristics import eligible_features, sample_features


def fixture():
    x = pd.DataFrame({'a': [1, 1, 0, 0], 'b': [0, 0, 1, 0],
                      'c': [0, 0, 0, 1], 'd': [1, 0, 0, 0]})
    labels = pd.DataFrame({'description': ['has fur', 'is red', 'is hard',
                                          'one two three four five six seven eight nine'],
                           'task_id': [0, 1, 2, 0]}, index=x.columns)
    return x, labels


def test_concise_filter_and_input_preservation():
    x, labels = fixture()
    before = x.copy(deep=True)
    assert eligible_features(x, labels, concise=True) == ['a', 'b', 'c']
    pd.testing.assert_frame_equal(x, before)


def test_coverage_and_reproducible_original_column_order():
    x, labels = fixture()
    ids, audit = sample_features(x, labels, 3, 12, 'concise_coverage')
    assert ids == ['a', 'b', 'c']
    assert audit['empty_objects'] == 0 and audit['missing_tasks'] == []
    assert sample_features(x, labels, 3, 12, 'concise_coverage')[0] == ids


def test_infeasible_coverage_is_reported_not_manufactured():
    x, labels = fixture()
    ids, audit = sample_features(x, labels, 1, 12, 'concise_coverage')
    assert len(ids) == 1 and audit['empty_objects'] > 0
    assert audit['missing_tasks']
    with pytest.raises(ValueError):
        sample_features(x, labels, 5, 12, 'uniform')


def test_random_and_soft_rules_are_size_matched_and_seeded():
    x, labels = fixture()
    for rule in ['uniform', 'concise_uniform', 'concise_coverage_soft']:
        a, _ = sample_features(x, labels, 2, 9, rule)
        b, _ = sample_features(x, labels, 2, 9, rule)
        assert a == b and len(a) == 2
        assert a == [f for f in x if f in a]


def test_deduplication_does_not_merge_different_membership_or_task():
    x = pd.DataFrame({'a':[1,0], 'b':[1,0], 'c':[0,1], 'd':[1,0]})
    labels = pd.DataFrame({'description':['Has fur',' has  fur ','has fur','has fur'],
                           'task_id':[0,0,0,1]}, index=x.columns)
    assert eligible_features(x,labels) == ['a','c','d']
