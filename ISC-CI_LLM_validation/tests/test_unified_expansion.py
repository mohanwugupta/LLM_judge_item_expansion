import numpy as np
import pandas as pd
import pytest

from semantic_retraining.unified_expansion import contexts, auxiliary_dataset, encoder_fingerprint


def test_unified_contexts_use_semantics_only_and_preserve_locked_vocabulary():
    matrix = pd.DataFrame([[1, 0, 1], [1, 1, 0], [1, 0, 0], [1, 1, 0]],
        index=['a', 'b', 'c', 'd'], columns=['shared', 'other', 'rare'])
    restricted = contexts(matrix, [0, 1], ['one', 'two'], 1)
    expanded = contexts(matrix, range(4), list(matrix.index), 4)
    locked = contexts(matrix, range(4), list(matrix.index), 4, locked_ids=list(restricted.columns))
    assert expanded.columns.tolist() == ['shared']
    assert locked.columns.tolist() == restricted.columns.tolist()
    assert not any(c.startswith('AUX:') for c in locked)
    with pytest.raises(ValueError): contexts(matrix, [0, 1], ['one', 'two'], 1, locked_ids=['missing'])


def test_unknown_auxiliaries_have_no_fabricated_positive_training_pair():
    matrix = pd.DataFrame([[1], [1]], index=['N0', 'N1'], columns=['f'])
    auxiliary = pd.DataFrame(dict(object_id=['N0', 'N1'], size_label=[1, None], category_label=[0, None]))
    data = auxiliary_dataset(matrix, {'f': 0}, auxiliary)
    assert data.values.shape == (2, 8)
    assert data.values[1, 1:6].sum() == 0
    assert [1, 33] not in data.pairs.tolist() and [1, 34] not in data.pairs.tolist()
    assert [1, 35] in data.pairs.tolist()
    assert encoder_fingerprint(data) != encoder_fingerprint(auxiliary_dataset(matrix, {'f': 1}, auxiliary))


def test_invalid_auxiliary_values_are_rejected_not_coerced_to_truthy_labels():
    matrix = pd.DataFrame([[1]], index=['a'], columns=['f'])
    for bad in [2, .5, -1]:
        auxiliary = pd.DataFrame(dict(object_id=['a'], size_label=[bad], category_label=[0]))
        with pytest.raises(ValueError): auxiliary_dataset(matrix, {'f': 0}, auxiliary)
