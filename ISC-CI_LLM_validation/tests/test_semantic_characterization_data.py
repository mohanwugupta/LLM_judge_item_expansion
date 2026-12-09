import numpy as np
import pandas as pd
import pytest
from semantic_retraining.characterization_data import project, content_groups


def test_projection_is_identity_ordered_and_does_not_impute_unknown_rows():
    x = pd.DataFrame([[1, 0], [0, 1]], index=['apple', 'pear'], columns=['f', 'g'])
    assert project(x, ['pear', 'apple']).index.tolist() == ['pear', 'apple']
    with pytest.raises(ValueError): project(x, ['apple', 'missing'])
    with pytest.raises(ValueError): project(x, ['apple', 'apple'])


def test_human_numeric_task_ids_are_not_automatically_given_collection_semantics():
    assert content_groups(5, original_numeric=True) == ['unknown_original_numeric']
    assert content_groups(5) == ['behavioral']
    assert set(content_groups(24)) == {'functional', 'situational'}


def test_empty_projection_preserves_known_negatives_and_feature_ids():
    x = pd.DataFrame([[1, 0], [0, 1]], index=['a', 'b'], columns=['f', 'g'])
    result = project(x, ['a'])
    assert result.columns.tolist() == ['f', 'g'] and result.iloc[0].tolist() == [1, 0]
