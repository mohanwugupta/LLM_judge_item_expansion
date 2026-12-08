import pandas as pd
import pytest
from v6_completion_results import completed_presence


def test_only_explicit_positives_add_presence_and_uncertainty_is_separate():
    original=pd.DataFrame([[1,0],[0,0]],index=['A','B'],columns=['f','g'])
    predictions=pd.DataFrame(dict(object_id=['A','B','B'],feature_id=['g','f','g'],
                                  final_status=['positive','negative','uncertain']))
    updated,codes=completed_presence(original,predictions)
    assert updated.values.tolist()==[[1,1],[0,0]]
    assert codes.values.tolist()==[[1,2],[3,4]]
    assert original.values.tolist()==[[1,0],[0,0]]


def test_missing_is_not_a_negative_and_duplicates_are_rejected():
    original=pd.DataFrame([[0]],index=['A'],columns=['f'])
    p=pd.DataFrame(dict(object_id=['A'],feature_id=['f'],final_status=['missing']))
    _,codes=completed_presence(original,p)
    assert codes.iloc[0,0]==5
    with pytest.raises(ValueError):completed_presence(original,pd.concat([p,p]))


def test_completion_cannot_overwrite_existing_positive_or_change_feature_ids():
    original=pd.DataFrame([[1]],index=['A'],columns=['f'])
    p=pd.DataFrame(dict(object_id=['A'],feature_id=['f'],final_status=['negative']))
    with pytest.raises(ValueError):completed_presence(original,p)
    p.feature_id='unknown'
    with pytest.raises(ValueError):completed_presence(original,p)
