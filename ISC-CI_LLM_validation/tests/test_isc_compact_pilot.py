import numpy as np
import pandas as pd
from semantic_retraining.compact_pilot import select_features, validate_selections
import pytest


def test_support_rule_counts_objects_not_response_frequency():
    x=pd.DataFrame({'a':[1,1,1,1,0],'b':[1,0,0,0,0],'c':[1,1,1,1,1]})
    before=x.copy()
    selected=select_features(x,7)
    assert selected['support_ge4']==['a','c']
    assert len(selected['random_matched'])==2
    assert selected['random_matched']==[c for c in x if c in selected['random_matched']]
    pd.testing.assert_frame_equal(x,before)


def test_random_rule_is_reproducible_and_size_matched():
    x=pd.DataFrame(np.random.default_rng(8).integers(0,2,(20,70)),columns=list(map(str,range(70))))
    a=select_features(x,123);b=select_features(x,123)
    assert a==b and len(a['support_ge4'])==len(a['random_matched'])


def test_external_selections_cannot_replace_references_or_change_column_order():
    x = pd.DataFrame({'a':[1], 'b':[0]})
    assert validate_selections({'new_rule':['a','b']},x)=={'new_rule':['a','b']}
    for selection in [{'v3_B_existing_seed0':['a']},{'new_rule':['b','a']},
                      {'new_rule':['unknown']},{'new_rule':['a','a']}]:
        with pytest.raises(ValueError):validate_selections(selection,x)
