import numpy as np
import pytest
from iscci_validation.matched_completion import matched_columns


def test_native_retention_differs_but_shared_columns_are_identical():
    source=np.array([[1,1,0],[1,0,0],[1,0,0],[1,0,0],[0,0,0]])
    completed=np.array([[1,1,1],[1,1,1],[1,1,1],[1,1,1],[0,0,0]])
    s,c=matched_columns(source,completed,'native_retention')
    assert s.tolist()==[0] and c.tolist()==[0,1,2]
    s,c=matched_columns(source,completed,'shared_retained')
    np.testing.assert_array_equal(s,c);assert s.tolist()==[0]
    s,c=matched_columns(source,completed,'candidate_matched')
    assert s.tolist()==c.tolist()==[0,1,2]


def test_unknowns_and_misaligned_inventories_are_rejected():
    with pytest.raises(ValueError): matched_columns(np.array([[np.nan]]),np.ones((1,1)),'candidate_matched')
    with pytest.raises(ValueError): matched_columns(np.zeros((2,3)),np.zeros((2,4)),'candidate_matched')


def test_no_column_or_value_is_added_by_empty_shared_rule():
    s=np.eye(3);c=np.ones((3,3));old=s.copy()
    a,b=matched_columns(s,c,'shared_retained')
    assert len(a)==len(b)==0
    np.testing.assert_array_equal(s,old)
