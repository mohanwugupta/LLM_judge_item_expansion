import pytest
from v5_consolidation_comparison_v3 import safe_pair


@pytest.mark.parametrize('left,right', [
    ('often made of metal and wood', 'often made of metal or wood'),
    ('used to tighten and loosen things', 'used to tighten or loosen things'),
    ('wooden if decorated', 'wooden'),
    ('has a tail', 'has no tail'),
    ('made of steel', 'made of metal'),
])
def test_logical_scope_and_previous_safety_constraints(left, right):
    assert not safe_pair(left, right)


def test_keeps_surface_equivalence_candidate():
    assert safe_pair('it is often used in folk music', 'it’s often used in folk music')
