import pytest

from v5_consolidation_comparison_v2 import safe_pair


@pytest.mark.parametrize('left,right', [
    ('made of metal', 'made of steel'),
    ('often made of metal', 'often made of steel'),
    ('has a big tail', 'has a long tail'),
    ('small', 'tiny'),
    ('lives in water', 'lives on water'),
    ('laid eggs', 'lays eggs'),
    ('usually wooden', 'wooden'),
    ('can swim', 'swim'),
    ('has a tail', 'has no tail'),
])
def test_preserve_material_degree_dimension_location_tense_and_qualifiers(left, right):
    assert not safe_pair(left, right)


@pytest.mark.parametrize('left,right', [
    ('made of wood', 'wooden'),
    ('found in a kitchen', 'found in the kitchen'),
    ('furry', 'hairy'),
    ('has a bib front', 'a bib front'),
])
def test_safe_surface_variants_are_still_candidates(left, right):
    assert safe_pair(left, right)
