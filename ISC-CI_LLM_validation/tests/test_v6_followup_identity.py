import pandas as pd
from semantic_retraining.v6_followup_identity import identity_flags


def test_identical_strings_do_not_silently_verify_a_polysemous_object():
    mapping = pd.DataFrame(dict(source_name=['plane', 'bee', 'axe'], status=['exact']*3))
    objects = pd.DataFrame(dict(identity_reviewed=[True, True, False]))
    result = identity_flags(mapping, objects)
    assert result.include_primary.tolist() == [False, True, False]
    assert 'polysem' in result.reason.iloc[0]
    assert 'unverified' in result.reason.iloc[2]
