import pandas as pd
from semantic_retraining.v6_followup_missingness import recall_bounds


def test_unknown_outcomes_widen_recall_bounds_instead_of_becoming_negatives():
    f = pd.DataFrame(dict(final_status=['positive', 'positive', 'missing', 'uncertain'],
                          weight=[1., 1., 2., 3.], source_positive=[False]*4,
                          k10=[True, False, False, True]))
    r = recall_bounds(f, 'k10')
    assert r['known_positive_recall'] == .5
    assert r['all_unknown_outcomes_lower'] == .25
    assert r['all_unknown_outcomes_upper'] == .8
