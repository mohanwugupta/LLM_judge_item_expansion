import pandas as pd
from semantic_retraining.unified_evaluation import subset_tasks, paired_conditions


def test_missing_stimuli_are_excluded_without_substitution():
    data = pd.DataFrame([{'Premise 1': 'apple', 'Conclusion': 'pear'}, {'Premise 1': 'apple', 'Conclusion': 'unknown'}])
    result = subset_tasks({'similarity': data}, ['apple', 'pear'])
    assert len(result['similarity']) == 1
    assert result['similarity'].iloc[0]['Conclusion'] == 'pear'


def test_prespecified_comparisons_include_matched_and_expansion_not_every_cross():
    names = ['human277_restricted228_min4', 'v6277_restricted228_min4', 'v6277_expanded277_min4']
    pairs = paired_conditions(names)
    assert ('human277_restricted228_min4', 'v6277_restricted228_min4') in pairs
    assert ('v6277_restricted228_min4', 'v6277_expanded277_min4') in pairs
