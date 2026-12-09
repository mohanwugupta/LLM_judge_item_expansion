import pytest
from semantic_retraining.characterization_pipeline import validate_scope, publication_member


def test_completion_gate_rejects_training_and_next_experiments():
    valid = {'new_cognitive_fits': 0, 'provider_calls': 0,
             'next_experiments_authorized': False, 'named_feature_sources': 7,
             'common_objects': 228, 'matched_objects': 277}
    validate_scope(valid)
    for key, value in [('new_cognitive_fits', 1), ('provider_calls', 1),
                       ('next_experiments_authorized', True), ('common_objects', 293)]:
        with pytest.raises(ValueError): validate_scope(dict(valid, **{key: value}))


def test_publication_excludes_pilot_copies_and_locks_not_primary_outputs():
    assert publication_member('views/v6__common228/features.csv.gz')
    assert publication_member('source_review/characterization_analysis_initial.py')
    assert not publication_member('views_initial_diagnostic/v6/summary.json')
    assert not publication_member('analysis_lock')
    assert not publication_member('budget.sqlite')
    assert not publication_member('elsewhere/.env')
