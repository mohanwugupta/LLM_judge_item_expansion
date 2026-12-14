import pytest


def test_prediction_record_requires_falsifiable_prospective_design_and_provenance():
    from semantic_retraining.mechanistic_predictions import validate_prediction
    with pytest.raises(ValueError, match='Missing'):
        validate_prediction({'family': 'information_quality'})
    record = dict(family='information_quality', scientific_question='q', competing_accounts='a versus b',
        manipulation='show reliable versus noisy property cues', candidate_stimuli='a,b,q',
        predictions='model probabilities', predicted_effect=.02, environmental_statistics='shared=3',
        seed_robustness=.75, confounds='familiarity', behavioral_measure='strength rating',
        falsification='opposite-signed paired effect', provenance='frozen file', new_responses_collected=False)
    assert validate_prediction(record) == record
    with pytest.raises(ValueError, match='responses'):
        validate_prediction(dict(record, new_responses_collected=True))
