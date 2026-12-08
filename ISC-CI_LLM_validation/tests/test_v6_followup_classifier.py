import numpy as np
from semantic_retraining.v6_followup_classifier import select_threshold, screening_metrics


def test_development_threshold_meets_target_without_test_outcomes():
    y = np.array([1, 1, 1, 1, 0, 0])
    score = np.array([.9, .8, .7, .6, .65, .1])
    threshold = select_threshold(y, score, .95)
    assert threshold == .6
    metrics = screening_metrics(y, score, threshold)
    assert metrics['sensitivity'] == 1
    assert metrics['specificity'] == .5
    assert metrics['forward_fraction'] == 5 / 6


def test_no_positive_development_labels_is_not_a_screening_threshold():
    import pytest
    with pytest.raises(ValueError): select_threshold(np.zeros(4), np.arange(4), .95)
