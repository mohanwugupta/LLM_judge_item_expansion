import pandas as pd
import pytest
from semantic_retraining.characterization_synthesis import compare_memberships, prevalence_standardize, heldout_prevalence_baseline, _contrast


def test_expansion_comparison_aligns_ids_and_detects_only_zero_added_features():
    a = pd.DataFrame([[1, 0], [0, 1]], index=['a', 'b'], columns=['f', 'g'])
    b = pd.DataFrame([[1, 0, 0], [0, 1, 0]], index=['b', 'a'], columns=['g', 'f', 'new'])
    result = compare_memberships(a, b)
    assert result['shared_assignment_changes'] == 0
    assert result['new_positive_assignments'] == 0
    assert result['restricted_geometry_identical'] is True
    b.loc['b', 'new'] = 1
    assert compare_memberships(a, b)['new_positive_assignments'] == 1
    b.loc['a', 'new'] = 1
    assert compare_memberships(a, b)['restricted_geometry_identical'] is False


def test_prevalence_standardization_does_not_claim_unsupported_target_strata():
    a = pd.DataFrame({'prevalence': [4, 4, 32], 'bridge': [0., 0., 1.]})
    b = pd.DataFrame({'prevalence': [4, 32], 'bridge': [0., 1.]})
    estimate = prevalence_standardize(a, b, 'bridge')
    assert estimate['standardized_mean'] == pytest.approx(.5)
    assert estimate['target_covered_fraction'] == 1
    missing = prevalence_standardize(a[a.prevalence.eq(4)], b, 'bridge')
    assert missing['target_covered_fraction'] == .5


def test_prevalence_baseline_never_uses_test_fold_targets():
    frame = pd.DataFrame({'target_feature_id': ['f']*4, 'fold': [0, 0, 1, 1],
                          'truth': [0, 0, 1, 0]})
    result = heldout_prevalence_baseline(frame)
    assert result.loc[result.fold.eq(0), 'baseline_probability'].tolist() == [.5, .5]
    changed = frame.copy(); changed.loc[changed.fold.eq(0), 'truth'] = 1
    revised = heldout_prevalence_baseline(changed)
    assert revised.loc[revised.fold.eq(0), 'baseline_probability'].tolist() == [.5, .5]
    assert result.baseline_logloss.notna().all()


def test_existing_paper_statistic_contrast_is_retained_and_correctly_reversed():
    frame = pd.DataFrame([dict(condition_a='b', condition_b='a', metric='paper_statistic',
        task='similarity', dataset='source', difference_a_minus_b=-.2, ci_low=-.3, ci_high=-.1)])
    result = _contrast(frame, 'a', 'b', 'A minus B')
    assert len(result) == 1
    assert result.difference_a_minus_b.iloc[0] == pytest.approx(.2)
    assert result.ci_low.iloc[0] == pytest.approx(.1)
    with pytest.raises(ValueError): _contrast(frame, 'a', 'missing', 'missing')
