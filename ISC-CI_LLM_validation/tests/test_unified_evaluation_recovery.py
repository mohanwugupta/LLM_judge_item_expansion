import pandas as pd
import pytest
from semantic_retraining.unified_evaluation_recovery import control_protocol, validate_control_tables


def test_reconstructed_control_protocol_is_explicitly_posthoc_and_has_actual_counts():
    record = {'encoders': [{'condition': 'human277', 'seed': seed} for seed in range(4)]}
    result = control_protocol(record)
    assert result['reconstructed_after_execution'] is True
    assert result['control_adaptations'] == 12
    assert result['behavior']['criterion'] == .18
    assert result['behavior']['noise_repeats'] == 71
    assert result['no_training_or_paid_calls'] is True


def test_summary_csv_alone_is_not_a_completed_control_report():
    expected = [('human277', seed) for seed in range(4)]
    summary = pd.DataFrame([dict(condition='human277', measure=m) for m in ['rt', 'error']])
    per_seed = pd.DataFrame([dict(condition='human277', seed=0, measure='rt')])
    with pytest.raises(ValueError, match='Incomplete'):
        validate_control_tables(summary, per_seed, expected)


def test_all_expected_control_seeds_and_measures_are_required():
    expected = [('human277', seed) for seed in range(4)]
    summary = pd.DataFrame([dict(condition='human277', measure=m) for m in ['rt', 'error']])
    per_seed = pd.DataFrame([dict(condition=c, seed=s, measure=m) for c, s in expected for m in ['rt', 'error']])
    validate_control_tables(summary, per_seed, expected)
    with pytest.raises(ValueError, match='Duplicate'):
        validate_control_tables(summary, pd.concat([per_seed, per_seed.iloc[:1]]), expected)
