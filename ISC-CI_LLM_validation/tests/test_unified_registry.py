import numpy as np
import pandas as pd
from semantic_retraining.unified_registry import deduplicate, matching_semantic_signature, context_diagnostics, display_names


def test_registry_deduplicates_only_identical_training_identity():
    rows = [dict(id='B5', signature='a'), dict(id='D1', signature='a'), dict(id='D3', signature='b')]
    result = deduplicate(rows)
    assert len(result) == 2 and result[0]['aliases'] == ['B5', 'D1']


def test_encoder_reuse_requires_complete_targets_order_and_native_settings():
    expected = dict(target_sha256='x', seed=0, objects=['a', 'b'], feature_ids=['f', 'g'])
    assert matching_semantic_signature(expected, dict(expected))
    assert not matching_semantic_signature(expected, dict(expected, target_sha256='y'))
    assert not matching_semantic_signature(expected, dict(expected, objects=['b', 'a']))


def test_exposure_reports_singletons_without_changing_cutoff():
    matrix = pd.DataFrame(np.array([[1, 1], [0, 1], [0, 0]], np.int8), columns=['single', 'shared'])
    report = context_diagnostics(matrix)
    assert report['singleton_features'] == 1
    assert report['expected_episodes_per_feature'] == 400*1024/2
    assert report['feature_prevalence'] == [1, 2]


def test_expanded_names_use_original_identity_when_no_context_alias_exists():
    roster = pd.DataFrame(dict(object_id=['a', 'b'], display_name=['apple', 'pear'], legacy_current_object=['apple', np.nan]))
    assert display_names(roster) == ['apple', 'pear']
