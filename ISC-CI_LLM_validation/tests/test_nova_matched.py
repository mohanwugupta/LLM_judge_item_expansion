import numpy as np
import pandas as pd
import pytest

from semantic_retraining.nova_matched import (
    matched_projection, required_stimuli, eligibility, reuse_labels, matched_dataset,
)


def test_projection_uses_only_verified_unique_common_objects():
    mapping = pd.DataFrame(dict(source_index=[2, 5, 8], include_primary=[True]*3))
    projection = pd.DataFrame(dict(current_object=['a', 'b', 'c', 'd'], original_index=[5, 2, 8, 9],
                                   independently_verified=[True, False, True, True]))
    result = matched_projection(mapping, projection)
    assert result.current_object.tolist() == ['a', 'c']
    assert result.matched_index.tolist() == [1, 2]
    projection.loc[2, 'original_index'] = 5
    with pytest.raises(ValueError): matched_projection(mapping, projection)


def test_item_coverage_checks_every_premise_query_and_context_distractor():
    row = {'Premise 1': 'a', 'Premise 2': None, 'Conclusion 1': 'b', 'Conclusion 2': 'c',
           'Distractor 1': 'd', 'Distractor 2': 'e', 'Conclusion 1 Chosen': 1., 'human': .7}
    assert required_stimuli(row) == {'a', 'b', 'c', 'd', 'e'}
    kept, missing = eligibility(row, {'a', 'b', 'c', 'd'})
    assert not kept and missing == ['e']


def test_exact_label_reuse_preserves_text_flags_and_conflicts():
    features = pd.DataFrame(dict(feature_id=['N1', 'N2', 'N3'], description=['HAS LEGS', 'has legs', 'red']))
    old = pd.DataFrame(dict(description=['has legs', 'red', 'red'], task_id=[6, 8, 12],
                           uncertain=[True, False, False], out_of_inventory=[False]*3))
    result = reuse_labels(features, old)
    assert result.reuse_status.tolist() == ['unresolved', 'exact_reuse', 'conflicting_cached_labels']
    assert result.description.tolist() == features.description.tolist()
    assert result.loc[1, 'uncertain']
    assert pd.isna(result.loc[0, 'task_id']) and pd.isna(result.loc[2, 'task_id'])


def test_auxiliary_targets_restrict_original_definitions_and_compact_name_identity():
    objects = pd.DataFrame(dict(object_id=['ISC0004', 'ISC0009'], category=['bird', 'tool'], size=[0, 1]))
    semantic = pd.DataFrame([[1, 0], [0, 1]], index=objects.object_id, columns=['f', 'g'])
    dataset = matched_dataset(semantic, {'f': 0, 'g': 1}, objects)
    assert dataset.values.shape == (2, 9)
    assert dataset.values[:, 2:4].tolist() == [[1, 0], [0, 1]]
    assert dataset.values[:, 4:7].tolist() == [[1, 0, 0], [0, 0, 1]]
    assert dataset.values[:, 7:].tolist() == np.eye(2).tolist()
    assert dataset.inputs([0])[0].shape[1] == 2
    assert dataset.feature_tasks[-7:].tolist() == [33, 33, 34, 34, 34, 35, 35]
