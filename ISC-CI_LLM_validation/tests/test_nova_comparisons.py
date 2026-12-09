import numpy as np
import pandas as pd
import pytest

from semantic_retraining.nova_comparisons import remap_probes, verify_common_items, primary_pairs, primary_conditions, freeze_protocol


def test_historical_probe_padding_and_objects_are_remapped_by_identity():
    probes = dict(contexts=np.array([[0, 2], [0, 1]]), query_objects=np.array([0, 1]),
        rdm_indices=np.array([0, 1]), context_dependent_rdm_indices=np.array([1]))
    result = remap_probes(probes, ['cat', 'dog'], ['mouse', 'dog', 'cat'])
    assert result['contexts'].tolist() == [[2, 3], [2, 1]]
    assert result['query_objects'].tolist() == [2, 1]
    assert probes['contexts'].tolist() == [[0, 2], [0, 1]]
    with pytest.raises(ValueError): remap_probes(probes, ['cat', 'dog'], ['cat', 'mouse'])


def test_item_alignment_checks_human_values_and_selection_not_only_count():
    reference = pd.DataFrame(dict(task=['thematic'], dataset=['thematic'], item_id=['a'], human=[.8], paper_selected=[True]))
    prediction = reference.assign(condition='nova_min4', seed=0)
    verify_common_items(prediction, reference)
    for key, value in [('item_id', 'b'), ('human', .2), ('paper_selected', False)]:
        wrong = prediction.copy(); wrong[key] = value
        with pytest.raises(ValueError): verify_common_items(wrong, reference)


def test_nova_primary_pairs_preserve_cutoff_and_include_human_and_random_controls():
    assert ('nova_min4', 'historical_human_min4') in primary_pairs()
    assert ('nova_min1', 'v6_k10_random_min1') in primary_pairs()
    assert ('nova_min1', 'nova_min4') in primary_pairs()
    assert len(primary_conditions()) == 12
    assert len(primary_pairs()) == len(set(primary_pairs()))


def test_protocol_replay_normalizes_json_tuple_representation_but_rejects_changes(tmp_path):
    path = tmp_path/'protocol.json'
    protocol = {'pairs': [('nova_min4', 'released')], 'seed': 1}
    freeze_protocol(path, protocol); freeze_protocol(path, protocol)
    with pytest.raises(ValueError): freeze_protocol(path, dict(protocol, seed=2))
