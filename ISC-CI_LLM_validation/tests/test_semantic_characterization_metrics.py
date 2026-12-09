import itertools
import numpy as np
import pytest
from semantic_retraining.characterization_metrics import (
    binary_matrix, pairwise_maxent, triple_information, feature_pairs, pair_statistics,
    object_geometry, global_structure, context_samples, prevalence_bins,
)


def test_binary_integrity_rejects_missing_and_nonbinary():
    for values in [[[0, np.nan]], [[0, 2]]]:
        with pytest.raises(ValueError): binary_matrix(values)


def test_parity_matches_all_pairs_but_has_one_bit_connected_information():
    independent = np.full(8, 1/8)
    parity = np.array([1/4 if sum(v) % 2 == 0 else 0 for v in itertools.product([0, 1], repeat=3)])
    q, error = pairwise_maxent(parity)
    assert np.allclose(q, independent) and error < 1e-10
    assert triple_information(independent)['connected_bits'] == pytest.approx(0, abs=1e-10)
    assert triple_information(parity)['connected_bits'] == pytest.approx(1)


def test_pairwise_ising_can_have_cmi_and_conjunction_without_connected_information():
    cells = np.array(list(itertools.product([0, 1], repeat=3)))
    p = np.exp(1.5*(cells[:, 0]*cells[:, 1]+cells[:, 1]*cells[:, 2])); p /= p.sum()
    result = triple_information(p)
    assert result['connected_bits'] < 1e-9
    assert result['conditional_mi_bits'] > .001 and result['triple_positive'] > .1


def test_category_confound_removed_by_conditional_covariance():
    x = np.array([[0, 0], [0, 0], [1, 1], [1, 1]])
    result = pair_statistics(x, np.array([[0, 1]]), np.array(['a', 'a', 'b', 'b']))
    assert result['covariance'][0] == .25
    assert result['category_covariance'][0] == 0


def test_stratified_pairs_are_unique_and_weights_recover_population_size():
    x = np.ones((20, 12), int); x[:18, :4] = 0; x[:10, 4:8] = 0
    pairs, labels, weights, populations = feature_pairs(x.sum(0), 3, 2)
    assert len({tuple(v) for v in pairs}) == len(pairs)
    assert all(a < b for a, b in pairs)
    assert weights.sum() == pytest.approx(12*11/2)
    assert np.array_equal(pairs, feature_pairs(x.sum(0), 3, 2)[0])


def test_empty_object_similarities_are_undefined_not_silently_zero():
    result = object_geometry(np.array([[1, 0], [1, 1], [0, 0]]))
    assert np.isnan(result['cosine'][0, 2])
    assert result['jaccard'][0, 1] == .5


def test_exact_duplicate_features_are_reported_without_semantic_merge():
    x = np.array([[1, 1, 0], [0, 0, 1], [1, 1, 1]])
    summary, spectrum, duplicates = global_structure(x)
    assert summary['duplicate_columns'] == 1
    assert len(duplicates) == 2
    assert summary['effective_dimension'] <= 2


def test_support_ambiguity_is_not_a_sampler_correct_posterior():
    x = np.array([[1, 1], [1, 0], [0, 1]])
    result = context_samples(x, 20, seed=5)
    assert (result.compatible_contexts >= 1).all()
    assert (result.actual_support <= result.requested_support).all()
    assert (result.query_entropy_bits >= 0).all()
    assert result.equals(context_samples(x, 20, seed=5))


def test_prevalence_boundaries_are_frozen():
    assert prevalence_bins(np.array([1, 3, 4, 15, 16])).tolist() == [0, 0, 1, 1, 2]
