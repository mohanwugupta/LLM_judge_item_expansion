import numpy as np
import pytest

from audit_v5_consolidation import verify_clusters


def test_audit_checks_internal_pairs_not_only_cluster_edges():
    e = np.array([[1., 0.], [.9, .43589], [.62, .7846]])
    with pytest.raises(ValueError, match='embedding'):
        verify_clusters([[0, 1, 2]], ['alpha', 'beta', 'gamma'], e, np.eye(3), .8, 0.)


def test_audit_rejects_unsafe_pair_even_with_high_embedding_similarity():
    with pytest.raises(ValueError, match='safety'):
        verify_clusters([[0, 1]], ['metal', 'steel'], np.ones((2, 1)), np.ones((2, 1)), .8, 0.)


def test_audit_accepts_disjoint_profile_only_when_profile_gate_is_off():
    e = np.ones((2, 1))
    assert verify_clusters([[0, 1]], ['furry', 'hairy'], e, np.eye(2), .8, 0.) == 1
    with pytest.raises(ValueError, match='profile'):
        verify_clusters([[0, 1]], ['furry', 'hairy'], e, np.eye(2), .8, .5)
