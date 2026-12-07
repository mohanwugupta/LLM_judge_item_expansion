import numpy as np
import torch

from summarize_isc_training import independent_patterns, logits, rank_agreement


def test_independent_pattern_formula_retains_full_targets_and_omits_unknown_aux_rows():
    features = np.array([[1, 1], [0, 1]])
    auxiliary = np.array([[1, 0, 0, 1, 0], [0, 0, 0, 0, 0]])
    values, tasks, pairs = independent_patterns(features, np.array([0, 1]), auxiliary)
    assert values.shape == (2, 9)
    assert set(map(tuple, pairs)) == {
        (0, 0),
        (0, 1),
        (0, 32),
        (0, 33),
        (0, 34),
        (1, 1),
        (1, 34),
    }
    assert tasks.tolist() == [0, 1, 32, 32, 33, 33, 33, 34, 34]


def test_manual_forward_matches_actual_original_class_without_training():
    import isc_training

    model = isc_training.original_modules().models.ISCModel(
        device="cpu", num_objects=2, num_tasks=2, num_output=4
    )
    x = [torch.eye(2), torch.eye(2)]
    with torch.no_grad():
        torch.testing.assert_close(
            logits(model.state_dict(), *x), model(x, take_sigmoid=False), atol=0, rtol=0
        )


def test_geometry_audit_counts_undefined_pairs_instead_of_imputing():
    result = rank_agreement(
        np.array([1.0, 2.0, 3.0, np.nan]), np.array([1.0, 3.0, 2.0, 4.0])
    )
    assert result["valid_pairs"] == 3
    assert result["undefined_pairs"] == 1
    assert np.isclose(result["rho"], 0.5)
