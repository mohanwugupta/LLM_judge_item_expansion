import numpy as np
import pandas as pd
import pytest
import torch


def test_contribution_and_native_residual_decomposition():
    from semantic_retraining.mechanistic_nonmonotonicity import decompose
    p = np.array([.2, .6, .2]); extended = np.array([.7, .1, .2]); membership = np.array([1., 0., .3])
    r = decompose(p, extended, membership, .7, .4)
    assert sum(r['context_contributions']) == pytest.approx(r['analytic_delta'])
    assert r['native_delta'] == pytest.approx(r['analytic_delta']+r['residual_delta'], abs=1e-14)
    assert r['native_delta'] == pytest.approx(-.3)
    assert decompose(p, p, membership, .7, .7)['analytic_delta'] == 0


def test_no_undefined_posterior_is_converted_to_a_zero_effect():
    from semantic_retraining.mechanistic_nonmonotonicity import decompose
    r = decompose(np.full(3, np.nan), np.ones(3)/3, np.ones(3), .7, .5)
    assert r['status'] == 'undefined_posterior' and np.isnan(r['analytic_delta'])


def test_argument_order_does_not_determine_which_support_is_extended():
    from semantic_retraining.mechanistic_nonmonotonicity import extension_identity
    assert extension_identity([2, 4], [2], 7, 7) == dict(original_argument=2, extended_argument=1)
    assert extension_identity([2], [4, 2], 7, 7) == dict(original_argument=1, extended_argument=2)
    with pytest.raises(ValueError):
        extension_identity([2], [4], 7, 7)
    with pytest.raises(ValueError):
        extension_identity([2], [2, 4], 7, 8)


def test_context_head_invertibility_is_checked_not_assumed_information_loss():
    from semantic_retraining.mechanistic_nonmonotonicity import head_information
    rng = np.random.default_rng(33)
    w = rng.normal(size=(14, 4)); b = rng.normal(size=14); c = rng.normal(size=(8, 4))
    result = head_information(w, b, c)
    assert result['centered_rank'] == 4 and result['full_column_rank']
    assert result['maximum_recovery_error'] < 1e-12
    w[:, -1] = w[:, 0]
    result = head_information(w, b, c)
    assert not result['full_column_rank'] and result['centered_rank'] == 3


def test_native_trace_matches_the_unmodified_model_and_does_not_mutate_it():
    from semantic_retraining.mechanistic_nonmonotonicity import native_trace
    from iscci_validation.modeling import CICOModel
    torch.manual_seed(44)
    model = CICOModel(7, 5, 64, 128, 128)
    model.input_to_independent.weight.data[-1] = 0
    state = {k: v.clone() for k, v in model.state_dict().items()}
    for support in [[0], [0, 1], [0, 1, 2]]:
        result = native_trace(model, support, 4, 6)
        padded = support+[6] if len(support) == 1 else support
        with torch.no_grad():
            context = model.get_context_rep(torch.tensor([padded]))
            expected = model.get_ft_output(torch.tensor([[4]]), context).item()
        assert result['logit'] == pytest.approx(expected, abs=1e-7)
        assert result['support_cardinality'] == len(support)
        assert result['sampler_in_distribution'] == (len(support) <= 2)
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in state.items())


def test_majority_baseline_is_not_mislabelled_as_nonmonotonicity():
    from semantic_retraining.mechanistic_nonmonotonicity import majority_baseline
    r = majority_baseline(np.array([.8, .9, .7, .2]))
    assert r['constant_argument2_rate'] == 1
    assert r['item_majority_agreement'] == .75
    assert r['constant_probability'] == .65
    assert not r['demonstrates_nonmonotonic_computation']
