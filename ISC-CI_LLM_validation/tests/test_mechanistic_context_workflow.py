import numpy as np
import pytest


def test_actual_probability_roundtrip_uses_each_models_own_head():
    from semantic_retraining.mechanistic_context import recover_context
    from scipy.special import softmax
    rng = np.random.default_rng(4)
    w = rng.normal(size=(12, 3)); b = rng.normal(size=12); c = rng.uniform(size=(7, 3))
    p = softmax(c@w.T+b, axis=1).astype(np.float32)
    recovered, info = recover_context(w, b, p)
    assert np.max(abs(recovered-c)) < 2e-6
    assert info['zero_probability_cells'] == 0
    assert info['projected_to_nonnegative_context']
    changed, _ = recover_context(w, b+np.arange(12)*.1, p)
    assert not np.allclose(recovered, changed)
    with pytest.raises(ValueError, match='rank'):
        recover_context(np.ones_like(w), b, p)


def test_prospective_selection_excludes_original_and_balances_stable_directions():
    from semantic_retraining.mechanistic_context import select_novel
    candidates = np.array([[0, 1, 2], [0, 2, 3], [1, 2, 3], [1, 3, 0], [2, 3, 0]])
    native = np.array([[.1, .2, -.1, -.2, .1]]*4)
    analytic = np.array([[-.1, .1, -.1, -.1, -.1]]*4)
    rows = select_novel(candidates, native, analytic, excluded={(0, 1, 2)}, maximum=4)
    assert len(rows) == 4
    assert {r['direction'] for r in rows} == {'increase', 'decrease'}
    assert all(tuple(candidates[r['candidate_index']]) != (0, 1, 2) for r in rows)
    assert all(r['seed_direction_agreement'] >= .75 for r in rows)
    assert sum(r['direction'] == 'increase' for r in rows) == 2
