import numpy as np
import pandas as pd
import pytest


def test_behavior_uncertainty_resamples_crossed_draws_seeds_and_human_clusters():
    from semantic_retraining.mechanistic_behavior import paired_behavior
    rows = []
    for t in range(2):
        for v in range(2):
            for s in range(4):
                for i in range(8):
                    for m, value in [('a', i+.2), ('b', i)]:
                        rows.append(dict(training_draw=t, evaluation_draw=v, seed=s, item_id=str(i),
                            cluster_id=str(i//2), human=i/8, prediction=value, task='induction',
                            paper_selected=True, mechanism=m))
    r = paired_behavior(pd.DataFrame(rows), 'a', 'b', metric='mean_prediction', draws=100)
    assert r['difference'] == pytest.approx(.2)
    assert r['ci_low'] == pytest.approx(.2)
    assert r['training_corruption_draws'] == r['evaluation_corruption_draws'] == 2
    assert r['model_seeds'] == 4 and r['paired_items'] == 8


def test_undefined_constant_correlation_is_not_evidence():
    from semantic_retraining.mechanistic_behavior import paired_behavior
    f = pd.DataFrame([dict(training_draw=0, evaluation_draw=0, seed=s, item_id=str(i), cluster_id=str(i),
        human=float(i), prediction=1., task='similarity', paper_selected=True, mechanism=m)
        for s in range(4) for i in range(8) for m in ['a', 'b']])
    r = paired_behavior(f, 'a', 'b', draws=100)
    assert np.isnan(r['difference']) and np.isnan(r['p_centered_bootstrap'])


def test_native_reference_selection_reuses_only_exact_condition_and_paired_seed():
    from semantic_retraining.mechanistic_behavior import select_native_reference
    frame = pd.DataFrame([dict(family=f, seed=s, task='nonmonotonicity', dataset='original', item_id='a', prediction=s+.1)
        for f in ['v6_ISC64_Q0_native', 'v6_PCA64_Q0_native'] for s in range(4)])
    r = select_native_reference(frame, dict(environment='v6', seed=2))
    assert len(r) == 1 and r.prediction.iloc[0] == 2.1
    with pytest.raises(ValueError):
        select_native_reference(frame, dict(environment='v6', seed=5))
