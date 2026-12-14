import numpy as np
import pandas as pd


def test_paired_control_bootstrap_keeps_draw_seed_object_task_axes():
    from semantic_retraining.functional_statistics import paired_control_bootstrap
    rows=[dict(draw=d,seed=s,object=o,task=t,difference=.2) for d in range(2) for s in range(4) for o in range(5) for t in range(3)]
    r=paired_control_bootstrap(pd.DataFrame(rows),draws=100)
    assert np.isclose(r['difference'],.2) and np.isclose(r['ci_low'],.2)
    assert r['model_seeds']==4 and r['split_draws']==2 and r['object_clusters']==5 and r['task_clusters']==3
    assert r['independent_environments']==1


def test_predictive_metrics_preserve_undefined_rank_and_report_interval_coverage():
    from semantic_retraining.functional_statistics import predictive_metrics
    r=predictive_metrics(np.array([1.,1.,1.]),np.array([1.,2.,3.]),np.zeros(3),np.full(3,2.))
    assert np.isnan(r['spearman']) and r['interval_coverage']==2/3
    assert r['rmse']>0 and np.isnan(r['calibration_slope'])


def test_prediction_ridge_refuses_to_fit_with_only_one_condition_group():
    from semantic_retraining.functional_statistics import fit_risk_response
    import pytest
    with pytest.raises(ValueError):
        fit_risk_response(np.ones((4,2)),np.ones(4),['one']*4)


def test_shared_item_risk_bootstrap_keeps_pairwise_mechanism_differences():
    from semantic_retraining.functional_statistics import item_risk_bootstrap
    truth=np.full((12,5),.5)
    a=np.full_like(truth,.6); b=np.full_like(truth,.7)
    r=item_risk_bootstrap({'a':a,'b':b},truth,np.array([[5,5]]*12),list(range(5)),draws=40)
    assert r['a'].shape==(40,) and np.allclose(r['a'],.01)
    assert np.allclose(r['b']-r['a'],.03)


def test_shared_evaluation_noise_is_resampled_once_per_condition_not_per_seed():
    from semantic_retraining.functional_statistics import shared_draw_weights
    weights=shared_draw_weights(['E1','E1','E2'],[2,2,2],draws=100)
    assert np.array_equal(weights[0],weights[1])
    assert not np.array_equal(weights[0],weights[2])
    assert np.allclose(weights[0].sum(1),1)
