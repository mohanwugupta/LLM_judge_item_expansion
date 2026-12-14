import numpy as np
import pytest


def test_structured_errors_match_counts_and_e5_exact_feature_marginals():
    from semantic_retraining.functional_prediction import structured_errors
    rng = np.random.default_rng(3); x = (rng.random((40, 24)) < .3).astype(float)
    relevance = np.linspace(.1, 1, 24); groups = np.arange(24)//3
    z = structured_errors(x, relevance, groups, 12, 8, seed=9)
    assert set(z) == {'E0','E1','E2','E3','E4','E5'}
    for family in ['E1','E2','E3','E4','E5']:
        assert ((x==0)&(z[family]==1)).sum() == 12
        assert ((x==1)&(z[family]==0)).sum() == 8
    for truth in [0,1]:
        assert np.array_equal(((x==truth)&(x!=z['E4'])).sum(0), ((x==truth)&(x!=z['E5'])).sum(0))
    assert np.array_equal(x, z['E0'])
    again = structured_errors(x,relevance,groups,12,8,seed=9)
    assert all(np.array_equal(z[k],again[k]) for k in z)
    with pytest.raises(ValueError):
        structured_errors(x,relevance,groups,100000,8,seed=9)


def test_predictive_theory_fit_never_uses_heldout_queries():
    from semantic_retraining.functional_prediction import train_theory, predict_theory
    rng = np.random.default_rng(9)
    x = (rng.random((15, 12)) < .4).astype(float); z = .8*x+.1
    p = rng.dirichlet(np.ones(12), 30); exact = rng.dirichlet(np.ones(12),30)
    a = train_theory(x,z,p,exact,[0,1,2,3,4],rank=3)
    changed = x.copy(); changed[5:] = 1-changed[5:]
    b = train_theory(changed,z,p,exact,[0,1,2,3,4],rank=3)
    ap = predict_theory(a,p[:5]); bp = predict_theory(b,p[:5])
    assert set(ap) == {'T0','T1','T2','T3','T4'}
    assert all(np.array_equal(ap[k],bp[k]) for k in ap)
    assert a['queries'] == 5 and a['rank'] == 3


def test_grouped_risk_predictions_exclude_entire_condition_and_all_seeds():
    from semantic_retraining.functional_prediction import grouped_risk_prediction
    x = np.arange(24).reshape(12,2)/24; y = np.arange(12)/12
    groups = np.repeat(np.arange(3),4)
    a = grouped_risk_prediction(x,y,groups,heldout_group=2)
    changed = y.copy(); changed[groups==2] = 1000
    b = grouped_risk_prediction(x,changed,groups,heldout_group=2)
    assert np.array_equal(a['prediction'], b['prediction'])
    assert set(a['fit_groups']) == {0,1} and a['fit_rows'] == 8


def test_historical_corrections_reuse_exact_frozen_family_specific_parameters(tmp_path,monkeypatch):
    from semantic_retraining.functional_inference import application_corrections
    from semantic_retraining import mechanistic_noise as noise
    from leuven_expansion.stage1_collection import atomic_json
    atomic_json(tmp_path/'estimated_process.json',dict(family='N0'))
    atomic_json(tmp_path/'recalibration.json',dict(weights=[1.,0.,0.]))
    monkeypatch.setattr(noise,'estimate_process',lambda *a:(_ for _ in ()).throw(AssertionError('Must reuse original correction')))
    r=application_corrections(dict(kind='controlled',fit_directory=str(tmp_path)),None,None,None,None,None,None)
    assert r['process']=={'family':'N0'} and r['recalibration']==[1.,0.,0.]
