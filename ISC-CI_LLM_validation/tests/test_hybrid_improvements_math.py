import numpy as np
import pytest
import torch

from semantic_retraining.hybrid_improvements_math import (
    pooled_input, collision_bound, reconstruction, fit_recalibration,
    calibrated_probability, covariance_weight, adaptive_weights, gate_inputs,
)


def test_pooling_permutation_padding_cardinality_and_equivalence():
    z=torch.tensor([[1.,3.],[3.,1.],[0.,0.]])
    s=torch.tensor([[0,1],[1,0],[0,2]])
    p=pooled_input(z,s,'product');d=pooled_input(z,s,'dispersion')
    assert torch.equal(p[0],p[1])
    assert torch.equal(p[2],torch.tensor([1.,3.,1.,9.,.5]))
    assert torch.allclose(p[:2,2:4],p[:2,:2]**2-d[:2,2:4]**2/4)
    assert torch.equal(pooled_input(z,s,'native'),z[s].mean(1))
    assert pooled_input(z,s,'cardinality')[-1,-1]==.5
    with pytest.raises(ValueError):pooled_input(z,torch.tensor([[2,2]]),'product')


def test_exact_collision_has_positive_error_but_binary_mean_retains_conjunction():
    assert np.isclose(collision_bound([0,1],[1,0]),.25)
    x=np.array([[1,0,1],[1,1,0]])
    assert np.array_equal(x.mean(0)==1,x.prod(0).astype(bool))


def test_nested_reconstruction_has_disjoint_objects_and_bounded_outputs():
    rng=np.random.default_rng(4);z=rng.normal(size=(30,4));x=(z[:,:2]>0).astype(float)
    r=reconstruction(z,x,seed=3,folds=3)
    assert r['known'].shape==x.shape and np.isfinite(r['oof']).all()
    assert ((r['oof']>=0)&(r['oof']<=1)).all()
    assert len(set(r['fold']))==3
    for train,test in r['splits']:assert not set(train)&set(test)


def test_same_information_and_identity_recalibration():
    m=np.array([[.2,.8],[.4,.6]]);h=np.array([0.,1.])
    assert np.allclose(calibrated_probability(m,h,[1,0,0]),m)
    y=np.array([[0.,1.],[0.,1.]])
    weights=fit_recalibration(m,h,y,l2=.01)
    assert len(weights)==3 and np.isfinite(weights).all()
    with pytest.raises(ValueError):gate_inputs(m,h,np.zeros((3,2)))


def test_covariance_rule_handles_correlated_errors_and_equal_channels():
    a=np.array([.8,.6,.4,.2]);b=a.copy();y=np.array([1,1,0,0.])
    assert covariance_weight(a,b,y)==.5
    assert np.isclose(covariance_weight(y,b,y),1)
    assert np.isclose(covariance_weight(a,y,y),0)
    h=np.array([.1,.8]);weights=adaptive_weights(h,np.array([.1,.3,.6,.9]))
    assert np.array_equal(weights,[.1,.9])
    assert np.isnan(adaptive_weights(np.array([np.nan]),np.ones(4)))[0]


def test_vectorized_ridge_matches_existing_nested_object_probe():
    from semantic_retraining.foundations_probes import nested_readout
    rng=np.random.default_rng(3);z=rng.normal(size=(30,4));x=rng.integers(2,size=(30,3)).astype(float)
    old,fold,alpha=nested_readout(z,x,seed=6,folds=3);new=reconstruction(z,x,seed=6,folds=3)
    assert np.allclose(new['oof'],np.clip(old,0,1),atol=1e-5)
    assert np.array_equal(new['fold'],fold) and np.array_equal(new['alpha'],alpha)


def test_paired_episode_bootstrap_is_reproducible_and_retains_pairing():
    from semantic_retraining.hybrid_improvements_analysis import episode_difference
    a=episode_difference(np.ones((4,12))*.1,draws=100);b=episode_difference(np.ones((4,12))*.1,draws=100)
    assert a==b and np.isclose(a['ci_low'],.1) and np.isclose(a['ci_high'],.1)
