import numpy as np
import pandas as pd
import pytest
import torch
from semantic_retraining.foundations_math import (compress, target_gram, exclude_targets,
    object_folds, match_moments, PosteriorHybrid, factorial_bootstrap, finite_macro,semantic_kernel,mixed_membership)


def test_semantic_informed_extension_preserves_padding_and_native_limit():
    k=semantic_kernel(np.eye(4),2)
    assert np.allclose(k.sum(1),1) and np.all(k.diagonal()==0)
    x=np.array([[1,0],[1,1],[0,1],[0,1]])
    assert np.allclose(mixed_membership([.25,.75],x,k,0),[.25,1,.75,.75,0])
    p=mixed_membership([.25,.75],x,k,.5)
    assert p[-1]==0 and ((p>=0)&(p<=1)).all()


def test_compression_geometry_reproducibility_and_task_unfolding():
    rng=np.random.default_rng(4);x=rng.normal(size=(10,20))
    p=compress(x,'PCA',4,2)
    u,s,v=np.linalg.svd(x-x.mean(0),full_matrices=False)
    assert np.allclose(p@p.T,(u[:,:4]*s[:4])@(u[:,:4]*s[:4]).T)
    assert np.array_equal(compress(x,'RP',4,2),compress(x,'RP',4,2))
    assert not np.array_equal(compress(x,'RP',4,2),compress(x,'RP',4,3))
    values=np.array([[1,0,1],[0,1,1]]);tasks=np.array([0,1,2]);pairs=np.array([[0,0],[0,2],[1,1],[1,2]])
    unfolded=np.zeros((2,3,3))
    for o,t in pairs:unfolded[o,t]=values[o]*(tasks==t)/np.sqrt(len(pairs))
    assert np.allclose(target_gram(values,tasks,pairs),unfolded.reshape(2,-1)@unfolded.reshape(2,-1).T)


def test_leakage_exclusion_and_disjoint_objects():
    x=np.array([[1,1,0],[0,0,1],[1,1,1]])
    kept=exclude_targets(x,0,.9)
    assert kept.tolist()==[2]
    for train,test in object_folds(20,5,3):assert not set(train)&set(test)
    a=np.arange(24.).reshape(6,4);b=a/10+.2
    matched=match_moments(a,b)
    assert np.isclose(matched.mean(),b.mean()) and np.isclose(matched.std(),b.std())


def test_hybrid_exact_analytic_membership_and_padding():
    class Network:
        def eval(self):return self
        def get_context_rep(self,s):return torch.zeros(len(s),2)
        def context_to_task_output(self,c):return torch.tensor([[0.,np.log(3.)]]).repeat(len(c),1)
    h=PosteriorHybrid(Network(),np.array([[1,0],[1,1],[0,1]]),['a','b'])
    logits=h.get_ft_output(torch.tensor([[0,1,2,3]]),h.get_context_rep(torch.tensor([[0,3]])))
    assert np.allclose(torch.sigmoid(logits).numpy().ravel(),[.25,1-1e-7,.75,1e-7],atol=1e-7)
    with pytest.raises(ValueError):PosteriorHybrid(Network(),np.ones((3,2)),['a','a'])


def test_four_cell_interaction_and_missing_statistics():
    # Shape: matrix draw, seed, item. AA is genuinely shared across draws.
    human=np.arange(8.)
    aa=np.tile(human,(4,1));ra=np.tile(human+1,(3,4,1));ar=np.tile(human+2,(3,4,1));rr=np.tile(human+2,(3,4,1))
    r=factorial_bootstrap(aa,ra,ar,rr,human,np.arange(8),100,2,metric='mean')
    assert r['interaction']==-1 and r['ci_low']==-1 and r['ci_high']==-1
    assert r['shared_reference_matrices']==1
    assert finite_macro([np.nan,.6,.4])==(.5,2)
    value,n=finite_macro([np.nan]);assert np.isnan(value) and n==0


def test_nearly_constant_correlations_are_not_silently_zero_or_missing():
    h=np.arange(6.);a=np.tile(10.+h*1e-10,(4,1));b=np.tile(a,(3,1,1))
    r=factorial_bootstrap(a,b,b,b,h,np.arange(6),100,2)
    assert abs(r['AA']-1)<1e-6
    constant=np.ones_like(b)
    r=factorial_bootstrap(a,b,b,constant,h,np.arange(6),100,2)
    assert np.isnan(r['interaction']) and r['status']=='undefined_cell_statistic'
