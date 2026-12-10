import numpy as np
import pandas as pd
import pytest
from semantic_retraining.causal_interventions import (select_inventory, selection_diagnostics,
    randomize_completion, validate_null, exact_information, monte_carlo_information)


def test_information_independent_sampler_agrees_with_exact_expectation():
    x=np.array([[1,1,0],[1,1,1],[1,0,1],[1,0,1],[0,1,1],[0,1,0]],int)
    result=monte_carlo_information(x,8192,31)
    assert result['passed']
    for row in result['comparisons']:
        assert abs(row['estimate']-row['exact'])<=row['tolerance']


def test_swap_kernel_matches_existing_implementation_under_identical_strata():
    from semantic_retraining.v6_training import random_completion
    from semantic_retraining.causal_interventions import null_strata
    rng=np.random.default_rng(17);x=rng.random((12,18))<.4;base=np.zeros_like(x);pool=np.ones_like(x)
    domain=np.repeat([0,1],6);category=np.tile(np.repeat(['a','b'],3),2);task=np.arange(18)%3
    for family in ['B1','B2']:
        rows,cols=null_strata(domain,category,task,x,family)
        old,audit=random_completion(x,pool,7,2,5000,row_weights=rows,column_groups=cols)
        new,record=randomize_completion(x,base,pool,domain,category,task,family,7,2,5000)
        assert np.array_equal(old,new)
        assert audit['accepted_swaps']==record['accepted_swaps']


def test_selection_keeps_columns_and_matches_available_prevalence_bins():
    rng=np.random.default_rng(3);x=pd.DataFrame((rng.random((12,40))<.5).astype(int))
    ref=x.iloc[:,:8];cats=np.array(['a']*6+['b']*6)
    ids=select_inventory(x,ref,cats,'A3',19,bins=[0,4,8,12])
    assert len(ids)==8 and len(set(ids))==8
    assert set(ids)<=set(x.columns)
    d=selection_diagnostics(x[ids],ref,cats,bins=[0,4,8,12])
    assert d['prevalence_histogram_exact']
    assert np.array_equal(x[ids].values,x.loc[:,ids].values)


def test_impossible_matching_is_not_fabricated():
    x=pd.DataFrame(np.eye(6,dtype=int));reference=pd.DataFrame(np.ones((6,3),int))
    with pytest.raises(ValueError):select_inventory(x,reference,['a']*6,'A3',1,bins=[0,2,6])


@pytest.mark.parametrize('family',['B1','B2'])
def test_null_preserves_fixed_source_pool_nested_task_and_category_counts(family):
    rng=np.random.default_rng(9);x=rng.random((16,20))<.45;base=x&(rng.random(x.shape)<.1)
    pool=~base;domain=np.arange(16)%2;category=np.arange(16)//4;task=np.arange(20)%2
    y,audit=randomize_completion(x,base,pool,domain,category,task,family,15,swaps_per_edge=2,max_proposals=5000)
    d=validate_null(x,y,base,pool,domain,category,task,family)
    assert d['hard_constraints_valid']
    assert audit['accepted_swaps']>0
    assert not np.array_equal(x,y)
    yy,_=randomize_completion(x,base,pool,domain,category,task,family,15,swaps_per_edge=2,max_proposals=5000)
    assert np.array_equal(y,yy)
    other,_=randomize_completion(x,base,pool,domain,category,task,family,16,swaps_per_edge=2,max_proposals=5000)
    assert not np.array_equal(other,y)


def test_exact_information_matches_enumeration_and_query_baseline():
    from semantic_retraining.experience_math import Experience,entropy
    x=np.array([[1,1],[1,1],[1,1],[1,0],[0,1],[0,0]])
    result=exact_information(x,batch_size=3)
    e=Experience(x);h=ig=q=mass=0.
    for i in range(len(x)):
        for support in [[i]]+[[i,j] for j in range(i+1,len(x))]:
            z=e.infer(support);w=z['evidence']*(2 if len(support)==2 else 1)
            if not w:continue
            mass+=w;h+=w*z['entropy_bits'];ig+=w*z['information_gain_bits']
            mask=np.ones(len(x),bool);mask[support]=False;p=e.membership(z['posterior'])[:-1]
            q+=w*np.mean(entropy(np.column_stack([p[mask],1-p[mask]])))
    assert result['support_mass']==pytest.approx(1)
    assert result['posterior_entropy_bits']==pytest.approx(h)
    assert result['context_information_bits']==pytest.approx(ig)
    assert result['query_posterior_entropy_bits']==pytest.approx(q)
    assert result['query_information_bits']>=-1e-12


def test_duplicate_labels_separate_group_from_label_entropy():
    x=np.array([[1,1],[1,1],[1,1],[1,1],[0,0]])
    r=exact_information(x)
    assert r['posterior_entropy_bits']==pytest.approx(1)
    assert r['group_posterior_entropy_bits']==pytest.approx(0)
