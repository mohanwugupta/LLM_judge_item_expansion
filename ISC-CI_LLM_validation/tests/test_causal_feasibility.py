import numpy as np
import pytest
from semantic_retraining.causal_feasibility import information_pair, optimize_null
from semantic_retraining.causal_interventions import validate_null


def test_information_pair_separates_query_from_context_identification():
    common=dict(prevalence_wasserstein=.01,coverage=228,duplicate_fraction=.1,object_degrees=[10]*228)
    rows=[dict(common,context_information_bits=2.,query_information_bits=.10),
          dict(common,context_information_bits=2.4,query_information_bits=.102),
          dict(common,context_information_bits=2.05,query_information_bits=.12)]
    assert information_pair(rows,'context')==(1,0)
    assert information_pair(rows,'query')==(2,0)
    assert information_pair(rows[:1],'query') is None


def test_optimized_null_cannot_violate_lower_order_hard_constraints():
    rng=np.random.default_rng(12);x=rng.random((16,24))<.5;base=x&(rng.random(x.shape)<.1)
    from semantic_retraining.causal_interventions import randomize_completion
    domain=np.arange(16)%2;cats=np.arange(16)//4;task=np.arange(24)%2;pool=~base
    start,_=randomize_completion(x,base,pool,domain,cats,task,'B2',6,swaps_per_edge=1,max_proposals=1000)
    targets=dict(feature_pairs=np.array([[0,1],[2,3]]),object_pairs=np.array([[0,2],[4,6]]),duplicate_pairs=np.array([[0,1]]))
    y,record=optimize_null(x,start,base,pool,domain,cats,task,'B3_F',targets,9,proposals=100)
    assert validate_null(x,y,base,pool,domain,cats,task,'B2')['hard_constraints_valid']
    assert record['objective_after']<=record['objective_before']+1e-12
