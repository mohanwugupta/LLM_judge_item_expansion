import numpy as np
import pandas as pd
from semantic_retraining.causal_evaluation import hierarchical_difference, holm, selection_guard


def test_hierarchical_bootstrap_pairs_draws_items_and_seeds_without_pseudoseeds():
    frames=[]
    for family,offset,draws,seeds in [('A0',0,[-1],[-1]),('A3',2,[0,1,2],[-1])]:
        for draw in draws:
            for seed in seeds:
                frames.append(pd.DataFrame(dict(family=family,draw=draw,seed=seed,item_id=list('abcd'),
                    cluster_id=list('abcd'),task='similarity',dataset='toy',human=[0.,1.,2.,4.],
                    prediction=np.array([0.,1.,2.,4.])+offset,paper_selected=True)))
    result=hierarchical_difference(pd.concat(frames), 'A0','A3',metric='mean_prediction',draws=100,seed=2)
    assert result['difference']==-2 and result['ci_low']==-2 and result['ci_high']==-2
    assert result['a_matrices']==1 and result['b_matrices']==3
    assert result['a_seeds']==0 and result['b_seeds']==0


def test_holm_and_equivalence_require_complete_interval():
    assert np.allclose(holm([.01,.04,.2]),[.03,.08,.2])
    assert selection_guard(dict(selection_frozen_before_new_behavior=True,no_B5=True))
