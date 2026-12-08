import numpy as np
import pandas as pd
import pytest

from semantic_retraining.v6_training import canonical_tasks, random_completion, project_contexts


def test_canonical_label_is_reused_exactly_and_alias_conflicts_are_reported():
    assignments=pd.DataFrame(dict(cluster_id=['C','C','D'],original_feature_id=['x','y','z'],
        original_description=['can break','used for breaking','furry'],
        canonical_original_description=['can break','can break','furry']))
    labels=pd.DataFrame(dict(feature_id=['x','y','z'],description=['can break','used for breaking','furry'],
        task_id=[14,24,8],uncertain=[True,False,False],out_of_inventory=[False,False,False]))
    result=canonical_tasks(assignments,labels,['C','D'])
    assert result.task_id.tolist()==[14,8]
    assert result.member_task_conflict.tolist()==[True,False]
    assert result.canonical_uncertain.tolist()==[True,False]
    with pytest.raises(ValueError):canonical_tasks(assignments,labels.iloc[1:],['C','D'])


def test_random_completion_preserves_both_margins_exactly_and_never_leaves_pool():
    pool=np.ones((8,8),dtype=bool)
    additions=np.eye(8,dtype=bool)|np.roll(np.eye(8,dtype=bool),1,axis=1)
    before=additions.copy()
    result,stats=random_completion(additions,pool,seed=7,swaps_per_edge=10,max_proposals=10000)
    assert np.array_equal(result.sum(0),additions.sum(0))
    assert np.array_equal(result.sum(1),additions.sum(1))
    assert not (result & ~pool).any() and np.array_equal(additions,before)
    assert not np.array_equal(result,before) and stats['accepted_swaps']==160
    again,_=random_completion(additions,pool,seed=7,swaps_per_edge=10,max_proposals=10000)
    assert np.array_equal(result,again)


def test_structurally_locked_pool_is_reported_not_fabricated():
    x=np.eye(3,dtype=bool)
    result,stats=random_completion(x,x,seed=7,swaps_per_edge=10,max_proposals=100)
    assert np.array_equal(result,x) and stats['accepted_swaps']==0
    assert stats['edge_fraction_changed']==0


def test_randomization_also_preserves_released_projection_weighted_columns():
    pool=np.ones((8,8),dtype=bool)
    x=np.eye(8,dtype=bool)|np.roll(np.eye(8,dtype=bool),1,axis=1)
    weights=np.array([0,0,1,1,1,1,2,2])
    result,_=random_completion(x,pool,seed=17,swaps_per_edge=5,max_proposals=10000,row_weights=weights)
    assert np.array_equal(weights@x,weights@result)


def test_randomization_preserves_row_degrees_inside_each_retained_feature_set():
    pool=np.ones((8,8),dtype=bool)
    x=np.eye(8,dtype=bool)|np.roll(np.eye(8,dtype=bool),1,axis=1)
    groups=np.array([0,0,0,0,1,1,1,1])
    result,_=random_completion(x,pool,seed=7,swaps_per_edge=5,max_proposals=10000,column_groups=groups)
    for group in np.unique(groups):assert np.array_equal(x[:,groups==group].sum(1),result[:,groups==group].sum(1))


def test_projection_uses_released_row_reuse_and_counts_rows_not_unique_objects():
    source=pd.DataFrame({'f':[1,1,1,0],'g':[0,0,0,1]})
    indices=[0,0,1,2,3];names=list('ABCDE')
    filtered=project_contexts(source,indices,names,4)
    assert list(filtered)==['f'] and filtered.f.sum()==4
    all_features=project_contexts(source,indices,names,1)
    assert list(all_features)==['f','g']
    assert all_features.index.tolist()==names
