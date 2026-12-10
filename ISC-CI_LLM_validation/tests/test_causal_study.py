import numpy as np
import pandas as pd
import pytest
import torch
from semantic_retraining.causal_study import inventory_valid, require_scope, freeze_matrix


def test_prevalence_gate_is_explicit_not_behavior_based():
    d=dict(features=325,coverage=228,prevalence_histogram_exact=True,prevalence_wasserstein=.04)
    assert inventory_valid(d,'A3',325)
    assert not inventory_valid(dict(d,prevalence_wasserstein=.11),'A3',325)
    assert not inventory_valid(dict(d,features=324),'A2',325)
    assert not inventory_valid(dict(d,coverage=227),'A3',325)


def test_reference_schedule_and_scope_cannot_be_extended():
    require_scope(dict(isc_epochs=40,ci_epochs=400,ci_episodes=1024,network_seeds=[0,1,2,3],no_provider_calls=True,no_B5=True))
    with pytest.raises(ValueError):require_scope(dict(isc_epochs=70,ci_epochs=400,ci_episodes=1024,network_seeds=[0,1,2,3],no_provider_calls=True,no_B5=True))


def test_saved_matrix_is_immutable_and_resume_detects_changed_cells(tmp_path):
    a=pd.DataFrame([[1,0],[0,1]],columns=['a','b'],index=['x','y'])
    path=tmp_path/'x.csv';freeze_matrix(path,a);freeze_matrix(path,a)
    b=a.copy();b.iloc[0,1]=1
    with pytest.raises(ValueError):freeze_matrix(path,b)


def test_native_ci_prefix_resume_parity_and_frozen_embedding(tmp_path):
    from semantic_retraining.capacity_exposure import fit
    torch.set_num_threads(1)
    x=pd.DataFrame(np.array([[1,1],[1,0],[1,1],[1,0],[0,1],[0,1],[0,0],[0,0]],np.int8))
    embedding=torch.cat([torch.rand(8,64),torch.zeros(1,64)])
    full,_=fit(x,embedding.clone(),3,128,3,episodes=8,batch_size=4)
    fit(x,embedding.clone(),3,128,1,episodes=8,batch_size=4,directory=tmp_path,milestones=(1,))
    resumed,_=fit(x,embedding.clone(),3,128,3,episodes=8,batch_size=4,resume=tmp_path/'epoch_0001/training_state.pt')
    for k,v in full.state_dict().items():assert torch.equal(v,resumed.state_dict()[k])
    assert torch.equal(full.input_to_independent.weight,embedding)


def test_native_isc_prefix_resume_parity_on_synthetic_full_targets(tmp_path):
    from semantic_retraining.unified_expansion import auxiliary_dataset
    from semantic_retraining.nova_training import fit_semantic
    matrix=pd.DataFrame([[1,1],[1,0],[0,1],[0,0]],index=list('abcd'),columns=['f','g'],dtype=np.int8)
    aux=pd.DataFrame(dict(object_id=list('abcd'),size_label=[0,1,0,1],category_label=[0,1,2,0]))
    ds=auxiliary_dataset(matrix,{'f':0,'g':1},aux)
    full,_=fit_semantic(ds,2,epochs=2)
    fit_semantic(ds,2,epochs=1,directory=tmp_path,milestones=(1,))
    resumed,_=fit_semantic(ds,2,epochs=2,directory=tmp_path,milestones=(2,))
    for key,value in full.state_dict().items():assert torch.equal(value,resumed.state_dict()[key])
