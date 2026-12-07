import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from semantic_retraining.rare_feature_sensitivity import RareFeatureDataset,nonempty_contexts,config,job_pairs
from iscci_validation.dataio import CICODataset


def test_singletons_are_retained_but_all_zero_columns_are_not_invented():
    x=pd.DataFrame({'singleton':[1,0,0,0],'double':[1,1,0,0],'absent':[0,0,0,0]})
    before=x.copy(deep=True);result=nonempty_contexts(x)
    assert list(result)==['singleton','double']
    pd.testing.assert_frame_equal(x,before)
    assert result.values.sum()==3


def test_eligible_features_have_exact_native_episode_and_rng_parity():
    x=pd.DataFrame({'a':[1,1,0,0,0,0],'b':[0,0,1,1,1,1]})
    native=CICODataset(x);new=RareFeatureDataset(x)
    np.random.seed(12);expected=[native[i] for i in range(25)];state=np.random.get_state()
    np.random.seed(12);actual=[new[i] for i in range(25)]
    for a,b in zip(expected,actual):
        assert a.keys()==b.keys() and all(np.array_equal(a[k],b[k]) for k in a)
    assert np.array_equal(np.random.get_state()[1],state[1])


def test_singleton_support_is_never_duplicated_and_batches_have_original_shapes():
    x=pd.DataFrame({'a':[1,0,0,0],'b':[0,1,1,1]})
    data=RareFeatureDataset(x,n_sequences=200)
    for i in range(len(data)):
        e=data[i];support=e['support_x'];query=e['query_x']
        assert support.shape==(2,) and query.shape==(4,)
        real=support[support<4]
        assert len(real)==len(set(real))
        assert not set(real)&set(query[query<4])
        if e['support_c'][0]==0:
            assert support.tolist()==[0,4] and e['support_y'].tolist()==[1,0]
            assert not e['query_y'].any()
    batch=next(iter(DataLoader(data,batch_size=16)))
    assert batch['support_x'].shape==(16,2) and batch['query_x'].shape==(16,4)


def test_zero_positive_task_fails_instead_of_padding_fake_positive_examples():
    with pytest.raises(ValueError):RareFeatureDataset(pd.DataFrame({'empty':[0,0,0]}))


def test_adapter_restores_original_helpers_and_sampler():
    from semantic_retraining import rare_feature_sensitivity as experiment
    old=experiment.baseline.prepare
    with experiment.adapted_pipeline():
        assert experiment.baseline.prepare is experiment.prepare
        from iscci_validation import training
        assert training.CICODataset is RareFeatureDataset
    assert experiment.baseline.prepare is old
    assert training.CICODataset is CICODataset


def test_separate_sensitivity_keeps40_epochs_and_matched_pairs():
    cfg=config()
    assert cfg['stage1_epochs']==40 and cfg['minimum_positive_objects']==1
    assert cfg['human_rater_cutoff']==3 and cfg['seeds']==[0,1,2,3]
    assert len(job_pairs())==52 and all(a==b for a,b,s in job_pairs())


def test_real_ci_training_supports_singletons_without_unfreezing_embedding(tmp_path):
    from unittest.mock import patch
    from iscci_validation import training
    from semantic_retraining.transfer_embeddings import train_context,load_context,frozen_embedding
    matrix=pd.DataFrame({'a':[1,0,0,0],'b':[0,1,1,0]},index=list('ABCD'))
    values=np.random.default_rng(3).random((4,64),dtype=np.float32)
    with patch.object(training,'CICODataset',RareFeatureDataset):
        result=train_context(matrix,values,list(matrix.index),'rare','rare',0,tmp_path,
            {'sampler':'cap_without_replacement','minimum_positive_objects':1},diagnostic=True)
    assert training.CICODataset is CICODataset
    model,_,_=load_context(tmp_path,matrix,frozen_embedding(values,list(matrix.index),list(matrix.index)))
    assert result['updates']==4 and not model.input_to_independent.weight.requires_grad
    assert torch.equal(model.input_to_independent.weight[-1],torch.zeros(64))
