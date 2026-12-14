from pathlib import Path
import numpy as np
import pytest
import torch


def test_original_native_prediction_parity_and_checkpoint_integrity(tmp_path):
    from semantic_retraining.functional_control import native_predictions
    from semantic_retraining.mechanistic_learning import ObjectiveModel
    from semantic_retraining.training_adapter import TaskDataset
    import pandas as pd
    from leuven_expansion.stage1_collection import sha
    x=pd.DataFrame([[1,0,1],[0,1,1]],index=['a','b'],columns=['f0','f1','f2'])
    data=TaskDataset(x,{'f0':0,'f1':0,'f2':1},36)
    original=ObjectiveModel(data,0,'R0')
    path=tmp_path/'model.pt'; torch.save(original.state_dict(),path); before=sha(path)
    pred=native_predictions(data,path,'R0',data.pairs)
    with torch.no_grad():
        expected=original.base(data.inputs(np.arange(len(data)))).numpy()
    assert np.array_equal(pred,expected)
    assert sha(path)==before


def test_packed_predictions_retain_exact_relevant_values_and_feature_identity():
    from semantic_retraining.functional_control import pack_relevant_predictions
    p=np.arange(24,dtype=np.float32).reshape(6,4)/24
    tasks=np.array([0,1,0,1]); cues=np.array([0,0,0,1,1,1])
    r=pack_relevant_predictions(p,tasks,cues)
    for i,t in enumerate(cues):
        a,b=r['offsets'][i:i+2]
        assert np.array_equal(r['feature_indices'][a:b],np.flatnonzero(tasks==t))
        assert np.array_equal(r['probability'][a:b],p[i,tasks==t])


def test_predictive_training_inventory_has_no_encoder_or_context_fits():
    from semantic_retraining.functional_pipeline import validate_fit_inventory
    good={'control_fits':192,'application_fits':96,'conditional_control_maximum':32,'isc_fits':0,'ci_fits':0}
    assert validate_fit_inventory(good)['passed']
    with pytest.raises(ValueError):
        validate_fit_inventory(dict(good,isc_fits=1))


def test_scoring_refuses_unfrozen_predictions(tmp_path):
    from semantic_retraining.functional_inference import require_frozen_predictions
    with pytest.raises(ValueError,match='Freeze'):
        require_frozen_predictions(tmp_path)


def test_real_representation_registry_rejects_width_or_inventory_drift():
    from semantic_retraining.functional_control import validate_representation
    assert validate_representation(np.zeros((228,64))) is True
    with pytest.raises(ValueError): validate_representation(np.zeros((228,65)))
    with pytest.raises(ValueError): validate_representation(np.zeros((227,64)))
