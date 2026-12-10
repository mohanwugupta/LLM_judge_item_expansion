import numpy as np
import pytest
import torch
from semantic_retraining.foundations_training import experimental_embedding,require_offline_gate


def test_signed_experimental_embedding_is_not_clipped_and_padding_stays_zero():
    x=np.linspace(-2,2,5*64).reshape(5,64).astype(np.float32)
    e=experimental_embedding(x)
    assert torch.equal(e[:-1],torch.from_numpy(x)) and torch.equal(e[-1],torch.zeros(64))
    with pytest.raises(ValueError):experimental_embedding(np.full((5,64),np.nan))
    with pytest.raises(ValueError):require_offline_gate({'complete':False})


def test_signed_input_native_checkpoint_prefix_has_exact_resume_parity(tmp_path):
    from semantic_retraining.capacity_exposure import fit
    import pandas as pd
    torch.set_num_threads(1)
    x=pd.DataFrame(np.array([[1,1],[1,0],[1,1],[1,0],[0,1],[0,1]],np.int8))
    e=experimental_embedding(np.random.default_rng(2).normal(size=(6,64)).astype(np.float32))
    full,_=fit(x,e,1,128,2,episodes=8,batch_size=4)
    fit(x,e,1,128,1,episodes=8,batch_size=4,directory=tmp_path,milestones=(1,))
    resumed,_=fit(x,e,1,128,2,episodes=8,batch_size=4,resume=tmp_path/'epoch_0001/training_state.pt')
    for key,value in full.state_dict().items():assert torch.equal(value,resumed.state_dict()[key])
