import numpy as np
import pandas as pd
import torch


def test_native_isc_epoch_loop_and_diagnostics_preserve_exact_training_prefix():
    from leuven_expansion.luna_automated_training import original_models
    from semantic_retraining.luna_epoch_extension import diagnostics
    models=original_models();torch.set_num_threads(1)
    x=[torch.eye(350)[:16],torch.eye(36)[np.arange(16)%36]]
    y=torch.zeros((16,16));y[np.arange(16),np.arange(16)]=1
    def initialize():
        torch.manual_seed(7);np.random.seed(7)
        m=models.ISCModel(num_objects=350,num_tasks=36,num_output=16,device='cpu');m.metrics=[];return m
    a=initialize();a.train(x,y,epochs=2,batch_size=64)
    b=initialize();diagnostics(b,x,y,10)
    for _ in range(2):b.train(x,y,epochs=1,batch_size=64);diagnostics(b,x,y,10)
    assert all(torch.equal(value,b.state_dict()[key]) for key,value in a.state_dict().items())


def test_ci_checkpointed_capped_sampler_has_exact_native_prefix_on_retained_features():
    from iscci_validation.training import train_model
    from semantic_retraining.capacity_exposure import fit
    from semantic_retraining.transfer_embeddings import frozen_embedding
    torch.set_num_threads(1)
    matrix=pd.DataFrame(dict(a=[1,1,1,1,0,0],b=[0,0,1,1,1,1]),index=list('ABCDEF'))
    e=frozen_embedding(np.random.default_rng(1).random((6,64),dtype=np.float32),list(matrix.index),list(matrix.index))
    a,metrics,_=train_model(matrix,e,2,2,16,8,.001,.5)
    b,other=fit(matrix,e,2,128,2,episodes=16,batch_size=8)
    assert all(torch.equal(value,b.state_dict()[key]) for key,value in a.state_dict().items())
    pd.testing.assert_frame_equal(metrics,other)
