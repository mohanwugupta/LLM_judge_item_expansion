"""Named pooling alternatives; original sampler, losses and frozen hub retained."""
import os
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from iscci_validation.modeling import CICOModel
from iscci_validation.dataio import set_random_seed,matrix_sha256
from .rare_feature_sensitivity import RareFeatureDataset
from .hybrid_improvements_math import pooled_input


class PoolingModel(CICOModel):
    def __init__(self,features,embedding,seed,kind):
        torch.manual_seed(seed);super().__init__(len(embedding),features,embedding.shape[1],128,128)
        self.kind=kind
        width=embedding.shape[1] if kind=='native' else embedding.shape[1]+1 if kind=='cardinality' else embedding.shape[1]*2+1
        if kind!='native':self.independent_to_context=torch.nn.Linear(width,128)
        with torch.no_grad():self.input_to_independent.weight.copy_(embedding)
        self.input_to_independent.weight.requires_grad_(False)

    def get_context_rep(self,support):
        return self.nonlinearity(self.independent_to_context(pooled_input(self.input_to_independent.weight,support,self.kind)))


def save_state(path,model,optimizer,epoch,signature,metrics):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.partial')
    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,signature=signature,metrics=metrics,
                    rng=dict(numpy=np.random.get_state(),torch=torch.get_rng_state(),python=random.getstate())),tmp);os.replace(tmp,path)


def restore_state(path,model,optimizer,signature):
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state['signature']!=signature:raise ValueError('Checkpoint identity changed')
    model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
    np.random.set_state(state['rng']['numpy']);torch.set_rng_state(state['rng']['torch']);random.setstate(state['rng']['python'])
    return state


def fit_pooling(matrix,embedding,seed,kind,folder,epochs=400,episodes=1024,milestones=(2,25,100,200,300,400)):
    import json,time
    from leuven_expansion import stage1_collection as io
    set_random_seed(seed);torch.set_num_threads(1);folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    model=PoolingModel(matrix.shape[1],embedding,seed,kind);optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    dataset=RareFeatureDataset(matrix,n_sequences=episodes,n_shot=(1,2));loader=DataLoader(dataset,batch_size=128,shuffle=False,num_workers=0)
    signature=dict(matrix=matrix_sha256(matrix),embedding=__import__('hashlib').sha256(embedding.numpy().tobytes()).hexdigest(),seed=seed,
                   pooling=kind,episodes=episodes,lr=.001,loss_weight=.5,batch_size=128)
    states=sorted(folder.glob('epoch_*/state.pt'));rows=[];start=0
    if states:
        manifest=json.loads((states[-1].parent/'hash.json').read_text())
        if io.sha(states[-1])!=manifest['sha256']:raise ValueError('Resume checkpoint hash changed')
        state=restore_state(states[-1],model,optimizer,signature);rows=state['metrics'];start=state['epoch']
    began=time.monotonic()
    for epoch in range(start,epochs):
        for batch in loader:
            tl,sl,ql,*_=model.losses(batch['support_x'].long(),batch['support_y'].float(),batch['support_c'].long(),batch['query_x'].long(),batch['query_y'].float())
            loss=.5*tl+.5*(sl+ql);optimizer.zero_grad();loss.backward();optimizer.step()
            rows.append(dict(epoch=epoch,loss=float(loss.detach()),task_loss=float(tl.detach()),support_loss=float(sl.detach()),query_loss=float(ql.detach())))
        if epoch+1 in milestones:
            path=folder/f'epoch_{epoch+1:04d}'/'state.pt';save_state(path,model,optimizer,epoch+1,signature,rows);io.freeze(path.parent/'hash.json',dict(sha256=io.sha(path)))
        if (epoch+1)%25==0:print(json.dumps(dict(pooling=kind,epoch=epoch+1,seconds=time.monotonic()-began)),flush=True)
    if not torch.equal(model.input_to_independent.weight,embedding):raise ValueError('Frozen encoder drift')
    return model,rows
