"""Frozen-context, explicitly information-matched query and integration readouts."""
import numpy as np
import torch
from scipy.special import expit
from .foundations_math import PosteriorHybrid
from .hybrid_improvements_math import calibrated_probability,adaptive_weights,gate_inputs
from .experience_math import Experience


class QueryAdapter(PosteriorHybrid):
    def __init__(self,network,matrix,feature_ids,expected_ids,weights=None):
        super().__init__(network,matrix,feature_ids,expected_ids);self.weights=weights

    def get_ft_output(self,queries,context):
        if self.weights is None:return super().get_ft_output(queries,context)
        with torch.no_grad():
            p=torch.softmax(self.network.context_to_task_output(context),-1).numpy()
            h=-np.sum(p*np.log(np.maximum(p,1e-30)),1)/max(np.log(p.shape[1]),1e-20)
            values=calibrated_probability(p@self.x.T,h,self.weights)
            values=np.column_stack([values,np.zeros(len(values))])
            out=np.take_along_axis(values,queries.numpy().astype(int),1)
            return torch.logit(torch.tensor(out,dtype=torch.float32).clamp(self.clip,1-self.clip)).unsqueeze(-1)


def episodes(matrix,count,seed):
    rng=np.random.default_rng(seed);x=np.asarray(matrix,float);n=len(x);supports=[];features=[]
    for _ in range(count):
        f=int(rng.integers(x.shape[1]));t=int(rng.integers(1,3));members=np.flatnonzero(x[:,f])
        if len(members)<t:raise ValueError('Context eligibility changed')
        supports.append(rng.choice(members,t,replace=False).tolist()+[n]*(2-t));features.append(f)
    s=np.array(supports);y=x[:,features].T.copy()
    for i,row in enumerate(s):y[i,row[row<n]]=np.nan
    return s,np.array(features),y


def probabilities(network,support,matrix):
    cp=[];native=[];n=len(matrix)
    with torch.no_grad():
        for start in range(0,len(support),32):
            c=network.get_context_rep(torch.tensor(support[start:start+32]));cp.extend(torch.softmax(network.context_to_task_output(c),-1).numpy())
            native.extend(torch.sigmoid(network.get_ft_output(torch.arange(n).expand(len(c),-1),c).squeeze(-1)).numpy())
    p=np.array(cp);h=-np.sum(p*np.log(np.maximum(p,1e-30)),1)/max(np.log(p.shape[1]),1e-20)
    return p,h,np.array(native)


def exact_probabilities(matrix,support):
    x=np.asarray(matrix,float);n=x.sum(0);weights=np.where(support[:,1,None]==len(x),.5/n,.5/(n*(n-1)))
    first=x[support[:,0]];second=x[np.minimum(support[:,1],len(x)-1)]
    w=first*np.where(support[:,1,None]==len(x),1,second)*weights;total=w.sum(1,keepdims=True)
    return np.divide(w,total,out=np.full_like(w,np.nan),where=total>0)


class IntegrationAdapter:
    def __init__(self,matrix,kernel,network=None,rule='fixed',parameters=None):
        self.x=np.asarray(matrix,float);self.smooth=np.asarray(kernel)@self.x;self.network=network
        self.rule=rule;self.parameters=parameters;self.experience=Experience(self.x)

    def eval(self):
        if self.network is not None:self.network.eval()
        return self

    def get_context_rep(self,support):return support

    def channels(self,support):
        if len(support)==0:
            p=np.empty((0,self.x.shape[1]),dtype=float)
        elif self.network is None:
            p=np.array([self.experience.infer(s)['posterior'] for s in support.numpy()])
        else:
            with torch.no_grad():p=torch.softmax(self.network.context_to_task_output(self.network.get_context_rep(support)),-1).numpy()
        h=-np.sum(p*np.log(np.maximum(p,1e-30)),1)/max(np.log(p.shape[1]),1e-20)
        return p@self.x.T,p@self.smooth.T,h

    def get_ft_output(self,queries,context):
        a,b,h=self.channels(context)
        if self.rule=='context':v=a
        elif self.rule=='fixed':v=.5*(a+b)
        elif self.rule=='adaptive':
            w=adaptive_weights(h,self.parameters);v=w[:,None]*a+(1-w[:,None])*b
        elif self.rule=='gate':
            w=expit(gate_inputs(a,h,b)@self.parameters);v=w*a+(1-w)*b
        elif self.rule=='oracle':
            w=float(self.parameters);v=w*a+(1-w)*b
        else:raise ValueError('Unknown integration rule')
        v=np.column_stack([v,np.zeros(len(v))]);out=np.take_along_axis(v,queries.numpy(),1)
        return torch.logit(torch.tensor(out,dtype=torch.float32).clamp(1e-7,1-1e-7)).unsqueeze(-1)
