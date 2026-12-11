"""Supplementary mechanism diagnostics, fixed independently of human outcomes."""
import numpy as np
import torch
from .experience_math import InferenceAdapter
from .foundations_math import semantic_kernel,mixed_membership


def subspace_overlap(a,b,rank=16):
    def basis(x):
        x=np.asarray(x,float);u,s,_=np.linalg.svd(x-x.mean(0),full_matrices=False)
        return u[:,:min(rank,int((s>max(s[0]*1e-8,1e-12)).sum()))]
    u,v=basis(a),basis(b)
    if not min(u.shape[1],v.shape[1]):return np.nan
    return float(np.sum((u.T@v)**2)/min(u.shape[1],v.shape[1]))


class SemanticInformedAdapter(InferenceAdapter):
    def __init__(self,experience,embedding,weight=.5,clip=1e-7):
        super().__init__(experience,'actual',clip);self.kernel=semantic_kernel(embedding,10);self.weight=weight
    def get_ft_output(self,queries,context):
        rows=[]
        for support,q in zip(context.numpy().astype(int),queries.numpy().astype(int)):
            z=self.experience.infer(support)
            p=mixed_membership(z['posterior'],self.experience.x,self.kernel,self.weight)[q] if z['status']=='defined' else np.full(len(q),np.nan)
            p=np.clip(p,self.clip,1-self.clip);rows.append(np.log(p/(1-p)))
        return torch.tensor(np.array(rows),dtype=torch.float32).unsqueeze(-1)


class NumericalHybrid:
    """Float64 clipping diagnostic; native float32 reference stays untouched."""
    def __init__(self,network,matrix,clip):self.network=network;self.x=np.asarray(matrix,float);self.clip=clip
    def eval(self):self.network.eval();return self
    def get_context_rep(self,support):return self.network.get_context_rep(support)
    def get_ft_output(self,queries,context):
        with torch.no_grad():
            posterior=torch.softmax(self.network.context_to_task_output(context),-1).double();prob=posterior@torch.tensor(self.x.T,dtype=torch.float64,device=posterior.device);prob=torch.cat([prob,torch.zeros((len(prob),1),dtype=prob.dtype,device=prob.device)],1)
            return torch.logit(torch.gather(prob,1,queries.long()).clamp(self.clip,1-self.clip)).unsqueeze(-1)


def prototype_scores(prototypes,held,labels):
    prototypes=np.asarray(prototypes,float);held=np.asarray(held,float);labels=np.asarray(labels,int)
    if len(held)!=len(labels) or held.shape[1]!=prototypes.shape[1]:raise ValueError('Prototype validation identity/shape mismatch')
    def norm(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-20)
    guess=(norm(held)@norm(prototypes).T).argmax(1);correct=guess==labels;n=len(correct);accuracy=float(correct.mean());chance=1/len(prototypes)
    # Fixed one-sided95% Wilson lower bound; never tuned to human responses.
    z=1.645;lower=(accuracy+z*z/(2*n)-z*np.sqrt(accuracy*(1-accuracy)/n+z*z/(4*n*n)))/(1+z*z/n)
    return dict(accuracy=accuracy,chance=chance,lower95=lower,validated=bool(accuracy>=.5 and lower>chance),heldout_episodes=n)


def robust_candidates(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if a.shape!=b.shape or a.ndim!=3 or a.shape[0]<3 or a.shape[1]<4:raise ValueError('Three independent matrices and four paired seeds required')
    sa=np.sign(a.mean((0,1)));sb=np.sign(b.mean((0,1)))
    good_a=((np.sign(a)==sa).mean(1)>=.75).all(0);good_b=((np.sign(b)==sb).mean(1)>=.75).all(0)
    return np.isfinite(a).all((0,1))&np.isfinite(b).all((0,1))&good_a&good_b&(sa*sb<0)


def stable_weighted_statistics(frame,weight):
    from .experience_evaluation import weighted_statistics
    results=weighted_statistics(frame,weight);h=frame.human.to_numpy(float);p=frame.prediction.to_numpy(float)
    h=h-h.mean();p=p-p.mean();sw=weight.sum(1);hm=weight@h/sw;pm=weight@p/sw
    cov=weight@(h*p)/sw-hm*pm;den=(weight@(h*h)/sw-hm**2)*(weight@(p*p)/sw-pm**2)
    r=np.clip(np.divide(cov,np.sqrt(np.maximum(den,0)),out=np.full(len(sw),np.nan),where=den>0),-1,1)
    results['pearson_r']=r
    if frame.task.iloc[0] in ['similarity','induction']:results['paper_statistic']=r
    return results


def paired_difference(*args,**kwargs):
    from unittest.mock import patch
    from .causal_evaluation import hierarchical_difference
    # Keep the established resampling, replacing only its unstable moment estimator.
    with patch('semantic_retraining.causal_evaluation.weighted_statistics',stable_weighted_statistics):
        result=hierarchical_difference(*args,**kwargs)
    record=result[0] if isinstance(result,tuple) else result
    if not np.isfinite(record['difference']):
        record.update(p_centered_bootstrap=np.nan,ci_low=np.nan,ci_high=np.nan,equivalent_within_05r=False,status='undefined_seed_statistic')
        if isinstance(result,tuple):result=(record,np.full_like(result[1],np.nan))
    return result


def interaction_draws(cells,human,clusters,draws=2000,seed=20261210):
    """Shared draw/seed/cluster indices for direct differences between mechanisms."""
    import pandas as pd
    from .experience_evaluation import bootstrap_weights
    aa,ra,ar,rr=[np.asarray(c,float) for c in cells];D,S,N=ra.shape
    if aa.shape!=(S,N) or ar.shape!=ra.shape or rr.shape!=ra.shape:raise ValueError('Unpaired mechanism factorial')
    w=bootstrap_weights(pd.DataFrame(dict(cluster_id=clusters)),draws,seed);rng=np.random.default_rng(seed+1);ds=rng.integers(D,size=(draws,D));ss=rng.integers(S,size=(draws,S));ii=np.arange(draws)
    def scores(x):
        out=[]
        for p in x.reshape(-1,N):out.append(stable_weighted_statistics(pd.DataFrame(dict(human=human,prediction=p,task='similarity',paper_selected=True)),w)['pearson_r'])
        return np.array(out).reshape(*x.shape[:-1],draws)
    base=scores(aa)[ss,ii[:,None]].mean(1);rest=[scores(c)[ds[:,:,None],ss[:,None,:],ii[:,None,None]].mean((1,2)) for c in [ra,ar,rr]]
    return base-rest[0]-rest[1]+rest[2]
