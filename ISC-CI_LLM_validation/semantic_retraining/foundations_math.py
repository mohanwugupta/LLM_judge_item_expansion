"""Auditable statistical representations and computational diagnostic readouts."""
import numpy as np
import torch
from sklearn.model_selection import KFold


def compress(x,kind,width=64,seed=20261210):
    x=np.asarray(x,float);rng=np.random.default_rng(seed)
    if kind=='RAW':return x.copy()
    if kind=='RP':return x@rng.normal(size=(x.shape[1],width))/np.sqrt(width)
    if kind=='IDENTITY':return rng.normal(size=(len(x),width))
    if kind=='PCA':x=x-x.mean(0)
    elif kind!='SVD':raise ValueError('Unknown representation')
    return gram_embedding(x@x.T,width)


def gram_embedding(gram,width=64):
    vals,vec=np.linalg.eigh(gram);order=np.argsort(vals)[::-1][:width]
    out=vec[:,order]*np.sqrt(np.maximum(vals[order],0))
    # Fix arbitrary eigenvector signs for reproducible saved coordinates.
    for j in range(out.shape[1]):
        if out[np.argmax(abs(out[:,j])),j]<0:out[:,j]*=-1
    return np.pad(out,((0,0),(0,max(0,width-out.shape[1]))))


def target_gram(values,tasks,pairs):
    values=np.asarray(values,float);tasks=np.asarray(tasks);pairs=np.asarray(pairs,int)
    allowed=np.zeros((len(values),int(tasks.max())+1),bool);allowed[pairs[:,0],pairs[:,1]]=True
    if np.any((values!=0)&~allowed[:,tasks]):raise ValueError('Positive target outside sampled object-task pairs')
    # Sparse conceptual unfolding: task blocks have disjoint nonzero feature columns.
    return values@values.T/len(pairs)


def exclude_targets(x,target,similarity=1.):
    x=np.asarray(x,bool);positive=(x&x[:,target,None]).sum(0);union=(x|x[:,target,None]).sum(0)
    jaccard=np.divide(positive,union,out=np.ones(len(union),float),where=union>0)
    return np.flatnonzero((np.arange(x.shape[1])!=target)&(jaccard<similarity))


def object_folds(n,folds=5,seed=20261210):
    return list(KFold(folds,shuffle=True,random_state=seed).split(np.arange(n)))


def match_moments(values,reference):
    values=np.asarray(values,float);reference=np.asarray(reference,float)
    if values.std()==0:raise ValueError('Degenerate representation')
    return (values-values.mean())/values.std()*reference.std()+reference.mean()


def semantic_kernel(embedding,k=10):
    a=np.asarray(embedding,float);norm=np.linalg.norm(a,axis=1);cosine=np.divide(a@a.T,norm[:,None]*norm[None,:],out=np.zeros((len(a),len(a))),where=norm[:,None]*norm[None,:]>0)
    np.fill_diagonal(cosine,-np.inf);kernel=np.zeros_like(cosine)
    for i in range(len(a)):
        chosen=np.argsort(-cosine[i],kind='stable')[:min(k,len(a)-1)];kernel[i,chosen]=np.maximum(cosine[i,chosen],0)
        if kernel[i].sum()==0:kernel[i,chosen]=1
        kernel[i]/=kernel[i].sum()
    return kernel


def mixed_membership(posterior,matrix,kernel,weight=.5):
    if not 0<=weight<=1:raise ValueError('Invalid fixed integration weight')
    x=np.asarray(matrix,float);q=(1-weight)*x+weight*(np.asarray(kernel)@x)
    return np.clip(np.r_[q@np.asarray(posterior,float),0.],0,1)


class PosteriorHybrid:
    """Native label head -> explicit membership; native hidden state untouched."""
    def __init__(self,network,matrix,feature_ids,expected_ids=None,clip=1e-7):
        self.network=network.eval();self.x=np.asarray(matrix,float);self.clip=clip
        if self.x.shape[1]!=len(feature_ids) or len(set(feature_ids))!=len(feature_ids):raise ValueError('Invalid context labels')
        if expected_ids is not None and list(feature_ids)!=list(expected_ids):raise ValueError('Context label alignment changed')
    def eval(self):return self
    def get_context_rep(self,support):return self.network.get_context_rep(support)
    def get_ft_output(self,queries,context):
        with torch.no_grad():
            p=torch.softmax(self.network.context_to_task_output(context),-1)
            if p.shape[-1]!=self.x.shape[1]:raise ValueError('Context head dimension mismatch')
            membership=p@torch.tensor(self.x.T,dtype=p.dtype,device=p.device)
            membership=torch.cat([membership,torch.zeros((len(p),1),dtype=p.dtype,device=p.device)],1)
            q=torch.gather(membership,1,queries.long()).clamp(self.clip,1-self.clip)
            return torch.logit(q).unsqueeze(-1)


def finite_macro(values):
    x=np.asarray(values,float);valid=np.isfinite(x)
    return (float(x[valid].mean()),int(valid.sum())) if valid.any() else (np.nan,0)


def factorial_bootstrap(aa,ra,ar,rr,human,clusters,draws=2000,seed=20261210,metric='pearson'):
    aa=np.asarray(aa,float);cells=[np.asarray(c,float) for c in [ra,ar,rr]];human=np.asarray(human,float)
    D,S,N=cells[0].shape
    if aa.shape!=(S,N) or any(c.shape!=(D,S,N) for c in cells):raise ValueError('Unpaired factorial cells')
    valid=np.isfinite(human)&np.isfinite(aa).all(0)
    for c in cells:valid &= np.isfinite(c).all(axis=(0,1))
    if valid.sum()<3:raise ValueError('Insufficient shared-defined items')
    aa=aa[:,valid];cells=[c[:,:,valid] for c in cells];h=human[valid];groups=np.asarray(clusters)[valid]
    from .experience_evaluation import bootstrap_weights
    import pandas as pd
    w=bootstrap_weights(pd.DataFrame(dict(cluster_id=groups)),draws,seed);unit=np.ones((1,len(h)))
    def statistic(p,weights):
        if metric=='mean':return weights@p/weights.sum(1)
        if metric=='squared_error':return weights@((p-h)**2)/weights.sum(1)
        hh=h-h.mean();pp=p-p.mean();sw=weights.sum(1);mh=weights@hh/sw;mp=weights@pp/sw
        cov=weights@(hh*pp)/sw-mh*mp;den=(weights@(hh*hh)/sw-mh**2)*(weights@(pp*pp)/sw-mp**2)
        return np.clip(np.divide(cov,np.sqrt(np.maximum(den,0)),out=np.full(len(sw),np.nan),where=den>0),-1,1)
    def score(c,weights):return np.array([statistic(p,weights) for p in c.reshape(-1,len(h))]).reshape(*c.shape[:-1],len(weights))
    point=[score(c,unit).ravel() for c in [aa]+cells]
    if any(not np.isfinite(p).all() for p in point):
        return dict(metric=metric,items=int(valid.sum()),matrix_draws=D,seeds=S,shared_reference_matrices=1,
            interaction=np.nan,ci_low=np.nan,ci_high=np.nan,status='undefined_cell_statistic',valid_bootstrap_draws=0)
    observed=[float(p.mean()) for p in point]
    rng=np.random.default_rng(seed+1);ds=rng.integers(D,size=(draws,D));ss=rng.integers(S,size=(draws,S));ii=np.arange(draws)
    ab=score(aa,w);asample=ab[ss,ii[:,None]].mean(1)
    sampled=[]
    for c in cells:
        scores=score(c,w);sampled.append(scores[ds[:,:,None],ss[:,None,:],ii[:,None,None]].mean((1,2)))
    interaction=asample-sampled[0]-sampled[1]+sampled[2];finite=interaction[np.isfinite(interaction)]
    estimate=observed[0]-observed[1]-observed[2]+observed[3]
    r=dict(metric=metric,items=int(valid.sum()),matrix_draws=D,seeds=S,shared_reference_matrices=1,
        AA=observed[0],RA=observed[1],AR=observed[2],RR=observed[3],interaction=estimate,
        ci_low=float(np.quantile(finite,.025)) if len(finite) else np.nan,ci_high=float(np.quantile(finite,.975)) if len(finite) else np.nan,
        valid_bootstrap_draws=len(finite),p_centered_bootstrap=float((1+sum(abs(finite-estimate)>=abs(estimate)))/(1+len(finite))) if len(finite) else np.nan,
        isc_effect_actual_ci=observed[0]-observed[1],isc_effect_random_ci=observed[2]-observed[3],
        ci_effect_actual_isc=observed[0]-observed[2],ci_effect_random_isc=observed[1]-observed[3])
    r['equivalent_within_05r']=bool(metric=='pearson' and r['ci_low']>-.05 and r['ci_high']<.05)
    return r
