"""Small information-matched interventions, independent of human outcomes."""
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit, logit


def pooled_input(embedding, support, kind):
    if support.ndim!=2 or (support<0).any() or (support>=len(embedding)).any():raise ValueError('Invalid support identities')
    z=embedding[support];mask=support.ne(len(embedding)-1);n=mask.sum(1,keepdim=True)
    if (n==0).any():raise ValueError('At least one real support required')
    if kind=='native':return z.mean(1)
    mean=(z*mask[...,None]).sum(1)/n
    count=n.to(z.dtype)/2
    if kind=='cardinality':return torch.cat([mean,count],1)
    real=torch.where(mask[...,None],z,mean[:,None,:])
    if kind=='product':extra=real.prod(1)
    elif kind=='dispersion':extra=abs(real[:,0]-real[:,1])
    else:raise ValueError('Unknown pooling mechanism')
    return torch.cat([mean,extra,count],1)


def collision_bound(a,b):
    """Equal probability, identical input, squared query loss: irreducible variance."""
    return float(np.mean((np.asarray(a)-b)**2)/4)


def reconstruction(z,x,seed=20261210,folds=5):
    from .foundations_math import object_folds
    from sklearn.preprocessing import StandardScaler
    z=np.asarray(z,float);x=np.asarray(x,float)
    if len(z)!=len(x) or not np.isfinite(z).all():raise ValueError('Reconstruction alignment')
    alphas=np.array([.01,.1,1.,10.,100.]);oof=np.zeros_like(x);fold=np.full(len(x),-1);alpha=[]
    def estimates(train,test,a):
        scaler=StandardScaler().fit(z[train]);za=scaler.transform(z[train]);zb=scaler.transform(z[test]);ym=x[train].mean(0)
        return zb@np.linalg.solve(za.T@za+a*np.eye(z.shape[1]),za.T@(x[train]-ym))+ym
    for k,(train,test) in enumerate(object_folds(len(z),folds,seed)):
        error=np.zeros((len(alphas),x.shape[1]))
        for a,b in object_folds(len(train),3,seed+k):
            for j,l2 in enumerate(alphas):error[j]+=np.mean((estimates(train[a],train[b],l2)-x[train[b]])**2,0)
        chosen=alphas[error.argmin(0)];alpha.append(chosen);fold[test]=k
        for l2 in np.unique(chosen):
            ids=np.flatnonzero(chosen==l2);oof[np.ix_(test,ids)]=estimates(train,test,l2)[:,ids]
    alpha=np.array(alpha);selected=np.median(alpha,axis=0);known=np.zeros_like(x)
    for a in np.unique(selected):
        ids=np.flatnonzero(selected==a)
        known[:,ids]=estimates(np.arange(len(z)),np.arange(len(z)),a)[:,ids]
    return dict(known=np.clip(known,0,1),oof=np.clip(oof,0,1),fold=fold,alpha=alpha,
                splits=[(a.tolist(),b.tolist()) for a,b in object_folds(len(z),folds,seed)])


def calibrated_probability(m,entropy,weights):
    m=np.asarray(m,float);h=np.asarray(entropy,float)
    if m.ndim!=2 or h.shape!=(len(m),):raise ValueError('Readout input alignment')
    a,b,g=weights
    return expit(a*logit(np.clip(m,1e-7,1-1e-7))+b+g*h[:,None])


def fit_recalibration(m,entropy,y,l2=.01):
    m=np.asarray(m,float);y=np.asarray(y,float);h=np.asarray(entropy,float)
    if m.shape!=y.shape:raise ValueError('Readout target alignment')
    features=np.stack([logit(np.clip(m,1e-7,1-1e-7)),np.ones_like(m),np.broadcast_to(h[:,None],m.shape)],-1)
    valid=np.isfinite(y)&np.isfinite(m);a=features[valid];target=y[valid];identity=np.array([1.,0.,0.])
    def objective(w):
        v=a@w;loss=np.mean(np.logaddexp(0,v)-target*v)+l2*np.sum((w-identity)**2)/2
        grad=a.T@(expit(v)-target)/len(target)+l2*(w-identity)
        return loss,grad
    r=minimize(objective,identity,jac=True,method='L-BFGS-B',options={'maxiter':200,'ftol':1e-10})
    if not r.success or not np.isfinite(r.x).all():raise ValueError('Readout optimizer failed: '+r.message)
    return r.x


def covariance_weight(a,b,y):
    """Minimize E[(w*a+(1-w)*b-y)^2]; retains correlated residuals."""
    a=np.asarray(a,float);b=np.asarray(b,float);y=np.asarray(y,float);mask=np.isfinite(a+b+y)
    difference=(a-b)[mask];residual=(y-b)[mask];den=np.mean(difference*difference)
    return float(np.clip(np.mean(difference*residual)/den,0,1)) if den>1e-15 else .5


def adaptive_weights(entropy,weights):
    h=np.asarray(entropy,float);valid=np.isfinite(h);out=np.full(h.shape,np.nan)
    out[valid]=np.asarray(weights)[np.minimum((np.clip(h[valid],0,1)*4).astype(int),3)]
    return out


def gate_inputs(a,entropy,b):
    a=np.asarray(a,float);b=np.asarray(b,float);h=np.asarray(entropy,float)
    if a.shape!=b.shape or a.ndim!=2 or len(h)!=len(a):raise ValueError('Gate information differs')
    return np.stack([np.ones_like(a),np.broadcast_to(h[:,None],a.shape),abs(a-b),a*(1-a)+b*(1-b)],-1)


def fit_gate(a,h,b,y,l2=.01):
    f=gate_inputs(a,h,b);valid=np.isfinite(a+b+y);f=f[valid];a=a[valid];b=b[valid];y=y[valid]
    def objective(w):
        g=expit(f@w);prediction=g*a+(1-g)*b;err=prediction-y
        return np.mean(err*err)+l2*(w@w)/2,2*f.T@(err*(a-b)*g*(1-g))/len(y)+l2*w
    r=minimize(objective,np.zeros(4),jac=True,method='L-BFGS-B')
    if not r.success:raise ValueError('Gate optimizer failed')
    return r.x
