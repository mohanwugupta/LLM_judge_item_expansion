"""Paired functional uncertainty and grouped prospective risk validation."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .environment_interactions_controls import bootstrap_summary


def paired_control_bootstrap(frame,draws=2000,seed=20261214):
    keys=['draw','seed','object','task']; y=frame.difference.to_numpy(float)
    indices=[]; sizes=[]
    for key in keys:
        labels,idx=np.unique(frame[key],return_inverse=True); indices.append(idx); sizes.append(len(labels))
    rng=np.random.default_rng(seed); samples=[]
    for _ in range(draws):
        weights=np.ones(len(y))
        for idx,n in zip(indices,sizes):
            weights*=rng.multinomial(n,np.full(n,1/n))[idx]
        valid=np.isfinite(y); total=weights[valid].sum()
        samples.append(float(np.sum(y[valid]*weights[valid])/total) if total else np.nan)
    result=bootstrap_summary(float(np.nanmean(y)),samples)
    return dict(result,difference=float(np.nanmean(y)),split_draws=sizes[0],model_seeds=sizes[1],
                object_clusters=sizes[2],task_clusters=sizes[3],independent_environments=1,
                axes='crossed paired split/seed/object/task, not environmental replications')


def predictive_metrics(prediction,observed,low=None,high=None):
    p,y=np.asarray(prediction,float),np.asarray(observed,float); valid=np.isfinite(p+y); p,y=p[valid],y[valid]
    if not len(y):
        return dict(n=0,rmse=np.nan,mae=np.nan,spearman=np.nan,calibration_slope=np.nan,calibration_intercept=np.nan,interval_coverage=np.nan)
    slope=float(np.cov(p,y,ddof=0)[0,1]/np.var(p)) if np.ptp(p)>1e-15 else np.nan
    rank=float(spearmanr(p,y).statistic) if np.ptp(p)>1e-15 and np.ptp(y)>1e-15 else np.nan
    coverage=float(((y>=np.asarray(low)[valid])&(y<=np.asarray(high)[valid])).mean()) if low is not None else np.nan
    return dict(n=len(y),rmse=float(np.sqrt(np.mean((p-y)**2))),mae=float(np.mean(abs(p-y))),
                spearman=rank,calibration_slope=slope,calibration_intercept=float(y.mean()-slope*p.mean()),interval_coverage=coverage)


def fit_risk_response(features,outcomes,groups):
    x=np.asarray(features,float); y=np.asarray(outcomes,float); groups=np.asarray(groups)
    unique=np.unique(groups)
    if len(unique)<2:
        raise ValueError('At least two condition groups required; seeds cannot substitute')
    folds=list(GroupKFold(min(4,len(unique))).split(x,y,groups)); scores=[]; residuals=[]
    for alpha in [.1,1.,10.]:
        cv=np.full(len(y),np.nan)
        for a,b in folds:
            model=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(x[a],y[a]); cv[b]=model.predict(x[b])
        scores.append(np.mean((cv-y)**2)); residuals.append(cv-y)
    k=int(np.argmin(scores)); alpha=[.1,1.,10.][k]
    model=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(x,y)
    radius=float(np.quantile(abs(residuals[k]),.95))
    return dict(model=model,alpha=alpha,radius=radius,fit_groups=unique.tolist(),fit_rows=len(y),
                interval='95% absolute grouped-CV residual quantile; empirical, not distribution-free coverage guarantee',
                residuals=residuals[k])


def item_risk_bootstrap(predictions,truth,support,queries,draws=2000,seed=20261214):
    truth=np.asarray(truth,float); q=np.asarray(queries,int); support=np.asarray(support,int)
    mask=~np.any(support[:,:,None]==q[None,None,:],axis=1)
    rng=np.random.default_rng(seed)
    episodes=rng.multinomial(len(truth),np.full(len(truth),1/len(truth)),size=draws)
    objects=rng.multinomial(len(q),np.full(len(q),1/len(q)),size=draws)
    denominator=((episodes@mask.astype(float))*objects).sum(1)
    result={}
    for name,p in predictions.items():
        error=(np.asarray(p)[:,q]-truth[:,q])**2
        numerator=((episodes@(error*mask))*objects).sum(1)
        result[name]=np.divide(numerator,denominator,out=np.full(draws,np.nan),where=denominator>0)
    return result


def shared_draw_weights(keys,sizes,draws=2000,seed=20261215):
    rng=np.random.default_rng(seed); weights={}
    for key,n in sorted(set(zip(keys,sizes))):
        if n<1: raise ValueError('Positive evaluation-draw count required')
        if key in weights: raise ValueError('One shared condition cannot have inconsistent draw counts')
        weights[key]=rng.multinomial(n,np.full(n,1/n),size=draws)/n
    return [weights[key] for key in keys]
