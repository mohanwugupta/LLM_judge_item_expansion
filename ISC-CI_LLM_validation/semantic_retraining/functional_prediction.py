"""Fixed-matrix error manipulations and train-only, bounded predictive theories."""
import numpy as np
from scipy.special import xlogy
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .functional_math import error_moments, weighted_error_prediction


def structured_errors(x, relevance, groups, false_positives, false_negatives, seed):
    x = np.asarray(x, float); relevance = np.asarray(relevance); groups = np.asarray(groups)
    if not np.isin(x, [0,1]).all() or x.shape[1] != len(relevance) or len(groups) != len(relevance):
        raise ValueError('Aligned binary memberships, relevance and original task groups required')
    rng = np.random.default_rng(seed); order = np.argsort(relevance, kind='stable')
    quartile = max(1, x.shape[1]//4); high, low = order[-quartile:], order[:quartile]
    result = dict(E0=x.copy()); counts = [(0,int(false_positives)),(1,int(false_negatives))]
    for family, features in [('E1',high),('E2',low),('E3',np.arange(x.shape[1])),('E4',np.arange(x.shape[1]))]:
        z = x.copy()
        _, inverse = np.unique(groups, return_inverse=True)
        shared = rng.random((len(x),len(set(inverse))))[:,inverse]
        for truth, count in counts:
            candidates = np.argwhere((x[:,features] == truth))
            if count < 0 or count > len(candidates):
                raise ValueError('Frozen error budget infeasible')
            if family == 'E4':
                priorities = shared[candidates[:,0],features[candidates[:,1]]]+rng.random(len(candidates))*1e-6
                ids = np.argsort(priorities,kind='stable')[:count]
            else:
                ids = rng.choice(len(candidates),size=count,replace=False)
            cells = candidates[ids]; z[cells[:,0],features[cells[:,1]]] = 1-truth
        result[family] = z
    z = x.copy()
    for f in range(x.shape[1]):
        for truth, _ in counts:
            candidates = np.flatnonzero(x[:,f] == truth)
            count = int(((x[:,f]==truth)&(result['E4'][:,f]!=truth)).sum())
            z[rng.choice(candidates,size=count,replace=False),f] = 1-truth
    result['E5'] = z
    return result


def entropy_bins(p):
    p = np.asarray(p, float)
    h = -xlogy(p,p).sum(1)/np.log(max(2,p.shape[1]))
    return np.minimum(3,np.floor(np.clip(h,0,1)*4)).astype(int)


@threadpool_limits.wrap(limits=1)
def train_theory(x, z, posterior, exact, train_rows, rank=8, support=None):
    rows = np.asarray(train_rows,int); x = np.asarray(x)[rows]; z = np.asarray(z)[rows]
    e = z-x; p = np.asarray(posterior,float); exact = np.asarray(exact,float)
    if p.shape != exact.shape or p.shape[1] != x.shape[1]:
        raise ValueError('Training posterior and membership feature identities differ')
    a = (p-exact) @ x.T
    mask = np.ones(a.shape, bool)
    if support is not None:
        mask = ~np.any(np.asarray(support)[:,:,None] == rows[None,None,:],axis=1)
    global_moments = error_moments(e,rank=rank,shrinkage=.5)
    bins = entropy_bins(p); conditional = []
    for k in range(4):
        select = bins == k
        if not select.any():
            select = np.ones(len(p),bool)
        valid = mask[select]; values = a[select]
        count = max(1,int(valid.sum()))
        conditional.append(dict(context_second=float(np.sum(values**2*valid)/count),
            cross_vector=((values*valid).sum(0) @ e)/count,
            moments=error_moments(e,rank=rank,shrinkage=.5,weights=valid.sum(0)),
            episodes=int(select.sum()), valid_pairs=int(valid.sum()),
            fallback=bool(not (bins==k).any())))
    return dict(moments=global_moments, conditional=conditional,
                global_mse=float(np.mean(e**2)), marginal_variance=float(np.mean(np.var(e,axis=0)))/e.shape[1],
                queries=len(rows), rank=min(rank,min(e.shape)), features=e.shape[1],
                training_only=True, shrinkage=.5, entropy_bins=4,
                limitation='Conditional error moments weight training queries by availability in each of four posterior-entropy bins; not a full generative error model')


def predict_theory(theory, posterior):
    p = np.asarray(posterior,float); m = theory['moments']
    bias = (p @ m['bias'])**2
    diagonal = m['diagonal']/(1-m['shrinkage'])
    t2 = bias+(p**2)@diagonal
    t3 = np.zeros(len(p)); t4=t3.copy(); bins=entropy_bins(p)
    for k in range(4):
        select = bins == k; c = theory['conditional'][k]
        t3[select]=weighted_error_prediction(p[select],c['moments'])
        t4[select]=t3[select]+c['context_second']+2*(p[select] @ c['cross_vector'])
    # Nonnegative risk projection is not used in the exact decomposition.
    return dict(T0=np.full(len(p),theory['global_mse']),
                T1=bias+theory['marginal_variance'], T2=t2, T3=t3, T4=np.maximum(0,t4))


def grouped_risk_prediction(features, outcomes, groups, heldout_group):
    x=np.asarray(features,float); y=np.asarray(outcomes,float); groups=np.asarray(groups)
    train=groups!=heldout_group; test=~train
    if not train.any() or not test.any():
        raise ValueError('Disjoint nonempty predictive fit/test groups required')
    fit_groups=np.unique(groups[train]); scores=[]
    if len(fit_groups) >= 2:
        for alpha in [.1,1.,10.]:
            losses=[]
            for a,b in GroupKFold(min(4,len(fit_groups))).split(x[train],y[train],groups[train]):
                model=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(x[train][a],y[train][a])
                losses.extend((model.predict(x[train][b])-y[train][b])**2)
            scores.append(float(np.mean(losses)))
        alpha=[.1,1.,10.][int(np.argmin(scores))]
    else:
        alpha=1.
    model=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(x[train],y[train])
    return dict(prediction=model.predict(x[test]),fit_groups=fit_groups.tolist(),fit_rows=int(train.sum()),alpha=alpha,
                predictor='empirical grouped ridge, NOT exact mathematical theory')
