"""Outcome-blind inventory selection, constrained nulls and exact experience statistics."""
import time
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from .characterization_metrics import feature_categories
from .experience_math import entropy


def bin_ids(counts,bins):return np.searchsorted(np.asarray(bins[1:]),counts,side='left')


def selection_diagnostics(matrix,reference,categories,bins=(3,7,15,31,63,127,228)):
    x=matrix.to_numpy(float);ref=reference.to_numpy(float);n=x.sum(0);target=ref.sum(0)
    f,_,_=feature_categories(x,categories);patterns=np.unique(np.packbits(x.T.astype(np.uint8),axis=1),axis=0)
    return dict(objects=len(x),features=x.shape[1],coverage=int((x.sum(1)>0).sum()),
        prevalence_histogram_exact=bool(np.array_equal(np.bincount(bin_ids(n,bins),minlength=len(bins)-1),np.bincount(bin_ids(target,bins),minlength=len(bins)-1))),
        prevalence_wasserstein=float(np.abs(np.sort(n)-np.sort(target)).sum()/target.sum()) if len(n)==len(target) else np.nan,
        bridge_fraction=float(f.bridge.mean()),category_entropy_bits=float(f.category_entropy_bits.mean()),
        duplicate_fraction=float(1-len(patterns)/len(n)),effective_membership_patterns=len(patterns),
        object_degrees=x.sum(1).tolist(),prevalence=n.astype(int).tolist())


def select_inventory(matrix,reference,categories,condition,seed,bins=(3,7,15,31,63,127,228)):
    rng=np.random.default_rng(seed);K=reference.shape[1]
    if matrix.shape[1]<K:raise ValueError('Insufficient existing features; no invented columns')
    if condition=='A2':return matrix.columns[rng.choice(matrix.shape[1],K,replace=False)].tolist()
    n=matrix.sum(0).to_numpy();target=reference.sum(0).to_numpy();a=bin_ids(target,bins);b=bin_ids(n,bins)
    for g in np.unique(a):
        if (a==g).sum()>(b==g).sum():raise ValueError('Prevalence stratum unavailable')
    cost=np.abs(np.log2(target[:,None])-np.log2(n[None,:]))
    cost+=rng.uniform(0,.20,cost.shape)
    if condition in ['A4','A5']:
        f,_,_=feature_categories(matrix.to_numpy(float),categories)
        reward=.5*f.bridge.to_numpy()+.1*f.category_entropy_bits.fillna(0).to_numpy()
        cost+=(-1 if condition=='A4' else 1)*reward[None,:]
    elif condition not in ['A3','A6','A7','A8','A9']:raise ValueError('Unknown selection rule')
    cost[a[:,None]!=b[None,:]]=1e9
    rows,cols=linear_sum_assignment(cost)
    if len(rows)!=K or (cost[rows,cols]>1e8).any():raise ValueError('No valid distinct column match')
    return matrix.columns[cols].tolist()


def null_strata(domain,categories,tasks,x,family):
    domain=np.asarray(domain,int);tasks=np.asarray(tasks,int)
    row_labels=[str(d) if family=='B1' else str(d)+':'+str(c) for d,c in zip(domain,categories)]
    _,rows=np.unique(row_labels,return_inverse=True)
    eligible=np.asarray(x,bool)[domain==1].sum(0)>=4
    return rows,tasks*2+eligible.astype(int)


def validate_null(original,candidate,base,pool,domain,categories,tasks,family):
    x=np.asarray(original,bool);y=np.asarray(candidate,bool);base=np.asarray(base,bool);pool=np.asarray(pool,bool)
    rows,cols=null_strata(domain,categories,tasks,x,family)
    checks=dict(source_positives_preserved=bool(y[base].all()),structural_zeros_preserved=bool(not (y&~base&~pool).any()),
        row_margins=bool(np.array_equal(x.sum(1),y.sum(1))),column_margins=bool(np.array_equal(x.sum(0),y.sum(0))))
    checks['nested_feature_margins']=all(np.array_equal(x[np.asarray(domain)==g].sum(0),y[np.asarray(domain)==g].sum(0)) for g in np.unique(domain))
    checks['task_and_retention_row_margins']=all(np.array_equal(x[:,cols==g].sum(1),y[:,cols==g].sum(1)) for g in np.unique(cols))
    checks['category_feature_margins']=all(np.array_equal(x[rows==g].sum(0),y[rows==g].sum(0)) for g in np.unique(rows))
    additions=x&~base;lost=int((x&~y).sum())
    return dict(**checks,hard_constraints_valid=all(checks.values()),lost_positive_cells=lost,
        completion_movement=lost/max(1,int(additions.sum())),all_positive_movement=lost/max(1,int(x.sum())),
        symmetric_cell_changes=int((x!=y).sum()))


def randomize_completion(original,base,pool,domain,categories,tasks,family,seed,swaps_per_edge=5,max_proposals=2000000):
    original=np.asarray(original,bool);base=np.asarray(base,bool);pool=np.asarray(pool,bool)&~base
    x=original&~base;before=x.copy()
    if (base&~original).any() or (x&~pool).any():raise ValueError('Actual additions must lie inside frozen K10 support')
    row_groups,col_groups=null_strata(domain,categories,tasks,original,family)
    pairs=[];commons=[]
    for i in range(len(x)):
        for j in range(i+1,len(x)):
            if row_groups[i]!=row_groups[j]:continue
            common=np.flatnonzero(pool[i]&pool[j])
            for group in np.unique(col_groups[common]):
                part=common[col_groups[common]==group]
                if len(part)>=2:pairs.append((i,j));commons.append(part)
    rng=np.random.default_rng(seed);target=int(x.sum())*swaps_per_edge;accepted=0;proposals=0;trace=[];started=time.monotonic()
    while pairs and accepted<target and proposals<max_proposals:
        k=int(rng.integers(len(pairs)));i,j=pairs[k];common=commons[k];proposals+=1
        a=common[x[i,common]&~x[j,common]];b=common[x[j,common]&~x[i,common]]
        if not len(a) or not len(b):continue
        f=int(rng.choice(a));g=int(rng.choice(b));x[i,f]=False;x[j,g]=False;x[i,g]=True;x[j,f]=True;accepted+=1
        if accepted%max(1,target//40)==0:
            trace.append(dict(accepted=accepted,proposals=proposals,moved_fraction=float((before&~x).sum()/max(1,before.sum()))))
    tail=[r['moved_fraction'] for r in trace[-10:]]
    audit=dict(seed=seed,accepted_swaps=accepted,target_swaps=target,proposals=proposals,eligible_row_pair_strata=len(pairs),
        acceptance_rate=accepted/max(1,proposals),trace=trace,tail_movement_range=max(tail)-min(tail) if len(tail)>=3 else 1.,
        elapsed_seconds=time.monotonic()-started,independent_chain_not_claimed_uniform_equilibrium=True)
    y=base|x;checks=validate_null(original,y,base,pool,domain,categories,tasks,family)
    if not checks['hard_constraints_valid']:raise ValueError('Constrained swap violated a hard invariant')
    return y,audit


def exact_information(x,batch_size=128):
    """Enumerate all min4 singleton/unordered-pair supports; no dense cubic tensor."""
    started=time.monotonic();x=np.asarray(x,float);N,F=x.shape;n=x.sum(0)
    if F==0 or (n<4).any():raise ValueError('Exact primary engine requires min4 nonempty contexts')
    pi=np.full(F,1/F);u=x@pi;v=x@(pi/n)
    _,inverse,counts=np.unique(np.packbits(x.T.astype(np.uint8),axis=1),axis=0,return_inverse=True,return_counts=True)
    logdup=np.log2(counts[inverse]);prior_group_entropy=float(entropy(counts/F))
    totals=dict(support_mass=0.,posterior_entropy_bits=0.,group_posterior_entropy_bits=0.,effective_hypotheses=0.,
        query_posterior_entropy_bits=0.,query_prior_entropy_bits=0.,query_naive_prior_entropy_bits=0.,
        query_bce_slot_entropy_bits=0.,query_squared_update=0.,positive_mass=0.,positive_squared=0.,negative_mass=0.,negative_squared=0.)
    a,b=np.triu_indices(N,1)
    for t,first,second in [(1,np.arange(N),None),(2,a,b)]:
        prior_q=np.clip((u-t*v)/(1-t*v),0,1);prior_h=entropy(np.stack([prior_q,1-prior_q],axis=1))
        naive_h=entropy(np.stack([u,1-u],axis=1));factor=pi*.5/n if t==1 else pi/(n*(n-1))
        for start in range(0,len(first),batch_size):
            ii=first[start:start+batch_size];w=x[ii]*factor
            jj=None if t==1 else second[start:start+batch_size]
            if t==2:w*=x[jj]
            z=w.sum(1);valid=z>0
            if not valid.any():continue
            ii=ii[valid];w=w[valid];z=z[valid]
            if t==2:jj=jj[valid]
            posterior=w/z[:,None];h=entropy(posterior);p=np.clip(posterior@x.T,0,1)
            qmask=np.ones_like(p,bool);qmask[np.arange(len(ii)),ii]=False
            if t==2:qmask[np.arange(len(ii)),jj]=False
            qh=entropy(np.stack([p,1-p],axis=-1));den=N-t
            totals['support_mass']+=float(z.sum());totals['posterior_entropy_bits']+=float(z@h)
            totals['group_posterior_entropy_bits']+=float(z@(h-posterior@logdup));totals['effective_hypotheses']+=float(z@(2**h))
            for name,values in [('query_posterior_entropy_bits',qh),('query_prior_entropy_bits',np.broadcast_to(prior_h,p.shape)),
                    ('query_naive_prior_entropy_bits',np.broadcast_to(naive_h,p.shape)),('query_squared_update',(p-prior_q)**2),
                    ('positive_mass',p),('positive_squared',p*p),('negative_mass',1-p),('negative_squared',(1-p)**2)]:
                totals[name]+=float(z@(np.where(qmask,values,0).sum(1)/den))
            totals['query_bce_slot_entropy_bits']+=float(z@(np.where(qmask,qh,0).sum(1)/N))
    if not np.isclose(totals['support_mass'],1,atol=1e-10):raise ValueError('Exact support distribution did not normalize')
    totals.update(prior_context_entropy_bits=float(np.log2(F)),prior_group_entropy_bits=prior_group_entropy,
        context_information_bits=float(np.log2(F)-totals['posterior_entropy_bits']),
        query_information_bits=totals['query_prior_entropy_bits']-totals['query_posterior_entropy_bits'],
        positive_predictability=totals['positive_squared']/totals['positive_mass'] if totals['positive_mass'] else np.nan,
        negative_predictability=totals['negative_squared']/totals['negative_mass'] if totals['negative_mass'] else np.nan,
        elapsed_seconds=time.monotonic()-started,exact_not_monte_carlo=True)
    return totals


def monte_carlo_information(x,samples,seed):
    """Independent native sampler validation; no outcome-dependent tolerances."""
    from .experience_math import Experience
    x=np.asarray(x,float);N,F=x.shape;n=x.sum(0);e=Experience(x);rng=np.random.default_rng(seed)
    rows=[];u=x.mean(1);v=(x/n).mean(1)
    for _ in range(samples):
        f=int(rng.integers(F));t=int(rng.integers(1,3));s=rng.choice(np.flatnonzero(x[:,f]),t,replace=False)
        z=e.infer(s);p=e.membership(z['posterior'])[:N];mask=np.ones(N,bool);mask[s]=False
        q0=np.clip((u-t*v)/(1-t*v),0,1)
        rows.append([z['entropy_bits'],float(entropy(np.stack([p[mask],1-p[mask]],axis=1)).mean()),
            float(entropy(np.stack([q0[mask],1-q0[mask]],axis=1)).mean())])
    values=np.asarray(rows);exact=exact_information(x);comparisons=[]
    for j,key in enumerate(['posterior_entropy_bits','query_posterior_entropy_bits','query_prior_entropy_bits']):
        estimate=float(values[:,j].mean());se=float(values[:,j].std(ddof=1)/np.sqrt(samples));tol=max(.005,5*se)
        comparisons.append(dict(metric=key,estimate=estimate,exact=exact[key],standard_error=se,tolerance=tol,passed=abs(estimate-exact[key])<=tol))
    return dict(samples=samples,seed=seed,comparisons=comparisons,passed=all(r['passed'] for r in comparisons))
