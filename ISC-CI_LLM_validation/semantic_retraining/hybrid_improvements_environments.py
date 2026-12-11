"""Independent intermediate B1 paths, preserving the prior hard invariants."""
import numpy as np
from .causal_interventions import null_strata,validate_null


def initial_swappable(original,base,pool,domain,categories,tasks):
    original=np.asarray(original,bool);base=np.asarray(base,bool);pool=np.asarray(pool,bool)&~base;x=original&~base
    groups,columns=null_strata(domain,categories,tasks,original,'B1');movable=np.zeros_like(x)
    for i in range(len(x)):
        for j in range(i+1,len(x)):
            if groups[i]!=groups[j]:continue
            ids=np.flatnonzero(pool[i]&pool[j])
            for c in np.unique(columns[ids]):
                part=ids[columns[ids]==c];a=part[x[i,part]&~x[j,part]];b=part[x[j,part]&~x[i,part]]
                if len(a) and len(b):movable[i,a]=True;movable[j,b]=True
    return movable


def movement_characterization():
    from . import hybrid_improvements_study as study,causal_study,causal_execution
    from leuven_expansion import stage1_collection as io
    import pandas as pd
    folder=study.OUTPUT/'movement_characterization'
    if study.done(folder):return
    s=causal_study.sources();actual=s['actual'].values.astype(bool);base=s['fixed'].values.astype(bool)
    movable=initial_swappable(actual,base,s['pool'],s['domain'],s['objects'].category.values,s['task']);rows=[]
    for mid in prepare_intermediates()['environments']:
        endpoint=next(e for e in causal_execution.plan()['environments'] if e['id']==mid['endpoint'])
        for level,path in [('intermediate',mid['semantic']),('degraded',endpoint['semantic']['path'])]:
            y=pd.read_csv(path,index_col=0).values.astype(bool);lost=actual&~y
            rows.append(dict(draw=mid['draw'],level=level,eligible_completion_positive_count=int((actual&~base).sum()),initially_swappable_positive_count=int(movable.sum()),
                             lost_completion_positives=int(lost.sum()),fraction_all_completion_relocated=float(lost.sum()/(actual&~base).sum()),
                             initially_swappable_relocated=int((lost&movable).sum()),fraction_initially_swappable_relocated=float((lost&movable).sum()/max(1,movable.sum())),
                             lost_initially_nonlocal_positives=int((lost&~movable).sum())))
    pd.DataFrame(rows).to_csv(folder/'movement_denominators.csv',index=False);np.save(folder/'initially_swappable_mask.npy',movable)
    study.finish(folder,scope='Initial valid-switch movability, not a global reachability proof; frozen intermediate matrices unchanged')


def partial_null(original,base,pool,domain,categories,tasks,target,seed,max_proposals=2000000):
    original=np.asarray(original,bool);base=np.asarray(base,bool);pool=np.asarray(pool,bool)&~base
    x=original&~base;initial=x.copy();groups,columns=null_strata(domain,categories,tasks,original,'B1')
    pairs=[];common=[]
    for i in range(len(x)):
        for j in range(i+1,len(x)):
            if groups[i]!=groups[j]:continue
            available=np.flatnonzero(pool[i]&pool[j])
            for c in np.unique(columns[available]):
                ids=available[columns[available]==c]
                if len(ids)>1:pairs.append((i,j));common.append(ids)
    rng=np.random.default_rng(seed);accepted=0;movement=0.;trace=[]
    for proposal in range(max_proposals):
        if movement>=target:break
        if not pairs:raise ValueError('No movable assignments')
        k=int(rng.integers(len(pairs)));i,j=pairs[k];ids=common[k]
        a=ids[x[i,ids]&~x[j,ids]];b=ids[x[j,ids]&~x[i,ids]]
        if not len(a) or not len(b):continue
        f=int(rng.choice(a));g=int(rng.choice(b));x[i,f]=x[j,g]=False;x[i,g]=x[j,f]=True;accepted+=1
        movement=float((initial&~x).sum()/max(1,initial.sum()))
        if accepted%100==0:trace.append(dict(accepted=accepted,movement=movement))
    result=base|x;audit=validate_null(original,result,base,pool,domain,categories,tasks,'B1')
    if not audit['hard_constraints_valid'] or movement<target:raise ValueError('Intermediate trajectory failed validity/first-passage gate')
    return result,dict(seed=seed,target=target,movement=movement,accepted_swaps=accepted,proposals=proposal+1,
                       trace=trace,validation=audit,independent_trajectory=True,not_equilibrium_sample=True)


def prepare_intermediates():
    import pandas as pd
    from leuven_expansion import stage1_collection as io
    from . import hybrid_improvements_study as study,causal_study,causal_execution
    folder=study.OUTPUT/'intermediates'
    if study.done(folder):return study.read(folder/'manifest.json')
    sources=causal_study.sources();old=causal_execution.plan();rows=[]
    actual=sources['actual'];ids=sources['common'].matched_index.to_numpy(int);eligible=actual.iloc[ids].sum(0).ge(4);names=sources['common'].current_object.tolist()
    for draw in range(3):
        parent=next(e for e in old['environments'] if e['id']==f'B1_draw{draw}')
        target=.5*parent['diagnostics']['completion_movement'];path=folder/f'draw{draw}_semantic.csv';audit=folder/f'draw{draw}_audit.json'
        if path.exists() and audit.exists():values=pd.read_csv(path,index_col=0).values;record=study.read(audit)
        else:
            values,record=partial_null(actual.values,sources['fixed'].values,sources['pool'],sources['domain'],sources['objects'].category.values,sources['task'],target,2026121400+draw)
            causal_study.freeze_matrix(path,pd.DataFrame(values,index=actual.index,columns=actual.columns));io.freeze(audit,record)
        context=pd.DataFrame(values,index=actual.index,columns=actual.columns).iloc[ids].loc[:,eligible];context.index=names
        cp=folder/f'draw{draw}_context.csv';causal_study.freeze_matrix(cp,context)
        rows.append(dict(draw=draw,semantic=str(path),context=str(cp),audit=str(audit),endpoint=parent['id'],endpoint_movement=parent['diagnostics']['completion_movement'],intermediate_movement=record['movement']))
    io.freeze(folder/'manifest.json',dict(environments=rows,independent_trajectories=True));study.finish(folder);return study.read(folder/'manifest.json')
