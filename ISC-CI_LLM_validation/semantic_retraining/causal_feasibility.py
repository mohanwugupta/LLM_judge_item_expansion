"""Conditional informativeness and selected lower-order matching, without human scores."""
import itertools
import json
import time
import numpy as np
import pandas as pd
from . import causal_study as study, causal_interventions as m
from leuven_expansion import stage1_collection as io


def information_pair(rows,kind):
    options=[]
    for i,j in itertools.permutations(range(len(rows)),2):
        a,b=rows[i],rows[j]
        if min(a['coverage'],b['coverage'])<228 or max(a['prevalence_wasserstein'],b['prevalence_wasserstein'])>.10:continue
        if abs(a['duplicate_fraction']-b['duplicate_fraction'])>.05:continue
        target='context_information_bits' if kind=='context' else 'query_information_bits'
        nuisance='query_information_bits' if kind=='context' else 'context_information_bits'
        if a[target]-b[target] < (.25 if kind=='context' else .01):continue
        if abs(a[nuisance]-b[nuisance]) > (.005 if kind=='context' else .10):continue
        error=np.abs(np.sort(a['object_degrees'])-np.sort(b['object_degrees'])).sum()/max(1,np.sum(a['object_degrees']))
        if error>.25:continue
        options.append((a[target]-b[target],i,j))
    if not options:return None
    _,i,j=max(options);return i,j


def information_feasibility():
    output,report=study.locations();marker=output/'information_feasibility.json'
    if marker.exists():return json.loads(marker.read_text())
    s=study.sources();cfg=study.config();entries=[];attempts=[]
    for draw in range(cfg['candidate_draws']):
        candidates=[];metrics=[]
        for candidate in range(cfg['information_candidates']):
            seed=cfg['seed']+600000+draw*1000+candidate
            ids=m.select_inventory(s['human'],s['original'],s['categories'],'A3',seed)
            matrix=s['human'].loc[:,sorted(ids)];d=m.selection_diagnostics(matrix,s['original'],s['categories'])
            if not study.inventory_valid(d,'A3',325):continue
            info=m.exact_information(matrix.values);metrics.append({**d,**info});candidates.append(matrix)
            attempts.append(dict(draw=draw,candidate=candidate,seed=seed,feature_ids=ids,metrics={**d,**info}))
        for kind,high,low in [('context','A6','A7'),('query','A8','A9')]:
            pair=information_pair(metrics,kind)
            if pair is None:continue
            for family,index in zip([high,low],pair):
                entry=study.save_environment(f'{family}_draw{draw}',program='A',family=family,draw=draw,context=candidates[index],
                    valid=True,primary=False,conditional=True,frozen_encoder='human350',diagnostics=metrics[index])
                entries.append(entry)
        print(json.dumps(dict(stage='information_feasibility',draw=draw,valid_candidates=len(candidates),validated_pairs=len([e for e in entries if e['draw']==draw])//2)),flush=True)
    for high,low in [('A6','A7'),('A8','A9')]:
        pairs=[e['draw'] for e in entries if e['family']==high]
        if len(pairs)>=cfg['primary_draws']:
            for e in entries:
                if e['family'] in [high,low] and e['draw'] in pairs[:cfg['primary_draws']]:e['conditional_primary']=True
    validations=[]
    for e in entries:
        if e['valid']:
            matrix=pd.read_csv(e['context']['path'],index_col=0)
            check=m.monte_carlo_information(matrix.values,cfg['information_probe_samples'],cfg['seed']+900000+e['draw'])
            validations.append(dict(environment=e['id'],**check))
    record=dict(environments=entries,attempts=attempts,independent_sampler_validation=validations,selection_used_human_scores=False,
        no_pair_found_is_finite_search_failure_not_impossibility=True)
    io.freeze(marker,record);return record


def select_targets(actual,domain,category,seed):
    x=np.asarray(actual,bool);domain=np.asarray(domain);rng=np.random.default_rng(seed)
    eligible=np.flatnonzero(x[domain==1].sum(0)>=4)
    candidate=sorted({tuple(sorted(rng.choice(eligible,2,replace=False))) for _ in range(20000)})
    candidate=np.array(candidate,int);overlap=(x[:,candidate[:,0]]&x[:,candidate[:,1]]).sum(0)
    candidate=candidate[overlap>=2];feature_pairs=candidate[rng.choice(len(candidate),min(256,len(candidate)),replace=False)]
    idx=np.flatnonzero(domain==1);a,b=np.triu_indices(len(idx),1);pairs=np.column_stack([idx[a],idx[b]])
    same=np.asarray(category)[pairs[:,0]]==np.asarray(category)[pairs[:,1]];selected=[]
    for mask in [same,~same]:
        options=pairs[mask];selected.extend(options[rng.choice(len(options),min(128,len(options)),replace=False)].tolist())
    packed=np.packbits(x[:,eligible].T,axis=1);_,groups=np.unique(packed,axis=0,return_inverse=True);duplicates=[]
    for group in np.unique(groups):
        f=eligible[groups==group]
        if len(f)>1:duplicates.extend([(int(f[0]),int(j)) for j in f[1:]])
    duplicates=np.array(duplicates,int).reshape(-1,2)
    if len(duplicates)>128:duplicates=duplicates[rng.choice(len(duplicates),128,replace=False)]
    return dict(feature_pairs=feature_pairs,object_pairs=np.array(selected,int),duplicate_pairs=duplicates)


def optimize_null(actual,start,base,pool,domain,categories,tasks,branch,targets,seed,proposals=20000):
    original=np.asarray(actual,bool);x=np.asarray(start,bool).copy();base=np.asarray(base,bool);pool=np.asarray(pool,bool)&~base
    rows,cols=m.null_strata(domain,categories,tasks,original,'B2');pairs=[];common=[]
    for i in range(len(x)):
        for j in range(i+1,len(x)):
            if rows[i]!=rows[j]:continue
            available=np.flatnonzero(pool[i]&pool[j])
            for group in np.unique(cols[available]):
                f=available[cols[available]==group]
                if len(f)>1:pairs.append((i,j));common.append(f)
    rng=np.random.default_rng(seed);domain=np.asarray(domain,bool);eligible=original[domain].sum(0)>=4;n=original[domain][:,eligible].sum(0)
    weights=.5/(int(eligible.sum())*n*(n-1)) if eligible.any() else np.array([])
    chosen=targets['feature_pairs' if branch=='B3_F' else 'object_pairs' if branch=='B3_O' else 'duplicate_pairs']
    M=len(chosen)
    def values(matrix,indices=None):
        ff=chosen if indices is None else chosen[indices]
        if not len(ff):return np.array([],float)
        if branch=='B3_F':
            return np.concatenate([(matrix[:,ff[:,0]]&matrix[:,ff[:,1]]).sum(0),(matrix[domain][:,ff[:,0]]&matrix[domain][:,ff[:,1]]).sum(0)]).astype(float)
        if branch=='B3_O':return ((matrix[ff[:,0]][:,eligible]&matrix[ff[:,1]][:,eligible])*weights).sum(1)
        return (matrix[:,ff[:,0]]!=matrix[:,ff[:,1]]).sum(0).astype(float)
    target=values(original);current=values(x)
    if not M:return x,dict(objective_before=np.nan,objective_after=np.nan,valid_target_count=0)
    def energy(v):return float(np.sum((v-target)**2))
    before=cost=energy(current);accepted=0;valid=0;trace=[];began=time.monotonic()
    for iteration in range(proposals):
        if not pairs:break
        k=int(rng.integers(len(pairs)));i,j=pairs[k];fset=common[k]
        a=fset[x[i,fset]&~x[j,fset]];b=fset[x[j,fset]&~x[i,fset]]
        if not len(a) or not len(b):continue
        f=int(rng.choice(a));g=int(rng.choice(b));valid+=1
        affected=np.flatnonzero(np.isin(chosen,[i,j]).any(1) if branch=='B3_O' else np.isin(chosen,[f,g]).any(1))
        slots=np.concatenate([affected,affected+M]) if branch=='B3_F' else affected
        x[i,f]=False;x[j,g]=False;x[i,g]=True;x[j,f]=True
        new=values(x,affected);candidate=cost+float(np.sum((new-target[slots])**2-(current[slots]-target[slots])**2))
        if candidate<=cost+1e-20:
            current[slots]=new;cost=max(0.,candidate);accepted+=1
        else:x[i,f]=True;x[j,g]=True;x[i,g]=False;x[j,f]=False
        if iteration%1000==0:trace.append(dict(proposals=iteration,objective=cost))
    record=dict(objective_before=before,objective_after=energy(values(x)),valid_target_count=M,
        proposals=proposals,valid_proposals=valid,accepted=accepted,trace=trace,elapsed_seconds=time.monotonic()-began)
    final=values(x)
    if branch=='B3_F':record.update(pair_count_mae=float(np.mean(np.abs(final-target))),exact_pair_fraction=float(np.mean(final==target)))
    elif branch=='B3_O':record['normalized_pair_rmse']=float(np.sqrt(np.mean((final-target)**2))/max(1e-30,np.sqrt(np.mean(target**2))))
    else:
        def duplicates(y):return y.shape[1]-len(np.unique(np.packbits(y.T,axis=1),axis=0))
        record.update(selected_duplicate_equality=float(np.mean(final==0)),global_duplicate_relative_error=abs(duplicates(x)-duplicates(original))/max(1,duplicates(original)))
    if not m.validate_null(original,x,base,pool,domain,categories,tasks,'B2')['hard_constraints_valid']:raise ValueError('Optimization broke lower-order controls')
    return x,record


def null_feasibility():
    output,report=study.locations();marker=output/'advanced_null_feasibility.json'
    if marker.exists():return json.loads(marker.read_text())
    s=study.sources();primary=study.prepare_B();selected=[e for e in primary['environments'] if e['family']=='B2' and e['primary']]
    targets=select_targets(s['actual'].values,s['domain'],s['objects'].category.values,study.config()['seed'])
    np.savez_compressed(output/'fixed_pairwise_targets.npz',**targets);entries=[]
    idx=s['common'].matched_index.to_numpy(int);names=s['common'].current_object.tolist();eligible=s['actual'].iloc[idx].sum(0).ge(4)
    for e in selected:
        start=pd.read_csv(e['semantic']['path'],index_col=0).to_numpy(bool)
        for branch in ['B3_F','B3_O','B4_R']:
            values,audit=optimize_null(s['actual'].values,start,s['fixed'].values,s['pool'],s['domain'],s['objects'].category.values,s['task'],
                branch,targets,study.config()['seed']+700000+e['draw'],proposals=20000)
            d=m.validate_null(s['actual'].values,values,s['fixed'].values,s['pool'],s['domain'],s['objects'].category.values,s['task'],'B2')
            target_valid=(audit.get('pair_count_mae',1)<=.10 and audit.get('exact_pair_fraction',0)>=.90) if branch=='B3_F' else audit.get('normalized_pair_rmse',1)<=.05 if branch=='B3_O' else (audit.get('selected_duplicate_equality',0)>=.99 and audit.get('global_duplicate_relative_error',1)<=.05)
            valid=bool(target_valid and d['hard_constraints_valid'] and d['completion_movement']>=.15 and d['all_positive_movement']>=.10)
            matrix=pd.DataFrame(values,index=s['actual'].index,columns=s['actual'].columns).astype(np.int8);ctx=matrix.iloc[idx].loc[:,eligible].copy();ctx.index=names
            entries.append(study.save_environment(f"{branch}_draw{e['draw']}",program='B',family=branch,draw=e['draw'],context=ctx,semantic=matrix,
                valid=valid,primary=False,conditional=True,frozen_encoder='v6277',diagnostics=d,optimization=audit))
            print(json.dumps(dict(stage='advanced_null_feasibility',branch=branch,draw=e['draw'],valid=valid,diagnostics=audit)),flush=True)
    record=dict(environments=entries,no_B5=True,neural_extension_requires_resource_review=True)
    io.freeze(marker,record);return record
