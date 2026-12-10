"""Versioned, outcome-blind A/B intervention preparation and validity gates."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from leuven_expansion import stage1_collection as io
from . import unified_expansion as baseline, characterization_data as characterization
from . import causal_interventions as methods

ROOT=baseline.ROOT
CONFIG=ROOT/'configs/causal_environments.json'
SPEC=ROOT.parent/'docs/iscci_semantic_retraining/causal_environments/SCIENTIFIC_SPECIFICATION.md'


def require_scope(cfg):
    expected=dict(isc_epochs=40,ci_epochs=400,ci_episodes=1024,network_seeds=[0,1,2,3],no_provider_calls=True,no_B5=True)
    if any(cfg.get(k)!=v for k,v in expected.items()):raise ValueError('Frozen reference schedule/scope changed')


def config():
    value=json.loads(CONFIG.read_text());require_scope(value);return value


def locations():
    c=config();return ROOT/c['output_directory'],ROOT/c['report_directory']


def freeze_matrix(path,matrix):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);matrix=matrix.astype(np.int8)
    if path.exists():
        old=pd.read_csv(path,index_col=0).astype(np.int8)
        if old.to_csv()!=matrix.to_csv():raise ValueError('Frozen matrix changed: '+str(path))
    else:matrix.to_csv(path)
    return dict(path=str(path),sha256=io.sha(path))


def inventory_valid(d,condition,K):
    if d['features']!=K or d['coverage']!=228:return False
    if condition!='A2' and (not d['prevalence_histogram_exact'] or d['prevalence_wasserstein']>.10):return False
    return True


@lru_cache(maxsize=1)
def sources():
    base,_=baseline.locations();registry=json.loads((base/'registry.json').read_text())
    common=pd.read_csv(base/'objects/restricted228.csv');objects=pd.read_csv(base/'objects/matched277.csv')
    categories=objects.iloc[common.matched_index.to_numpy(int)].category.to_numpy()
    phase0=characterization.prepare();plans={p['id']:p for p in phase0['views']}
    human=pd.read_csv(plans['human_isc__common228']['matrix'],index_col=0).astype(np.int8);human.index=common.current_object
    original=pd.read_csv(plans['human_context__common228']['matrix'],index_col=0).astype(np.int8);original.index=common.current_object
    human=human.loc[:,human.sum(0).ge(4)];original=original.loc[:,original.sum(0).ge(4)]
    if original.shape!=(228,325) or human.shape!=(228,1406):raise ValueError('Frozen common human inventories differ')
    full=pd.read_csv(base/'semantic_matrices/v6277.csv',index_col=0).astype(np.int8)
    source=baseline.previous.previous.locations()[0]
    allbase=pd.read_csv(source/'data/v5_nli.csv',index_col=0).iloc[objects.original_index.to_numpy(int)]
    allfull=pd.read_csv(source/'data/v6_k10.csv',index_col=0)
    fixed=allbase.loc[:,full.columns].astype(np.int8);fixed.index=full.index
    with np.load(source/'random_completion.npz') as z:
        pool=z['candidate_pool'][objects.original_index.to_numpy(int)][:,allfull.columns.get_indexer(full.columns)].astype(bool)
    pool &= ~fixed.to_numpy(bool)
    domain=np.zeros(277,int);domain[common.matched_index]=1
    labels=pd.read_csv(base/'task_labels/v6277.csv').set_index('feature_id').loc[full.columns]
    task=labels.task_id.to_numpy(int)
    paths=[CONFIG,SPEC,base/'registry.json',base/'objects/restricted228.csv',base/'objects/matched277.csv',
        source/'data/v5_nli.csv',source/'data/v6_k10.csv',source/'random_completion.npz',base/'task_labels/v6277.csv',
        Path(plans['human_isc__common228']['matrix']),Path(plans['human_context__common228']['matrix']),
        base/'semantic_matrices/v6277.csv',base/'objects/matched277_aux.csv']
    return dict(base=base,registry=registry,common=common,objects=objects,categories=categories,human=human,original=original,
        actual=full,fixed=fixed,pool=pool,domain=domain,task=task,labels=labels,paths=paths)


def pair_valid(a,b,cfg):
    degree=np.abs(np.sort(a['object_degrees'])-np.sort(b['object_degrees'])).sum()/max(1,np.sum(a['object_degrees']))
    return bool(a['bridge_fraction']-b['bridge_fraction']>=cfg['min_bridge_separation'] and
        a['category_entropy_bits']-b['category_entropy_bits']>=cfg['min_category_entropy_separation'] and
        abs(a['duplicate_fraction']-b['duplicate_fraction'])<=cfg['max_pair_duplicate_difference'] and
        degree<=cfg['max_pair_degree_wasserstein'])


def save_environment(ident,program,family,draw,context,semantic=None,**metadata):
    output,_=locations();folder=output/'environments'/ident
    ctx=freeze_matrix(folder/'context.csv',context)
    sem=freeze_matrix(folder/'semantic.csv',semantic) if semantic is not None else None
    return dict(id=ident,program=program,family=family,draw=draw,context=ctx,semantic=sem,**metadata)


def prepare_A():
    s=sources();cfg=config();output,report=locations();marker=output/'A_registry.json'
    if marker.exists():return json.loads(marker.read_text())
    K=325;entries=[];attempts=[];human=s['human'];reference=s['original'];cats=s['categories']
    for family,matrix in [('A0',reference),('A1',human)]:
        entries.append(save_environment(family,program='A',family=family,draw=-1,context=matrix,
            valid=True,primary=True,frozen_encoder='human350',diagnostics=methods.selection_diagnostics(matrix,reference,cats)))
    for draw in range(cfg['candidate_draws']):
        for family in ['A2','A3']:
            selected=None;diagnostic=None
            for attempt in range(cfg['selection_attempts']):
                seed=cfg['seed']+int(family[1:])*100000+draw*100+attempt
                ids=methods.select_inventory(human,reference,cats,family,seed);matrix=human.loc[:,sorted(ids)]
                d=methods.selection_diagnostics(matrix,reference,cats);valid=inventory_valid(d,family,K)
                attempts.append(dict(family=family,draw=draw,attempt=attempt,seed=seed,feature_ids=ids,valid=valid,diagnostics=d))
                selected=matrix;diagnostic=d
                if valid:break
            entries.append(save_environment(f'{family}_draw{draw}',program='A',family=family,draw=draw,context=selected,
                valid=valid,primary=False,frozen_encoder='human350',diagnostics=diagnostic))
        chosen={}
        for attempt in range(cfg['selection_attempts']):
            for family in ['A4','A5']:
                seed=cfg['seed']+int(family[1:])*100000+draw*100+attempt
                ids=methods.select_inventory(human,reference,cats,family,seed);matrix=human.loc[:,sorted(ids)]
                chosen[family]=(matrix,methods.selection_diagnostics(matrix,reference,cats),ids,seed)
            valid=all(inventory_valid(chosen[f][1],f,K) for f in chosen) and pair_valid(chosen['A4'][1],chosen['A5'][1],cfg)
            for family,(matrix,d,ids,seed) in chosen.items():attempts.append(dict(family=family,draw=draw,attempt=attempt,seed=seed,feature_ids=ids,valid=valid,diagnostics=d))
            if valid:break
        for family,(matrix,d,ids,seed) in chosen.items():
            entries.append(save_environment(f'{family}_draw{draw}',program='A',family=family,draw=draw,context=matrix,
                valid=valid,primary=False,frozen_encoder='human350',diagnostics=d))
        print(json.dumps(dict(stage='A_selection',draw=draw,cross_category_pair_valid=valid)),flush=True)
    for family in ['A2','A3','A4','A5']:
        candidates=[e for e in entries if e['family']==family and e['valid']]
        if len(candidates)>=cfg['primary_draws']:
            for e in candidates[:cfg['primary_draws']]:e['primary']=True
    record=dict(environments=entries,attempts=attempts,K=K,selection_blind_to_behavior=True)
    io.freeze(marker,record);pd.DataFrame([dict(id=e['id'],valid=e['valid'],primary=e['primary'],**e['diagnostics']) for e in entries]).to_csv(report/'A_selection_validation.csv',index=False)
    return record


def prepare_B():
    s=sources();cfg=config();output,report=locations();marker=output/'B_registry.json'
    if marker.exists():return json.loads(marker.read_text())
    actual=s['actual'];base=s['fixed'].to_numpy(bool);domain=s['domain'];cats=s['objects'].category.to_numpy();task=s['task']
    idx=s['common'].matched_index.to_numpy(int);names=s['common'].current_object.tolist();eligible=actual.iloc[idx].sum(0).ge(4)
    def contexts(matrix):
        ctx=matrix.iloc[idx].loc[:,eligible].copy();ctx.index=names;return ctx
    entries=[save_environment('B0',program='B',family='B0',draw=-1,context=contexts(actual),semantic=actual,valid=True,primary=True,frozen_encoder='v6277')]
    for family in ['B1','B2']:
        for draw in range(cfg['candidate_draws']):
            seed=cfg['seed']+int(family[1:])*1000000+draw
            values,audit=methods.randomize_completion(actual.values,base,s['pool'],domain,cats,task,family,seed,
                cfg['swaps_per_edge'],cfg['max_swap_proposals'])
            d=methods.validate_null(actual.values,values,base,s['pool'],domain,cats,task,family)
            valid=bool(d['hard_constraints_valid'] and d['completion_movement']>=cfg['minimum_completion_movement'] and
                d['all_positive_movement']>=cfg['minimum_all_positive_movement'] and
                audit['accepted_swaps']==audit['target_swaps'] and audit['tail_movement_range']<=cfg['maximum_tail_movement_change'])
            matrix=pd.DataFrame(values,index=actual.index,columns=actual.columns).astype(np.int8)
            entries.append(save_environment(f'{family}_draw{draw}',program='B',family=family,draw=draw,semantic=matrix,context=contexts(matrix),
                valid=valid,primary=False,frozen_encoder='v6277',diagnostics=d,chain=audit))
            io.atomic_json(output/'preparation_status.json',dict(stage='B_nulls',family=family,draw=draw,valid=valid,diagnostics=d))
            print(json.dumps(dict(stage='B_null',family=family,draw=draw,valid=valid,completion_movement=d['completion_movement'],seconds=audit['elapsed_seconds'])),flush=True)
        valid_entries=[e for e in entries if e['family']==family and e['valid']]
        if len(valid_entries)>=cfg['primary_draws']:
            for e in valid_entries[:cfg['primary_draws']]:e['primary']=True
    io.freeze(marker,dict(environments=entries,draws_independent_within_family=True,no_B5=True))
    pd.DataFrame([dict(id=e['id'],valid=e['valid'],primary=e['primary'],**e.get('diagnostics',{})) for e in entries]).to_csv(report/'B_null_validation.csv',index=False)
    return json.loads(marker.read_text())


def prepare():
    output,report=locations();output.mkdir(parents=True,exist_ok=True);report.mkdir(parents=True,exist_ok=True)
    marker=output/'prepared.json'
    if marker.exists():
        baseline.previous.previous.verify(json.loads((output/'input_hashes.json').read_text()));return json.loads(marker.read_text())
    s=sources();shutil.copy2(SPEC,report/'SCIENTIFIC_SPECIFICATION.md')
    A=prepare_A();B=prepare_B();entries=A['environments']+B['environments']
    io.freeze(output/'input_hashes.json',{str(p):io.sha(p) for p in s['paths']})
    record=dict(environments=entries,reference_commit=config()['reference_commit'],no_provider_calls=True,no_B5=True)
    io.freeze(marker,record);return record


def preflight():
    output,_=locations();output.mkdir(parents=True,exist_ok=True)
    tests=sorted((ROOT/'tests').glob('test_causal_*.py'))+[ROOT/'tests'/name for name in [
        'test_experience_math.py','test_experience_pipeline.py','test_experience_report.py',
        'test_semantic_characterization_metrics.py','test_unified_training.py','test_capacity_exposure.py']]
    result=subprocess.run([sys.executable,'-m','pytest','-q']+list(map(str,tests)),capture_output=True,text=True)
    record=dict(passed=result.returncode==0,stdout=result.stdout,stderr=result.stderr,returncode=result.returncode)
    io.atomic_json(output/'preflight.json',record)
    if not record['passed']:raise ValueError('Causal validation tests failed')
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',required=True,
        choices=['preflight','prepare','offline','plan','profile','run','launch','fit','evaluate','status','report'])
    parser.add_argument('--id');args=parser.parse_args()
    if args.stage=='preflight':print(json.dumps(preflight()),flush=True);return
    if args.stage=='prepare':prepare();return
    from . import causal_execution as execution
    getattr(execution,args.stage)(*([args.id] if args.stage in ['fit','evaluate'] else []))


if __name__=='__main__':main()
