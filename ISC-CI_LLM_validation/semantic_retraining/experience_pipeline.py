"""Offline inventory, validation and analytic experience stages; immutable historical inputs."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from leuven_expansion import stage1_collection as io
from . import characterization_data as previous
from .experience_math import Experience, entropy

ROOT=previous.ROOT
CONFIG=ROOT/'configs/experience_bayes.json'
SPEC=ROOT.parent/'docs/iscci_semantic_retraining/experience_bayes/SCIENTIFIC_SPECIFICATION.md'


def config(): return json.loads(CONFIG.read_text())
def locations():
    c=config(); return ROOT/c['output_directory'],ROOT/c['report_directory']
def verify(hashes): return previous.previous.previous.previous.verify(hashes)
def inventory_key(matrix):
    return hashlib.sha256(matrix.to_csv().encode()).hexdigest()[:20]


@lru_cache(maxsize=1)
def prepare():
    output,report=locations();output.mkdir(parents=True,exist_ok=True);report.mkdir(parents=True,exist_ok=True)
    marker=output/'registry.json'
    if marker.exists():
        verify(json.loads((output/'input_hashes.json').read_text()));return json.loads(marker.read_text())
    phase0=previous.prepare();base,oldreport=previous.previous.locations()
    old=json.loads((base/'registry.json').read_text()); inventories={}; models=[]; sources=[CONFIG,SPEC,base/'registry.json']
    common=pd.read_csv(base/'objects/restricted228.csv').current_object.tolist()
    def inventory(matrix,source,scope):
        key=inventory_key(matrix)
        if key not in inventories:
            folder=output/'inventories'/key;folder.mkdir(parents=True,exist_ok=True);matrix.to_csv(folder/'matrix.csv')
            inventories[key]=dict(id=key,matrix=str(folder/'matrix.csv'),source=str(source),scope=scope,
                objects=matrix.index.tolist(),features=matrix.columns.tolist(),N=len(matrix),F=matrix.shape[1])
        return key
    for c in old['contexts']:
        matrix=pd.read_csv(c['matrix'],index_col=0)
        if matrix.index.tolist()!=c['object_names'] or matrix.columns.tolist()!=c['feature_ids']:raise ValueError('Historical context identities changed')
        key=inventory(matrix,c['matrix'],'actual_training')
        models.append(dict(condition=c['condition'],seed=c['seed'],checkpoint=c['checkpoint'],inventory=key,loader='trained'))
        sources += [Path(c['matrix']),Path(c['checkpoint'])]
    original=previous.previous.previous.previous
    for minimum in [4,1]:
        root=original.PARENT if minimum==4 else original.RARE
        path=root/'data_matrices/human.csv';matrix=pd.read_csv(path,index_col=0);key=inventory(matrix,path,'actual_training')
        sources.append(path)
        conditions=[f'historical_human_min{minimum}']+(['released','original_reconstructed'] if minimum==4 else [])
        for condition in conditions:
            for seed in range(4):
                if condition=='released':checkpoint=original.UPSTREAM/f'models/1and2shot_isc-seed{seed}.pt'
                elif condition=='original_reconstructed':checkpoint=ROOT/'artifacts/semantic_retraining_human_behavior_20261103/original_baseline/models'/f'seed_{seed}/checkpoint.pt'
                else:checkpoint=root/'models/human'/f'seed_{seed}/checkpoint.pt'
                models.append(dict(condition=condition,seed=seed,checkpoint=str(checkpoint),inventory=key,loader='historical'))
                sources.append(checkpoint)
    projections=[]
    for p in phase0['views']:
        if p['domain']!='common228':continue
        frame=pd.read_csv(p['matrix'],index_col=0);frame.index=common
        for minimum in [4,1]:
            selected=frame.loc[:,frame.sum(0).ge(minimum)]
            key=inventory(selected,p['matrix'],'projected_common228')
            projections.append(dict(source=p['environment'],minimum=minimum,inventory=key))
            sources += [Path(p['matrix']),Path(p['objects']),Path(p['content'])]
    sources += list((base/'evaluation_plan/common').glob('*.csv'))
    sources += [oldreport/'behavior/common_all_items.csv.gz',oldreport/'statistics/summary.csv',
        oldreport/'statistics/paired_contrasts.csv',base/'evaluation_checkpoint_hashes.json',
        ROOT/'iscci_validation/dataio.py',ROOT/'iscci_validation/modeling.py',
        ROOT/'semantic_retraining/rare_feature_sensitivity.py',ROOT/'semantic_retraining/capacity_exposure.py',
        original.UPSTREAM/'analysis.py',original.UPSTREAM/'data.py',original.UPSTREAM/'models.py',
        ROOT.parent/'ISCCI_2026Jan_ArXiv.pdf',previous.locations()[1]/'reproducibility_manifest.json']
    record=dict(version=config()['version'],inventories=list(inventories.values()),models=models,
        projections=projections,common_names=common,new_training=0,provider_calls=0)
    io.freeze(marker,record);io.freeze(output/'input_hashes.json',{str(p):io.sha(p) for p in set(sources)})
    shutil.copy2(SPEC,report/'SCIENTIFIC_SPECIFICATION.md')
    return record


def compare_sampler(x,draws,seed):
    from .rare_feature_sensitivity import RareFeatureDataset
    x=np.asarray(x);e=Experience(x);mom=e.moments();N=len(x)
    state=np.random.get_state();np.random.seed(seed);dataset=RareFeatureDataset(pd.DataFrame(x))
    one=np.zeros(N);pair=np.zeros((N,N));inclusion=np.zeros(N);pos=np.zeros(N);neg=np.zeros(N)
    lengths=True;padzero=True;supportpad=0;querypad=0
    try:
        for i in range(draws):
            row=dataset[i];s=row['support_x'];q=row['query_x'];real=s[s<N]
            if len(real)==1:one[real[0]]+=1
            else:pair[real[0],real[1]]+=1
            inclusion[real]+=1;supportpad+=int((s==N).sum());querypad+=int((q==N).sum())
            positive=q[(q<N)&(row['query_y']==1)];negative=q[(q<N)&(row['query_y']==0)]
            pos[positive]+=1;neg[negative]+=1;lengths &= len(q)==N
            padzero &= bool((row['support_y'][s==N]==0).all() and (row['query_y'][q==N]==0).all())
    finally:np.random.set_state(state)
    checks=[]
    for actual,target in [(one/draws,mom['support_one']),(pair/draws,mom['support_pair']),
        (inclusion/draws,mom['support_inclusion']),(pos/draws,mom['positive_query']),(neg/draws,mom['negative_query'])]:
        error=np.abs(actual-target);bound=6*np.sqrt(np.maximum(target*(1-target),0)/draws)+2/draws
        checks.append(dict(max_absolute_error=float(error.max()),failed_cells=int((error>bound).sum())))
    return dict(draws=draws,passed=all(c['failed_cells']==0 for c in checks) and lengths and padzero,
        moment_checks=checks,query_length_always_N=bool(lengths),support_padding_targets_zero=bool(padzero),
        empirical_support_padding=supportpad/draws,analytic_support_padding=mom['support_padding'],
        empirical_query_padding=querypad/draws,analytic_query_padding=mom['query_padding'],
        confidence_rule='Six Bernoulli standard errors plus2/M; fixed seed, no threshold tuning')


def validate():
    output,report=locations();prepare()
    tests=sorted((ROOT/'tests').glob('test_experience_*.py'))
    result=subprocess.run([sys.executable,'-m','pytest','-q']+list(map(str,tests)),capture_output=True,text=True)
    x=np.array([[1,1,1],[0,1,1],[0,0,1],[0,0,0]])
    mc=compare_sampler(x,config()['synthetic_mc'],config()['seed'])
    record=dict(passed=result.returncode==0 and mc['passed'],returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,actual_sampler_mc=mc)
    io.atomic_json(output/'validation.json',record)
    if not record['passed']:raise ValueError('Mathematical validation gate failed')
    print(json.dumps(record),flush=True)


def probe_plan(matrix):
    from .rare_feature_sensitivity import RareFeatureDataset
    cfg=config();N=len(matrix);state=np.random.get_state();np.random.seed(cfg['seed']);rows=[]
    dataset=RareFeatureDataset(matrix)
    try:
        for i in range(cfg['episode_probes']):
            row=dataset[i];s=row['support_x'];real=s[s<N];c=int(row['support_c'][0])
            rows.append(dict(probe=i,scope='episode',support=','.join(map(str,s)),effective=len(real),
                generating_context=c,generating_prevalence=int(matrix.iloc[:,c].sum())))
    finally:np.random.set_state(state)
    common=prepare()['common_names'];pool=np.array([matrix.index.get_loc(n) for n in common if n in matrix.index])
    rng=np.random.default_rng(cfg['seed'])
    for i in range(cfg['uniform_probes']):
        t=1+i%2;s=rng.choice(pool,t,replace=False).tolist()+[N]*(2-t)
        rows.append(dict(probe=len(rows),scope='uniform_common',support=','.join(map(str,s)),effective=t,generating_context=-1,generating_prevalence=np.nan))
    return pd.DataFrame(rows)


def characterize(plan):
    output,report=locations();folder=report/'inventories'/plan['id'];marker=folder/'complete.json'
    if marker.exists():verify(json.loads(marker.read_text())['files']);return
    folder.mkdir(parents=True,exist_ok=True);matrix=pd.read_csv(plan['matrix'],index_col=0);e=Experience(matrix.values);mom=e.moments();cfg=config()
    probes=probe_plan(matrix);probes.to_csv(folder/'probes.csv',index=False)
    category_map={}
    for p in previous.prepare()['views']:
        obj=pd.read_csv(p['objects'])
        for r in obj.dropna(subset=['category']).itertuples():category_map[str(r.name)]=r.category
    cats=np.array([category_map.get(n) for n in matrix.index],object);known=pd.notna(cats)
    np.savez_compressed(folder/'analytic_moments.npz',**mom)
    pd.DataFrame(dict(object=matrix.index,category=cats,support_one=mom['support_one'],support_inclusion=mom['support_inclusion'],
        positive_query=mom['positive_query'],negative_query=mom['negative_query'],membership=mom['positive_membership'])).to_csv(folder/'object_exposure.csv',index=False)
    pd.DataFrame(dict(feature=matrix.columns,prevalence=e.n,prior=e.prior,effective_one=e.size_mass[1],effective_two=e.size_mass[2],
        duplicate_group=e.duplicate_group,nominal_episodes=409600*e.prior)).to_csv(folder/'contexts.csv',index=False)
    probe_stats=[]
    for r in probes.itertuples():
        s=list(map(int,r.support.split(',')));real=[i for i in s if i<e.N];mask=np.ones(e.N,bool);mask[real]=False
        for variant in ['actual','uniform','noisy','manuscript']:
            z=e.infer(s,variant);p=e.membership(z['posterior'])[:e.N]
            probe_stats.append(dict(probe=r.probe,scope=r.scope,variant=variant,effective=r.effective,
                generating_prevalence=r.generating_prevalence,status=z['status'],evidence=z['evidence'],entropy_bits=z['entropy_bits'],
                information_gain_bits=z['information_gain_bits'],effective_hypotheses=z['effective_hypotheses'],
                compatible_contexts=z['compatible_contexts'],duplicate_group_entropy_bits=z['duplicate_group_entropy_bits'],
                query_entropy_bits=float(np.mean(entropy(np.column_stack([p[mask],1-p[mask]])))) if np.isfinite(p).all() else np.nan,
                cross_category=bool(len(real)==2 and known[real].all() and cats[real[0]]!=cats[real[1]]),
                categories_known=bool(known[real].all())))
    stats=pd.DataFrame(probe_stats);stats.to_csv(folder/'posterior_diagnostics.csv',index=False)
    triple=[];rng=np.random.default_rng(cfg['seed']);selected=set()
    while len(selected)<min(cfg['triple_samples'],__import__('math').comb(e.N,3)):
        selected.add(tuple(sorted(rng.choice(e.N,3,replace=False))))
    for indices in sorted(selected):
        triple.append(dict(object_a=matrix.index[indices[0]],object_b=matrix.index[indices[1]],object_c=matrix.index[indices[2]],
            hypothetical_positive_triple=e.positive_draws(indices),actual_three_support_probability=0.,
            positive_comembership=float(e.prior@e.x[list(indices)].prod(0))))
    pd.DataFrame(triple).to_csv(folder/'sampled_positive_triples.csv',index=False)
    common=prepare()['common_names'];indices=np.array([matrix.index.get_loc(n) for n in common if n in matrix.index]);a,b=np.triu_indices(len(indices),1)
    xx=e.x[indices];norm=np.linalg.norm(xx,axis=1);cos=(xx@xx.T)/np.outer(norm,norm)
    pair=mom['support_pair'][np.ix_(indices,indices)]
    pd.DataFrame(dict(object_a=np.array(common)[a],object_b=np.array(common)[b],raw_cosine=cos[a,b],
        ordered_support_pair=pair[a,b],positive_comembership=mom['positive_comembership'][np.ix_(indices,indices)][a,b])).to_csv(folder/'common_pair_geometry.csv.gz',index=False)
    summary=dict(inventory=plan['id'],scope=plan['scope'],N=e.N,F=e.F,context_prior_entropy_bits=float(entropy(e.prior)),
        unique_context_memberships=len(set(e.duplicate_group)),duplicate_fraction=1-len(set(e.duplicate_group))/e.F,
        effective_one_mass=float(mom['support_one'].sum()),effective_two_mass=float(mom['support_pair'].sum()),
        support_padding=mom['support_padding'],query_padding=mom['query_padding'],
        cross_category_support_mass=float(mom['support_pair'][known[:,None]&known[None,:]&(cats[:,None]!=cats[None,:])].sum()),
        known_category_objects=int(known.sum()),common_support_pair_mass=float(pair.sum()),
        common_geometry_spearman=float(spearmanr(cos[a,b],pair[a,b]).statistic),
        real_objects_observed_every_episode=True,actual_three_support_mass=0)
    for variant in ['actual','uniform','noisy','manuscript']:
        part=stats[stats.scope.eq('episode')&stats.variant.eq(variant)]
        summary[variant+'_defined_fraction']=float(part.status.eq('defined').mean())
        for field in ['entropy_bits','information_gain_bits','effective_hypotheses','query_entropy_bits']:
            values=part[field].dropna();summary[variant+'_'+field]=float(values.mean());summary[variant+'_'+field+'_mc_se']=float(values.std()/np.sqrt(len(values)))
    io.freeze(folder/'summary.json',summary);io.freeze(marker,dict(files={str(p):io.sha(p) for p in folder.iterdir() if p.is_file()}))
    print(json.dumps(dict(stage='experience',inventory=plan['id'],N=e.N,F=e.F)),flush=True)


def analyze():
    record=prepare();output,report=locations()
    if not json.loads((output/'validation.json').read_text())['passed']:raise ValueError('Validation gate required')
    for plan in record['inventories']:characterize(plan)
    rows=[json.loads((report/'inventories'/p['id']/'summary.json').read_text()) for p in record['inventories']]
    pd.DataFrame(rows).to_csv(report/'experience_summary.csv',index=False)
    selected=[]
    for source in ['human350','nova787']:
        m=next(m for m in record['models'] if m['condition']==source+('_expanded787_min1' if source=='nova787' else '_expanded350_min1'))
        p=next(p for p in record['inventories'] if p['id']==m['inventory'])
        result=compare_sampler(pd.read_csv(p['matrix'],index_col=0).values,config()['real_mc'],config()['seed'])
        selected.append(dict(inventory=p['id'],condition=m['condition'],**result))
    io.freeze(output/'real_mc_validation.json',selected)
    if not all(r['passed'] for r in selected):raise ValueError('Real sampler validation failed')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=['prepare','validate','analyze','neural','behavior','statistics','report','finalize','publish','all'])
    args=parser.parse_args();prepare()
    if args.stage in ['validate','all']:validate()
    if args.stage in ['analyze','all']:analyze()
    if args.stage in ['neural','behavior','statistics','all']:
        if not json.loads((locations()[0]/'validation.json').read_text())['passed']:raise ValueError('Validation required')
        from . import experience_evaluation as evaluation
        if args.stage in ['neural','all']:evaluation.neural_all()
        if args.stage in ['behavior','all']:evaluation.behavior_all()
        if args.stage in ['statistics','all']:evaluation.statistics()
    if args.stage in ['report','finalize','publish','all']:
        from . import experience_report as reporting
        if args.stage in ['report','all']:reporting.run()
        if args.stage in ['finalize','all']:reporting.finalize()
        if args.stage=='publish':reporting.publish()


if __name__=='__main__':main()
