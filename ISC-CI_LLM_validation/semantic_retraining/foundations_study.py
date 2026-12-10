"""Versioned offline computational-foundations preparation and analyses."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import subprocess
import os
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from leuven_expansion import stage1_collection as io
from . import unified_expansion as prior, unified_registry, unified_training
from . import causal_study,causal_execution
from .foundations_math import compress,gram_embedding,target_gram,exclude_targets,finite_macro,factorial_bootstrap

ROOT=prior.ROOT
OUTPUT=ROOT/'artifacts/computational_foundations_20261210_v1'
REPORT=ROOT/'reports/computational_foundations_20261210_v1'
DOC=ROOT.parent/'docs/iscci_semantic_retraining/computational_foundations'


def prepare():
    OUTPUT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True);path=OUTPUT/'registry_v2.json'
    if path.exists():
        r=json.loads(path.read_text());causal_execution._verify(r['sources']);return r
    old=causal_study.sources();registry=old['registry'];environments=[];sources={str(DOC/'SCIENTIFIC_SPECIFICATION.md'):io.sha(DOC/'SCIENTIFIC_SPECIFICATION.md')}
    sources.update({str(p):io.sha(p) for p in (ROOT/'semantic_retraining').glob('foundations_*.py')})
    for name in ['human350','v5277','v6277','random277','nova277','nova787','nova787_matched_vocab','nova787_verified_aux']:
        dataset,matrix,labels,aux=unified_registry.dataset_for(name)
        if name=='human350':idx=old['common'].original_index.to_numpy(int)
        elif name.startswith('nova787'):
            roster=pd.read_csv(old['base']/'objects/nova787.csv');lookup={int(r.verified_original_index):int(r.nova_index) for r in roster.dropna(subset=['verified_original_index']).itertuples()}
            idx=np.array([lookup[int(i)] for i in old['common'].original_index])
        else:idx=old['common'].matched_index.to_numpy(int)
        checkpoint=[]
        for seed in range(4):
            _,e=unified_training.encoder_values(registry,f'{name}_seed{seed}');checkpoint.append(e['checkpoint']);sources[e['checkpoint']]=io.sha(Path(e['checkpoint']))
        p=OUTPUT/'inputs'/name;p.mkdir(parents=True,exist_ok=True);causal_study.freeze_matrix(p/'semantic.csv',matrix)
        if not (p/'targets.npz').exists():np.savez_compressed(p/'targets.npz',values=dataset.values,tasks=dataset.feature_tasks,pairs=dataset.pairs)
        environments.append(dict(id=name,matrix=str(p/'semantic.csv'),targets=str(p/'targets.npz'),common_indices=idx.tolist(),checkpoints=checkpoint,original_numeric_tasks_unnamed=name=='human350'))
    causal=causal_execution.plan()
    for e in causal['environments']:
        if e['family'] not in ['B1','B2'] or not e['primary']:continue
        matrix=pd.read_csv(e['semantic']['path'],index_col=0).astype(np.int8)
        dataset=prior.auxiliary_dataset(matrix,dict(zip(matrix.columns,map(int,old['task']))),pd.read_csv(old['base']/'objects/matched277_aux.csv'))
        p=OUTPUT/'inputs'/e['id'];p.mkdir(parents=True,exist_ok=True);causal_study.freeze_matrix(p/'semantic.csv',matrix)
        if not (p/'targets.npz').exists():np.savez_compressed(p/'targets.npz',values=dataset.values,tasks=dataset.feature_tasks,pairs=dataset.pairs)
        checkpoint=[next(j['checkpoint'] for j in causal['jobs'] if j['environment']==e['id'] and j['kind']=='ISC' and j['seed']==seed) for seed in range(4)]
        environments.append(dict(id=e['id'],matrix=str(p/'semantic.csv'),targets=str(p/'targets.npz'),common_indices=old['common'].matched_index.tolist(),checkpoints=checkpoint))
        for f in checkpoint:sources[f]=io.sha(Path(f))
    for e in environments:
        for k in ['matrix','targets']:sources[e[k]]=io.sha(Path(e[k]))
    for p in (old['base']/'evaluation_plan/common').glob('*.csv'):sources[str(p)]=io.sha(p)
    r=dict(environments=environments,sources=sources,seeds=[0,1,2,3],alpha_grid=[.01,.1,1,10,100],
        no_training_initial_phase=True,no_paid_calls=True,training_authorized_only_after_offline_and_resource_gates=True)
    io.freeze(path,r);shutil.copy2(DOC/'SCIENTIFIC_SPECIFICATION.md',REPORT/'SCIENTIFIC_SPECIFICATION.md');return r


def synthesis():
    old=causal_study.locations()[1];f=pd.read_csv(old/'per_environment_seed_statistics.csv');rows=[]
    for keys,part in f.groupby(['family','mechanism','localization','task']):
        mean,n=finite_macro(part.pearson_r);rows.append(dict(zip(['family','mechanism','localization','task'],keys),mean_r=mean,defined_statistics=n,undefined_statistics=int(part.pearson_r.isna().sum())))
    pd.DataFrame(rows).to_csv(REPORT/'previous_finite_macros.csv',index=False)
    audit=f[f.dataset.str.contains('Osherson',na=False)].copy();audit['undefined_not_zero_filled']=audit.pearson_r.isna();audit.to_csv(REPORT/'osherson_statistics_audit.csv',index=False)
    text='''# Previous Results Synthesis

Question: what computational gap remains after environmental controls?

On common228 with identical full-human350 encoders, original versus unified
contexts yields neural macro similarity r=.5412 versus .5396, not the historical
large deficit. Exact inference improves from .5141 to .6536. The question is why
learned inference fails to exploit that additional information, not how to repair
a reliably reproduced large neural similarity deficit. Dataset-level changes are
heterogeneous and these macro averages are descriptive, not aggregate tests.

B1/B2 both reduce prediction despite preserving margins; category prevalence alone
does not restore actual structure. These interventions do not preserve all
category-conditioned covariance. Cross-category enrichment appears to benefit
similarity more than induction; source replication remains necessary. The four-cell
pattern motivates, but does not establish, compensation: direct AA-RA-AR+RR tests
are required. A valid encoder gives native CI information unavailable to context-only
Bayes, so that gap is not a fair comparison of computation alone.

Existing safe_correlation returns NaN for constant/undersized datasets; existing
weighted statistics also leave undefined correlations missing. The attached
Osherson audit reports all undefined estimates rather than replacing them by0.
The new factorial estimator centers predictions before weighted covariance; a
synthetic nearly-constant test exposed catastrophic cancellation in the uncentered
moment formula. Historical tables are not altered. New factorial contrasts require
every four-cell statistic to be defined, preventing
asymmetric available-seed averaging. Historical tables remain unchanged.

Compression controls, matched readouts and hybrid context probabilities address
different uncertainties: information accessibility, explicit label identification,
and downstream application. None alone identifies a unique causal mechanism.
'''
    (REPORT/'PREVIOUS_RESULTS_SYNTHESIS.md').write_text(text)


def representations(ident):
    record=prepare();e=next(e for e in record['environments'] if e['id']==ident);folder=OUTPUT/'representations'/ident;folder.mkdir(parents=True,exist_ok=True)
    marker=folder/'complete.json'
    if marker.exists():causal_execution._verify(json.loads(marker.read_text())['files']);return
    matrix=pd.read_csv(e['matrix'],index_col=0).values.astype(float);idx=np.array(e['common_indices']);z=np.load(e['targets']);common=matrix[idx]
    from summarize_isc_training import hub
    arrays={'RAW':matrix.astype(np.float32),'PCA64':compress(matrix,'PCA').astype(np.float32),'SVD64':gram_embedding(target_gram(z['values'],z['tasks'],z['pairs'])).astype(np.float32)}
    for seed,path in enumerate(e['checkpoints']):
        arrays[f'RP64_seed{seed}']=compress(matrix,'RP',seed=20261210+seed).astype(np.float32)
        arrays[f'IDENTITY64_seed{seed}']=compress(matrix,'IDENTITY',seed=20261210+seed).astype(np.float32)
        arrays[f'ISC64_seed{seed}']=hub(torch.load(path,map_location='cpu',weights_only=True))
        parent=Path(path).parent.parent if Path(path).parent.name.startswith('epoch_') else Path(path).parent
        for epoch in [5,10,20,30]:
            p=parent/f'epoch_{epoch:03d}'/'model.pt'
            if p.exists():arrays[f'ISC64_e{epoch}_seed{seed}']=hub(torch.load(p,map_location='cpu',weights_only=True))
    np.savez_compressed(folder/'representations.npz',**arrays,common_indices=idx,object_ids=np.array(pd.read_csv(e['matrix'],index_col=0).index,dtype=str))
    cats=causal_study.sources()['categories'];reference=pdist(causal_study.sources()['human'].values,'cosine');triangle=np.triu_indices(228,1);same=cats[triangle[0]]==cats[triangle[1]];rows=[];spectra=[]
    for name,values in arrays.items():
        for scope,values2 in [('full_training_domain',values),('common228',values[idx])]:
            gram=(values2-values2.mean(0))@(values2-values2.mean(0)).T;ev=np.maximum(np.linalg.eigvalsh(gram)[::-1],0);ev[ev<1e-10]=0
            rdm=pdist(values2,'cosine');row=dict(environment=ident,representation=name,scope=scope,objects=len(values2),width=values2.shape[1],global_mean=float(values2.mean()),global_sd=float(values2.std()),mean_norm=float(np.linalg.norm(values2,axis=1).mean()),effective_dimension=float(ev.sum()**2/(ev@ev)))
            if scope=='common228':row.update(human_rdm_r=float(spearmanr(rdm,reference).statistic),within_category_r=float(spearmanr(rdm[same],reference[same]).statistic),cross_category_r=float(spearmanr(rdm[~same],reference[~same]).statistic))
            rows.append(row);spectra.extend(dict(environment=ident,representation=name,scope=scope,mode=i,eigenvalue=v) for i,v in enumerate(ev))
    pd.DataFrame(rows).to_csv(folder/'geometry.csv',index=False);pd.DataFrame(spectra).to_csv(folder/'spectra.csv',index=False)
    io.freeze(marker,dict(files={str(p):io.sha(p) for p in folder.iterdir() if p.is_file()}))


def probes(ident):
    from .foundations_probes import nested_readout
    from iscci_validation.behavior import safe_correlation
    e=next(e for e in prepare()['environments'] if e['id']==ident);representations(ident);folder=OUTPUT/'probes'/ident;folder.mkdir(parents=True,exist_ok=True);marker=folder/'complete.json'
    if marker.exists():causal_execution._verify(json.loads(marker.read_text())['files']);return
    raw=pd.read_csv(e['matrix'],index_col=0);idx=np.array(e['common_indices']);x=raw.values[idx];targets=np.load(e['targets'])['tasks'][:raw.shape[1]];selected=[]
    for t in np.unique(targets):
        eligible=np.flatnonzero((targets==t)&(x.sum(0)>=4)&(x.sum(0)<=224))
        if len(eligible):selected.append(int(eligible[np.argmin(abs(x[:,eligible].mean(0)-.25))]))
    if not selected:raise ValueError('No valid probe targets')
    y=x[:,selected];exclude=set()
    for target in selected:exclude.update(set(range(x.shape[1]))-set(exclude_targets(x,target,.9)))
    keep=sorted(set(range(x.shape[1]))-exclude);np.savez_compressed(folder/'targets_and_exclusions.npz',target_ids=selected,excluded_columns=sorted(exclude),targets=y)
    arrays=np.load(OUTPUT/'representations'/ident/'representations.npz');rows=[]
    for name in arrays.files:
        if name in ['object_ids','common_indices'] or '_e' in name:continue
        path=folder/(name+'.npz')
        if path.exists():continue
        values=x[:,keep] if name=='RAW' else arrays[name][idx]
        pred,fold,alpha=nested_readout(values,y)
        np.savez_compressed(path,prediction=pred,fold=fold,alpha=alpha,targets=y)
        print(json.dumps(dict(stage='nested_probe',environment=ident,representation=name)),flush=True)
    for path in folder.glob('*.npz'):
        if path.name=='targets_and_exclusions.npz':continue
        a=np.load(path)
        for j,col in enumerate(selected):rows.append(dict(environment=ident,representation=path.stem,feature=raw.columns[col],task_id=int(targets[col]),mse=float(np.mean((a['prediction'][:,j]-y[:,j])**2)),pearson_r=safe_correlation(a['prediction'][:,j],y[:,j]),interpretation='known-object accessibility; learned representations saw target; raw excludes all selected target/near-duplicate columns'))
    pd.DataFrame(rows).to_csv(folder/'statistics.csv',index=False);io.freeze(marker,dict(files={str(p):io.sha(p) for p in folder.iterdir() if p.is_file()}))


def strict_similarity(ident):
    if ident not in ['human350','v6277','nova277']:return
    from .foundations_probes import strict_similarity_readout
    from .unified_evaluation import _tasks
    from iscci_validation.behavior import item_table,safe_correlation
    e=next(e for e in prepare()['environments'] if e['id']==ident);idx=np.array(e['common_indices']);arrays=np.load(OUTPUT/'representations'/ident/'representations.npz')
    items,_=item_table('similarity',_tasks('common')['similarity']);names=causal_study.sources()['common'].current_object.tolist()
    pairs=np.array([[names.index(a),names.index(b)] for a,b in zip(items['Premise 1'],items.Conclusion)])
    folder=OUTPUT/'strict_similarity'/ident;folder.mkdir(parents=True,exist_ok=True)
    for name in arrays.files:
        if name in ['object_ids','common_indices','RAW'] or '_e' in name:continue
        path=folder/(name+'.csv')
        if path.exists():continue
        pred,fold=strict_similarity_readout(arrays[name][idx],pairs,items.human.values)
        f=items.copy();f['prediction']=pred;f['outer_object_fold']=fold;f.to_csv(path,index=False)
    summary=[]
    for path in folder.glob('*.csv'):
        f=pd.read_csv(path)
        for ds,p in f.groupby('dataset'):summary.append(dict(environment=ident,representation=path.stem,dataset=ds,coverage=float(p.prediction.notna().mean()),pearson_r=safe_correlation(p.prediction,p.human)))
    pd.DataFrame(summary).to_csv(REPORT/(ident+'_strict_object_similarity.csv'),index=False)


def interactions():
    from iscci_validation.behavior import cross_validated_mapping
    old_report=causal_study.locations()[1];record=causal_execution.plan();cache={};rows=[]
    def load(env,loc,seed):
        j=next(j for j in record['jobs'] if j['environment']==env and j['localization']==loc and j['seed']==seed)
        if j['id'] not in cache:cache[j['id']]=pd.read_csv(old_report/'neural'/j['id']/'items.csv.gz',low_memory=False)
        return cache[j['id']]
    for family in ['B1','B2']:
        for (task,dataset),ref in load('B0','context',0).groupby(['task','dataset']):
            if task=='phenomena':continue
            parts=[[load('B0','context',s) for s in range(4)]]
            for loc in ['ISC','CI','BOTH']:parts.append([load(f'{family}_draw{d}',loc,s) for d in range(3) for s in range(4)])
            subset=lambda p:p[p.task.eq(task)&p.dataset.eq(dataset)]
            ids=set(subset(parts[0][0]).item_id)
            for cell in parts:
                for p in cell:
                    f=subset(p);ids &= set(f.loc[np.isfinite(f.human)&np.isfinite(f.prediction),'item_id'])
            ids=sorted(ids)
            if len(ids)<3:continue
            aligned=[[subset(p).set_index('item_id').loc[ids].reset_index() for p in cell] for cell in parts]
            h=aligned[0][0].human.values;clusters=aligned[0][0].cluster_id.values
            for metric in ['pearson','mean','squared_error']:
                values=[]
                for cell in aligned:
                    values.append(np.array([(cross_validated_mapping(p,5).cv_prediction if metric=='squared_error' else p.prediction).values for p in cell]))
                try:r=factorial_bootstrap(values[0],*[v.reshape(3,4,len(ids)) for v in values[1:]],h,clusters,metric=metric)
                except ValueError:continue
                rows.append(dict(family=family,task=task,dataset=dataset,**r))
            print(json.dumps(dict(stage='factorial',family=family,task=task,dataset=dataset)),flush=True)
    out=pd.DataFrame(rows)
    from .causal_evaluation import holm
    out['holm_p']=out.groupby('metric').p_centered_bootstrap.transform(lambda p:holm(p.values));out.to_csv(REPORT/'four_cell_interactions.csv',index=False)


def training_plan():
    """Freeze theory-selected comparisons, not permission to bypass offline gates."""
    record=prepare();jobs=[]
    contexts=[('human_original','human350','A0'),('human_unified','human350','A1'),('v6','v6277','B0'),('nova','nova277','nova277_restricted228_min4')]
    for label,env,context in contexts:
        for representation in ['PCA64','SVD64','RP64','IDENTITY64']:
            for seed in (range(4) if representation in ['PCA64','SVD64'] else [0]):
                jobs.append(dict(id=f'{label}_{representation}_seed{seed}',semantic_environment=env,context=context,representation=representation,
                    seed=seed,stage='single_seed_feasibility' if seed==0 else 'replication',epochs=400,episodes_per_epoch=1024,
                    input_width=64,preprocessing='global_mean_and_RMS_matched_to_paired_native_ISC',
                    purpose='Statistical compression versus learned semantic organization; no behavior-based selection'))
    for draw in range(3):
        for seed in range(4):jobs.append(dict(id=f'v6_B1draw{draw}_PCA64_seed{seed}',semantic_environment='v6277',context=f'B1_draw{draw}',
            representation='PCA64',seed=seed,stage='targeted_compensation',epochs=400,episodes_per_epoch=1024,input_width=64,
            preprocessing='global_mean_and_RMS_matched_to_paired_native_ISC',purpose='Does statistical semantic compression protect against corrupted contexts?'))
    io.freeze(OUTPUT/'contingent_fit_manifest.json',dict(jobs=jobs,new_fits=len(jobs),no_training_started=True,
        source_registry_sha256=io.sha(OUTPUT/'registry_v2.json'),required_before_fit=['initial_offline_complete.json','passing native prefix parity','measured alternative-input runtime/memory profile'],
        raw_supplementary='Not in initial training queue; requires separate input-width and parameter resource gate',
        native_references='Reuse exact A0/A1/B0 and NOVA277 common228 checkpoints; never retrain matching references'))
    (REPORT/'COMPUTATIONAL_MANIFEST.md').write_text('# Computational Manifest\n\nContingent, outcome-blind plan:52new CI400fits, not yet authorized by offline/resource gates.\n\n32replicated PCA/SVD fits across four context inventories;8single-seed RP/identity feasibility controls;12targeted PCA+B1 fits (three matrix draws/four seeds). Seed0pilots are reused within replicated conditions. No ISC retraining, new labels or raw-input training launched.\n\nFull fit identities are in contingent_fit_manifest.json. Runtime and memory must be measured on the actual signed/moment-matched inputs before launch; previous native timings are not a validated alternative-input forecast.\n')


def run():
    r=prepare();synthesis();training_plan();interactions()
    for e in r['environments']:representations(e['id']);probes(e['id']);strict_similarity(e['id'])
    pd.concat([pd.read_csv(OUTPUT/'representations'/e['id']/'geometry.csv') for e in r['environments']]).to_csv(REPORT/'representation_geometry.csv',index=False)
    pd.concat([pd.read_csv(OUTPUT/'probes'/e['id']/'statistics.csv') for e in r['environments']]).to_csv(REPORT/'accessibility_probes.csv',index=False)
    from .foundations_localization import run as localize
    localize()
    io.freeze(OUTPUT/'initial_offline_complete.json',dict(complete=True,scope='geometry,accessibility probes,factorial analysis; not entire PRD',new_cognitive_fits=0))


def launch():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    marker=OUTPUT/'offline_pid.json'
    if marker.exists():
        try:os.kill(json.loads(marker.read_text())['pid'],0);print('Existing offline process still present');return
        except ProcessLookupError:pass
        except PermissionError:raise ValueError('Cannot verify previous process; inspect runner_lock before restarting')
    env=os.environ.copy();env.update(PYTHONPATH=str(ROOT)+os.pathsep+str(ROOT.parent),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    command=[sys.executable,'-m','semantic_retraining.foundations_study','--stage','run']
    if Path('/usr/bin/caffeinate').exists():command=['/usr/bin/caffeinate','-i']+command
    with (OUTPUT/'offline.log').open('a') as log:child=subprocess.Popen(command,cwd=ROOT.parent,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,close_fds=True)
    io.atomic_json(marker,dict(pid=child.pid,command=command));print(json.dumps(dict(pid=child.pid,log=str(OUTPUT/'offline.log'))))


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['prepare','synthesis','representations','probes','interactions','run','launch'],required=True);p.add_argument('--id');a=p.parse_args()
    if a.stage in ['representations','probes']:globals()[a.stage](a.id)
    elif a.stage=='run':
        with io.lock(OUTPUT/'runner_lock'):run()
    else:globals()[a.stage]()


if __name__=='__main__':main()
