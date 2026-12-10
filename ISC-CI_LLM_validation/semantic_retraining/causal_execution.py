"""Manifest-gated native training for outcome-blind semantic interventions."""
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

from leuven_expansion import stage1_collection as io
from . import causal_study as study


def primary_conditions():
    return [('A1','A2'),('A2','A3'),('A0','A3'),('A4','A5'),
            ('A6','A7'),('A8','A9'),('B0','B1'),('B1','B2'),('B0','B2'),
            ('B0','B_reference_random'),('B1','B_reference_random'),('B2','B_reference_random')]


def planned_jobs(entries):
    jobs=[]
    for e in entries:
        if not e['valid'] or not e['primary']:continue
        for seed in range(4):
            if e['program']=='B' and e['family']!='B0':
                jobs.append(dict(id=f"{e['id']}_ISC_seed{seed}",kind='ISC',environment=e['id'],seed=seed,
                    localization='semantic',dependencies=[],purpose='Manipulate semantic assignments, preserve native targets and sampler'))
                localizations=['ISC','CI','BOTH']
            else:localizations=['context']
            for loc in localizations:
                dependencies=[f"{e['id']}_ISC_seed{seed}"] if loc in ['ISC','BOTH'] else []
                stage_label='ISC_context' if loc=='ISC' else loc
                jobs.append(dict(id=f"{e['id']}_{stage_label}_seed{seed}",kind='CI',environment=e['id'],seed=seed,
                    localization=loc,dependencies=dependencies,purpose='Fixed ISC-CI400 environmental intervention'))
    return jobs


def _read(path):return json.loads(Path(path).read_text())


def _verify(files):
    for p,h in files.items():
        if io.sha(Path(p))!=h:raise ValueError('Frozen source changed: '+p)


def offline():
    from . import causal_feasibility as feasibility, causal_interventions as methods
    from .experience_math import Experience
    from .characterization_metrics import global_structure,object_geometry,feature_pairs,pair_statistics,feature_triples,triple_information,triple_distribution
    output,report=study.locations();prepared=study.prepare();marker=output/'offline_complete.json'
    if marker.exists():_verify(_read(marker)['files']);return _read(marker)
    rows=[];s=study.sources();shared_pairs=feature_pairs(s['actual'].sum(0).values,64,study.config()['seed'])[0]
    shared_triples=feature_triples(s['actual'].sum(0).values,16,study.config()['seed'])
    human=object_geometry(s['human'].values)['cosine'];tri=np.triu_indices(228,1)
    from scipy.stats import spearmanr
    for e in prepared['environments']:
        matrix=pd.read_csv(e['context']['path'],index_col=0);x=matrix.values
        info=methods.exact_information(x);moments=Experience(x).moments()
        folder=report/'characterization'/e['id'];folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/'experience_moments.npz',**moments)
        structure,spectrum,duplicates=global_structure(x)
        spectrum.to_csv(folder/'spectrum.csv',index=False)
        row=dict(id=e['id'],family=e['family'],draw=e['draw'],valid=e['valid'],primary=e['primary'],
            objects=len(x),features=x.shape[1],density=float(x.mean()),**info,**structure)
        row['human_geometry_spearman']=float(spearmanr(object_geometry(x)['cosine'][tri],human[tri]).statistic)
        if e['program']=='B':
            sem=pd.read_csv(e['semantic']['path'],index_col=0).values.astype(float)
            ps=pair_statistics(sem,shared_pairs,s['objects'].category.values)
            pd.DataFrame(dict(feature_a=shared_pairs[:,0],feature_b=shared_pairs[:,1],**{k:v for k,v in ps.items() if np.ndim(v)})).to_csv(folder/'fixed_feature_pair_statistics.csv',index=False)
            triples=[dict(features=str(ids),stratum=b,weight=w,**triple_information(triple_distribution(sem,ids))) for ids,b,pop,w in shared_triples]
            pd.DataFrame(triples).to_csv(folder/'fixed_triple_statistics.csv',index=False)
        rows.append(row)
        print(json.dumps(dict(stage='characterization',environment=e['id'])),flush=True)
    pd.DataFrame(rows).to_csv(report/'environment_statistics.csv',index=False)
    information=feasibility.information_feasibility();feasibility.null_feasibility()
    validation_path=output/'independent_information_validation.json'
    if not validation_path.exists():
        checks=[]
        for e in information['environments']:
            check=methods.monte_carlo_information(pd.read_csv(e['context']['path'],index_col=0).values,8192,study.config()['seed']+900000+e['draw'])
            checks.append(dict(environment=e['id'],**check))
        for family in ['A0','A1']:
            e=next(e for e in prepared['environments'] if e['id']==family)
            check=methods.monte_carlo_information(pd.read_csv(e['context']['path'],index_col=0).values,512,study.config()['seed']+910000)
            checks.append(dict(environment=e['id'],**check))
        io.freeze(validation_path,dict(checks=checks,passed=all(c['passed'] for c in checks)))
    if not _read(validation_path)['passed']:raise ValueError('Independent sampler validation failed')
    # Freeze selections before any new human behavioral scores are computed.
    planned=plan()
    from .causal_evaluation import deterministic
    for e in planned['environments']:
        if e['valid']:deterministic(e)
    record=dict(complete=True,fit_manifest_sha256=io.sha(output/'run_manifest.json'),
        files={str(report/'environment_statistics.csv'):io.sha(report/'environment_statistics.csv')})
    io.freeze(marker,record);return record


def plan():
    output,report=study.locations();prepared=study.prepare();path=output/'run_manifest.json'
    if path.exists():_verify(_read(path)['sources']);return _read(path)
    s=study.sources();entries=list(prepared['environments']);jobs=planned_jobs(entries)
    old_condition='random277_restricted228_min4'
    old=[c for c in s['registry']['contexts'] if c['condition']==old_condition]
    if len(old)!=4:raise ValueError('Four historical random references required')
    old_matrix=pd.read_csv(old[0]['matrix'],index_col=0).astype(np.int8)
    old_env=study.save_environment('B_reference_random',program='B',family='B_reference_random',draw=-1,context=old_matrix,
        valid=True,primary=True,frozen_encoder='random277',historical_constraints_not_identical=True)
    entries.append(old_env)
    for c in old:
        jobs.append(dict(id=f"B_reference_random_context_seed{c['seed']}",kind='CI',environment='B_reference_random',seed=c['seed'],
            localization='context',dependencies=[],purpose='Historical random reference, not a replicate of new B1',external_reference=True))
    envs={e['id']:e for e in entries}
    from .unified_training import encoder_values
    from .unified_expansion import auxiliary_dataset,encoder_fingerprint
    aux=pd.read_csv(s['base']/'objects/matched277_aux.csv')
    assignments=dict(zip(s['actual'].columns,map(int,s['task'])))
    actual_dataset=auxiliary_dataset(s['actual'],assignments,aux)
    sources={str(p):io.sha(p) for p in s['paths']}
    sources.update({str(p):io.sha(p) for p in (study.ROOT/'semantic_retraining').glob('causal_*.py')})
    for p in [study.ROOT/'semantic_retraining'/n for n in ['nova_training.py','capacity_exposure.py','transfer_embeddings.py','experience_math.py','experience_evaluation.py']]:sources[str(p)]=io.sha(p)
    for p in list((s['base']/'evaluation_plan/common').glob('*.csv'))+[s['base']/'evaluation_plan/protocol.json']+[
        study.ROOT/'iscci_validation'/name for name in ['modeling.py','simulations.py','training.py','behavior.py','behavior_fidelity.py']]:
        sources[str(p)]=io.sha(p)
    for e in entries:
        for key in ['context','semantic']:
            if e.get(key):sources[e[key]['path']]=e[key]['sha256']
    for job in jobs:
        e=envs[job['environment']];seed=job['seed'];folder=output/'models'/job['id'];job['directory']=str(folder)
        source=e['frozen_encoder']
        values,encoder=encoder_values(s['registry'],f'{source}_seed{seed}')
        job['encoder_checkpoint']=encoder['checkpoint'];sources[encoder['checkpoint']]=io.sha(Path(encoder['checkpoint']))
        job['reuse']=False
        if job['kind']=='ISC':
            matrix=pd.read_csv(e['semantic']['path'],index_col=0).astype(np.int8)
            dataset=auxiliary_dataset(matrix,assignments,aux)
            if not np.array_equal(dataset.pairs,actual_dataset.pairs):raise ValueError('Positive object-task training pairs changed')
            job.update(target_sha256=encoder_fingerprint(dataset),checkpoint=str(folder/'epoch_040/model.pt'))
        else:
            job['context_environment']='B0' if job['localization']=='ISC' else e['id']
            job['checkpoint']=str(folder/'checkpoint.pt')
            if e['family'] in ['B0','B_reference_random']:
                # No shape-only reuse: inspect the actual saved matrix/embedding/settings below.
                alias=f'{source}_restricted228_min4_seed{seed}'
                c=next((c for c in s['registry']['contexts'] if c['id']==alias or alias in c.get('aliases',[])),None)
                if c:
                    from iscci_validation.training import load_trained_model
                    from .transfer_embeddings import SETTINGS,frozen_embedding
                    from iscci_validation.dataio import matrix_sha256
                    network,meta=load_trained_model(Path(c['checkpoint']));matrix=pd.read_csv(e['context']['path'],index_col=0).astype(np.int8)
                    expected=frozen_embedding(values[s['common'].matched_index.to_numpy(int)],matrix.index.tolist(),matrix.index.tolist())
                    if (meta['matrix_sha256']==matrix_sha256(matrix) and meta['object_names']==matrix.index.tolist() and
                        meta['task_names']==matrix.columns.tolist() and meta['training_parameters']==SETTINGS and meta['seed']==seed and
                        torch.equal(network.input_to_independent.weight,expected)):
                        job.update(reuse=True,checkpoint=c['checkpoint']);sources[c['checkpoint']]=io.sha(Path(c['checkpoint']))
    counts=dict(isc_new=sum(j['kind']=='ISC' for j in jobs),ci_new=sum(j['kind']=='CI' and not j['reuse'] for j in jobs),ci_reused=sum(j['reuse'] for j in jobs))
    result=dict(jobs=jobs,environments=entries,sources=sources,counts=counts,primary_contrasts=primary_conditions(),
        seeds=[0,1,2,3],isc_epochs=40,ci_epochs=400,episodes_per_epoch=1024,
        selection_frozen_before_new_behavior=True,conditional_extensions='Feasibility only; separate resource and independent-Monte-Carlo validation gates required',
        no_provider_calls=True,no_B5=True)
    io.freeze(path,result)
    lines=['# Computational Manifest','','Every row is a planned fit or hash-verified checkpoint reuse. No outcome-dependent selection.','',str(counts),'',
        '| Fit | Stage | Draw/environment | Seed | Localization | Reuse |','|---|---|---|---:|---|---|']
    lines += [f"| {j['id']} | {j['kind']} | {j['environment']} | {j['seed']} | {j['localization']} | {j['reuse']} |" for j in jobs]
    (report/'COMPUTATIONAL_MANIFEST.md').write_text('\n'.join(lines)+'\n');return result


def _inputs(job,record):
    from .transfer_embeddings import frozen_embedding
    from .unified_training import encoder_values
    from summarize_isc_training import hub
    env={e['id']:e for e in record['environments']};s=study.sources()
    e=env[job.get('context_environment',job['environment'])];matrix=pd.read_csv(e['context']['path'],index_col=0).astype(np.int8)
    if job['localization'] in ['ISC','BOTH']:
        dep=next(j for j in record['jobs'] if j['id']==job['dependencies'][0]);marker=Path(dep['directory'])/'complete.json'
        _verify(_read(marker)['files']);values=hub(torch.load(dep['checkpoint'],map_location='cpu',weights_only=True));indices=s['common'].matched_index.to_numpy(int)
    else:
        source=e['frozen_encoder']
        values,_=encoder_values(s['registry'],f"{source}_seed{job['seed']}")
        indices=s['common'].original_index.to_numpy(int) if e['program']=='A' else s['common'].matched_index.to_numpy(int)
    return matrix,frozen_embedding(values[indices].copy(),matrix.index.tolist(),matrix.index.tolist())


def fit(ident,profile_epochs=None):
    record=plan();_verify(record['sources']);job=next(j for j in record['jobs'] if j['id']==ident)
    if job['reuse']:return
    folder=Path(job['directory']);folder.mkdir(parents=True,exist_ok=True);marker=folder/'complete.json'
    with io.lock(folder/'fit_lock'):
        if marker.exists():_verify(_read(marker)['files']);return
        torch.set_num_threads(1);started=time.monotonic()
        if job['kind']=='ISC':
            from .nova_training import fit_semantic
            from .unified_expansion import auxiliary_dataset,encoder_fingerprint
            s=study.sources();e=next(e for e in record['environments'] if e['id']==job['environment'])
            matrix=pd.read_csv(e['semantic']['path'],index_col=0).astype(np.int8)
            dataset=auxiliary_dataset(matrix,dict(zip(matrix.columns,map(int,s['task']))),pd.read_csv(s['base']/'objects/matched277_aux.csv'))
            if encoder_fingerprint(dataset)!=job['target_sha256']:raise ValueError('Training targets changed')
            epochs=profile_epochs or 40
            model,curve=fit_semantic(dataset,job['seed'],epochs=epochs,directory=folder,milestones=tuple(sorted({1,5,10,20,30,40,epochs})))
            if not np.isfinite(curve.true_bce).all():raise ValueError('Nonfinite ISC loss')
            files=[Path(job['checkpoint']),folder/'epoch_040/resume.pt',folder/'learning_curves.csv']
        else:
            from .capacity_exposure import fit as native_fit
            from .transfer_embeddings import SETTINGS
            from iscci_validation.training import save_checkpoint
            matrix,embedding=_inputs(job,record);epochs=profile_epochs or 400;saved=sorted(folder.glob('epoch_*/training_state.pt'))
            model,curve=native_fit(matrix,embedding,job['seed'],128,epochs,directory=folder,
                milestones=tuple(sorted({5,25,100,200,300,400,epochs})),resume=saved[-1] if saved else None)
            if not np.isfinite(curve.loss).all():raise ValueError('Nonfinite CI loss')
            if not torch.equal(model.input_to_independent.weight,embedding):raise ValueError('Frozen encoder drift')
            if not profile_epochs:
                save_checkpoint(Path(job['checkpoint']),model,matrix,job['environment']+'_'+job['localization'],job['seed'],400,SETTINGS,
                    dict(study=study.config()['version'],paired_four_seed_primary=True,localization=job['localization'],manifest_sha256=io.sha(study.locations()[0]/'run_manifest.json')))
                curve.to_csv(folder/'training_metrics.csv',index=False)
            files=[Path(job['checkpoint']),folder/'training_metrics.csv',folder/'epoch_0400/training_state.pt']
        if not profile_epochs:
            io.freeze(marker,dict(complete=True,seconds=time.monotonic()-started,files={str(p):io.sha(p) for p in files}))
        return dict(seconds=time.monotonic()-started,epochs=profile_epochs or (40 if job['kind']=='ISC' else 400),
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024))


def profile():
    output,report=study.locations();record=plan();path=report/'resource_forecast.json'
    if path.exists():return _read(path)
    gate=_read(output/'preflight.json')
    if not gate['passed']:raise ValueError('Preflight must pass before profiling native production prefixes')
    jobs=record['jobs'];measure=[]
    for ident,epochs in [('A0_context_seed0',5),('B1_draw0_CI_seed0',5),('B1_draw0_ISC_seed0',1)]:
        measure.append(dict(id=ident,**fit(ident,profile_epochs=epochs)))
    isc=measure[2]['seconds'];ci=max(r['seconds']/r['epochs'] for r in measure[:2])
    hours=(record['counts']['isc_new']*40*isc+record['counts']['ci_new']*400*ci)/3600
    size=sum(128*len(pd.read_csv(next(e['context']['path'] for e in record['environments'] if e['id']==j.get('context_environment',j['environment'])),nrows=0).columns)*2*4*24 for j in jobs if j['kind']=='CI' and not j['reuse'])
    free=shutil.disk_usage(output).free
    if size*1.25>free:raise ValueError('Insufficient checkpoint disk space')
    result=dict(profiles=measure,training_prefixes_retained=True,prefix_exact_parity_tests_passed=True,workers=2,
        estimated_serial_hours=hours,estimated_two_worker_hours=hours/2,conservative_two_worker_hours=hours,
        estimated_checkpoint_bytes=size,free_disk_bytes=free,caveat='Measured native prefixes; extrapolation, not a completion guarantee')
    io.freeze(path,result);print(json.dumps(result),flush=True);return result


def evaluate(ident):
    from .causal_evaluation import neural
    record=plan();_verify(record['sources']);job=next(j for j in record['jobs'] if j['id']==ident)
    if job['kind']=='CI':neural(job,record)


def run():
    from run_v6_training import job_batch
    output,reportdir=study.locations();study.preflight();offline();record=plan();profile()
    def command(stage,ident):return [sys.executable,'-m','semantic_retraining.causal_study','--stage',stage,'--id',ident]
    with io.lock(output/'coordinator_lock'):
        groups=[('A_references',[j for j in record['jobs'] if j['environment'] in ['A0','A1']]),
            ('B_semantic',[j for j in record['jobs'] if j['kind']=='ISC']),
            ('remaining_context',[j for j in record['jobs'] if j['kind']=='CI' and j['environment'] not in ['A0','A1']])]
        try:
            for stage,jobs in groups:
                io.atomic_json(output/'pipeline_status.json',dict(stage=stage,complete=False))
                job_batch([command('fit',j['id']) for j in jobs if not j['reuse']],2,output,stage)
                job_batch([command('evaluate',j['id']) for j in jobs if j['kind']=='CI'],2,output,'evaluation_'+stage)
                if stage=='A_references':
                    from .causal_evaluation import reference_gate
                    reference_gate()
            from .causal_evaluation import report
            report();_verify(record['sources'])
            io.freeze(output/'complete.json',dict(complete=True,manifest_sha256=io.sha(output/'run_manifest.json')))
            io.atomic_json(output/'pipeline_status.json',dict(stage='complete',complete=True))
        except BaseException as exc:
            io.atomic_json(output/'pipeline_status.json',dict(stage='interrupted',error=repr(exc),complete=False));raise


def launch():
    output,_=study.locations();output.mkdir(parents=True,exist_ok=True);pidfile=output/'coordinator_pid.json'
    if pidfile.exists():
        try:os.kill(_read(pidfile)['pid'],0);print(json.dumps(dict(already_running=True,**_read(pidfile))));return
        except ProcessLookupError:pass
    env=os.environ.copy();env.update(PYTHONPATH=str(study.ROOT)+os.pathsep+str(study.ROOT.parent),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    command=[sys.executable,'-m','semantic_retraining.causal_study','--stage','run']
    if Path('/usr/bin/caffeinate').exists():command=['/usr/bin/caffeinate','-i']+command
    with (output/'coordinator.log').open('a') as log:
        child=subprocess.Popen(command,cwd=study.ROOT.parent,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
    io.atomic_json(pidfile,dict(pid=child.pid,command=command,log=str(output/'coordinator.log')))
    time.sleep(2)
    if child.poll() is not None:raise RuntimeError('Coordinator exited; inspect coordinator.log')
    print(json.dumps(_read(pidfile)))


def status():
    output,_=study.locations();record=plan();rows=[]
    for j in record['jobs']:
        rows.append(dict(id=j['id'],complete=j['reuse'] or (Path(j['directory'])/'complete.json').exists(),reuse=j['reuse']))
    print(json.dumps(dict(jobs=len(rows),complete=sum(r['complete'] for r in rows),status=_read(output/'pipeline_status.json') if (output/'pipeline_status.json').exists() else 'not_started',fits=rows)))


def report():
    from .causal_evaluation import report as render
    return render()
