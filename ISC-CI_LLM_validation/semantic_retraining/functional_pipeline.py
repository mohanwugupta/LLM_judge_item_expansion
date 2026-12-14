"""Bounded execution using the existing subprocess coordinator and fit lock."""
import argparse
import importlib
import importlib.metadata
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
import traceback
from leuven_expansion import stage1_collection as io
from . import functional_study as study

MODULES=dict(A='control',B='inference',C='behavior',D='conditional')


def validate_fit_inventory(record):
    if (record['isc_fits']!=0 or record['ci_fits']!=0 or record['control_fits']>192 or
            record['application_fits']>96 or record['conditional_control_maximum']>32):
        raise ValueError('Registered fit inventory exceeded')
    return dict(passed=True,**record)


def resource_forecast(controller_epoch_seconds,application_pass_seconds,controls=192,applications=96):
    expected=(controls+32)*40*controller_epoch_seconds+applications*80*application_pass_seconds+4*3600
    return dict(controller_epochs=40,application_passes=80,control_fits=controls,application_fits=applications,
                conditional_control_maximum=32,analysis_reserve_cpu_seconds=4*3600,
                expected_cpu_seconds=expected,conservative_cpu_seconds=2*expected,
                training_prefixes_reused=True,schedules_not_shortened=True)


def prepare():
    study.initialize()
    if (study.OUTPUT/'complete.json').exists():
        study.verify()
        return study.read(study.OUTPUT/'fit_manifest.json')
    from . import functional_control as a,functional_inference as b,functional_behavior as c
    from .functional_control_analysis import prepare_nova
    from .functional_reporting import historical_ledger
    aa=a.prepare(); bb=b.prepare(); nova=prepare_nova(); cc=c.audit(); bc=c.bhatia_audit(); historical_ledger()
    counts=validate_fit_inventory(dict(control_fits=len(aa['jobs']),application_fits=bb['new_application_fits'],
        conditional_control_maximum=len(nova['jobs']),isc_fits=0,ci_fits=0))
    record=dict(counts=counts,A_jobs=aa['jobs'],B_jobs=bb['jobs'],conditional_NOVA_jobs=nova['jobs'],
        reused_application_readouts=bb['reused_readouts'],human_outcome_eligibility_frozen=True,
        no_paid_calls=True,no_human_or_feature_generation=True,source_hashes_frozen=True)
    io.freeze(study.OUTPUT/'fit_manifest.json',record)
    path=study.OUTPUT/'input_registry.json'
    if not path.exists():
        sources={}
        for e in aa['inputs'].values():
            sources.update(e['hashes'])
            for r in e['representations']: sources[r['path']]=r['sha256']
        sources.update(nova['sources']); sources.update(bb['sources'])
        for j in bb['jobs']:
            ref=b.reference(j['environment'],j['seed'])
            for p in [Path(ref['checkpoint']),Path(ref['matrix']),b.bank(ref)]: sources[str(p)]=io.sha(p)
            if j['reuse']:
                p=Path(j['fit_directory'])/'epoch_0080.pt'; sources[str(p)]=io.sha(p)
            if j['kind']=='controlled':
                old=j['old_job']; family=old['family']; level=old['level']
                for phase in ['train','validation','test']:
                    for draw in [0,1]:
                        lev,d,ph=(-1,-1,'identity') if family=='N0' else (level,draw,phase)
                        p=study.previous.OUTPUT/'B/corruptions'/j['environment']/f'{family}_{lev}_{ph}_draw{d}'/'memberships.npz'
                        sources[str(p)]=io.sha(p)
        for root in [study.OUTPUT/'B/corruptions',study.OUTPUT/'B/matching',study.OUTPUT/'external_sources']:
            for p in root.rglob('*'):
                if p.is_file(): sources[str(p)]=io.sha(p)
        for p in [study.OUTPUT/'A/manifest.json',study.OUTPUT/'B/manifest.json',study.OUTPUT/'fit_manifest.json',
                  study.OUTPUT/'A/conditional_nova/manifest.json',study.OUTPUT/'A/conditional_nova/targets.npz',study.OUTPUT/'A/conditional_nova/splits.json']:
            sources[str(p)]=io.sha(p)
        io.freeze(path,dict(sources=sources,all_old_checkpoints_read_only=True))
    study.previous.causal_execution._verify(study.read(path)['sources'])
    controls=study.ROOT/'reports/unified_expanded_20261208_v1/controls'
    extra=[controls/name for name in ['control_learning_curves.csv','human_agreement_per_seed.csv',
        'original_interference_effects.csv','human_condition_profile_reliability.csv','human_interference_effects.csv',
        'experiment2_size_geometry.csv','experiment2_original_human_geometry.csv','SCOPE_RECOVERY.md']]
    extra+=[study.DOC/'THIRD_PARTY_SOURCES.md']
    io.freeze(study.OUTPUT/'additional_source_registry.json',dict(sources={str(p):io.sha(p) for p in extra}))
    corrections={}
    for j in bb['jobs']:
        names=['estimated_process.json','recalibration.json'] if j['kind']=='controlled' else ['reliability.json'] if j['kind']=='actual' and j['reuse'] else []
        for name in names:
            p=Path(j['fit_directory'])/name; corrections[str(p)]=io.sha(p)
    io.freeze(study.OUTPUT/'correction_source_registry.json',dict(sources=corrections))
    return record


def preflight():
    study.initialize(); sources={str(p):io.sha(p) for p in study.source_files()}
    patterns=['test_functional_*.py','test_mechanistic_*.py','test_environment_interactions_*.py',
        'test_hybrid_improvements_*.py','test_foundations_*.py','test_causal_*.py',
        'test_experience_math.py','test_experience_pipeline.py','test_capacity_exposure.py','test_unified_training.py']
    files=sorted({p for pattern in patterns for p in (study.ROOT/'tests').glob(pattern)})
    command=[sys.executable,'-m','pytest','-q',*map(str,files)]
    before=resource.getrusage(resource.RUSAGE_CHILDREN); start=time.monotonic()
    result=subprocess.run(command,capture_output=True,text=True)
    after=resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime
    changes=[p for p,h in sources.items() if not Path(p).exists() or io.sha(Path(p))!=h]
    record=dict(passed=result.returncode==0 and not changes,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,
        command=command,validation_source_hashes=sources,source_changes=changes,elapsed_seconds=time.monotonic()-start,child_cpu_seconds=cpu)
    io.atomic_json(study.OUTPUT/'preflight.json',record)
    archive=study.OUTPUT/'validation/preflight'/study.identity(sources)
    archive.mkdir(parents=True,exist_ok=True)
    store_preflight_attempt(archive,record)
    for name,digest in sources.items():
        destination=archive/'sources'/Path(name).relative_to(study.ROOT.parent); destination.parent.mkdir(parents=True,exist_ok=True)
        if not destination.exists(): shutil.copy2(name,destination)
        if io.sha(destination)!=digest: raise ValueError('Validated source snapshot changed')
    red=Path('/tmp/functional_math_red.log')
    if red.exists() and not (study.OUTPUT/'validation/initial_math_red.log').exists(): shutil.copy2(red,study.OUTPUT/'validation/initial_math_red.log')
    study.budget(cpu)
    if not record['passed']: raise ValueError('Preflight failed; see new study preflight.json')
    return record


def store_preflight_attempt(folder,record):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    attempt=folder/f'attempt_{len(list(folder.glob("attempt_*.json")))+1:04d}.json'
    io.freeze(attempt,record)
    return attempt


def profile():
    path=study.OUTPUT/'profile_gate.json'
    if path.exists():
        result=study.read(path)
        if not result['passed']: raise ValueError('Full resource forecast failed; do not launch')
        return result
    study.freeze_code(); study.require_training_gate(); record=prepare()
    from . import functional_control as a,functional_inference as b
    measurements=[]
    for env in study.config()['primary_environments']:
        for family in ['direct','learned']:
            job=next(j for j in record['A_jobs'] if j['environment']==env and j['family']==family and j['condition']=='R0' and j['seed']==0 and j['draw']==0)
            a.fit_job(job,epochs=1)
            curve=__import__('pandas').read_csv(Path(job['directory'])/'learning_curve.csv')
            checkpoint=Path(job['directory'])/'epoch_001.pt'
            measurements.append(dict(environment=env,kind='controller_epoch',family=family,seconds=float(curve.iloc[0].cpu_seconds),
                actual_state_bytes=checkpoint.stat().st_size,retained_prefix=True))
        job=next(j for j in record['B_jobs'] if not j['reuse'] and j['environment']==env and j['kind']=='structured' and j['family']=='E3' and j['seed']==0 and j['draw']==0)
        b.fit_job(job,passes=1); measured=study.read(Path(job['fit_directory'])/'profile.json')
        measurements.append(dict(environment=env,kind='application_pass',seconds=measured['pass1_cpu_seconds'],retained_prefix=True))
    a_rate=max(v['seconds'] for v in measurements if v['kind']=='controller_epoch')
    b_rate=max(v['seconds'] for v in measurements if v['kind']=='application_pass')
    forecast=resource_forecast(a_rate,b_rate,record['counts']['control_fits'],record['counts']['application_fits'])
    estimated=0
    for env in study.config()['primary_environments']:
        values,tasks,pairs,_=a.dataset(env)
        for family in ['direct','learned']:
            measured=next(v for v in measurements if v['kind']=='controller_epoch' and v['environment']==env and v['family']==family)
            estimated+=48*(3*measured['actual_state_bytes']+values.size*8+len(pairs)*256)
    # Includes conditional states, full item predictions, bootstrap draws,
    # coefficient/source snapshots, reports and conservative publication space.
    estimated=estimated*1.25+6_000_000_000
    resources=study.budget(); limits=study.config()['resource_limits']
    passed=bool(resources['cpu_seconds']+forecast['conservative_cpu_seconds']<=limits['cpu_hours']*3600 and
        resources['disk_bytes']+estimated<=limits['disk_bytes'] and estimated<shutil.disk_usage(study.OUTPUT).free and
        resources['max_observed_rss_bytes']<limits['rss_bytes'])
    result=dict(passed=passed,measurements=measurements,forecast=forecast,estimated_additional_bytes=estimated,
        resource_snapshot=resources,limits=limits,full_schedules_and_prefix_parity_preserved=True)
    io.freeze(path,result)
    if not passed: raise ValueError('Resource forecast failed; prefixes preserved, no full sweep launched')
    return result


def workstream(name,allow_training=False):
    folder=study.OUTPUT/'workstreams'/name
    if study.done(folder): return study.read(folder/'result.json')
    try:
        study.verify(); study.budget()
        if allow_training and not study.read(study.OUTPUT/'profile_gate.json')['passed']: raise ValueError('Passed profile gate required')
        io.atomic_json(folder/'status.json',dict(stage='running',complete=False))
        module=importlib.import_module('.functional_'+MODULES[name],__package__)
        result=module.run(allow_training)
        io.atomic_json(folder/'status.json',dict(stage='complete' if result['complete'] else 'offline_complete',**result))
        if result['complete']:
            io.freeze(folder/'result.json',result); study.finish(folder)
        return result
    except Exception as exc:
        io.atomic_json(folder/'status.json',dict(stage='failed',complete=False,error=repr(exc))); traceback.print_exc()
        return dict(complete=False,error=repr(exc))


def finalize():
    if (study.OUTPUT/'complete.json').exists():
        study.verify()
        manifest=study.read(study.REPORT/'REPRODUCIBILITY_MANIFEST.json')
        for key in ['source_hashes','code_hashes','report_hashes']:
            study.previous.causal_execution._verify(manifest[key])
        return
    for name in MODULES:
        folder=study.OUTPUT/'workstreams'/name
        if not (folder/'result.json').exists() or not study.read(folder/'result.json')['complete']: raise ValueError('Incomplete workstream '+name)
        study.done(folder)
    study.verify(); study.previous.causal_execution._verify(study.read(study.OUTPUT/'input_registry.json')['sources'])
    from .functional_reporting import reports,REPORTS
    reports()
    for marker in study.OUTPUT.rglob('complete.json'):
        study.previous.causal_execution._verify(study.read(marker).get('files',{}))
    for name in REPORTS:
        if not (study.REPORT/name).exists(): raise ValueError('Missing required report '+name)
    figures=study.read(study.REPORT/'figure_manifest.json')
    if len(figures)!=10 or not all(v['nonblank'] for v in figures): raise ValueError('Figure gate failed')
    for r in figures: study.previous.causal_execution._verify(r['files'])
    record=dict(complete=True,source_hashes=dict(study.read(study.OUTPUT/'source_registry.json')['sources'],
        **study.read(study.OUTPUT/'input_registry.json')['sources'],**study.read(study.OUTPUT/'additional_source_registry.json')['sources'],
        **study.read(study.OUTPUT/'correction_source_registry.json')['sources']),code_hashes=study.read(study.OUTPUT/'code_registry.json')['files'],
        report_hashes={str(p):io.sha(p) for p in study.REPORT.rglob('*') if p.is_file() and p.name!='REPRODUCIBILITY_MANIFEST.json'},
        resource_snapshot=study.budget(),reference_commit=study.config()['reference_commit'],
        packages={n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','torch','scikit-learn','matplotlib','openpyxl']},
        no_paid_calls=True,new_encoders=0,new_ci_fits=0,independent_human_validation_established=False)
    io.freeze(study.REPORT/'REPRODUCIBILITY_MANIFEST.json',record)
    io.freeze(study.OUTPUT/'complete.json',dict(complete=True,manifest_sha256=io.sha(study.REPORT/'REPRODUCIBILITY_MANIFEST.json')))
    io.atomic_json(study.OUTPUT/'status.json',dict(complete=True,stage='scientifically_complete',commit_pending=True))


def run(commit_on_complete=False):
    from run_v6_training import job_batch
    with io.lock(study.OUTPUT/'coordinator_lock'):
        if not (study.OUTPUT/'complete.json').exists():
            prepare(); preflight(); study.freeze_code(); profile()
            if not workstream('C')['complete']: raise ValueError('Behavioral audit incomplete; inspect its status')
            command=lambda n:[sys.executable,str(study.ROOT/'run_functional_predictive_foundations.py'),
                '--stage','workstream','--workstream',n,'--allow-training','--independent-worker']
            job_batch([command(n) for n in ['A','B']],2,study.OUTPUT,'functional_ABC')
            for name in ['A','B']:
                if not (study.OUTPUT/'workstreams'/name/'result.json').exists(): raise ValueError('Workstream failed: '+name)
            if not workstream('D')['complete']: raise ValueError('Conditional analysis incomplete')
            finalize()
        if commit_on_complete:
            from .functional_publication import publish
            publish(commit=True)


def status():
    result=dict(complete=(study.OUTPUT/'complete.json').exists(),
        workstreams={n:study.read(p) if (p:=study.OUTPUT/'workstreams'/n/'status.json').exists() else dict(stage='not_started') for n in MODULES})
    path=study.OUTPUT/'fit_manifest.json'
    if path.exists():
        manifest=study.read(path)
        result['fits']={label:dict(total=len(jobs),completed=sum((Path(j['directory'] if label=='A' else j['fit_directory'])/'complete.json').exists() for j in jobs))
            for label,jobs in [('A',manifest['A_jobs']),('B_new',[j for j in manifest['B_jobs'] if not j['reuse']])]}
        result['inference_cases']=dict(total=len(manifest['B_jobs']),predictions_frozen=sum((Path(j['directory'])/'prospective/complete.json').exists() for j in manifest['B_jobs']),
            evaluated=sum((Path(j['directory'])/'evaluation/complete.json').exists() for j in manifest['B_jobs']))
    if (study.OUTPUT/'resource_progress.json').exists(): result['resources']=study.read(study.OUTPUT/'resource_progress.json')
    print(__import__('json').dumps(result),flush=True); return result


def launch(commit_on_complete=False):
    study.OUTPUT.mkdir(parents=True,exist_ok=True)
    with io.lock(study.OUTPUT/'coordinator_lock'): pass
    env=os.environ.copy(); env.update(PYTHONPATH=str(study.ROOT)+os.pathsep+str(study.ROOT.parent),
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        MPLCONFIGDIR='/tmp/iscci-functional-matplotlib')
    command=[sys.executable,str(study.ROOT/'run_functional_predictive_foundations.py'),'--stage','run']
    if commit_on_complete: command.append('--commit-on-complete')
    if Path('/usr/bin/caffeinate').exists(): command=['/usr/bin/caffeinate','-i']+command
    with (study.OUTPUT/'coordinator.log').open('ab',buffering=0) as log:
        child=subprocess.Popen(command,cwd=study.ROOT.parent,env=env,stdin=subprocess.DEVNULL,stdout=log,
            stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
    io.atomic_json(study.OUTPUT/'coordinator_pid.json',dict(pid=child.pid,command=command)); time.sleep(2)
    if child.poll() is not None: raise ValueError('Coordinator stopped; inspect its log')
    print(dict(pid=child.pid,log=str(study.OUTPUT/'coordinator.log')),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=['prepare','preflight','profile','run','launch','workstream','finalize','status','publish'])
    parser.add_argument('--workstream',choices=MODULES); parser.add_argument('--allow-training',action='store_true')
    parser.add_argument('--independent-worker',action='store_true'); parser.add_argument('--commit-on-complete',action='store_true'); args=parser.parse_args()
    try:
        if args.stage=='workstream':
            if not args.workstream: parser.error('--workstream required')
            result=workstream(args.workstream,args.allow_training)
            if not result['complete'] and not args.independent_worker: raise SystemExit(1)
        elif args.stage in ['run','launch']: globals()[args.stage](args.commit_on_complete)
        elif args.stage=='publish':
            from .functional_publication import publish
            publish(commit=True)
        else: globals()[args.stage]()
    except Exception as exc:
        complete=(study.OUTPUT/'complete.json').exists()
        io.atomic_json(study.OUTPUT/'status.json',dict(complete=complete,stage=args.stage,error=repr(exc),
            scientific_complete=complete,commit_pending=complete)); raise
