"""Reuse native subprocess batches; independent A--E failure/completion records."""
import argparse
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from leuven_expansion import stage1_collection as io
from . import environment_interactions_study as study,causal_execution

MODULES={'A':'sampling','B':'heldout','C':'mechanisms','D':'crosscategory','E':'controls'}


def module(name):return importlib.import_module('.environment_interactions_'+MODULES[name],__package__)


def deduplicate(jobs):
    keys=[(j['workstream'],j['id']) for j in jobs]
    if len(keys)!=len(set(keys)):raise ValueError('Duplicate fit manifest entry')
    return jobs


def validation_sources():
    return sorted(list((study.ROOT/'semantic_retraining').glob('environment_interactions_*.py'))+list((study.ROOT/'tests').glob('test_environment_interactions_*.py'))+[study.CONFIG,study.ROOT/'run_environment_interactions.py']+list(study.DOC.glob('*SPECIFICATION.md')))


def preflight():
    study.OUTPUT.mkdir(parents=True,exist_ok=True)
    patterns=['test_environment_interactions_*.py','test_hybrid_improvements_*.py','test_foundations_*.py','test_causal_*.py','test_experience_math.py','test_experience_pipeline.py','test_capacity_exposure.py','test_unified_training.py']
    files=sorted({p for pattern in patterns for p in (study.ROOT/'tests').glob(pattern)})
    sources={str(p):io.sha(p) for p in validation_sources()}
    command=[sys.executable,'-m','pytest','-q',*map(str,files)];result=subprocess.run(command,capture_output=True,text=True)
    changed=[p for p,h in sources.items() if not Path(p).exists() or io.sha(Path(p))!=h]
    record=dict(passed=result.returncode==0 and not changed,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,command=command,validation_source_hashes=sources,source_changes=changed)
    io.atomic_json(study.OUTPUT/'preflight.json',record)
    if not record['passed']:raise ValueError('Preflight failed; inspect preflight.json')
    archive=study.OUTPUT/'validation/preflight'/f'{study.fit_identity(sources)}.json'
    if not archive.exists():io.freeze(archive,record)
    return record


def prepare():
    study.initialize();records={};jobs=[]
    for name in MODULES:
        records[name]=module(name).prepare()
        jobs.extend(dict(j,workstream=name) for j in module(name).jobs())
    from . import environment_interactions_sampling_cross as cross
    conditional=cross.prepare()
    io.freeze(study.OUTPUT/'conditional_scope.json',dict(maximum_additional_ci_fits=conditional['maximum_new_fits'],manifest=str(study.OUTPUT/'C_sampling_cross/manifest.json'),manifest_sha256=io.sha(study.OUTPUT/'C_sampling_cross/manifest.json'),selection_uses_human_outcomes=False))
    deduplicate(jobs)
    old=study.read(study.previous.OUTPUT/'resource_profile.json')['profiles'];rates={r['kind']:r['seconds']/r['epochs'] for r in old}
    fresh=[j for j in jobs if not j.get('reuse',False) and j.get('new_native_fits',1)>0]
    isc=sum(j.get('kind','CI').upper().startswith('ISC') for j in fresh);ci=len(fresh)-isc
    expected=(ci*400*rates['CI']+isc*40*rates['ISC'])/3600
    forecast=dict(estimated_native_training_hours=expected,conservative_native_training_hours=3*expected,analysis_hours_not_in_training_estimate=True,
                  prior_measured_profiles=str(study.previous.OUTPUT/'resource_profile.json'),new_native_ci=ci,new_native_isc=isc,one_active_neural_fit=True,
                  unchanged_limits=study.config()['resource_limits'],expected_new_fit_storage_bytes=ci*35_000_000+isc*100_000_000,
                  readouts_and_analytic_outputs_not_in_fit_storage=True,requires_actual_prefix_profiles=True)
    manifest=dict(jobs=jobs,workstreams={name:dict(new_fits=sum(j['workstream']==name for j in fresh),reused_fits=sum(j['workstream']==name and j.get('reuse',False) for j in jobs),scheduled_jobs=sum(j['workstream']==name for j in jobs)) for name in MODULES},resource_forecast=forecast,
                  reference_commit=study.config()['reference_commit'],selection_before_new_human_scores=True,readout_jobs=module('E').readout_jobs())
    io.freeze(study.OUTPUT/'missing_fit_manifest.json',manifest);io.freeze(study.OUTPUT/'resource_forecast.json',forecast)
    return manifest


def profile():
    path=study.OUTPUT/'profile_gate.json'
    if path.exists():return study.read(path)
    if not study.read(study.OUTPUT/'preflight.json')['passed']:raise ValueError('Validation required before native prefixes')
    record=prepare();study.verify();start=time.monotonic()
    # A retains two actual nonuniform CI prefixes; other workstreams validate their
    # own input-specific profiles before fitting their missing native conditions.
    saved=study.OUTPUT/'A/prefix_profile.json'
    selected=study.read(saved)['profiles'] if saved.exists() else []
    if not selected:
        for env in ['human_unified','v6']:
            j=next(j for j in record['jobs'] if j['workstream']=='A' and j['environment']==env and j['seed']==0 and j['policy']=='A2_specificity')
            if list(Path(j['directory']).glob('epoch_*/training_state.pt')):raise ValueError('Existing prefix has no measured timing; refuse zero-update profiling')
            began=time.monotonic();module('A').fit({k:v for k,v in j.items() if k!='workstream'},epochs=2);selected.append(dict(id=j['id'],epochs=2,seconds=time.monotonic()-began))
        io.freeze(saved,dict(profiles=selected,prefixes_retained=True))
    conservative=max(r['seconds']/2 for r in selected)*400*record['resource_forecast']['new_native_ci']*1.5/3600
    budget=study.budget();passed=conservative<study.config()['resource_limits']['cpu_hours'] and budget['peak_rss_bytes']<study.config()['resource_limits']['rss_bytes']
    value=dict(passed=passed,profiles=selected,conservative_ci_hours=conservative,initial_all_native_contingency_hours=record['resource_forecast']['conservative_native_training_hours'],runtime_seconds=time.monotonic()-start,resource_snapshot=budget,
               gate_scope='CI prefix feasibility; target-excluded ISC and readout-specific gates plus aggregate runtime budget remain mandatory',native_prefix_parity='uniform and nonuniform/resume exact equality covered in preflight',prefixes_retained=True)
    io.freeze(path,value)
    if not passed:raise ValueError('Prefix profile exceeds frozen resources')
    return value


def workstream(name,allow_training=False):
    folder=study.OUTPUT/'workstreams'/name;folder.mkdir(parents=True,exist_ok=True)
    try:
        study.verify();study.budget()
        if (folder/'status.json').exists() and study.read(folder/'status.json').get('complete'):
            if not study.done(folder):raise ValueError('Completed workstream lacks verified completion record')
            return True
        io.atomic_json(folder/'status.json',dict(stage='running',complete=False,allow_training=allow_training))
        implementation=module(name);result=implementation.run(allow_training=allow_training)
        if allow_training:
            if isinstance(result,dict) and result.get('pending_jobs',0):raise ValueError('Workstream still has pending native fits')
            planned=implementation.jobs() if hasattr(implementation,'jobs') else []
            if name=='E':planned+=implementation.readout_jobs()
            for j in planned:
                if not j.get('reuse',False) and not study.done(Path(j['directory'])):raise ValueError('Missing completed fit '+j['id'])
        study.budget();io.atomic_json(folder/'status.json',dict(stage='complete' if allow_training else 'offline_complete',complete=allow_training,offline_complete=True))
        if allow_training:study.finish(folder,workstream=name)
        return True
    except Exception as exc:
        io.atomic_json(folder/'status.json',dict(stage='failed',complete=False,error=repr(exc)))
        import traceback
        traceback.print_exc();return False


def require_workstreams():
    for name in MODULES:
        p=study.OUTPUT/'workstreams'/name/'status.json'
        if not p.exists() or not study.read(p).get('complete'):raise ValueError('Incomplete workstream '+name)


def conditional_extensions():
    from . import environment_interactions_sampling_cross as cross
    result=cross.run(allow_training=True)
    if result.get('status') not in ['evaluated','not_triggered']:raise ValueError('Conditional environment/sampling cross remains incomplete')
    return result


def finalize():
    require_workstreams();study.verify()
    from .environment_interactions_reporting import reports
    reports()
    figures=study.read(study.REPORT/'figure_manifest.json')
    if len(figures)!=10 or not all(f['nonblank'] for f in figures):raise ValueError('Ten verified figures required')
    for f in figures:causal_execution._verify(f['files'])
    for p in study.OUTPUT.rglob('complete.json'):
        if 'files' in study.read(p):causal_execution._verify(study.read(p)['files'])
    for p in study.OUTPUT.rglob('scorer_parity.csv'):
        import pandas as pd
        if not pd.read_csv(p).passed.all():raise ValueError('Original scorer parity failed')
    files={str(p):io.sha(p) for p in study.REPORT.rglob('*') if p.is_file() and p.name!='reproducibility_manifest.json'}
    code=study.read(study.active_code_registry_path())
    manifest=dict(complete=True,report_hashes=files,source_hashes=study.read(study.OUTPUT/'source_registry.json')['sources'],code_hashes=code['files'],dependency_registry_sha256=io.sha(study.OUTPUT/'dependency_registry.json'),resources=study.budget(),
                  active_code_registry=str(study.active_code_registry_path()),active_code_registry_sha256=io.sha(study.active_code_registry_path()),engineering_revision=code.get('engineering_revision'),parent_snapshot_hashes=code.get('parent_snapshot_hashes',{}),
                  packages={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','torch','scikit-learn','matplotlib']},scope='Environmental/computational interactions implementation PRD; not the full mega PRD',conditional=study.read(study.REPORT/'C_sampling_cross/status.json'),no_paid_calls=True)
    io.freeze(study.REPORT/'reproducibility_manifest.json',manifest);io.freeze(study.OUTPUT/'complete.json',dict(complete=True,manifest_sha256=io.sha(study.REPORT/'reproducibility_manifest.json')))


def run(publish_when_complete=False):
    from run_v6_training import job_batch
    with io.lock(study.OUTPUT/'coordinator_lock'):
        complete=study.OUTPUT/'complete.json'
        if complete.exists() and study.read(complete).get('complete'):
            study.verify();manifest=study.read(study.REPORT/'reproducibility_manifest.json')
            for key in ['report_hashes','source_hashes','code_hashes']:causal_execution._verify(manifest[key])
            if publish_when_complete:publish(True)
            io.atomic_json(study.OUTPUT/'status.json',dict(complete=True,stage='complete',publication_pending=not (study.OUTPUT/'publication_complete.json').exists()));return
        preflight();prepare();study.freeze_code();profile()
        command=lambda name,train:[sys.executable,str(study.ROOT/'run_environment_interactions.py'),'--stage','workstream','--workstream',name]+(['--allow-training'] if train else [])
        # Statistical repairs and cheap diagnostics need not wait for neural work.
        job_batch([command('E',False)],1,study.OUTPUT,'statistical_repairs')
        job_batch([command(n,True) for n in ['A','B','C','D','E']],2,study.OUTPUT,'validated_workstreams')
        require_workstreams();conditional_extensions();finalize();io.atomic_json(study.OUTPUT/'status.json',dict(complete=True,stage='complete',publication_pending=True))
        if publish_when_complete:publish(True)


def status():
    result={name:study.read(p) if (p:=study.OUTPUT/'workstreams'/name/'status.json').exists() else {'stage':'not_started','complete':False} for name in MODULES}
    progress={};path=study.OUTPUT/'missing_fit_manifest.json'
    if path.exists():
        manifest=study.read(path)
        for name in MODULES:
            jobs=[j for j in manifest['jobs'] if j['workstream']==name]
            if name=='E':jobs=manifest['readout_jobs']
            native=[j for j in jobs if j.get('new_native_fits',1)>0 and j.get('kind')!='readout'];fresh=[j for j in native if not j.get('reuse',False)]
            complete=lambda j:j.get('reuse',False) or (Path(j['directory'])/'complete.json').exists()
            progress[name]=dict(new_native_complete=sum(complete(j) for j in fresh),new_native_total=len(fresh),reused_native_total=sum(j.get('reuse',False) for j in native),all_job_markers_complete=sum(complete(j) for j in jobs),all_jobs_total=len(jobs),counts_are_observed_markers_finalization_verifies_hashes=True)
    print(json.dumps(dict(complete=(study.OUTPUT/'complete.json').exists(),workstreams=result,progress=progress,resources=study.read(study.OUTPUT/'resource_progress.json') if (study.OUTPUT/'resource_progress.json').exists() else None)),flush=True)


def launch(publish_when_complete=False):
    study.OUTPUT.mkdir(parents=True,exist_ok=True)
    with io.lock(study.OUTPUT/'coordinator_lock'):pass
    env=os.environ.copy();env.update(PYTHONPATH=str(study.ROOT)+os.pathsep+str(study.ROOT.parent),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR='/tmp/iscci-environment-matplotlib',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    command=[sys.executable,str(study.ROOT/'run_environment_interactions.py'),'--stage','run']
    if publish_when_complete:command.append('--publish-on-complete')
    if Path('/usr/bin/caffeinate').exists():command=['/usr/bin/caffeinate','-i']+command
    with (study.OUTPUT/'coordinator.log').open('ab',buffering=0) as log:child=subprocess.Popen(command,env=env,cwd=study.ROOT.parent,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
    io.atomic_json(study.OUTPUT/'coordinator_pid.json',dict(pid=child.pid,command=command));time.sleep(2)
    if child.poll() is not None:raise ValueError('Coordinator stopped; inspect coordinator.log')
    print(json.dumps(dict(pid=child.pid,log=str(study.OUTPUT/'coordinator.log'))),flush=True)


def publish(push=False):
    path=study.OUTPUT/'complete.json'
    if not path.exists() or not study.read(path).get('complete'):raise ValueError('Scientific completion required before publication')
    from .environment_interactions_publication import publish as publish_results
    return publish_results(push)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',required=True,choices=['preflight','prepare','profile','launch','run','workstream','status','finalize','publish']);parser.add_argument('--workstream',choices=MODULES);parser.add_argument('--allow-training',action='store_true');parser.add_argument('--publish-on-complete',action='store_true');args=parser.parse_args()
    if args.stage=='workstream':
        if not args.workstream:parser.error('--workstream required')
        workstream(args.workstream,args.allow_training)
    elif args.stage=='publish':publish(True)
    elif args.stage in ['run','launch']:globals()[args.stage](publish_when_complete=args.publish_on_complete)
    else:globals()[args.stage]()


if __name__=='__main__':main()
