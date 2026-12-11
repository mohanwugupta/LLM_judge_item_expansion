"""Resumable staged hybrid study. Completion is distinct from process launch."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from leuven_expansion import stage1_collection as io
from . import hybrid_improvements_study as study,causal_execution


def preflight():
    names=['test_hybrid_improvements_*.py','test_foundations_*.py','test_causal_*.py','test_capacity_exposure.py','test_experience_math.py','test_experience_pipeline.py','test_experience_report.py','test_unified_training.py','test_semantic_characterization_metrics.py']
    tests=sorted({p for name in names for p in (study.ROOT/'tests').glob(name)})
    r=subprocess.run([sys.executable,'-m','pytest','-q']+list(map(str,tests)),capture_output=True,text=True)
    study.OUTPUT.mkdir(parents=True,exist_ok=True);io.atomic_json(study.OUTPUT/'preflight.json',dict(passed=r.returncode==0,stdout=r.stdout,stderr=r.stderr,command=[sys.executable,'-m','pytest','-q']+list(map(str,tests))))
    if r.returncode:raise ValueError('Hybrid preflight failed; inspect preflight.json')


def status():
    p=study.OUTPUT/'status.json';fits=study.OUTPUT/'fit_manifest.json'
    record=dict(stage=study.read(p) if p.exists() else 'not_started',application_completed=len(list((study.OUTPUT/'application').glob('*/complete.json'))),application_total=32,
                raw_grid_completed=len(list((study.OUTPUT/'raw_grid').glob('*/complete.json'))),raw_grid_total=27,
                hub_grid_completed=len(list((study.OUTPUT/'hub_grid').glob('*/complete.json'))),hub_grid_total=108,
                native_integration_completed=len(list((study.OUTPUT/'native_integration').glob('*/complete.json'))),native_integration_primary_total=88,
                resource_usage=study.read(study.OUTPUT/'resource_progress.json') if (study.OUTPUT/'resource_progress.json').exists() else None)
    if fits.exists():
        jobs=study.read(fits)['jobs'];record['fits']={k:dict(complete=sum((Path(j['directory'])/'complete.json').exists() for j in jobs if j['kind']==k),total=sum(j['kind']==k for j in jobs)) for k in ['ISC','CI','pooling']}
    print(json.dumps(record),flush=True)


def finalize():
    from .hybrid_improvements_execution import plan,budget
    from .foundations_training import plan as old_plan
    r=study.prepare();causal_execution.plan();old_plan();code=study.freeze_code();causal_execution._verify(code['files'])
    if len(list((study.OUTPUT/'application').glob('*/complete.json')))!=32:raise ValueError('Incomplete application comparisons')
    for name,total in [('raw_grid',27),('hub_grid',108),('native_integration',88),('pooling_analysis',12)]:
        if len(list((study.OUTPUT/name).glob('*/complete.json')))<total:raise ValueError('Incomplete '+name)
    for job in plan()['jobs']:
        if not study.done(Path(job['directory'])):raise ValueError('Missing fit '+job['id'])
    for marker in study.OUTPUT.rglob('complete.json'):
        value=study.read(marker)
        if 'files' in value:causal_execution._verify(value['files'])
    for p in study.OUTPUT.rglob('scorer_parity.csv'):
        import pandas as pd
        if not pd.read_csv(p).passed.all():raise ValueError('Original scorer parity failure')
    figures=study.read(study.REPORT/'figure_manifest.json')
    if len(figures)!=8:raise ValueError('Eight verified figures required')
    for f in figures:causal_execution._verify(f['files'])
    required=['SCIENTIFIC_SPECIFICATION','EXPERIMENT_3_1_CONTEXT_APPLICATION','EXPERIMENT_3_2_INFORMATION_INTEGRATION','EXPERIMENT_3_3_CONTEXT_FORMATION','HYBRID_ISCCI_EVALUATION','MODEL_COMPARISON','THEORETICAL_SYNTHESIS','NOVEL_PREDICTIONS','RECOMMENDED_NEXT_EXPERIMENTS','COMPUTATIONAL_MANIFEST']
    if any(not (study.REPORT/(name+'.md')).exists() for name in required):raise ValueError('Missing required report')
    manifest=dict(complete=True,source_hashes={**r['sources'],**code['files']},report_hashes={str(p):io.sha(p) for p in study.REPORT.rglob('*') if p.is_file()},
                  packages={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','torch','matplotlib','Pillow']},resources=budget(),no_paid_calls=True,
                  original_reference_checkpoints_unchanged=True,scope='Hybrid ISC-CI PRD, not the entire mega PRD',conditional=study.read(study.OUTPUT/'conditional/manifest.json'),
                  active_code_registry=str(study.active_code_registry_path()),active_code_registry_sha256=io.sha(study.active_code_registry_path()),
                  engineering_revision=code.get('engineering_revision'),parent_snapshot_hashes=code.get('parent_snapshot_hashes',{}))
    io.freeze(study.REPORT/'reproducibility_manifest.json',manifest);io.freeze(study.OUTPUT/'complete.json',dict(complete=True,manifest_sha256=io.sha(study.REPORT/'reproducibility_manifest.json')))


def run():
    from . import hybrid_improvements_application as application,hybrid_improvements_integration as integration,hybrid_improvements_execution as training,hybrid_improvements_pooling as pooling,hybrid_improvements_analysis as analysis,hybrid_improvements_reporting as reporting
    study.OUTPUT.mkdir(parents=True,exist_ok=True)
    with io.lock(study.OUTPUT/'runner_lock'):
        if (study.OUTPUT/'complete.json').exists():
            manifest=study.read(study.REPORT/'reproducibility_manifest.json');causal_execution._verify(manifest['source_hashes']);causal_execution._verify(manifest['report_hashes']);io.atomic_json(study.OUTPUT/'status.json',dict(stage='complete',complete=True,publication_pending=not (study.OUTPUT/'publication_complete.json').exists()));return
        try:
            study.prepare();preflight();study.freeze_code()
            from .hybrid_improvements_environments import movement_characterization
            stages=[('context_application',application.run),('synthetic_integration',integration.synthetic),('neural_profile',training.profile),
                    ('movement_denominators',movement_characterization),
                    ('raw_reliability_grid',integration.grid),('intermediate_semantic_training',lambda:training.run_group('ISC')),
                    ('intermediate_context_training',lambda:training.run_group('CI')),('hub_reliability_grid',lambda:integration.grid(True)),
                    ('native_integration',integration.native_models),('synthetic_pooling',pooling.synthetic),('support_pooling_analysis',pooling.realistic),
                    ('pooling_training',lambda:training.run_group('pooling')),('neural_evaluation',training.evaluate_neural),('paired_statistics',analysis.summaries),
                    ('direct_interactions',analysis.interactions),('computational_intervals',analysis.computational_contrasts),('adoption_gates',analysis.adoption_gate),('conditional_extensions',analysis.conditional),
                    ('conditional_statistics',analysis.conditional_summary),('novel_predictions',analysis.novel)]
            for name,action in stages:
                training.budget();io.atomic_json(study.OUTPUT/'status.json',dict(stage=name,complete=False));print(json.dumps(dict(stage=name,event='start')),flush=True);action();print(json.dumps(dict(stage=name,event='finished')),flush=True)
            io.atomic_json(study.OUTPUT/'status.json',dict(stage='reports_and_figures',complete=False));data=reporting.tables();reporting.reports(data);reporting.figures(data);finalize()
            io.atomic_json(study.OUTPUT/'status.json',dict(stage='complete',complete=True,publication_pending=True))
        except BaseException as e:
            io.atomic_json(study.OUTPUT/'status.json',dict(stage='interrupted',complete=False,error=repr(e)));raise


def launch():
    study.OUTPUT.mkdir(parents=True,exist_ok=True)
    try:
        with io.lock(study.OUTPUT/'runner_lock'):pass
    except ValueError:raise ValueError('A study coordinator is already running; inspect status before launching')
    env=os.environ.copy();env.update(PYTHONPATH=str(study.ROOT)+os.pathsep+str(study.ROOT.parent),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR='/tmp/iscci-hybrid-matplotlib',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    cmd=[sys.executable,'-m','semantic_retraining.hybrid_improvements_pipeline','--stage','run']
    if Path('/usr/bin/caffeinate').exists():cmd=['/usr/bin/caffeinate','-i']+cmd
    with (study.OUTPUT/'coordinator.log').open('ab',buffering=0) as log:child=subprocess.Popen(cmd,cwd=study.ROOT.parent,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
    io.atomic_json(study.OUTPUT/'coordinator_pid.json',dict(pid=child.pid,command=cmd));time.sleep(2)
    if child.poll() is not None:raise RuntimeError('Coordinator stopped; inspect coordinator.log')
    print(json.dumps(dict(pid=child.pid,log=str(study.OUTPUT/'coordinator.log'))),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=['prepare','preflight','profile','launch','run','status','publish'],required=True);args=parser.parse_args()
    if args.stage=='prepare':study.prepare()
    elif args.stage=='profile':
        from .hybrid_improvements_execution import profile
        print(json.dumps(profile()))
    elif args.stage=='publish':
        from .hybrid_improvements_publication import publish
        publish(push=True)
    else:globals()[args.stage]()


if __name__=='__main__':main()
