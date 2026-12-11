"""Resume remaining foundations work and enforce scientific completion gates."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from leuven_expansion import stage1_collection as io
from . import foundations_study as study,foundations_training as training,causal_execution,unified_expansion
from .foundations_supplement import OUTPUT,REPORT,read,finish,models


def command(module):return [sys.executable,'-m','semantic_retraining.'+module]


def execute(cmd,name):
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/(name+'.log')).open('ab',buffering=0) as log:
        r=subprocess.run(cmd,cwd=study.ROOT.parent,stdout=log,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError('Stage failed: '+name+'; inspect '+str(OUTPUT/(name+'.log')))


def preflight():
    names=['test_foundations_*.py','test_causal_*.py','test_experience_math.py','test_experience_pipeline.py','test_experience_report.py','test_semantic_characterization_metrics.py','test_unified_training.py','test_capacity_exposure.py'];tests=sorted({p for name in names for p in (study.ROOT/'tests').glob(name)})
    r=subprocess.run([sys.executable,'-m','pytest','-q']+list(map(str,tests)),capture_output=True,text=True)
    OUTPUT.mkdir(parents=True,exist_ok=True);io.atomic_json(OUTPUT/'preflight.json',dict(passed=r.returncode==0,stdout=r.stdout,stderr=r.stderr))
    if r.returncode:raise ValueError('Completion preflight failed')


def evaluate_training():
    from iscci_validation.training import load_trained_model
    from iscci_validation.behavior_fidelity import item_fidelity
    from .unified_evaluation import _tasks
    folder=OUTPUT/'new_model_parity';folder.mkdir(parents=True,exist_ok=True)
    magnitude=[]
    for j in training.plan()['jobs']:
        model,meta=load_trained_model(Path(j['checkpoint']));expected=training.experimental_embedding(np.load(j['embedding']))
        import torch
        if not torch.equal(model.input_to_independent.weight,expected):raise ValueError('Alternative embedding changed: '+j['id'])
        values=expected.numpy()[:-1];magnitude.append(dict(model=j['id'],width=values.shape[1],objects=len(values),global_mean=float(values.mean()),global_sd=float(values.std()),mean_coordinate_variance=float(values.var(0).mean()),mean_row_norm=float(np.linalg.norm(values,axis=1).mean()),sd_row_norm=float(np.linalg.norm(values,axis=1).std()),trainable_parameters=j['trainable_parameters']))
        p=folder/(j['id']+'.csv')
        if not p.exists():
            parity=item_fidelity(model,_tasks('common'),meta['object_names'],unified_expansion.previous.previous.UPSTREAM,1e-5)
            if not parity.passed.all():raise ValueError('Alternative original scorer parity failed')
            parity.to_csv(p,index=False)
        if not pd.read_csv(p).passed.all():raise ValueError('Stored scorer parity failed')
        hp=folder/(j['id']+'_hybrid.json')
        if not hp.exists():
            from .foundations_math import PosteriorHybrid
            from iscci_validation.behavior_fidelity import original_analysis
            from iscci_validation.simulations import score_arguments
            from types import SimpleNamespace
            matrix=pd.read_csv(j['matrix'],index_col=0);hybrid=PosteriorHybrid(model,matrix.values,matrix.columns.tolist(),meta['task_names']);data=_tasks('common')['induction'].copy();loader=SimpleNamespace(dataset=SimpleNamespace(df=pd.DataFrame(index=meta['object_names'])))
            with original_analysis(unified_expansion.previous.previous.UPSTREAM) as analysis:a=analysis.calc_argument_strength(data,hybrid,loader)['ISC-CI'].values
            error=float(np.max(abs(a-score_arguments(hybrid,data,meta['object_names']))))
            if error>1e-5:raise ValueError('Alternative hybrid scorer parity failed')
            io.freeze(hp,dict(passed=True,max_absolute_error=error,tolerance=1e-5))
    pd.DataFrame(magnitude).to_csv(REPORT/'input_magnitude_and_parameters.csv',index=False)
    for j in read(OUTPUT/'preprocessing_manifest.json')['jobs']:
        model,meta=load_trained_model(Path(j['checkpoint']));expected=training.experimental_embedding(np.load(j['embedding']))
        if not torch.equal(model.input_to_independent.weight,expected):raise ValueError('Standardized frozen input changed')
        p=folder/(j['id']+'.csv')
        if not p.exists():
            parity=item_fidelity(model,_tasks('common'),meta['object_names'],unified_expansion.previous.previous.UPSTREAM,1e-5)
            if not parity.passed.all():raise ValueError('Standardized scorer parity failed')
            parity.to_csv(p,index=False)
        if not pd.read_csv(p).passed.all():raise ValueError('Stored standardized scorer parity failed')
    raw=OUTPUT/'raw_pilot/checkpoint.pt'
    if raw.exists() and not (folder/'raw.csv').exists():
        model,meta=load_trained_model(raw);p=item_fidelity(model,_tasks('common'),meta['object_names'],unified_expansion.previous.previous.UPSTREAM,1e-5)
        if not p.passed.all():raise ValueError('Raw original scorer parity failed')
        p.to_csv(folder/'raw.csv',index=False)


def freeze_sources():
    spec=study.DOC/'COMPLETION_SPECIFICATION.md';files=list((study.ROOT/'semantic_retraining').glob('foundations_*.py'))+list((study.ROOT/'tests').glob('test_foundations_*.py'))+[spec,study.DOC/'IMPLEMENTATION_REQUEST.md']
    docs=[study.DOC/'WORKFLOW.md',study.DOC.parent/'SCRATCHPAD.md'];record=dict(files={str(p):io.sha(p) for p in files},training_manifest_sha256=io.sha(study.OUTPUT/'alternative_training_manifest.json'),initial_registry_sha256=io.sha(study.OUTPUT/'registry_v2.json'),publication_attributes_sha256=io.sha(study.ROOT.parent/'.gitattributes'),publication_docs={str(p):io.sha(p) for p in docs})
    io.freeze(OUTPUT/'sources.json',record);return record


def wait_training():
    # A running native queue owns this lock. If it stops prematurely, resume it once.
    recoveries=0
    while not (study.OUTPUT/'alternative_training_complete.json').exists():
        io.atomic_json(OUTPUT/'status.json',dict(stage='waiting_for_alternative_training',complete=False))
        try:
            with io.lock(study.OUTPUT/'alternative_training_lock'):pass
        except ValueError:
            time.sleep(30);continue
        if recoveries>=1:raise RuntimeError('Training stopped twice; retained checkpoints require inspection')
        recoveries+=1;execute(command('foundations_training')+['--stage','run'],'resumed_training')


def run(publish=False):
    OUTPUT.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    with io.lock(OUTPUT/'runner_lock'):
        try:
            if (OUTPUT/'complete.json').exists():
                manifest=read(REPORT/'reproducibility_manifest.json');causal_execution._verify(manifest['source_hashes']);causal_execution._verify(manifest['report_hashes']);execute(command('foundations_publish')+(['--push'] if publish else []),'publication');io.atomic_json(OUTPUT/'status.json',dict(stage='complete',complete=True,publication_pending=not publish));return
            preflight();source=freeze_sources()
            io.atomic_json(OUTPUT/'status.json',dict(stage='supplementary_diagnostics',complete=False))
            execute(command('foundations_supplement'),'supplement')
            from .foundations_finish_analysis import probe_sensitivities,behavioral_summaries,information_interactions,metadata_probes,full_triplets,decision_sensitivity,trajectory_probes
            probe_sensitivities();metadata_probes();trajectory_probes();full_triplets();decision_sensitivity();wait_training()
            io.atomic_json(OUTPUT/'status.json',dict(stage='raw_supplementary_pilot',complete=False))
            execute(command('foundations_raw'),'raw_pilot')
            execute(command('foundations_preprocessing'),'preprocessing_sensitivity')
            evaluate_training();behavioral_summaries();information_interactions()
            execute(command('foundations_context_metrics'),'context_metrics')
            from .foundations_finish_reporting import reports,figures
            reports();figures();finalize(source)
            execute(command('foundations_publish')+(['--push'] if publish else []),'publication')
            io.atomic_json(OUTPUT/'status.json',dict(stage='complete',complete=True,publication_pending=not publish))
        except BaseException as exc:
            io.atomic_json(OUTPUT/'status.json',dict(stage='interrupted',error=repr(exc),complete=False,scientific_complete=(OUTPUT/'complete.json').exists()));raise


def finalize(source):
    causal_execution._verify(source['files']);study.prepare();r=training.plan()
    for j in r['jobs']:
        causal_execution._verify(read(Path(j['directory'])/'complete.json')['files'])
        causal_execution._verify(read(study.OUTPUT/'localization'/j['id']/'complete.json')['files'])
    for j in models():
        marker=read(OUTPUT/'models'/j['id']/'complete.json');causal_execution._verify(marker['files'])
        if marker['checkpoint_sha256']!=io.sha(Path(j['checkpoint'])):raise ValueError('Diagnostic checkpoint identity changed')
        causal_execution._verify(read(OUTPUT/'models'/j['id']/'prototype_completion_v2/complete.json')['files'])
        causal_execution._verify(read(OUTPUT/'models'/j['id']/'precision_oracle_completion_v2/complete.json')['files'])
    for f in read(REPORT/'figure_manifest.json'):causal_execution._verify(f['files'])
    if len(read(REPORT/'figure_manifest.json'))!=10:raise ValueError('Ten verified figures required')
    if len(list((OUTPUT/'new_model_parity').glob('*.csv')))<64:raise ValueError('Missing original scorer parity')
    for j in read(OUTPUT/'preprocessing_manifest.json')['jobs']:causal_execution._verify(read(Path(j['directory'])/'complete.json')['files'])
    for name in ['SCIENTIFIC_SPECIFICATION','PREVIOUS_RESULTS_SYNTHESIS','EXPERIMENT_2_1_RESULTS','EXPERIMENT_2_2_RESULTS','EXPERIMENT_2_5_RESULTS','LEARNING_STAGE_INTERACTIONS','INFORMATION_MATCHED_INFERENCE','COMPETING_EXPLANATIONS','THEORETICAL_SYNTHESIS','NOVEL_PREDICTIONS','RECOMMENDED_NEXT_EXPERIMENTS','COMPUTATIONAL_MANIFEST']:
        if not (REPORT/(name+'.md')).exists():raise ValueError('Missing report '+name)
    for name in ['constant_response_baselines.csv','human_reliability.csv','human_participant_agreement.csv']:
        if not (REPORT/name).exists():raise ValueError('Missing baseline/reliability report '+name)
    manifest=dict(complete=True,scope='Computational foundations implementation command, not the entire mega PRD',alternative_fits=52,matched_preprocessing_sensitivity_fits=12,
        raw_pilot=read(OUTPUT/'raw_pilot/complete.json'),source_hashes=source['files'],python=sys.version,platform=platform.platform(),
        packages={n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','torch','scikit-learn']},
        report_hashes={str(p):io.sha(p) for p in REPORT.rglob('*') if p.is_file()},paid_calls=0,new_feature_collection=0,
        limits='Known-object accessibility, not held-out-feature discovery; human numeric taxonomy unnamed; oracle validation and pilot seed limitations reported; no general law or unique causal percentages')
    io.freeze(REPORT/'reproducibility_manifest.json',manifest);io.freeze(OUTPUT/'complete.json',dict(complete=True,reproducibility_manifest_sha256=io.sha(REPORT/'reproducibility_manifest.json')))


def launch(publish=False):
    OUTPUT.mkdir(parents=True,exist_ok=True);env=os.environ.copy();env.update(PYTHONPATH=str(study.ROOT)+os.pathsep+str(study.ROOT.parent),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR='/tmp/iscci-foundations-matplotlib',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    cmd=command('foundations_finish')+['--stage','run']
    if publish:cmd+=['--publish']
    if Path('/usr/bin/caffeinate').exists():cmd=['/usr/bin/caffeinate','-i']+cmd
    with (OUTPUT/'coordinator.log').open('ab',buffering=0) as log:
        child=subprocess.Popen(cmd,cwd=study.ROOT.parent,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
    io.atomic_json(OUTPUT/'coordinator_pid.json',dict(pid=child.pid,command=cmd));time.sleep(2)
    if child.poll() is not None:raise RuntimeError('Completion coordinator stopped; inspect log')
    print(json.dumps(dict(pid=child.pid,log=str(OUTPUT/'coordinator.log'))))


def status():
    primary=read(study.OUTPUT/'alternative_training_manifest.json')['jobs'];pp=OUTPUT/'preprocessing_manifest.json';sensitivity=read(pp)['jobs'] if pp.exists() else []
    print(json.dumps(dict(primary_completed=sum((Path(j['directory'])/'complete.json').exists() for j in primary),primary_total=len(primary),preprocessing_completed=sum((Path(j['directory'])/'complete.json').exists() for j in sensitivity),preprocessing_total=12,supplementary_models_completed=len(list((OUTPUT/'models').glob('*/complete.json'))),supplementary_models_total=len(models()),stage=read(OUTPUT/'status.json') if (OUTPUT/'status.json').exists() else 'not_started',published=read(OUTPUT/'publication_complete.json') if (OUTPUT/'publication_complete.json').exists() else False)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['run','launch','preflight','status'],required=True);p.add_argument('--publish',action='store_true',help='Requires separate authorization for unattended repository publication');a=p.parse_args()
    if a.stage in ['run','launch']:globals()[a.stage](publish=a.publish)
    else:globals()[a.stage]()
