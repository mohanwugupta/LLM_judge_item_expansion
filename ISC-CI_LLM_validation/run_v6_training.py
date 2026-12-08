#!/usr/bin/env python3
"""Frozen V6 ISC40 -> ISC-CI400 experiment, with resumable job orchestration."""
import argparse
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from semantic_retraining import v6_training as experiment


def command(stage,condition=None,seed=None,minimum=None):
    result=[sys.executable,str(Path(__file__).resolve()),'--stage',stage]
    for key,value in [('condition',condition),('seed',seed),('minimum',minimum)]:
        if value is not None:result+=['--'+key,str(value)]
    return result


def run_job(cmd,output):
    key='_'.join(cmd[cmd.index('--stage')+1:]).replace('/','_')
    logs=output/'logs';logs.mkdir(exist_ok=True)
    with (logs/(key+'.log')).open('ab',buffering=0) as handle:
        result=subprocess.run(cmd,cwd=ROOT.parent,stdout=handle,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError('Job failed; inspect '+str(logs/(key+'.log')))
    return key


def job_batch(commands,workers,output,stage):
    pending=iter(commands);completed=0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active={}
        while True:
            while len(active)<workers:
                cmd=next(pending,None)
                if cmd is None:break
                active[pool.submit(run_job,cmd,output)]=cmd
            if not active:break
            done,_=wait(active,return_when=FIRST_COMPLETED)
            for future in done:
                cmd=active.pop(future);future.result();completed+=1
                record=dict(stage=stage,complete=False,completed_jobs=completed,expected_jobs=len(commands),last_command=cmd)
                experiment.io.atomic_json(output/'status.json',record);print(json.dumps(record),flush=True)


def all_stages(workers):
    from semantic_retraining import v6_training_evaluation as evaluation
    experiment.prepare();output,report=experiment.locations()
    if not json.loads((output/'gates/preflight.json').read_text()).get('passed'):raise ValueError('Offline preflight required')
    cfg=experiment.config()
    with experiment.io.lock(output/'pipeline_lock'):
        run_job(command('profile-stage1'),output)
        job_batch([command('stage1',c,s) for c in cfg['conditions'] for s in cfg['seeds']],workers,output,'stage1')
        run_job(command('evaluate-stage1'),output)
        run_job(command('profile-stage2'),output)
        job_batch([command('stage2',c,s,m) for c in cfg['conditions'] for m in cfg['stage2_minimum_prevalence'] for s in cfg['seeds']],workers,output,'stage2')
        run_job(command('controls'),output)
        run_job(command('evaluate-stage2'),output)
        evaluation.final_report()
        experiment.io.atomic_json(output/'status.json',dict(stage='complete',complete=True,stage1_models=12,stage2_models=24,report=str(report),publication='pending'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=['prepare','preflight','stage1','stage2','profile-stage1','profile-stage2','evaluate-stage1','controls','evaluate-stage2','report','all','background'])
    parser.add_argument('--condition');parser.add_argument('--seed',type=int);parser.add_argument('--minimum',type=int)
    parser.add_argument('--workers',type=int,default=2);args=parser.parse_args()
    if not 1<=args.workers<=4:parser.error('workers must be1-4')
    from semantic_retraining import v6_training_evaluation as evaluation
    if args.stage=='prepare':experiment.prepare()
    elif args.stage=='preflight':
        output,_=experiment.locations();output.mkdir(parents=True,exist_ok=True)
        tests=[ROOT/'tests'/n for n in ['test_v6_training_data.py','test_v6_training_parity.py','test_v6_training_evaluation.py','test_v6_training_report.py','test_v6_training_publication.py','test_rare_feature_sensitivity.py','test_capacity_exposure.py']]
        result=subprocess.run([sys.executable,'-m','pytest','-q',*map(str,tests)],capture_output=True,text=True)
        record=dict(passed=result.returncode==0,stdout=result.stdout,stderr=result.stderr,returncode=result.returncode,no_paid_calls=True)
        experiment.io.atomic_json(output/'gates/preflight.json',record);print(json.dumps(record))
        if not record['passed']:raise ValueError('Preflight failed')
    elif args.stage=='stage1':experiment.stage1(args.condition,args.seed)
    elif args.stage=='stage2':experiment.stage2(args.condition,args.minimum,args.seed)
    elif args.stage=='profile-stage1':evaluation.profile_stage1()
    elif args.stage=='profile-stage2':evaluation.profile_stage2()
    elif args.stage=='evaluate-stage1':evaluation.evaluate_stage1()
    elif args.stage=='controls':evaluation.controls()
    elif args.stage=='evaluate-stage2':evaluation.evaluate_stage2(args.workers)
    elif args.stage=='report':evaluation.final_report()
    elif args.stage=='all':all_stages(args.workers)
    else:
        experiment.prepare();output,_=experiment.locations();record=output/'background_launch.json'
        if record.exists():
            try:os.kill(json.loads(record.read_text())['pid'],0)
            except ProcessLookupError:pass
            else:raise ValueError('Recorded background job is active; avoid duplicate work')
        env=dict(os.environ,PYTHONUNBUFFERED='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
            HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MPLCONFIGDIR='/private/tmp/iscci-v6-training-mpl')
        with (output/'background.log').open('ab',buffering=0) as handle:
            child=subprocess.Popen(command('all')+['--workers',str(args.workers)],cwd=ROOT.parent,env=env,
                stdin=subprocess.DEVNULL,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
        experiment.io.atomic_json(record,dict(pid=child.pid,workers=args.workers,started=time.time(),no_paid_calls=True))
        time.sleep(2)
        if child.poll() is not None:raise ValueError('Background job exited; inspect background.log')
        print(json.dumps(dict(pid=child.pid,output=str(output),no_paid_calls=True)))


if __name__=='__main__':
    try:main()
    except BaseException as error:
        out,_=experiment.locations();experiment.io.atomic_json(out/'last_error.json',dict(type=type(error).__name__,message=str(error)))
        raise
