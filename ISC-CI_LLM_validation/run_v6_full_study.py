#!/usr/bin/env python3
"""Durable controller: frozen training,evaluation,numerical synthesis,and publication."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from semantic_retraining import v6_training as study


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--background',action='store_true');parser.add_argument('--worker',action='store_true')
    parser.add_argument('--workers',type=int,default=2);parser.add_argument('--publish-when-complete',action='store_true')
    args=parser.parse_args()
    if args.background==args.worker or not 1<=args.workers<=4:parser.error('Choose background or worker;workers1-4')
    study.prepare();output,report=study.locations()
    if not json.loads((output/'gates/preflight.json').read_text())['passed']:raise ValueError('Preflight required before background training')
    environment=dict(os.environ,PYTHONUNBUFFERED='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MPLCONFIGDIR='/private/tmp/iscci-v6-training-mpl',
        PYTHONPATH=os.pathsep.join([str(ROOT),str(ROOT.parent),os.environ.get('PYTHONPATH','')]))
    if args.background:
        launch=output/'controller_launch.json'
        if launch.exists():
            try:os.kill(json.loads(launch.read_text())['pid'],0)
            except ProcessLookupError:pass
            else:raise ValueError('Controller already active; do not duplicate jobs')
        command=[sys.executable,str(Path(__file__).resolve()),'--worker','--workers',str(args.workers)]
        if args.publish_when_complete:command+=['--publish-when-complete']
        with (output/'controller.log').open('ab',buffering=0) as handle:
            child=subprocess.Popen(command,cwd=ROOT.parent,env=environment,stdin=subprocess.DEVNULL,
                stdout=handle,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
        study.io.atomic_json(launch,dict(pid=child.pid,started=time.time(),parallel_training_jobs=args.workers,
            no_paid_calls=True,publish_requested=args.publish_when_complete,controller_sha256=study.io.sha(Path(__file__))))
        time.sleep(2)
        if child.poll() is not None:raise ValueError('Controller exited;inspect controller.log')
        print(json.dumps(dict(pid=child.pid,output=str(output),no_paid_calls=True)));return
    marker=output/'controller_status.json'
    try:
        stages=[('training_and_original_evaluation',[sys.executable,str(ROOT/'run_v6_training.py'),'--stage','all','--workers',str(args.workers)]),
                ('consolidated_interpretation',[sys.executable,'-m','semantic_retraining.v6_training_report'])]
        if args.publish_when_complete:stages.append(('publication',[sys.executable,'-m','semantic_retraining.v6_training_publication']))
        for label,command in stages:
            study.io.atomic_json(marker,dict(stage=label,complete=False,no_paid_calls=True))
            subprocess.run(command,cwd=ROOT.parent,env=environment,check=True)
        study.io.atomic_json(marker,dict(stage='complete',complete=True,published=args.publish_when_complete,no_paid_calls=True))
    except BaseException as error:
        study.io.atomic_json(marker,dict(stage='stopped',complete=False,error=type(error).__name__+': '+str(error),
            preserve_results=True,no_automatic_scientific_setting_changes=True));raise


if __name__=='__main__':main()
