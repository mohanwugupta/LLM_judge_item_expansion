#!/usr/bin/env python3
"""Detach the already-authorized collector and summarize only completed collection."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import v6_completion_collection as collection


def pipeline_commands(env_file,workers):
    if not 1<=workers<=16:raise ValueError('workers must be1-16')
    root=Path(__file__).resolve().parent
    return ([sys.executable,str(root/'v6_completion_collection.py'),'--stage','run','--live',
             '--workers',str(workers),'--env-file',str(env_file)],
            [sys.executable,str(root/'v6_completion_results.py')])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start',action='store_true');parser.add_argument('--worker',action='store_true')
    parser.add_argument('--live',action='store_true');parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--env-file',type=Path,required=True)
    args=parser.parse_args()
    if args.start==args.worker or not args.live:parser.error('Choose --start or --worker;--live required')
    out=collection.OUTPUT;cfg=json.loads((out/'collection_config.json').read_text());collection.verify(cfg)
    commands=pipeline_commands(args.env_file.resolve(),args.workers)
    record_path=out/'background_launch.json'
    if args.start:
        if record_path.exists():
            old=json.loads(record_path.read_text())
            try:os.kill(old['pid'],0)
            except ProcessLookupError:pass
            else:raise RuntimeError('Recorded background job is still active; do not duplicate dispatch')
        log=out/'background.log'
        environment=dict(os.environ,PYTHONUNBUFFERED='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
            HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MPLCONFIGDIR='/private/tmp/iscci-compression-mpl')
        command=[sys.executable,str(Path(__file__).resolve()),'--worker','--live',
                 '--workers',str(args.workers),'--env-file',str(args.env_file.resolve())]
        with log.open('ab',buffering=0) as handle:
            process=subprocess.Popen(command,cwd=collection.core.PROJECT,env=environment,
                stdin=subprocess.DEVNULL,stdout=handle,stderr=subprocess.STDOUT,
                start_new_session=True,close_fds=True)
        record=dict(pid=process.pid,log=str(log),started_unix=time.time(),workers=args.workers,
            run_cap_usd=15,source_sha256=collection.io.sha(Path(__file__)),commands=commands,
            same_run_scope=True,no_new_budget_allowance=True,automatic_training=False)
        collection.io.atomic_json(record_path,record)
        time.sleep(2)
        if process.poll() is not None:raise RuntimeError('Detached job exited;inspect background.log')
        print(json.dumps(record));return
    state=out/'background_status.json'
    collection.io.atomic_json(state,dict(stage='collecting',worker_pid=os.getpid()))
    code=subprocess.run(commands[0],cwd=collection.core.PROJECT).returncode
    status=json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else {}
    if code!=0 or not status.get('complete'):
        collection.io.atomic_json(state,dict(stage='stopped',collector_exit=code,collection_complete=False,
            paid_restart_not_automatic=True,partial_results_preserved=True));return
    collection.io.atomic_json(state,dict(stage='offline_summary',collection_complete=True))
    summary=subprocess.run(commands[1],cwd=collection.core.PROJECT).returncode
    collection.io.atomic_json(state,dict(stage='complete' if summary==0 else 'summary_failed',
        collection_complete=True,summary_exit=summary,no_training=True))


if __name__=='__main__':main()
