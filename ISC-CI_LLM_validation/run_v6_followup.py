#!/usr/bin/env python3
"""Offline V6 follow-up: diagnostics first, bounded native fits, no paid calls."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from semantic_retraining import v6_followup as study


def environment():
    return dict(os.environ, PYTHONUNBUFFERED='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
        PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT.parent)]),
        MPLCONFIGDIR='/private/tmp/iscci-v6-followup-mpl', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')


def command(stage, **options):
    cmd = [sys.executable, str(Path(__file__).resolve()), '--stage', stage]
    for key, value in options.items(): cmd += ['--' + key.replace('_', '-'), str(value)]
    return cmd


def run_job(cmd):
    key = '_'.join(cmd[cmd.index('--stage')+1:]).replace('/', '_')
    directory = study.OUTPUT / 'logs'; directory.mkdir(parents=True, exist_ok=True)
    with (directory / (key + '.log')).open('ab', buffering=0) as handle:
        result = subprocess.run(cmd, cwd=ROOT.parent, env=environment(), stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode: raise RuntimeError('Follow-up stage failed; inspect ' + str(directory / (key + '.log')))


def batch(commands, label):
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(run_job, cmd): cmd for cmd in commands}
        for completed, future in enumerate(as_completed(futures), 1):
            future.result()
            study.prior.io.atomic_json(study.OUTPUT / 'status.json', dict(stage=label, complete=False,
                completed_jobs=completed, expected_jobs=len(commands), last_command=futures[future]))


def all_stages(publish=False):
    from semantic_retraining.v6_followup_models import training_jobs
    with study.prior.io.lock(study.OUTPUT / 'pipeline_lock'):
        for stage in ['diagnostics', 'pilot-plan', 'prepare']:
            study.prior.io.atomic_json(study.OUTPUT / 'status.json', dict(stage=stage, complete=False))
            run_job(command(stage))
        jobs = training_jobs()
        batch([command('stage1', condition=j['encoder']) for j in jobs if j['encoder'] == j['context']], 'stage1')
        batch([command('stage2', job=i) for i in range(len(jobs))], 'stage2')
        for stage in ['semantic-evaluation', 'structure', 'classifier', 'evaluation', 'report']:
            study.prior.io.atomic_json(study.OUTPUT / 'status.json', dict(stage=stage, complete=False))
            run_job(command(stage))
        if publish:
            from semantic_retraining.v6_followup_publication import publish as publish_results
            study.prior.io.atomic_json(study.OUTPUT / 'status.json', dict(stage='publication', complete=False))
            publish_results()
        study.prior.io.atomic_json(study.OUTPUT / 'status.json', dict(stage='complete', complete=True,
            no_paid_calls=True, new_stage1=6, new_stage2=30, publication='complete' if publish else 'pending'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--background', action='store_true')
    parser.add_argument('--publish-when-complete', action='store_true')
    parser.add_argument('--stage', default='all', choices=['all', 'diagnostics', 'pilot-plan', 'prepare', 'stage1', 'stage2', 'classifier', 'structure', 'semantic-evaluation', 'evaluation', 'report', 'preflight'])
    parser.add_argument('--condition'); parser.add_argument('--job', type=int)
    args = parser.parse_args()
    study.OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.background:
        for launch in ['launch.json']:
            path = study.OUTPUT / launch
            if path.exists():
                try: os.kill(json.loads(path.read_text())['pid'], 0)
                except ProcessLookupError: pass
                else: raise ValueError('Follow-up already running')
        gate = json.loads((study.OUTPUT / 'preflight.json').read_text())
        if not gate['passed']: raise ValueError('Preflight tests required')
        with (study.OUTPUT / 'run.log').open('ab', buffering=0) as handle:
            cmd = command('all') + (['--publish-when-complete'] if args.publish_when_complete else [])
            child = subprocess.Popen(cmd, cwd=ROOT.parent, env=environment(), stdin=subprocess.DEVNULL,
                stdout=handle, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        study.prior.io.atomic_json(study.OUTPUT / 'launch.json', dict(pid=child.pid, started=time.time(), no_paid_calls=True))
        time.sleep(2)
        if child.poll() is not None: raise RuntimeError('Controller exited; inspect run.log')
        print(json.dumps(dict(pid=child.pid, no_paid_calls=True)), flush=True)
    elif args.stage == 'preflight':
        tests = list((ROOT / 'tests').glob('test_v6_followup*.py')) + [ROOT / 'tests' / n for n in
            ['test_v6_training_parity.py', 'test_v6_training_recovery.py', 'test_v6_collection.py', 'test_v6_feasibility.py']]
        result = subprocess.run([sys.executable, '-m', 'pytest', '-q', *map(str, tests)], capture_output=True, text=True, env=environment())
        study.prior.io.atomic_json(study.OUTPUT / 'preflight.json', dict(passed=result.returncode == 0,
            returncode=result.returncode, stdout=result.stdout, stderr=result.stderr, no_paid_calls=True))
        print(result.stdout)
        if result.returncode: raise ValueError('Preflight failed')
    elif args.stage == 'all': all_stages(args.publish_when_complete)
    elif args.stage == 'diagnostics':
        from semantic_retraining.v6_followup_diagnostics import thematic, nova
        thematic(); nova()
    elif args.stage == 'pilot-plan':
        from semantic_retraining.v6_followup_pilot_plan import prepare_plan
        prepare_plan()
    elif args.stage == 'classifier':
        from semantic_retraining.v6_followup_instruction import run
        run()
    elif args.stage == 'structure':
        from semantic_retraining.v6_followup_structure import summarize_structure
        summarize_structure()
    elif args.stage in ['prepare', 'stage1', 'stage2']:
        from semantic_retraining import v6_followup_models as models
        if args.stage == 'prepare': models.prepare()
        elif args.stage == 'stage1': models.stage1(args.condition)
        else: models.stage2(models.training_jobs()[args.job])
    else:
        from semantic_retraining import v6_followup_evaluation as evaluation
        {'semantic-evaluation': evaluation.semantic_pilots, 'evaluation': evaluation.evaluate, 'report': evaluation.report}[args.stage]()


if __name__ == '__main__':
    try: main()
    except BaseException as error:
        study.prior.io.atomic_json(study.OUTPUT / 'status.json', dict(stage='stopped', complete=False,
            error=type(error).__name__ + ': ' + str(error), preserve_results=True, no_paid_calls=True))
        raise
