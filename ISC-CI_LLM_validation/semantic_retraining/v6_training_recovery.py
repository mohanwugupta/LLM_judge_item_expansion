"""Resume V6 evaluation on CPU without editing frozen sources or retraining."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import torch

from . import v6_training as study


@contextmanager
def cpu_stimulus_device(data):
    # Original factories choose hardware independently of the CPU control model.
    with patch.object(data, 'set_torch_device', lambda: torch.device('cpu')):
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--background', action='store_true')
    parser.add_argument('--stage', choices=['controls', 'resume'], default='resume')
    parser.add_argument('--publish-when-complete', action='store_true')
    args = parser.parse_args()
    study.prepare()
    output, _ = study.locations()
    env = dict(os.environ, PYTHONUNBUFFERED='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               PYTHONPATH=os.pathsep.join([str(study.ROOT), str(study.PROJECT)]),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               MPLCONFIGDIR='/private/tmp/iscci-v6-training-mpl')
    if args.background:
        for filename in ['controller_launch.json', 'evaluation_recovery_launch.json']:
            path = output / filename
            if path.exists():
                try:
                    os.kill(json.loads(path.read_text())['pid'], 0)
                except ProcessLookupError:
                    pass
                else:
                    raise ValueError('Existing controller active; do not duplicate evaluation')
        cmd = [sys.executable, '-m', __spec__.name, '--stage', 'resume']
        if args.publish_when_complete:
            cmd.append('--publish-when-complete')
        with (output / 'evaluation_recovery.log').open('ab', buffering=0) as handle:
            child = subprocess.Popen(cmd, cwd=study.PROJECT, env=env, stdin=subprocess.DEVNULL,
                                     stdout=handle, stderr=subprocess.STDOUT,
                                     start_new_session=True, close_fds=True)
        study.io.atomic_json(output / 'evaluation_recovery_launch.json', dict(
            pid=child.pid, started=time.time(), publish_authorized=args.publish_when_complete,
            no_retraining=True, no_paid_calls=True))
        time.sleep(2)
        if child.poll() is not None:
            raise RuntimeError('Recovery exited; inspect evaluation_recovery.log')
        print(json.dumps(dict(pid=child.pid, no_retraining=True)), flush=True)
        return
    if args.stage == 'controls':
        from . import v6_training_evaluation as evaluation
        study.native.original_models()
        with cpu_stimulus_device(sys.modules['data']):
            evaluation.controls()
        return
    marker = output / 'evaluation_recovery_status.json'
    try:
        with study.io.lock(output / 'pipeline_lock'):
            for condition in study.config()['conditions']:
                for seed in study.config()['seeds']:
                    for directory in [output / 'stage1' / condition / f'seed_{seed}', *[
                            output / 'stage2' / f'{condition}_min{m}' / f'seed_{seed}' for m in [4, 1]]]:
                        study.verify(json.loads((directory / 'complete.json').read_text())['files'])
            study.io.atomic_json(output / 'evaluation_recovery_provenance.json', dict(
                reason='Original stimulus auto-device selected MPS for an explicitly CPU model',
                intervention='Scoped CPU device selection for original control stimulus factories only',
                no_training_changes=True, frozen_sources_verified=True,
                runner_sha256=study.io.sha(Path(__file__)),
                checkpoint_hashes={str(p): study.io.sha(p) for pattern in
                                   ['stage1/*/seed_*/model.pt', 'stage2/*/seed_*/checkpoint.pt']
                                   for p in output.glob(pattern)}))
            stages = [
                ('controls', [sys.executable, '-m', __spec__.name, '--stage', 'controls']),
                ('human_evaluation', [sys.executable, str(study.ROOT / 'run_v6_training.py'),
                                      '--stage', 'evaluate-stage2', '--workers', '2']),
                ('report', [sys.executable, str(study.ROOT / 'run_v6_training.py'), '--stage', 'report']),
                ('consolidated_interpretation', [sys.executable, '-m',
                                                'semantic_retraining.v6_training_report'])]
            if args.publish_when_complete:
                stages.append(('publication', [sys.executable, '-m',
                                                'semantic_retraining.v6_training_publication']))
            for label, command in stages:
                study.io.atomic_json(marker, dict(stage=label, complete=False, no_retraining=True))
                subprocess.run(command, cwd=study.PROJECT, env=env, check=True)
            study.io.atomic_json(marker, dict(stage='complete', complete=True,
                published=args.publish_when_complete, no_retraining=True))
    except BaseException as error:
        study.io.atomic_json(marker, dict(stage='stopped', complete=False,
            error=type(error).__name__ + ': ' + str(error), preserve_results=True))
        raise


if __name__ == '__main__':
    main()
