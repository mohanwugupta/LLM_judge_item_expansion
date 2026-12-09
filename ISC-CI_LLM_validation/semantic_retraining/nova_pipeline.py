"""Resumable primary matched-domain training; no paid calls or ablation sweep."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

from . import nova_matched as study


def primary_jobs(conditions, seeds):
    seeds = list(seeds)
    return dict(stage1=[('stage1', c, s, None) for c in conditions for s in seeds],
        stage2=[('stage2', c, s, minimum) for c in conditions for minimum in [4, 1] for s in seeds])


def training_phases(conditions):
    zero = primary_jobs(conditions, [0]); remaining = primary_jobs(conditions, [1, 2, 3])
    return [('seed0_stage1', zero['stage1']), ('seed0_stage2', zero['stage2']),
        ('smoke_gate', [('smoke', None, None, None)]),
        ('remaining_stage1', remaining['stage1']), ('remaining_stage2', remaining['stage2'])]


def command(job):
    stage, condition, seed, minimum = job
    result = [sys.executable, str(study.ROOT/'run_nova_matched.py'), '--stage', stage]
    for key, value in [('condition', condition), ('seed', seed), ('minimum', minimum)]:
        if value is not None: result += ['--'+key, str(value)]
    return result


def profile(stage):
    from . import nova_training as training
    labels = training.freeze_training(); output, _ = study.locations()
    path = output/'profiles'/f'{stage}.json'
    if path.exists(): return json.loads(path.read_text())
    torch.set_num_threads(1)
    started = time.perf_counter()
    if stage == 'stage1':
        paths = list((output/'stage1_matrices').glob('*.csv'))
        source = max(paths, key=lambda p: len(pd.read_csv(p, index_col=0, nrows=0).columns))
        condition = source.stem; matrix = pd.read_csv(source, index_col=0).astype(np.int8)
        assignments = dict(zip(labels[condition].feature_id, map(int, labels[condition].task_id)))
        data = study.matched_dataset(matrix, assignments, pd.read_csv(output/'objects.csv'))
        started = time.perf_counter(); model, curve = training.fit_semantic(data, 0, epochs=1)
        seconds = time.perf_counter()-started; epochs = 40; fits = 20
        if not np.isfinite(curve.true_bce).all(): raise ValueError('Nonfinite profile loss')
    elif stage == 'stage2':
        from .capacity_exposure import fit
        from .transfer_embeddings import frozen_embedding
        source = max((output/'contexts').glob('*.csv'), key=lambda p: len(pd.read_csv(p, index_col=0, nrows=0).columns))
        condition = source.stem.rsplit('_min', 1)[0]
        matrix = pd.read_csv(source, index_col=0).astype(np.int8)
        projection = pd.read_csv(output/'projection.csv')
        with np.load(output/'stage1'/condition/'seed_0/epoch_040/semantic_representations.npz') as snapshot:
            hub = snapshot['hub'][projection.matched_index.to_numpy(int)].copy()
        embedding = frozen_embedding(hub, list(matrix.index), list(matrix.index))
        started = time.perf_counter(); model, curve = fit(matrix, embedding, 0, 128, 2)
        seconds = (time.perf_counter()-started)/2; epochs = 400; fits = 40
        if not np.isfinite(curve.loss).all(): raise ValueError('Nonfinite profile loss')
    else: raise ValueError('Unknown profile stage')
    record = dict(stage=stage, representative_source=source.stem, objects=len(matrix), features=matrix.shape[1],
        measured_seconds_per_epoch=seconds, projected_one_fit_seconds=seconds*epochs,
        projected_total_serial_seconds=seconds*epochs*fits,
        projection_note='Largest output head by inventory size; startup, I/O and source-specific variation may change runtime',
        peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == 'darwin' else 1024),
        threads=1, profile_weights_discarded=True, no_paid_calls=True)
    study.previous.io.freeze(path, record)
    print(json.dumps(record), flush=True)
    return record


def run(workers):
    if (study.locations()[0]/'primary_scope_superseded.json').exists():
        raise ValueError('All-source retraining was cancelled by the user; use run_nova_only.py')
    from .nova_training import freeze_training
    from .nova_setup import validate_smoke
    from run_v6_training import job_batch, run_job
    freeze_training(); output, report = study.locations()
    if workers not in [1, 2]: raise ValueError('Use one or two concurrent primary fits')
    with study.previous.io.lock(output/'pipeline_lock'):
        run_job(command(('profile-stage1', None, None, None)), output)
        for name, jobs in training_phases(study.config()['conditions']):
            if name == 'seed0_stage2': run_job(command(('profile-stage2', None, None, None)), output)
            job_batch([command(job) for job in jobs], workers, output, name)
        validate_smoke(output/'smoke_gate.json')
        markers = list((output/'stage1').glob('*/seed_*/complete.json'))+list((output/'stage2').glob('*/seed_*/complete.json'))
        if len(markers) != 60: raise ValueError('Expected20 semantic and40 context fits')
        for marker in markers: study.previous.verify(json.loads(marker.read_text())['files'])
        study.previous.io.freeze(output/'primary_training_complete.json', dict(complete=True,
            stage1_models=20, stage2_models=40, evaluation_complete=False,
            evaluation_status='Training complete; matched human and representational evaluation remains pending',
            files={str(p): study.previous.io.sha(p) for p in markers}, no_paid_calls=True))
        study.previous.io.atomic_json(output/'status.json', dict(stage='primary_training_complete', complete=True,
            stage1_models=20, stage2_models=40, report=str(report), evaluation_complete=False))


def background(workers):
    if (study.locations()[0]/'primary_scope_superseded.json').exists():
        raise ValueError('All-source retraining was cancelled by the user; use run_nova_only.py')
    from .nova_training import freeze_training
    freeze_training(); output, _ = study.locations()
    path = output/'training_launch.json'
    with study.previous.io.lock(output/'launch_lock'):
        if path.exists():
            try: os.kill(json.loads(path.read_text())['pid'], 0)
            except ProcessLookupError: pass
            else: raise ValueError('Recorded training coordinator is active')
        env = dict(os.environ, PYTHONUNBUFFERED='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
            HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', MPLCONFIGDIR='/private/tmp/iscci-nova-mpl')
        cmd = command(('train', None, None, None))+['--workers', str(workers)]
        with (output/'training.log').open('ab', buffering=0) as handle:
            child = subprocess.Popen(cmd, cwd=study.previous.PROJECT, env=env, stdin=subprocess.DEVNULL,
                stdout=handle, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        study.previous.io.atomic_json(path, dict(pid=child.pid, started=time.time(), workers=workers,
            no_paid_calls=True, planned_stage1=20, planned_stage2=40))
        time.sleep(2)
        if child.poll() is not None: raise RuntimeError('Coordinator exited; inspect training.log')
    print(json.dumps(dict(pid=child.pid, workers=workers, output=str(output))), flush=True)
