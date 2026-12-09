"""Resumable fixed native training; registry reuse is mandatory, not optional."""
import argparse
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

from leuven_expansion import stage1_collection as io
from . import unified_expansion as study, unified_registry as registry


def validate_fixed_settings(cfg):
    if cfg['isc'] != dict(epochs=40, hub=64, task=16, dependent=128, learning_rate=.05, batch_size=64, semantic_tasks=33, auxiliary_tasks=3):
        raise ValueError('ISC40 native configuration changed')
    if cfg['iscci'] != dict(epochs=400, context=128, dependent=128, episodes=1024, batch_size=128,
        learning_rate=.001, task_loss_weight=.5, support_sizes=[1, 2], frozen_encoder=True, zero_padding=True):
        raise ValueError('ISC-CI400 native configuration changed')
    if cfg['seeds'] != [0, 1, 2, 3]: raise ValueError('Four paired seeds required')


def jobs(record):
    return [('semantic', e['id']) for e in record['encoders'] if not e['reuse']]+[
        ('context', e['id']) for e in record['contexts'] if not e['reuse']]


def require_registry():
    validate_fixed_settings(study.config()); output, _ = study.locations()
    record = json.loads((output/'registry.json').read_text())
    study.previous.previous.verify(json.loads((output/'training_sources.json').read_text()))
    return record


def encoder_values(record, eid):
    e = next(e for e in record['encoders'] if eid in e['aliases'])
    if e['reuse']:
        if io.sha(Path(e['checkpoint'])) != e['reuse']['checkpoint_sha256']: raise ValueError('Reused encoder changed')
    else:
        marker = Path(e['checkpoint']).parent.parent/'complete.json'
        study.previous.previous.verify(json.loads(marker.read_text())['files'])
    from summarize_isc_training import hub
    values = hub(torch.load(e['checkpoint'], map_location='cpu', weights_only=True))
    if values.shape != (len(e['object_ids']), 64) or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError('Semantic embedding shape/order/dtype failed')
    return values, e


def semantic(eid):
    from .nova_training import fit_semantic
    record = require_registry(); e = next(e for e in record['encoders'] if e['id'] == eid)
    if e['reuse']: raise ValueError('Refusing to retrain a reusable encoder')
    folder = Path(e['checkpoint']).parent.parent; marker = folder/'complete.json'
    if marker.exists(): study.previous.previous.verify(json.loads(marker.read_text())['files']); return
    dataset, _, _, _ = registry.dataset_for(e['condition'])
    if study.encoder_fingerprint(dataset) != e['target_sha256']: raise ValueError('Frozen target fingerprint changed')
    model, curve = fit_semantic(dataset, e['seed'], directory=folder)
    if not all(torch.isfinite(p).all() for p in model.parameters()) or not np.isfinite(curve.true_bce).all(): raise ValueError('Nonfinite semantic training')
    io.freeze(folder/'exposure.json', dataset.exposure())
    io.freeze(marker, dict(complete=True, signature=e['signature'], files={str(p): io.sha(p) for p in
        [Path(e['checkpoint']), folder/'epoch_040/resume.pt', folder/'epoch_040/semantic_representations.npz', folder/'learning_curves.csv', folder/'exposure.json']}))


def context(cid):
    from .capacity_exposure import fit
    from .transfer_embeddings import frozen_embedding, SETTINGS
    from iscci_validation.training import save_checkpoint, load_trained_model
    from iscci_validation.dataio import matrix_sha256
    record = require_registry(); c = next(c for c in record['contexts'] if c['id'] == cid)
    if c['reuse']: raise ValueError('Refusing to retrain a reusable context model')
    folder = Path(c['checkpoint']).parent; folder.mkdir(parents=True, exist_ok=True); marker = folder/'complete.json'
    if marker.exists(): study.previous.previous.verify(json.loads(marker.read_text())['files']); return
    matrix = pd.read_csv(c['matrix'], index_col=0).astype(np.int8)
    if matrix_sha256(matrix) != c['matrix_sha256']: raise ValueError('Context feature/object inventory changed')
    values, e = encoder_values(record, c['encoder_id']); values = values[c['encoder_indices']].copy()
    embedding = frozen_embedding(values, matrix.index.tolist(), matrix.index.tolist()); torch.set_num_threads(1)
    saved = sorted(folder.glob('epoch_*/training_state.pt'))
    model, metrics = fit(matrix, embedding, c['seed'], 128, 400, directory=folder,
        milestones=(100, 200, 300, 400), resume=saved[-1] if saved else None)
    if not np.isfinite(metrics.loss).all(): raise ValueError('Nonfinite context loss')
    save_checkpoint(Path(c['checkpoint']), model, matrix, c['condition'], c['seed'], 400, SETTINGS,
        dict(registry_signature=c['signature'], encoder_checkpoint_sha256=io.sha(Path(e['checkpoint'])),
            same_semantic_feature_source=True, minimum_positive_rows=c['minimum'], domain=c['domain'], automated_labels_not_human_validated=not e['condition'].startswith('human')))
    metrics.to_csv(folder/'training_metrics.csv', index=False); np.save(folder/'frozen_embeddings.npy', values)
    loaded, _ = load_trained_model(Path(c['checkpoint']))
    if not torch.equal(loaded.input_to_independent.weight, embedding): raise ValueError('Frozen embedding changed')
    io.freeze(marker, dict(complete=True, signature=c['signature'], files={str(p): io.sha(p) for p in
        [Path(c['checkpoint']), folder/'training_metrics.csv', folder/'frozen_embeddings.npy']}))


def profile():
    from .nova_training import fit_semantic
    from .capacity_exposure import fit
    from .transfer_embeddings import frozen_embedding
    record = require_registry(); output, report = study.locations(); path = report/'resource_forecast.json'
    if path.exists(): return json.loads(path.read_text())
    torch.set_num_threads(1)
    largest = max([e for e in record['encoders'] if not e['reuse']], key=lambda e: len(e['feature_ids'])*len(e['object_ids']))
    dataset, matrix, _, _ = registry.dataset_for(largest['condition'])
    started = time.perf_counter(); model, curve = fit_semantic(dataset, 0, epochs=1)
    semantic_seconds = time.perf_counter()-started
    if not np.isfinite(curve.true_bce).all(): raise ValueError('Profile semantic loss nonfinite')
    largest_context = max(record['contexts'], key=lambda c: len(c['object_names'])*len(c['feature_ids']))
    context_matrix = pd.read_csv(largest_context['matrix'], index_col=0).astype(np.int8)
    # Engineering timing only: no fitted profile weights are used for scientific runs.
    values = np.full((len(context_matrix), 64), .5, np.float32)
    embedding = frozen_embedding(values, context_matrix.index.tolist(), context_matrix.index.tolist())
    started = time.perf_counter(); proxy, metrics = fit(context_matrix, embedding, 0, 128, 2)
    context_seconds = (time.perf_counter()-started)/2
    if not np.isfinite(metrics.loss).all(): raise ValueError('Profile context loss nonfinite')
    serial = semantic_seconds*40*record['counts']['isc_new']+context_seconds*400*record['counts']['iscci_new']
    # Four Adam/RNG snapshots plus the final state; feature heads dominate disk use.
    bytes_estimate = sum((2*128*len(c['feature_ids'])+128*64+128*128+len(c['object_names'])*64)*4*14
        for c in record['contexts'] if not c['reuse'])
    free = shutil.disk_usage(output).free
    if free < bytes_estimate*1.25: raise ValueError('Insufficient free space for retained intermediate checkpoints')
    result = dict(counts=record['counts'], threads_per_fit=1, workers=2,
        semantic_profile=dict(condition=largest['condition'], measured_seconds_per_epoch=semantic_seconds),
        context_profile=dict(condition=largest_context['condition'], measured_seconds_per_epoch=context_seconds,
            constant_embedding_proxy=True, profile_weights_discarded=True),
        approximate_serial_hours=serial/3600, approximate_two_worker_hours=serial/7200,
        conservative_two_worker_hours=serial/3600, estimated_checkpoint_bytes=bytes_estimate,
        free_disk_bytes=free, peak_profile_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == 'darwin' else 1024),
        caveats='Largest shape extrapolation, not a runtime guarantee; includes diagnostics but actual I/O and support prevalence differ. Four seeds; no behavioral selection.')
    io.freeze(path, result); print(json.dumps(result), flush=True); return result


def preflight():
    output, _ = study.locations(); output.mkdir(parents=True, exist_ok=True)
    tests = ['test_unified_expansion.py', 'test_unified_labels.py', 'test_unified_collection.py',
        'test_unified_registry.py', 'test_unified_training.py', 'test_unified_evaluation.py', 'test_unified_controls.py', 'test_unified_reporting.py',
        'test_nova_training.py', 'test_capacity_exposure.py', 'test_nova_comparisons.py']
    command = [sys.executable, '-m', 'pytest', '-q']+[str(study.ROOT/'tests'/t) for t in tests]
    run = subprocess.run(command, capture_output=True, text=True)
    paths = [Path(__file__), Path(registry.__file__), study.ROOT/'run_unified_expansion.py']
    if (study.ROOT/'semantic_retraining/unified_evaluation.py').exists(): paths.append(study.ROOT/'semantic_retraining/unified_evaluation.py')
    paths.append(study.ROOT/'semantic_retraining/unified_controls.py')
    paths.append(study.ROOT/'semantic_retraining/unified_reporting.py')
    sources = {str(p): io.sha(p) for p in paths}
    result = dict(passed=run.returncode == 0, command=command, returncode=run.returncode, stdout=run.stdout, stderr=run.stderr, sources=sources)
    io.atomic_json(output/'engineering_preflight.json', result)
    if not result['passed']: raise ValueError('Unified training preflight failed')
    return result


def run(workers=2):
    from run_v6_training import job_batch, run_job
    output, _ = study.locations()
    gate = json.loads((output/'engineering_preflight.json').read_text())
    if not gate['passed']: raise ValueError('Preflight failed')
    study.previous.previous.verify(gate['sources'])
    with io.lock(output/'pipeline_lock'):
        while not (output/'collection/complete.json').exists():
            io.atomic_json(output/'pipeline_status.json', dict(stage='waiting_for_complete_labels', training_started=False))
            time.sleep(30)
        record = registry.prepare()
        from .unified_evaluation import prepare as freeze_evaluation
        freeze_evaluation(record)
        run_job([sys.executable, str(study.ROOT/'run_unified_expansion.py'), '--stage', 'profile'], output)
        def command(stage, ident): return [sys.executable, str(study.ROOT/'run_unified_expansion.py'), '--stage', stage, '--id', ident]
        queued = jobs(record)
        for stage in ['semantic', 'context']:
            selected = [(s, ident) for s, ident in queued if s == stage]
            # Native initialization/RNG belongs to each subprocess, not shared threads.
            io.atomic_json(output/'pipeline_status.json', dict(stage=stage, fits_queued=len(selected), counts=record['counts']))
            job_batch([command(s, ident) for s, ident in selected], workers, output, 'unified_'+stage)
        for e in record['encoders']:
            encoder_values(record, e['id'])
        for c in record['contexts']:
            if c['reuse']:
                if io.sha(Path(c['checkpoint'])) != c['reuse']['checkpoint_sha256']: raise ValueError('Reused context checkpoint changed')
            else: study.previous.previous.verify(json.loads((Path(c['checkpoint']).parent/'complete.json').read_text())['files'])
        io.freeze(output/'training_complete.json', dict(complete=True, counts=record['counts'], registry_sha256=io.sha(output/'registry.json')))
        job_batch([command('controls', e['id']) for e in record['encoders']], workers, output, 'original_control_adaptations')
        run_job([sys.executable, str(study.ROOT/'run_unified_expansion.py'), '--stage', 'evaluate', '--workers', str(workers)], output)
        io.atomic_json(output/'pipeline_status.json', dict(stage='complete', training_complete=True, evaluation_complete=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['preflight', 'registry', 'profile', 'semantic', 'context', 'controls', 'run', 'evaluate'], default='preflight')
    parser.add_argument('--id'); parser.add_argument('--workers', type=int, choices=[1, 2], default=2)
    args = parser.parse_args()
    if args.stage == 'preflight': print(json.dumps(preflight()))
    elif args.stage == 'registry': registry.prepare()
    elif args.stage == 'profile': profile()
    elif args.stage == 'semantic': semantic(args.id)
    elif args.stage == 'context': context(args.id)
    elif args.stage == 'controls':
        from .unified_controls import run_one
        run_one(args.id)
    elif args.stage == 'run': run(args.workers)
    else:
        from .unified_evaluation import run as evaluate
        evaluate(args.workers)
        from .unified_reporting import run as report
        report()


if __name__ == '__main__': main()
