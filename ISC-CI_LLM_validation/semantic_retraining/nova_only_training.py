"""User-revised NOVA-only execution, preserving the superseded matched sweep."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

from . import nova_matched as study
from . import nova_training as native

OUTPUT = study.ROOT/'artifacts/nova_only_20261208_v2'
REPORT = study.ROOT/'reports/nova_only_20261208_v2'


def phases():
    return [('seed0_stage1', [('stage1', 0, None)]),
        ('seed0_stage2', [('stage2', 0, minimum) for minimum in [4, 1]]),
        ('nova_smoke_gate', [('gate', None, None)]),
        ('remaining_stage1', [('stage1', seed, None) for seed in [1, 2, 3]]),
        ('remaining_stage2', [('stage2', seed, minimum) for seed in [1, 2, 3] for minimum in [4, 1]])]


def validate_gate(path):
    record = json.loads(Path(path).read_text()) if Path(path).exists() else {}
    if (not record.get('passed') or record.get('condition') != 'nova'
            or record.get('semantic_models') != 1 or record.get('context_models') != 2 or not record.get('files')):
        raise ValueError('Passed NOVA-only seed0 engineering gate required')
    study.previous.verify(record['files'])


def initialize():
    from .nova_setup import validate_preflight, engineering_sources
    inputs, _ = study.locations(); study.prepare()
    validate_preflight(inputs/'gates/preflight.json', engineering_sources())
    labels = native.require_labels()['nova']
    study.previous.verify(json.loads((inputs/'training_sources.json').read_text()))
    OUTPUT.mkdir(parents=True, exist_ok=True); REPORT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT/'sources.json').exists():
        study.previous.verify(json.loads((OUTPUT/'sources.json').read_text()))
        return inputs, labels
    paths = [Path(__file__), study.ROOT/'run_nova_only.py', inputs/'training_sources.json',
        inputs/'source_hashes.json', inputs/'labels/final/nova.csv', inputs/'labels/final/manifest.json']
    study.previous.io.freeze(OUTPUT/'sources.json', {str(p): study.previous.io.sha(p) for p in paths})
    study.previous.io.freeze(OUTPUT/'protocol.json', dict(condition='nova', stage1_models=4, stage2_models=8,
        seeds=[0, 1, 2, 3], semantic_objects=277, context_objects=228, stage1_epochs=40, stage2_epochs=400,
        minimum_positive_objects=[4, 1], frozen_semantic_embedding=True, original_zero_padding=True,
        input_directory=str(inputs), scientific_training_settings_unchanged=True,
        authorization='User explicitly replaced all-source retraining with NOVA-only; reuse historical trained conditions',
        comparisons='Existing350/293-domain historical models are references, not identically trained277/228-domain controls. Use frozen common evaluation items and disclose domain confound.',
        historical_conditions_queued=False, no_paid_calls=True, no_ablation_or_exposure_extension=True))
    return inputs, labels


def stage1(seed):
    inputs, labels = initialize()
    if seed: validate_gate(OUTPUT/'nova_seed0_gate.json')
    folder = OUTPUT/'stage1/nova'/f'seed_{seed}'; marker = folder/'complete.json'
    if marker.exists(): study.previous.verify(json.loads(marker.read_text())['files']); return
    matrix = pd.read_csv(inputs/'stage1_matrices/nova.csv', index_col=0).astype(np.int8)
    dataset = study.matched_dataset(matrix, dict(zip(labels.feature_id, map(int, labels.task_id))), pd.read_csv(inputs/'objects.csv'))
    previous = inputs/'stage1/nova'/f'seed_{seed}'
    if not folder.exists() and previous.exists():
        for snapshot in sorted(previous.glob('epoch_*')):
            manifest = snapshot/'manifest.json'
            if not manifest.exists(): continue
            study.previous.verify(json.loads(manifest.read_text())['files'])
            target = folder/snapshot.name
            shutil.copytree(snapshot, target)
            study.previous.io.freeze(target/'reuse_source.json', dict(source=str(snapshot), prefix_reused_without_weight_changes=True))
    model, curves = native.fit_semantic(dataset, seed, directory=folder)
    if not all(torch.isfinite(p).all() for p in model.parameters()) or not np.isfinite(curves.true_bce).all():
        raise ValueError('Nonfinite NOVA semantic training')
    study.previous.io.freeze(folder/'exposure.json', dataset.exposure())
    study.previous.io.freeze(marker, dict(complete=True, condition='nova', seed=seed,
        files={str(p): study.previous.io.sha(p) for p in folder.rglob('*') if p.is_file() and p != marker}))


def stage2(seed, minimum):
    from .transfer_embeddings import frozen_embedding, SETTINGS
    from .capacity_exposure import fit
    from iscci_validation.training import save_checkpoint, load_trained_model
    inputs, _ = initialize()
    if seed: validate_gate(OUTPUT/'nova_seed0_gate.json')
    source = OUTPUT/'stage1/nova'/f'seed_{seed}'
    study.previous.verify(json.loads((source/'complete.json').read_text())['files'])
    folder = OUTPUT/'stage2'/f'nova_min{minimum}'/f'seed_{seed}'; marker = folder/'complete.json'
    if marker.exists(): study.previous.verify(json.loads(marker.read_text())['files']); return
    matrix = pd.read_csv(inputs/'contexts'/f'nova_min{minimum}.csv', index_col=0).astype(np.int8)
    projection = pd.read_csv(inputs/'projection.csv'); objects = pd.read_csv(inputs/'objects.csv')
    with np.load(source/'epoch_040/semantic_representations.npz') as snapshot:
        if snapshot['object_ids'].tolist() != objects.object_id.tolist(): raise ValueError('Semantic identity changed')
        values = snapshot['hub'][projection.matched_index.to_numpy(int)].copy()
    embedding = frozen_embedding(values, list(matrix.index), list(matrix.index)); torch.set_num_threads(1)
    folder.mkdir(parents=True, exist_ok=True); saved = sorted(folder.glob('epoch_*/training_state.pt'))
    model, metrics = fit(matrix, embedding, seed, 128, 400, directory=folder,
        milestones=tuple(range(25, 401, 25)), resume=saved[-1] if saved else None)
    save_checkpoint(folder/'checkpoint.pt', model, matrix, f'nova_min{minimum}', seed, 400, SETTINGS,
        dict(semantic_source='nova', context_source='nova', minimum_positive_objects=minimum,
            source_checkpoint_sha256=study.previous.io.sha(source/'epoch_040/model.pt'),
            execution_protocol_sha256=study.previous.io.sha(OUTPUT/'protocol.json')))
    metrics.to_csv(folder/'training_metrics.csv', index=False); np.save(folder/'frozen_embeddings.npy', values)
    loaded, _ = load_trained_model(folder/'checkpoint.pt')
    if not torch.equal(loaded.input_to_independent.weight, embedding) or not np.isfinite(metrics.loss).all():
        raise ValueError('Frozen-embedding or finite-loss check failed')
    study.previous.io.freeze(marker, dict(complete=True, condition='nova', seed=seed, minimum=minimum,
        files={str(folder/name): study.previous.io.sha(folder/name) for name in ['checkpoint.pt', 'training_metrics.csv', 'frozen_embeddings.npy']}))


def gate():
    from iscci_validation.training import load_trained_model
    from iscci_validation.behavior_fidelity import item_fidelity
    inputs, _ = initialize(); marker = OUTPUT/'nova_seed0_gate.json'
    if marker.exists(): validate_gate(marker); return
    tasks = {p.stem.removesuffix('_trials'): pd.read_csv(p) for p in (inputs/'evaluation').glob('*_trials.csv')}
    names = pd.read_csv(inputs/'projection.csv').current_object.tolist(); checks = []; files = []
    semantic = OUTPUT/'stage1/nova/seed_0/complete.json'
    study.previous.verify(json.loads(semantic.read_text())['files']); files.append(semantic)
    for minimum in [4, 1]:
        folder = OUTPUT/'stage2'/f'nova_min{minimum}'/'seed_0'
        study.previous.verify(json.loads((folder/'complete.json').read_text())['files'])
        model, _ = load_trained_model(folder/'checkpoint.pt')
        check = item_fidelity(model, tasks, names, study.previous.UPSTREAM, 1e-5)
        if not check.passed.all(): raise ValueError('Original scorer parity failed')
        check['minimum'] = minimum; checks.append(check)
        files += [folder/'complete.json', folder/'checkpoint.pt']
    path = REPORT/'seed0_scorer_parity.csv'; pd.concat(checks).to_csv(path, index=False); files.append(path)
    study.previous.io.freeze(marker, dict(passed=True, condition='nova', semantic_models=1, context_models=2,
        criterion='Execution and original scorer parity, not favorable human behavior',
        files={str(p): study.previous.io.sha(p) for p in files}))


def command(job):
    stage, seed, minimum = job
    result = [sys.executable, str(study.ROOT/'run_nova_only.py'), '--stage', stage]
    if seed is not None: result += ['--seed', str(seed)]
    if minimum is not None: result += ['--minimum', str(minimum)]
    return result


def run(workers):
    from run_v6_training import job_batch
    initialize()
    with study.previous.io.lock(OUTPUT/'pipeline_lock'):
        for name, jobs in phases(): job_batch([command(job) for job in jobs], workers, OUTPUT, name)
        markers = list((OUTPUT/'stage1').glob('*/seed_*/complete.json'))+list((OUTPUT/'stage2').glob('*/seed_*/complete.json'))
        if len(markers) != 12: raise ValueError('Expected4 NOVA encoders and8 context fits')
        for marker in markers: study.previous.verify(json.loads(marker.read_text())['files'])
        study.previous.io.freeze(OUTPUT/'training_complete.json', dict(complete=True, stage1_models=4, stage2_models=8,
            evaluation_pending=True, no_non_nova_retraining=True,
            files={str(p): study.previous.io.sha(p) for p in markers}))
        study.previous.io.atomic_json(OUTPUT/'status.json', dict(stage='training_complete', complete=True, stage1_models=4, stage2_models=8, evaluation_pending=True))


def background(workers):
    initialize(); launch = OUTPUT/'launch.json'
    with study.previous.io.lock(OUTPUT/'launch_lock'):
        if launch.exists():
            try: os.kill(json.loads(launch.read_text())['pid'], 0)
            except ProcessLookupError: pass
            else: raise ValueError('NOVA-only coordinator already active')
        env = dict(os.environ, PYTHONUNBUFFERED='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
            HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        with (OUTPUT/'training.log').open('ab', buffering=0) as handle:
            child = subprocess.Popen(command(('train', None, None))+['--workers', str(workers)],
                cwd=study.previous.PROJECT, env=env, stdin=subprocess.DEVNULL, stdout=handle,
                stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        study.previous.io.atomic_json(launch, dict(pid=child.pid, started=time.time(), workers=workers, planned_stage1=4, planned_stage2=8))
        time.sleep(2)
        if child.poll() is not None: raise ValueError('NOVA-only coordinator exited; inspect log')
    print(json.dumps(dict(pid=child.pid, condition='nova', output=str(OUTPUT))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=['stage1', 'stage2', 'gate', 'train', 'background', 'status'])
    parser.add_argument('--seed', type=int, choices=range(4)); parser.add_argument('--minimum', type=int, choices=[4, 1])
    parser.add_argument('--workers', type=int, choices=[1, 2], default=2); args = parser.parse_args()
    if args.stage == 'status':
        print(json.dumps(dict(stage1_completed=len(list((OUTPUT/'stage1').glob('*/seed_*/complete.json'))),
            stage2_completed=len(list((OUTPUT/'stage2').glob('*/seed_*/complete.json'))), stage1_required=4,
            stage2_required=8, condition='nova', output=str(OUTPUT)))); return
    if args.stage in ['stage1', 'stage2'] and args.seed is None: parser.error('--seed required')
    if args.stage == 'stage1': stage1(args.seed)
    elif args.stage == 'stage2':
        if args.minimum is None: parser.error('--minimum required')
        stage2(args.seed, args.minimum)
    elif args.stage == 'gate': gate()
    elif args.stage == 'train': run(args.workers)
    else: background(args.workers)
