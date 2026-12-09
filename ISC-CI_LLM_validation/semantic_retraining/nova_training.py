"""Original native ISC40 and matched ISC-CI400 on a verified common domain."""
from contextlib import chdir
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch

from leuven_expansion.luna_automated_training import original_models
from . import nova_matched as study
from . import luna_epoch_extension as extension


def require_labels():
    output, _ = study.locations(); folder = output/'labels/final'
    if not (folder/'manifest.json').exists():
        raise ValueError('NOVA semantic-task classification is incomplete; all new primary training remains gated')
    manifest = json.loads((folder/'manifest.json').read_text())
    if not manifest.get('complete') or manifest['file_sha256'] != study.previous.io.sha(folder/'nova.csv'):
        raise ValueError('NOVA classification handoff integrity failed')
    from .nova_classification import validate_final_labels
    catalog = pd.read_csv(output/'nova_feature_inventory.csv')
    nova = validate_final_labels(catalog, pd.read_csv(folder/'nova.csv'))
    reused = pd.read_csv(output/'labels/nova_reuse_audit.csv')
    reused = reused[reused.reuse_status.eq('exact_reuse')].set_index('feature_id')
    current = nova.set_index('feature_id').loc[reused.index]
    for flag in ['uncertain', 'out_of_inventory']:
        if (reused[flag].astype(bool) & ~current[flag]).any():
            raise ValueError('Exact-reuse uncertainty/provenance was silently removed')
    if not current.task_id.eq(reused.task_id).all(): raise ValueError('Exact-reuse task IDs changed')
    labels = {'nova': nova}
    for condition in ['human', 'v5', 'v6', 'v6_random']:
        labels[condition] = pd.read_csv(output/'labels'/f'{condition}.csv')
    for condition, frame in labels.items():
        matrix = pd.read_csv(output/'stage1_matrices'/f'{condition}.csv', index_col=0, nrows=0)
        # Historical canonical-task exports name their matrix feature-ID index "index".
        if 'feature_id' not in frame and condition in ['v5', 'v6', 'v6_random'] and 'index' in frame:
            frame = frame.rename(columns={'index': 'feature_id'})
        if not {'feature_id', 'task_id'} <= set(frame):
            raise ValueError('Complete exact33-class source assignments required: '+condition)
        tasks = pd.to_numeric(frame.task_id, errors='coerce')
        if (frame.feature_id.isna().any() or frame.feature_id.duplicated().any()
                or set(frame.feature_id) != set(matrix.columns)
                or tasks.isna().any() or not tasks.between(0, 32).all() or (tasks % 1 != 0).any()):
            raise ValueError('Complete exact33-class source assignments required: '+condition)
        frame = frame.copy(); frame['task_id'] = tasks.astype(int)
        labels[condition] = frame
    return labels


def fit_semantic(dataset, seed, epochs=40, directory=None, milestones=(5, 10, 20, 30, 40)):
    models = original_models(); torch.set_num_threads(1)
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    n = len(dataset.object_ids); semantic = dataset.values.shape[1]-(5+n)
    x = dataset.inputs(np.arange(len(dataset))); y = dataset.targets(np.arange(len(dataset)))
    model = models.ISCModel(num_objects=n, num_output=y.shape[1], num_tasks=36,
        num_hub_hidden_units=64, num_task_context_units=16, num_context_dependent_hidden_units=128,
        biases=True, lr=.05, device='cpu')
    model.metrics = []
    signature = dict(objects=dataset.object_ids, feature_ids=dataset.feature_ids, seed=seed,
        target_sha256=hashlib.sha256(dataset.values.tobytes()+dataset.feature_tasks.tobytes()+dataset.pairs.tobytes()).hexdigest(),
        native_update='Original ISCModel.train,Adam.05,batch64,full-output BCE; corrected target parser')
    directory = Path(directory) if directory is not None else None
    epoch = 0; history = [dict(epoch=0, **extension.diagnostics(model, x, y, semantic))]
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
        snapshots = sorted(directory.glob('epoch_*/resume.pt'))
        if snapshots:
            epoch, history = extension.restore_resume(snapshots[-1], model, signature)
            saved = torch.load(snapshots[-1], weights_only=True, map_location='cpu')
            random.setstate(saved['python_rng'])
        if epoch > epochs: raise ValueError('Do not resume an earlier endpoint from a later checkpoint')
    with chdir(study.previous.SOURCE):
        while epoch < epochs:
            model.train(x, y, epochs=1, batch_size=64); epoch += 1
            history.append(dict(epoch=epoch, **extension.diagnostics(model, x, y, semantic)))
            if directory:
                pd.DataFrame(history).to_csv(directory/'learning_curves.csv', index=False)
                if epoch in milestones:
                    folder = directory/f'epoch_{epoch:03d}'; folder.mkdir(exist_ok=True)
                    extension.save_resume(folder/'resume.pt', model, epoch, history, signature)
                    state = torch.load(folder/'resume.pt', map_location='cpu', weights_only=True)
                    state['python_rng'] = random.getstate(); extension._torch_save(folder/'resume.pt', state)
                    extension._torch_save(folder/'model.pt', model.state_dict())
                    np.savez_compressed(folder/'semantic_representations.npz', hub=model.get_context_independent_reps(),
                        object_ids=dataset.object_ids)
                    study.previous.io.freeze(folder/'manifest.json', dict(epoch=epoch, seed=seed, signature=signature,
                        files={str(p): study.previous.io.sha(p) for p in folder.iterdir() if p.is_file() and p.name != 'manifest.json'}))
    return model, pd.DataFrame(history)


def freeze_training():
    study.prepare(); output, _ = study.locations(); labels = require_labels()
    from .nova_setup import validate_preflight, engineering_sources
    validate_preflight(output/'gates/preflight.json', engineering_sources())
    destination = output/'training_protocol.json'
    if destination.exists():
        study.previous.verify(json.loads((output/'training_sources.json').read_text())); return labels
    from . import capacity_exposure
    sources = [study.CONFIG, Path(__file__), Path(capacity_exposure.__file__), output/'prepared.json',
        output/'source_hashes.json', output/'labels/final/nova.csv', output/'labels/final/manifest.json',
        study.ROOT/'iscci_validation/modeling.py', study.ROOT/'iscci_validation/training.py',
        study.ROOT/'semantic_retraining/rare_feature_sensitivity.py']
    sources += [Path(extension.__file__), study.ROOT/'semantic_retraining/training_adapter.py',
        study.ROOT/'semantic_retraining/transfer_embeddings.py',
        study.previous.PROJECT/'leuven_expansion/luna_automated_training.py']
    sources += [study.previous.SOURCE/name for name in ['models.py', 'data.py', 'utils.py', 'analysis.py']]
    sources += list((output/'labels').glob('*.csv'))+list((output/'stage1_matrices').glob('*.csv'))+list((output/'contexts').glob('*.csv'))
    study.previous.io.freeze(output/'training_sources.json', {str(p): study.previous.io.sha(p) for p in sources})
    study.previous.io.freeze(destination, dict(complete_label_gate=True, stage1_fits=20, stage2_fits=40,
        original_native_constructor_and_train=True, object_input_and_name_outputs=277, auxiliary_outputs=282,
        semantic_tasks=33, total_tasks=36, hub=64, task=16, dependent=128, biases=True,
        isc=dict(epochs=40, learning_rate=.05, batch_size=64, checkpoints=[5, 10, 20, 30, 40]),
        iscci=dict(objects=228, epochs=400, episodes=1024, batch_size=128, lr=.001, task_loss_weight=.5,
            widths=[128, 128], support=[1, 2], original_zero_padding=True, frozen_encoder=True),
        no_paid_calls=True, no_auto_exposure_or_ablation_sweep=True,
        smoke='Finish seed0 for all5 sources and both context variants; check original scorer parity. Proceed seeds1-3 regardless of behavioral favorability.'))
    return labels


def semantic(condition, seed):
    labels = freeze_training(); output, _ = study.locations()
    if condition not in study.config()['conditions'] or seed not in range(4): raise ValueError('Unknown primary source/seed')
    if seed:
        from .nova_setup import validate_smoke
        validate_smoke(output/'smoke_gate.json')
    folder = output/'stage1'/condition/f'seed_{seed}'; marker = folder/'complete.json'
    if marker.exists(): study.previous.verify(json.loads(marker.read_text())['files']); return
    objects = pd.read_csv(output/'objects.csv')
    matrix = pd.read_csv(output/'stage1_matrices'/f'{condition}.csv', index_col=0).astype(np.int8)
    assignments = dict(zip(labels[condition].feature_id, map(int, labels[condition].task_id)))
    dataset = study.matched_dataset(matrix, assignments, objects)
    model, history = fit_semantic(dataset, seed, directory=folder)
    study.previous.io.freeze(folder/'exposure.json', dataset.exposure())
    study.previous.io.freeze(marker, dict(complete=True, condition=condition, seed=seed,
        files={str(p): study.previous.io.sha(p) for p in folder.rglob('*') if p.is_file() and p != marker}))


def context(condition, minimum, seed):
    freeze_training(); output, _ = study.locations()
    if condition not in study.config()['conditions'] or minimum not in [1, 4] or seed not in range(4): raise ValueError('Unknown context source/cutoff/seed')
    if seed:
        from .nova_setup import validate_smoke
        validate_smoke(output/'smoke_gate.json')
    source = output/'stage1'/condition/f'seed_{seed}'
    study.previous.verify(json.loads((source/'complete.json').read_text())['files'])
    projection = pd.read_csv(output/'projection.csv'); objects = pd.read_csv(output/'objects.csv')
    matrix = pd.read_csv(output/'contexts'/f'{condition}_min{minimum}.csv', index_col=0).astype(np.int8)
    with np.load(source/'epoch_040/semantic_representations.npz') as snapshot:
        if snapshot['object_ids'].tolist() != objects.object_id.tolist(): raise ValueError('Semantic object identity differs')
        values = snapshot['hub'][projection.matched_index.to_numpy(int)].copy()
    from .transfer_embeddings import frozen_embedding, SETTINGS
    from .capacity_exposure import fit
    from iscci_validation.training import save_checkpoint, load_trained_model
    embedding = frozen_embedding(values, list(matrix.index), list(matrix.index))
    folder = output/'stage2'/f'{condition}_min{minimum}'/f'seed_{seed}'; folder.mkdir(parents=True, exist_ok=True)
    marker = folder/'complete.json'
    if marker.exists(): study.previous.verify(json.loads(marker.read_text())['files']); return
    saved = sorted(folder.glob('epoch_*/training_state.pt'))
    model, metrics = fit(matrix, embedding, seed, 128, 400, directory=folder,
        milestones=tuple(range(25, 401, 25)), resume=saved[-1] if saved else None)
    save_checkpoint(folder/'checkpoint.pt', model, matrix, f'{condition}_min{minimum}', seed, 400, SETTINGS,
        dict(domain277_228=True, matched_source=True, source_checkpoint_sha256=study.previous.io.sha(source/'epoch_040/model.pt'),
             minimum_positive_objects=minimum, source_protocol_sha256=study.previous.io.sha(output/'training_protocol.json')))
    metrics.to_csv(folder/'training_metrics.csv', index=False); np.save(folder/'frozen_embeddings.npy', values)
    loaded, _ = load_trained_model(folder/'checkpoint.pt')
    if not torch.equal(loaded.input_to_independent.weight, embedding): raise ValueError('Transferred semantic table changed')
    study.previous.io.freeze(marker, dict(complete=True, condition=condition, minimum=minimum, seed=seed,
        files={str(folder/n): study.previous.io.sha(folder/n) for n in ['checkpoint.pt', 'training_metrics.csv', 'frozen_embeddings.npy']}))
