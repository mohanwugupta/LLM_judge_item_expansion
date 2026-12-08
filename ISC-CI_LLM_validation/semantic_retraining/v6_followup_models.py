"""Frozen follow-up target construction and native training jobs."""
from contextlib import chdir
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from . import v6_followup as study
from . import v6_training as prior

CONFIG = study.ROOT / 'configs/v6_followup.json'


def cfg(): return json.loads(CONFIG.read_text())


def training_jobs():
    jobs = study.crossed_jobs()
    for condition in ['completion_025', 'completion_050', 'completion_075',
                      'null_global_draw0', 'null_k10_draw0', 'null_margin_k10_draw0']:
        jobs.append(dict(encoder=condition, context=condition, minimum=4, seed=0,
                         condition=condition + '_min4'))
    return jobs


def prepare():
    output = study.OUTPUT
    if (output / 'prepared.json').exists():
        prior.verify(json.loads((output / 'source_hashes.json').read_text()))
        return
    for experiment in ['experiment1', 'experiment2']:
        if not study.complete(study.REPORT / experiment): raise ValueError('Run offline diagnostics first')
    matrices, objects, labels, projection = study.inputs()
    base = matrices['v5_nli'].to_numpy(bool)
    full = matrices['v6_k10'].to_numpy(bool); added = full & ~base
    parent, _ = prior.locations()
    pool = np.load(parent / 'random_completion.npz')['candidate_pool']
    if not np.array_equal(base | added, full) or int(added.sum()) != 50495:
        raise ValueError('Exact frozen endpoints required')
    output.mkdir(parents=True, exist_ok=True)
    directory = output / 'matrices'; directory.mkdir(exist_ok=True)
    report = study.REPORT / 'experiment4'; report.mkdir(parents=True, exist_ok=True)
    original = matrices['v5_nli']
    tasks = labels.task_id.to_numpy()
    prevalence = base.sum(0)
    bins = np.where(prevalence == 1, '1', np.where(prevalence < 4, '2-3', np.where(prevalence < 10, '4-9', '10+')))
    strata = np.array([[f'{i}:{tasks[j]}:{bins[j]}' for j in range(base.shape[1])] for i in range(350)])
    # Allocation uses no behavioral outcomes. Sequence 1 is diagnostic-only until replication is approved.
    from .v6_followup_diagnostics import structural_metrics
    from v5_consolidation_comparison import human_reference, matrix_metrics
    human = human_reference(original.index.tolist(), objects)
    metrics = []; allocations = []
    for sequence, seed in enumerate(cfg()['nested_sequences']):
        for fraction, values in study.nested_completion(base, added, strata, seed).items():
            name = f'sequence{sequence}_completion_{round(fraction*100):03d}'
            matrix = pd.DataFrame(values.astype(np.int8), index=original.index, columns=original.columns)
            matrix.to_csv(directory / f'{name}.csv')
            metrics.append(dict(sequence=sequence, fraction=fraction, **matrix_metrics(matrix, human, name)))
            selected = values & ~base
            for i in range(350):
                for task in range(33):
                    mask = tasks == task
                    allocations.append(dict(sequence=sequence, fraction=fraction, object_id=original.index[i], task_id=task,
                        available=int(added[i, mask].sum()), selected=int(selected[i, mask].sum())))
            if sequence == 0 and fraction in [.25, .5, .75]:
                matrix.to_csv(directory / f'completion_{round(fraction*100):03d}.csv')
    pd.DataFrame(metrics).to_csv(report / 'nested_raw_geometry.csv', index=False)
    pd.DataFrame(allocations).to_csv(report / 'allocation_diagnostics.csv.gz', index=False)
    from .v6_training_evaluation import _matplotlib
    plt = _matplotlib(); fig, ax = plt.subplots(figsize=(7, 5), layout='constrained')
    for sequence, group in pd.DataFrame(metrics).groupby('sequence'):
        ax.plot(group.fraction, group.human_rdm_spearman, 'o-', label=f'Sequence {sequence}')
    ax.set(xlabel='Fraction of frozen positive completions', ylabel='Raw human RDM Spearman', title='Nested completion: descriptive geometry'); ax.legend()
    for ext in ['png', 'pdf']: fig.savefig(report / f'completion_geometry.{ext}', dpi=200)
    plt.close(fig)
    null_report = study.REPORT / 'experiment5'; null_report.mkdir(parents=True, exist_ok=True)
    null_rows = []; null_audit = []; selected_jobs = []
    weights = np.bincount(projection.original_index.to_numpy(int), minlength=350)
    projected = full[projection.original_index.to_numpy(int)].sum(0)
    retention = np.where(projected >= 4, 2, np.where(projected > 0, 1, 0))
    for mode in cfg()['null_modes']:
        for draw, seed in enumerate(cfg()['null_draw_seeds']):
            path = directory / f'null_{mode}_draw{draw}.csv'
            audit_path = output / f'null_{mode}_draw{draw}_audit.json'
            if path.exists() and audit_path.exists():
                matrix = pd.read_csv(path, index_col=0).astype(np.int8)
                audit = json.loads(audit_path.read_text()); prior.verify({str(path): audit['matrix_sha256']})
                result = matrix.to_numpy(bool) & ~base
            else:
                if mode == 'margin_k10':
                    result, audit = prior.random_completion(added, pool, seed, cfg()['margin_swaps_per_added_edge'],
                        cfg()['margin_max_proposals'], weights, retention)
                else:
                    result = study.random_additions(base, added, pool, mode, seed)
                    audit = dict(seed=seed, method='Uniform subset without replacement', accepted_swaps=None,
                        exact_object_margins=False, exact_feature_margins=False)
                matrix = pd.DataFrame((base | result).astype(np.int8), index=original.index, columns=original.columns)
                matrix.to_csv(path)
                audit.update(mode=mode, draw=draw, synthetic_not_judgments=True, candidate_pool_preserved=mode != 'global',
                    added_cells=int(result.sum()), baseline_preserved=not bool((base & ~matrix.to_numpy(bool)).any()),
                    actual_edge_overlap=float((result & added).sum() / added.sum()),
                    object_degree_l1_deviation=int(abs(result.sum(1).astype(int)-added.sum(1)).sum()),
                    feature_degree_l1_deviation=int(abs(result.sum(0).astype(int)-added.sum(0)).sum()),
                    eligible_cells=int((~base).sum() if mode == 'global' else pool.sum()), matrix_sha256=prior.io.sha(path))
                prior.io.freeze(audit_path, audit)
            if int(result.sum()) != 50495 or (result & base).any(): raise ValueError('Null target constraints failed')
            if mode != 'global' and (result & ~pool).any(): raise ValueError('Null left retrieval pool')
            stats, pairs = structural_metrics(matrix.values, objects.category)
            pairs.to_csv(null_report / f'null_{mode}_draw{draw}_covariance.csv', index=False)
            null_rows.append({**matrix_metrics(matrix, human, path.stem), **stats, 'mode': mode, 'draw': draw})
            null_audit.append(audit)
            print(json.dumps(dict(stage='null_prepared', mode=mode, draw=draw)), flush=True)
    pd.DataFrame(null_rows).to_csv(null_report / 'null_geometry_structure.csv', index=False)
    prior.io.freeze(null_report / 'null_audit.json', null_audit)
    prior.io.freeze(output / 'training_jobs.json', dict(new_stage1=6, new_stage2=30, jobs=training_jobs(),
        random_draw_selection='Draw0 and training seed0 fixed before inspecting geometry; no behavioral selection',
        intermediate_replication='Do not auto-extend; inspect sequence0/seed0 first', no_paid_calls=True))
    # Reuse exact human context matrices, including its established 385-feature source.
    for context in ['v5_nli', 'v6_k10', 'human', *[j['context'] for j in training_jobs() if j['encoder'] == j['context']]]:
        for minimum in ([4] if context == 'human' else [4, 1]):
            if context == 'human':
                matrix = pd.read_csv(prior.PARENT / 'data_matrices/human.csv', index_col=0).astype(np.int8)
            elif context in matrices:
                matrix = prior.project_contexts(matrices[context], projection.original_index.to_numpy(int), projection.current_object.tolist(), minimum)
            else:
                matrix = prior.project_contexts(pd.read_csv(directory / f'{context}.csv', index_col=0),
                    projection.original_index.to_numpy(int), projection.current_object.tolist(), minimum)
            dest = output / 'contexts'; dest.mkdir(exist_ok=True)
            matrix.to_csv(dest / f'{context}_min{minimum}.csv')
    sources = [CONFIG, *sorted((study.ROOT / 'semantic_retraining').glob('v6_followup*.py')),
               study.ROOT / 'run_v6_followup.py', parent / 'protocol.json', parent / 'source_hashes.json',
               parent / 'task_labels/canonical_tasks.csv', *sorted(directory.glob('*.csv')),
               *sorted((output / 'contexts').glob('*.csv'))]
    prior.io.freeze(output / 'source_hashes.json', {str(p): prior.io.sha(p) for p in sources})
    prior.io.freeze(output / 'prepared.json', dict(complete=True, no_paid_calls=True, stage1_models=6, stage2_models=30,
        raw_sequences=2, null_matrices=15, secondary_replicated_intermediates_not_authorized=True))


def encoder_path(condition, seed):
    if condition == 'human':
        from . import luna_epoch_extension as old
        return old.OUTPUT / 'training' / old.HUMAN / f'seed_{seed}/epoch_040/semantic_representations.npz'
    if condition in ['v5_nli', 'v6_k10']:
        return prior.locations()[0] / 'stage1' / condition / f'seed_{seed}/semantic_representations.npz'
    return study.OUTPUT / 'stage1' / condition / f'seed_{seed}/semantic_representations.npz'


def checked_encoder(path, expected_ids, indices):
    with np.load(path) as archive:
        values = archive['hub']
        if archive['object_ids'].tolist() != list(expected_ids):
            raise ValueError('Encoder original object identity/order changed')
        if values.shape != (350, 64) or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError('Invalid original-domain encoder')
        return values[np.asarray(indices, int)].copy()


def stage1(condition, seed=0):
    from . import luna_epoch_extension as extension
    prepare(); torch.set_num_threads(1)
    if condition not in {j['encoder'] for j in training_jobs() if j['encoder'] == j['context']} or seed != 0:
        raise ValueError('Only prespecified intermediate/null pilot encoders')
    folder = study.OUTPUT / 'stage1' / condition / f'seed_{seed}'; folder.mkdir(parents=True, exist_ok=True)
    marker = folder / 'complete.json'
    if marker.exists(): prior.verify(json.loads(marker.read_text())['files']); return
    matrix = pd.read_csv(study.OUTPUT / 'matrices' / f'{condition}.csv', index_col=0).astype(np.int8)
    labels = pd.read_csv(prior.locations()[0] / 'task_labels/canonical_tasks.csv')
    dataset = prior.native.dataset(matrix, dict(zip(labels.feature_id, labels.task_id.astype(int))), prior.auto.canonical_objects())
    x = dataset.inputs(np.arange(len(dataset))); y = dataset.targets(np.arange(len(dataset)))
    models = prior.native.original_models(); torch.manual_seed(seed); np.random.seed(seed)
    model = models.ISCModel(num_output=y.shape[1], device='cpu'); model.metrics = []
    signature = dict(condition=condition, seed=seed, protocol=prior.io.sha(study.OUTPUT / 'prepared.json'))
    epoch = 0; rows = [dict(epoch=0, **extension.diagnostics(model, x, y, matrix.shape[1]))]
    if (folder / 'resume.pt').exists(): epoch, rows = extension.restore_resume(folder / 'resume.pt', model, signature)
    with chdir(prior.SOURCE):
        while epoch < 40:
            model.train(x, y, epochs=1, batch_size=64); epoch += 1
            rows.append(dict(epoch=epoch, **extension.diagnostics(model, x, y, matrix.shape[1])))
            pd.DataFrame(rows).to_csv(folder / 'learning_curves.csv', index=False)
            extension.save_resume(folder / 'resume.pt', model, epoch, rows, signature)
    extension._torch_save(folder / 'model.pt', model.state_dict())
    np.savez_compressed(folder / 'semantic_representations.npz', hub=model.get_context_independent_reps(), object_ids=matrix.index.tolist())
    prior.io.freeze(folder / 'exposure.json', dataset.exposure())
    prior.io.freeze(marker, dict(complete=True, files={str(p): prior.io.sha(p) for p in folder.iterdir() if p.is_file() and p != marker}))


def stage2(job):
    from .capacity_exposure import fit
    from .transfer_embeddings import frozen_embedding, SETTINGS
    from iscci_validation.training import save_checkpoint, load_trained_model
    prepare(); torch.set_num_threads(1)
    if job not in training_jobs(): raise ValueError('Unapproved follow-up model')
    directory = study.OUTPUT / 'stage2' / job['condition'] / f'seed_{job["seed"]}'
    directory.mkdir(parents=True, exist_ok=True); marker = directory / 'complete.json'
    if marker.exists(): prior.verify(json.loads(marker.read_text())['files']); return
    source = encoder_path(job['encoder'], job['seed'])
    source_record = json.loads((source.parent / 'complete.json').read_text())
    prior.verify({str(Path(p) if Path(p).is_absolute() else source.parent / p): h
                  for p, h in source_record['files'].items()})
    projection = pd.read_csv(prior.locations()[0] / 'release_projection.csv')
    matrix = pd.read_csv(study.OUTPUT / 'contexts' / f'{job["context"]}_min{job["minimum"]}.csv', index_col=0).astype(np.int8)
    if matrix.index.tolist() != projection.current_object.tolist(): raise ValueError('Crossed context object order mismatch')
    objects = pd.read_csv(prior.PROJECT / 'configs/stage1_collection/objects_template.csv')
    values = checked_encoder(source, objects.object_id, projection.original_index.to_numpy(int))
    embedding = frozen_embedding(values, list(matrix.index), list(matrix.index))
    np.save(directory / 'frozen_embeddings.npy', values)
    saved = sorted(directory.glob('epoch_*/training_state.pt'))
    model, metrics = fit(matrix, embedding, job['seed'], 128, 400, directory=directory,
        milestones=tuple(range(25, 401, 25)), resume=saved[-1] if saved else None)
    save_checkpoint(directory / 'checkpoint.pt', model, matrix, job['condition'], job['seed'], 400, SETTINGS,
        dict(encoder=job['encoder'], context=job['context'], encoder_sha256=prior.io.sha(source),
             minimum_prevalence=job['minimum'], exploratory=True, no_architecture_changes=True))
    loaded, checkpoint = load_trained_model(directory / 'checkpoint.pt')
    if not torch.equal(loaded.input_to_independent.weight, embedding): raise ValueError('Frozen encoder changed')
    metrics.to_csv(directory / 'training_metrics.csv', index=False)
    prior.io.freeze(marker, dict(complete=True, **job, files={str(directory / n): prior.io.sha(directory / n)
        for n in ['checkpoint.pt', 'training_metrics.csv', 'frozen_embeddings.npy']}))
