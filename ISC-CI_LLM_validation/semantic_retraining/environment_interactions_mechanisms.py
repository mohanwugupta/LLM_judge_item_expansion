"""Workstream C: frozen, stage-matched environment by mechanism experiments.

Historical artifacts are read-only. Preparation never reads human outcomes and
run() never trains unless explicitly requested after the parent's preflight.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from leuven_expansion import stage1_collection as io

MECHANISMS = ('raw_overlap', 'weighted_overlap', 'exact', 'PCA64CI',
              'SVD64CI', 'ISC64CI', 'explicit')
STAGES = ('ISC', 'CI', 'BOTH')
MILESTONES = (2, 100, 400)
ALIASES = {'v6': 'B0', 'A0': 'human_original', 'A1': 'human_unified'}


def _study():
    from . import environment_interactions_study
    return environment_interactions_study


def _locations():
    study = _study()
    return study.OUTPUT / 'C', study.REPORT / 'C'


def verify_sources(sources):
    for path, expected in sources.items():
        if not Path(path).is_file() or io.sha(Path(path)) != expected:
            raise ValueError('Frozen source changed: ' + str(path))


def validate_checkpoint(matrix, metadata, seed):
    """Require identities, matrix contents, native schedule, and paired seed."""
    from iscci_validation.dataio import matrix_sha256
    from .transfer_embeddings import SETTINGS
    if (metadata['object_names'] != matrix.index.tolist() or
            metadata['task_names'] != matrix.columns.tolist()):
        raise ValueError('Checkpoint identities do not match named matrix')
    if (metadata.get('matrix_sha256') != matrix_sha256(matrix.astype(np.int8)) or
            metadata.get('seed') != seed or metadata.get('epoch') != 400 or
            metadata.get('training_parameters') != SETTINGS):
        raise ValueError('Checkpoint matrix/seed/native CI400 schedule mismatch')


def targeted_jobs(environments, references, output):
    """Only the existing B1/B2 stage-matched experiment; no new null search."""
    envs = {e['id']: e for e in environments}
    base = envs['B0']['context']['path']
    result = []
    for e in environments:
        if e['family'] not in ('B1', 'B2') or not e['valid'] or not e['primary']:
            continue
        if e['draw'] not in (0, 1, 2):
            continue
        for representation in ('PCA64', 'SVD64'):
            for seed in range(4):
                reference = next(r for r in references if
                                 ALIASES.get(r['environment'], r['environment']) == 'B0'
                                 and r['representation'] == representation and r['seed'] == seed)
                for stage in (STAGES if representation == 'PCA64' else ('CI',)):
                    ident = f"{e['id']}_{representation}_{stage}_seed{seed}"
                    folder = Path(output) / 'models' / ident
                    result.append(dict(id=ident, kind='CI', environment=e['id'],
                                       family=e['family'], draw=e['draw'], stage=stage,
                                       seed=seed, representation=representation,
                                       matrix=base if stage == 'ISC' else e['context']['path'],
                                       embedding_source_environment='v6277' if stage == 'CI' else e['id'],
                                       reference=reference['checkpoint'], epochs=400,
                                       episodes_per_epoch=1024, directory=str(folder),
                                       checkpoint=str(folder / 'checkpoint.pt'),
                                       embedding=str(folder / 'frozen_embeddings.npy'), reuse=False))
    return result


def _inventory():
    """Read saved registries only; never invoke historical prepare/plan writers."""
    study = _study()
    root = study.ROOT
    causal = root / 'artifacts/causal_environments_20261210_v1'
    foundations = root / 'artifacts/computational_foundations_20261210_v1'
    paths = [causal / 'run_manifest.json', foundations / 'registry_v2.json',
             foundations / 'alternative_training_manifest.json']
    old, representations, alternatives = [study.read(p) for p in paths]
    envs = [dict(e) for e in old['environments'] if e['valid'] and e['primary'] and
            e['family'] in ('A0', 'A1', 'B0', 'B1', 'B2', 'B_reference_random')]
    lookup = {e['id']: e for e in envs}
    models = []
    for job in old['jobs']:
        if job['kind'] != 'CI' or job['environment'] not in lookup:
            continue
        e = lookup[job['environment']]
        stage = job['localization'] if job['localization'] in STAGES else 'reference'
        models.append(dict(id=job['id'], environment=ALIASES.get(e['id'], e['id']),
                           family=ALIASES.get(e['family'], e['family']), draw=e['draw'],
                           stage=stage, representation='ISC64', seed=job['seed'],
                           checkpoint=job['checkpoint'],
                           matrix=lookup[job.get('context_environment', e['id'])]['context']['path'],
                           native_items=str(root / 'reports/causal_environments_20261210_v1/neural' /
                                            job['id'] / 'items.csv.gz')))
    for j in alternatives['jobs']:
        if j['representation'] not in ('PCA64', 'SVD64'):
            continue
        e = lookup.get(j['context'])
        if e is None:
            if j['semantic_environment'] != 'nova277':
                continue
            environment, family, draw = 'nova', 'nova', -1
        else:
            environment = ALIASES.get(e['id'], e['id'])
            family, draw = ALIASES.get(e['family'], e['family']), e['draw']
        stage = 'CI' if family in ('B1', 'B2') else 'reference'
        models.append(dict(id=j['id'], environment=environment, family=family,
                           draw=draw, stage=stage, representation=j['representation'], seed=j['seed'],
                           checkpoint=j['checkpoint'], matrix=j['matrix'], embedding=j['embedding'],
                           native_items=str(Path(j['directory']) / 'native_items.csv.gz')))
    for j in study.references():
        if any(m['checkpoint'] == j['checkpoint'] for m in models):
            continue
        env = ALIASES.get(j['environment'], j['environment'])
        models.append(dict(j, environment=env, family=env, draw=-1, stage='reference'))
    if not any(e['id'] == 'nova' for e in envs):
        ref = next(m for m in models if m['environment'] == 'nova')
        envs.append(dict(id='nova', family='nova', draw=-1, valid=True, primary=True,
                         context=dict(path=ref['matrix'], sha256=io.sha(Path(ref['matrix'])))))
    sources = {str(p): io.sha(p) for p in paths}
    # Validate selected artifacts against historical recorded hashes, not just
    # their current contents. Historical source code is not executed or rewritten.
    expected = dict(old['sources'])
    expected.update(representations['sources'])
    expected.update(alternatives['sources'])
    for e in envs:
        sources[e['context']['path']] = e['context']['sha256']
    for m in models:
        for key in ('matrix', 'checkpoint', 'embedding'):
            p = m.get(key)
            if not p:
                continue
            if p in expected:
                sources[p] = expected[p]
            else:
                marker = Path(m['checkpoint']).parent / 'complete.json'
                record = study.read(marker) if marker.exists() else {}
                if key == 'checkpoint' and p not in record.get('files', {}):
                    raise ValueError('Unverified historical checkpoint: ' + p)
                sources[p] = record.get('files', {}).get(p, io.sha(Path(p)))
    verify_sources(sources)
    return envs, models, representations['environments'], sources


def _embedding(job, semantic_environments):
    """Reuse saved PCA/SVD, match paired native moments before common228 slice."""
    from .foundations_math import match_moments
    study = _study()
    e = next(e for e in semantic_environments if e['id'] == job['embedding_source_environment'])
    path = study.ROOT / 'artifacts/computational_foundations_20261210_v1/representations' / e['id'] / 'representations.npz'
    marker = study.read(path.parent / 'complete.json')
    verify_sources(marker['files'])
    with np.load(path) as arrays:
        values = match_moments(arrays[job['representation']], arrays[f"ISC64_seed{job['seed']}"])
        names = arrays['object_ids'].astype(str) if 'object_ids' in arrays else None
        indices = np.asarray(e['common_indices'], int)
        raw = pd.read_csv(e['matrix'], index_col=0)
        if names is not None and not np.array_equal(names, raw.index.astype(str)):
            raise ValueError('Representation object identities changed')
        result = values[indices].astype(np.float32)
    base_names = pd.read_csv(next(m['matrix'] for m in _study().references()
                                  if m['environment'] == 'v6'), index_col=0).index
    matrix = pd.read_csv(job['matrix'], index_col=0)
    if not matrix.index.equals(base_names) or len(result) != len(matrix) or result.shape[1] != 64:
        raise ValueError('Common228 embedding identities/shape changed')
    return result, path


def _validated_model(record):
    from iscci_validation.training import load_trained_model
    model, metadata = load_trained_model(Path(record['checkpoint']))
    matrix = pd.read_csv(record['matrix'], index_col=0).astype(np.int8)
    validate_checkpoint(matrix, metadata, record['seed'])
    # requires_grad is not serialized by torch state_dict. The saved training
    # settings certify freezing; restore that flag for all evaluation adapters.
    model.input_to_independent.weight.requires_grad_(False)
    if record.get('embedding'):
        expected = np.load(record['embedding'])
        if not np.array_equal(model.input_to_independent.weight.detach().numpy()[:-1], expected):
            raise ValueError('Frozen checkpoint embedding mismatch')
    return model.eval(), matrix


def prepare():
    """Freeze outcome-blind inputs, coverage, deduplicated missing jobs and costs."""
    study = _study()
    output, report = _locations()
    output.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    path = output / 'manifest.json'
    if path.exists():
        record = study.read(path)
        verify_sources(record['sources'])
        return record
    study.config()
    envs, models, semantic, sources = _inventory()
    for model in models:
        _validated_model(model)
    planned = targeted_jobs(envs, models, output)
    for job in planned:
        existing = next((m for m in models if all(m.get(k) == job[k] for k in
                        ('environment', 'representation', 'stage', 'seed'))), None)
        if existing:
            job.update(reuse=True, checkpoint=existing['checkpoint'], embedding=existing['embedding'],
                       reused_id=existing['id'])
            continue
        values, source = _embedding(job, semantic)
        folder = Path(job['directory'])
        folder.mkdir(parents=True, exist_ok=True)
        if Path(job['embedding']).exists():
            if not np.array_equal(np.load(job['embedding']), values):
                raise ValueError('Partial embedding changed')
        else:
            np.save(job['embedding'], values)
        sources[str(source)] = io.sha(source)
        sources[job['embedding']] = io.sha(Path(job['embedding']))
    cfg = study.config()
    for p in [Path(__file__), study.DOC / 'MECHANISM_SPECIFICATION.md', study.CONFIG]:
        sources[str(p)] = io.sha(p)
    new = sum(not j['reuse'] for j in planned)
    profile_path = study.ROOT / 'reports/computational_foundations_20261210_v1/alternative_resource_profile.json'
    profile = study.read(profile_path)
    sources[str(profile_path)] = io.sha(profile_path)
    timing = next(p for p in profile['profiles'] if p['id'] == 'v6_PCA64_seed0')
    base_width = pd.read_csv(next(m['matrix'] for m in models if m['environment'] == 'B0'),
                             index_col=0, nrows=0).shape[1]
    from iscci_validation.modeling import initialize_model
    from .foundations_training import experimental_embedding
    disk, hours = 0, 0.
    for job in planned:
        if job['reuse']:
            continue
        width = pd.read_csv(job['matrix'], index_col=0, nrows=0).shape[1]
        model = initialize_model(width, experimental_embedding(np.load(job['embedding'])), job['seed'])
        state_bytes = sum(t.numel() * t.element_size() for t in model.state_dict().values())
        adam_bytes = 2 * sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
        job['forecast_checkpoint_bytes'] = state_bytes
        # The native saver retains both a model and Adam/RNG snapshot at each
        # milestone. Allow metadata, training curves and 20MB of evaluation.
        job['forecast_disk_bytes'] = len(MILESTONES) * (2 * state_bytes + adam_bytes + 2_000_000) + state_bytes + 20_000_000
        disk += job['forecast_disk_bytes']
        hours += 400 * timing['seconds'] / timing['epochs'] * width / base_width / 3600
    forecast = dict(estimated_cpu_hours=hours * 2,
                    estimated_disk_bytes=disk,
                    new_ci_fits=new, reused_ci_cells=len(planned) - new, new_isc_fits=0,
                    evaluation_excluded=True, timing_contingency=2,
                    milestones=list(MILESTONES), reference_context_width=base_width,
                    extrapolation_not_a_guarantee=True)
    record = dict(environments=envs, models=models, jobs=planned, sources=sources,
                  semantic_environments=semantic, mechanisms=list(MECHANISMS),
                  selection_frozen_before_human_outcomes=True, seeds=cfg['seeds'],
                  matrix_draws=cfg['matrix_draws'], resource_forecast=forecast,
                  sampling_crosses=[], unrestricted_factorial=False,
                  deferred=['SVD64 ISC-only and combined: no automatic expansion'],
                  primary_interactions=['environment_x_mechanism', 'environment_x_stage',
                                        'environment_x_mechanism_x_stage', 'mechanism_x_task'])
    io.freeze(path, record)
    coverage_table(record).to_csv(report / 'coverage_audit.csv', index=False)
    io.freeze(report / 'resource_forecast.json', forecast)
    return record


def jobs():
    """List dictionaries for the parent's deduplicated, process-isolated runner."""
    return prepare()['jobs']


def coverage_table(record):
    rows = []
    for e in record['environments']:
        env = ALIASES.get(e['id'], e['id'])
        for mechanism in MECHANISMS:
            matches = [m for m in record['models'] if m['environment'] == env and
                       (m['representation'] + 'CI' == mechanism or mechanism == 'explicit')]
            planned = sum(j['environment'] == e['id'] and j['representation'] + 'CI' == mechanism
                          for j in record['jobs'])
            rows.append(dict(environment=env, family=ALIASES.get(e['family'], e['family']),
                             draw=e['draw'], mechanism=mechanism,
                             status='analytic_audit' if mechanism in MECHANISMS[:3] else
                             'validated_checkpoint' if matches else
                             'missing_planned' if planned else 'missing_not_authorized',
                             checkpoints=len(matches),
                             stages=','.join(sorted({m['stage'] for m in matches})),
                             planned_cells=planned,
                             historical_random_not_B1=env == 'B_reference_random'))
    return pd.DataFrame(rows)


def _metric(frame, weights, metric):
    from .experience_evaluation import weighted_statistics
    if metric == 'mean_prediction':
        return weights @ frame.prediction.to_numpy(float) / weights.sum(1)
    if metric == 'pearson_r':
        # The original covariance formula loses precision for near constants.
        centered = frame.copy()
        for name in ('human', 'prediction'):
            centered[name] = centered[name] - centered[name].mean()
        return weighted_statistics(centered, weights)[metric]
    if metric == 'paper_statistic':
        if frame.task.iloc[0] in ('similarity', 'induction'):
            return _metric(frame, weights, 'pearson_r')
        return weighted_statistics(frame, weights)[metric]
    raise ValueError('Unknown interaction metric: ' + metric)


def interaction(frame, coefficients, metric='pearson_r', draws=2000, seed=20261211, item_seed=None):
    """Direct linear contrast with shared draw/seed/item-cluster resampling.

    Each cell has draw=-1 for a fixed environment, seed=-1 for an analytic
    mechanism, or the *same explicit* replicate IDs as its matched cells.
    Fixed references are indexed once, never counted as new matrix draws.
    """
    from .experience_evaluation import bootstrap_weights
    if draws < 1 or len(coefficients) < 2 or not np.isclose(sum(coefficients.values()), 0):
        raise ValueError('A prespecified zero-sum contrast and positive draws are required')
    data = frame[frame.cell.isin(coefficients)].copy()
    if len(data[['task', 'dataset']].drop_duplicates()) != 1:
        raise ValueError('One task/dataset per matched interaction required')
    if data.duplicated(['cell', 'draw', 'seed', 'item_id']).any():
        raise ValueError('Duplicate matched item identities')
    cell_groups = {}
    draw_sets, seed_sets = [], []
    for cell in sorted(coefficients):
        part = data[data.cell.eq(cell)]
        if part.empty:
            raise ValueError('Missing cell: ' + cell)
        ds, ss = set(part.draw), set(part.seed)
        if -1 in ds and len(ds) != 1 or -1 in ss and len(ss) != 1:
            raise ValueError('Mixed fixed and replicated identities')
        if ds != {-1}:
            draw_sets.append(ds)
        if ss != {-1}:
            seed_sets.append(ss)
        groups = {(d, s): g for (d, s), g in part.groupby(['draw', 'seed'], sort=True)}
        if set(groups) != {(d, s) for d in ds for s in ss}:
            raise ValueError('Missing matched draw/seed pair')
        cell_groups[cell] = groups
    if any(ds != draw_sets[0] for ds in draw_sets):
        raise ValueError('Environmental draw IDs do not match')
    if any(ss != seed_sets[0] for ss in seed_sets):
        raise ValueError('Network seed IDs do not match')
    draw_ids = sorted(draw_sets[0]) if draw_sets else [-1]
    seed_ids = sorted(seed_sets[0]) if seed_sets else [-1]
    groups = [g for cg in cell_groups.values() for g in cg.values()]
    common = set(groups[0].item_id)
    for g in groups:
        common &= set(g.loc[np.isfinite(g.prediction) & np.isfinite(g.human), 'item_id'])
    ids = sorted(common)
    if len(ids) < 3:
        raise ValueError('Fewer than three shared-defined items')
    ref = groups[0].set_index('item_id').loc[ids].reset_index()
    ref = ref.sort_values('item_id').reset_index(drop=True)
    weights = bootstrap_weights(ref, draws, seed if item_seed is None else item_seed)
    unit = np.ones((1, len(ref)))
    rng = np.random.default_rng(seed + 1)
    # One seed resample is shared across environmental draws and every cell.
    # This preserves paired initialization IDs without declaring seeds to be
    # independent environmental interventions.
    dchosen = rng.integers(len(draw_ids), size=(draws, len(draw_ids)))
    schosen = rng.integers(len(seed_ids), size=(draws, len(seed_ids)))
    samples = np.zeros(draws)
    estimate = 0.
    maximum = {}
    for cell, cg in cell_groups.items():
        statistics, points = {}, {}
        available = set()
        for key, g in cg.items():
            available |= set(g.loc[np.isfinite(g.prediction) & np.isfinite(g.human), 'item_id'])
            aligned = g.set_index('item_id').loc[ids].reset_index()
            for name in ('human', 'cluster_id', 'paper_selected'):
                if not np.array_equal(aligned[name].to_numpy(), ref[name].to_numpy(), equal_nan=False):
                    raise ValueError('Matched human/item metadata changed: ' + name)
            statistics[key] = _metric(aligned, weights, metric)
            points[key] = _metric(aligned, unit, metric)[0]
        maximum[cell] = len(available)
        dkeys = {k[0] for k in cg}
        skeys = {k[1] for k in cg}
        cube = np.stack([np.stack([statistics[(d if -1 not in dkeys else -1,
                                               s if -1 not in skeys else -1)]
                                  for s in seed_ids]) for d in draw_ids])
        sampled = np.zeros(draws)
        for slot in range(len(draw_ids)):
            selected = cube[dchosen[:, slot, None], schosen, np.arange(draws)[:, None]]
            sampled += selected.mean(1) / len(draw_ids)
        samples += coefficients[cell] * sampled
        estimate += coefficients[cell] * float(np.mean(list(points.values())))
    result = uncertainty(estimate, samples)
    result.update(metric=metric, shared_items=len(ids), maximum_available_items=maximum,
                  environment_draw_ids=[int(d) for d in draw_ids if d >= 0],
                  network_seed_ids=[int(s) for s in seed_ids if s >= 0],
                  fixed_reference_not_environment_replication=True)
    return result, samples


def uncertainty(estimate, samples):
    finite = np.asarray(samples)[np.isfinite(samples)]
    valid = np.isfinite(estimate) and len(finite) > 0
    return dict(estimate=float(estimate),
                ci_low=float(np.quantile(finite, .025)) if valid else np.nan,
                ci_high=float(np.quantile(finite, .975)) if valid else np.nan,
                p_centered_bootstrap=float((1 + np.count_nonzero(np.abs(finite - estimate) >= abs(estimate))) /
                                           (1 + len(finite))) if valid else np.nan,
                finite_replicates=len(finite), requested_replicates=len(samples),
                undefined_replicates=len(samples) - len(finite))


def training_gate(record):
    if not record.get('validation_passed'):
        raise ValueError('Parent RED/GREEN validation gate has not passed')
    forecast = record['resource_forecast']
    if (forecast.get('estimated_cpu_hours', float('inf')) > 48 or
            forecast.get('estimated_disk_bytes', float('inf')) > 25_000_000_000):
        raise ValueError('Workstream forecast exceeds study budget')


def fit(job):
    """One resumable native CI fit, only behind parent validation and fit lock."""
    study = _study()
    record = prepare()
    frozen = next(j for j in record['jobs'] if j['id'] == (job if isinstance(job, str) else job['id']))
    if isinstance(job, dict) and job != frozen:
        raise ValueError('Job differs from frozen manifest')
    job = frozen
    if job['reuse']:
        return dict(id=job['id'], reused=True)
    study.verify()
    gate = study.read(study.OUTPUT / 'preflight.json')
    training_gate(dict(validation_passed=gate.get('passed', False),
                       resource_forecast=record['resource_forecast']))
    import torch
    from .capacity_exposure import fit as native_fit
    from .foundations_training import experimental_embedding
    from .transfer_embeddings import SETTINGS
    from iscci_validation.training import save_checkpoint
    folder = Path(job['directory'])
    with study.training_lock():
        if study.done(folder):
            return dict(id=job['id'], resumed_complete=True)
        verify_sources(record['sources'])
        study.budget()
        torch.set_num_threads(1)
        matrix = pd.read_csv(job['matrix'], index_col=0).astype(np.int8)
        embedding = experimental_embedding(np.load(job['embedding']))
        states = sorted(folder.glob('epoch_*/training_state.pt'))
        model, curve = native_fit(matrix, embedding, job['seed'], 128, 400,
                                  directory=folder, milestones=MILESTONES,
                                  resume=states[-1] if states else None,
                                  epoch_hook=lambda *args: study.budget())
        if not torch.equal(model.input_to_independent.weight, embedding):
            raise ValueError('Frozen PCA/SVD input changed during CI training')
        save_checkpoint(Path(job['checkpoint']), model, matrix, job['id'], job['seed'], 400,
                        SETTINGS, dict(stage=job['stage'], draw=job['draw'],
                                       representation=job['representation'],
                                       manifest_sha256=io.sha(_locations()[0] / 'manifest.json')))
        curve.to_csv(folder / 'training_metrics.csv', index=False)
        study.budget()
        study.finish(folder, extra_files=[folder / 'epoch_0400/training_state.pt'],
                     kind='CI', id=job['id'])
    return dict(id=job['id'], complete=True)


def run(allow_training=False):
    """Offline by default. The parent may execute jobs individually via fit()."""
    record = prepare()
    offline(record)
    if allow_training:
        for job in record['jobs']:
            fit(job)
        offline(record)
    analyze(record)
    return dict(training_launched=bool(allow_training),
                pending_jobs=sum(not j.get('reuse', False) and
                                 not (Path(j.get('directory', '.')) / 'complete.json').exists()
                                 for j in record['jobs']))


def analytic_predictions(task, data, matrix, mechanism):
    """Existing original scorers, including undefined supports and fixed LCA."""
    from .experience_evaluation import static_items
    if mechanism in ('raw_overlap', 'weighted_overlap'):
        return static_items(task, data, matrix, mechanism)
    if mechanism != 'exact':
        raise ValueError('Unknown analytic mechanism')
    from .experience_math import Experience, InferenceAdapter
    from .hybrid_improvements_application import analytic_task_predictions
    adapter = InferenceAdapter(Experience(matrix.values), 'actual', 1e-7)
    if task != 'context':
        return analytic_task_predictions(task, data, adapter, matrix.index.tolist())[0]
    from iscci_validation.behavior import item_table
    from iscci_validation.simulations import model_similarity_context_predictions
    items, _ = item_table(task, data)
    names = matrix.index.tolist()
    values = []
    for _, row in items.iterrows():
        supports = [[names.index(row['Premise 1']), names.index(row[col])]
                    for col in ('Conclusion 1', 'Conclusion 2', 'Distractor 1', 'Distractor 2')]
        valid = all(adapter.experience.infer(s)['status'] == 'defined' for s in supports)
        values.append(model_similarity_context_predictions(row, adapter, names, 20260804)['model_effect']
                      if valid else np.nan)
    items['prediction'] = values
    items['prediction_status'] = np.where(np.isfinite(values), 'defined', 'undefined_drift')
    return items


def query_metrics(prediction, truth, support):
    """Per-episode metrics on a common named query inventory; support excluded."""
    from scipy.special import xlogy
    p, t, s = np.asarray(prediction, float), np.asarray(truth, float), np.asarray(support, int)
    if p.shape != t.shape or len(p) != len(s) or p.ndim != 2:
        raise ValueError('Query predictions/targets/support shape mismatch')
    rows = []
    for i in range(len(p)):
        mask = np.ones(p.shape[1], bool)
        mask[s[i][s[i] < p.shape[1]]] = False
        a, b = p[i, mask], t[i, mask]
        undefined = int((~np.isfinite(a) | ~np.isfinite(b)).sum())
        valid = not undefined and len(a) > 0
        clipped = np.clip(a, 1e-7, 1 - 1e-7)
        loss = -xlogy(b, clipped) - xlogy(1 - b, 1 - clipped)
        oracle = -xlogy(b, b) - xlogy(1 - b, 1 - b)
        rows.append(dict(item_id=f'episode{i}', cluster_id=f'episode{i}',
                         query_count=len(a), undefined_queries=undefined,
                         brier=float(np.mean((a - b)**2 + b * (1 - b))) if valid else np.nan,
                         brier_excess=float(np.mean((a - b)**2)) if valid else np.nan,
                         log_loss=float(np.mean(loss)) if valid else np.nan,
                         log_loss_excess=float(np.mean(loss - oracle)) if valid else np.nan,
                         calibration_bias=float(np.mean(a - b)) if valid else np.nan))
    return pd.DataFrame(rows)


def _cached_file(path, checkpoint=None):
    """Reuse only hash-recorded predictions from completed historical leaves."""
    path = Path(path)
    if not path.exists():
        return None
    candidates = [path.parent / 'complete.json', path.with_name(path.name.replace('.csv.gz', '.json'))]
    for marker in candidates:
        if not marker.exists():
            continue
        record = _study().read(marker)
        if str(path) not in record.get('files', {}):
            continue
        verify_sources({str(path): record['files'][str(path)]})
        if checkpoint and record.get('checkpoint_sha256', io.sha(Path(checkpoint))) != io.sha(Path(checkpoint)):
            raise ValueError('Cached prediction checkpoint changed')
        return path
    return None


def _readout_sources(model):
    root = _study().ROOT
    native = []
    if model.get('native_items'):
        native.append(Path(model['native_items']))
    native.append(root / 'artifacts/hybrid_improvements_20261210_v1/evaluation' / model['id'] / 'native/items.csv.gz')
    explicit = [root / 'artifacts/hybrid_improvements_20261210_v1/application' / model['id'] / 'Q1_explicit/items.csv.gz',
                root / 'artifacts/computational_foundations_20261210_v1/localization' / model['id'] / 'hybrid_items.csv.gz']
    return {key: next((p for p in (_cached_file(p, model['checkpoint']) for p in paths) if p), None)
            for key, paths in [('native', native), ('explicit', explicit)]}


def _annotate(frame, model, mechanism):
    frame = frame.copy()
    for key in ('environment', 'family', 'draw', 'seed', 'stage'):
        frame[key] = model[key]
    frame['mechanism'] = mechanism
    return frame


def _analytic(record):
    from .unified_evaluation import _tasks
    study = _study()
    output, _ = _locations()
    for e in record['environments']:
        env = ALIASES.get(e['id'], e['id'])
        meta = dict(environment=env, family=ALIASES.get(e['family'], e['family']),
                    draw=e['draw'], seed=-1, stage='context_analytic')
        for mechanism in MECHANISMS[:3]:
            folder = output / 'analytic' / env / mechanism
            if study.done(folder):
                continue
            study.budget()
            old_label = 'actual' if mechanism == 'exact' else mechanism
            cached = _cached_file(study.ROOT / 'reports/causal_environments_20261210_v1/predictions' /
                                  e['id'] / (old_label + '.csv.gz'))
            matrix = pd.read_csv(e['context']['path'], index_col=0)
            if cached:
                items = pd.read_csv(cached, low_memory=False)
                source = {str(cached): io.sha(cached)}
            else:
                items = pd.concat([analytic_predictions(task, data, matrix, mechanism)
                                   for task, data in _tasks('common').items()], ignore_index=True)
                source = {e['context']['path']: e['context']['sha256']}
            _annotate(items, meta, mechanism).to_csv(folder / 'items.csv.gz', index=False)
            io.freeze(folder / 'inputs.json', dict(sources=source, reused=bool(cached)))
            study.finish(folder)


def evaluate(job, record=None):
    """Evaluate a verified checkpoint without writing into historical leaves."""
    import torch
    from .unified_evaluation import _tasks
    from .hybrid_improvements_readouts import QueryAdapter, episodes, probabilities, exact_probabilities
    from .hybrid_improvements_application import scorer_parity
    from .unified_expansion import previous
    from iscci_validation.behavior import predict_task
    from scipy.special import xlogy
    study = _study()
    record = prepare() if record is None else record
    if isinstance(job, str):
        job = next(j for j in record['models'] + record['jobs'] if j['id'] == job)
    if job.get('reuse'):
        job = next(m for m in record['models'] if m['id'] == job['reused_id'])
    output, _ = _locations()
    folder = output / 'evaluation' / job['id']
    if study.done(folder):
        return
    study.budget()
    torch.set_num_threads(1)
    model, matrix = _validated_model(job)
    sources = _readout_sources(job)
    tasks = None
    before = io.sha(Path(job['checkpoint']))
    inputs = {job['checkpoint']: before, job['matrix']: io.sha(Path(job['matrix']))}
    for label in ('native', 'explicit'):
        mechanism = job['representation'] + 'CI' if label == 'native' else 'explicit_' + job['representation']
        if sources[label]:
            items = pd.read_csv(sources[label], low_memory=False)
            inputs[str(sources[label])] = io.sha(sources[label])
        else:
            tasks = _tasks('common') if tasks is None else tasks
            adapter = model if label == 'native' else QueryAdapter(model, matrix.values,
                                                                   matrix.columns.tolist(), matrix.columns.tolist())
            frames = []
            for task, data in tasks.items():
                items, trials = predict_task(task, data, adapter, matrix.index.tolist(), 20260804)
                frames.append(items)
            items = pd.concat(frames, ignore_index=True)
            parity = scorer_parity(adapter, tasks, matrix.index.tolist(), previous.previous.UPSTREAM)
            if not parity.passed.all():
                raise ValueError('Original scorer parity failed')
            parity.to_csv(folder / (label + '_scorer_parity.csv'), index=False)
        _annotate(items, job, mechanism).to_csv(folder / (label + '_items.csv.gz'), index=False)
    # A common B0 episode bank and target are used in every B-family model.
    # Own-context exact diagnostics are retained separately, never substituted
    # for common-distribution outcomes in a direct interaction.
    base = next(e for e in record['environments'] if e['id'] == 'B0')
    is_b = job['family'] in ('B0', 'B1', 'B2', 'B_reference_random')
    bank = pd.read_csv(base['context']['path'], index_col=0) if is_b else matrix
    support, generating, _ = episodes(bank.values, study.config()['readout_test_episodes'], 20261213)
    exact = exact_probabilities(bank.values, support)
    target = exact @ bank.values.T
    posterior, _, native = probabilities(model, support, matrix.values)
    own_exact = exact_probabilities(matrix.values, support)
    explicit = posterior @ matrix.values.T
    rows = []
    for label, values in [('native', native), ('explicit', explicit)]:
        mechanism = job['representation'] + 'CI' if label == 'native' else 'explicit_' + job['representation']
        metrics = query_metrics(values, target, support)
        metrics['own_context_kl'] = np.sum(xlogy(own_exact, np.maximum(own_exact, 1e-30) /
                                                np.maximum(posterior, 1e-30)), axis=1)
        metrics['evaluation_distribution'] = 'common_B0' if is_b else job['family']
        rows.append(_annotate(metrics, job, mechanism))
    pd.concat(rows, ignore_index=True).to_csv(folder / 'query_metrics.csv.gz', index=False)
    np.savez_compressed(folder / 'common_query_predictions.npz', support=support,
                        generating_feature=generating, object_ids=np.asarray(matrix.index, str),
                        feature_ids=np.asarray(matrix.columns, str), posterior=posterior,
                        own_exact=own_exact, common_target=target, native=native, explicit=explicit)
    if io.sha(Path(job['checkpoint'])) != before:
        raise ValueError('Reference checkpoint mutated')
    io.freeze(folder / 'inputs.json', dict(sources=inputs))
    study.finish(folder)
    study.budget()


def offline(record=None):
    """Broad cheap analytics, reused predictions, and frozen-model diagnostics."""
    record = prepare() if record is None else record
    verify_sources(record['sources'])
    _analytic(record)
    for job in record['models']:
        evaluate(job, record)
    for job in record['jobs']:
        if not job['reuse'] and (Path(job['directory']) / 'complete.json').exists():
            if _study().done(job['directory']):
                evaluate(job, record)


def _cell(family, mechanism, stage):
    return '|'.join((family, mechanism, stage))


def planned_contrasts():
    """Outcome-independent estimands, not differences between p-values."""
    result = []
    def add(ident, kind, coefficients, **meta):
        result.append(dict(contrast=ident, interaction_family=kind, coefficients=coefficients, **meta))
    for family in ('B1', 'B2'):
        for other in ('PCA64CI', 'SVD64CI', 'explicit_ISC64'):
            for stage in (STAGES if other != 'SVD64CI' else ('CI',)):
                coeff = {_cell(family, other, stage): 1, _cell('B0', other, 'reference'): -1,
                         _cell(family, 'ISC64CI', stage): -1, _cell('B0', 'ISC64CI', 'reference'): 1}
                add(f'{family}_{other}_{stage}', 'environment_x_mechanism', coeff,
                    family=family, mechanism=other, stage=stage)
        for mechanism in ('ISC64CI', 'PCA64CI', 'explicit_ISC64'):
            for left, right in [('ISC', 'CI'), ('BOTH', 'CI')]:
                add(f'{family}_{mechanism}_{left}_vs_{right}', 'environment_x_stage',
                    {_cell(family, mechanism, left): 1, _cell(family, mechanism, right): -1},
                    family=family, mechanism=mechanism, stage=left + '-' + right)
            add(f'{family}_{mechanism}_factorial', 'semantic_x_context',
                {_cell(family, mechanism, 'BOTH'): 1, _cell(family, mechanism, 'ISC'): -1,
                 _cell(family, mechanism, 'CI'): -1, _cell('B0', mechanism, 'reference'): 1},
                family=family, mechanism=mechanism, stage='factorial')
        coeff = {}
        for mechanism, sign in [('PCA64CI', 1), ('ISC64CI', -1)]:
            for stage, weight in [('BOTH', 1), ('ISC', -1), ('CI', -1)]:
                coeff[_cell(family, mechanism, stage)] = sign * weight
            coeff[_cell('B0', mechanism, 'reference')] = sign
        add(f'{family}_PCA_native_factorial', 'environment_x_mechanism_x_stage', coeff,
            family=family, mechanism='PCA64CI-ISC64CI', stage='factorial')
        for mechanism in ('raw_overlap', 'weighted_overlap'):
            add(f'{family}_{mechanism}_vs_exact', 'environment_x_mechanism',
                {_cell(family, mechanism, 'context_analytic'): 1,
                 _cell('B0', mechanism, 'context_analytic'): -1,
                 _cell(family, 'exact', 'context_analytic'): -1,
                 _cell('B0', 'exact', 'context_analytic'): 1},
                family=family, mechanism=mechanism + '-exact', stage='context_analytic')
    return result


def analyze(record=None):
    """Report direct interactions and missing cells; never rank macro scores."""
    record = prepare() if record is None else record
    study = _study()
    output, report = _locations()
    files = list((output / 'analytic').glob('*/*/items.csv.gz'))
    files += list((output / 'evaluation').glob('*/native_items.csv.gz'))
    files += list((output / 'evaluation').glob('*/explicit_items.csv.gz'))
    frames, computational = [], []
    for path in files:
        if not (path.parent / 'complete.json').exists():
            continue
        if not study.done(path.parent):
            continue
        verify_sources(study.read(path.parent / 'inputs.json')['sources'])
        frames.append(pd.read_csv(path, low_memory=False))
    for path in (output / 'evaluation').glob('*/query_metrics.csv.gz'):
        if (path.parent / 'complete.json').exists() and study.done(path.parent):
            frame = pd.read_csv(path)
            frame = frame[frame.evaluation_distribution.eq('common_B0')]
            for metric in ('brier_excess', 'brier', 'log_loss', 'log_loss_excess', 'calibration_bias'):
                values = frame.copy()
                values['prediction'] = values[metric]
                values['human'] = 0.
                values['paper_selected'] = True
                values['task'] = 'computational'
                values['dataset'] = metric
                computational.append(values)
    if not frames:
        return
    behavioral = pd.concat(frames, ignore_index=True)
    group = ['family', 'mechanism', 'stage', 'draw', 'seed', 'task', 'dataset']
    coverage = behavioral.groupby(group, dropna=False).prediction.agg(
        total_items='size', defined_items=lambda v: int(np.isfinite(v).sum())).reset_index()
    coverage.to_csv(report / 'coverage_observed.csv', index=False)
    rows, pending, cached = [], [], {}
    data = pd.concat([behavioral] + computational, ignore_index=True)
    data['cell'] = [_cell(f, m, s) for f, m, s in data[['family', 'mechanism', 'stage']].itertuples(index=False, name=None)]
    for (task, dataset), part in data[data.task.ne('phenomena')].groupby(['task', 'dataset']):
        item_seed = int(hashlib.sha256((str(task) + str(dataset)).encode()).hexdigest()[:8], 16)
        for design in planned_contrasts():
            for metric in (('mean_prediction',) if task == 'computational' else
                           ('pearson_r', 'paper_statistic', 'mean_prediction')):
                meta = {k: v for k, v in design.items() if k != 'coefficients'}
                meta.update(outcome='computational' if task == 'computational' else 'behavioral',
                            task=task, dataset=dataset, metric=metric)
                try:
                    result, samples = interaction(part, design['coefficients'], metric,
                                                  study.config()['bootstrap_draws'], item_seed=item_seed)
                    # The configured independent intervention/seed inventory is
                    # mandatory for primary conclusions, not silently reduced.
                    if result['environment_draw_ids'] != record['matrix_draws'] or (
                            result['network_seed_ids'] and result['network_seed_ids'] != record['seeds']):
                        raise ValueError('Incomplete prespecified replicate inventory')
                except ValueError as exc:
                    pending.append(dict(**meta, reason=str(exc)))
                    continue
                rows.append({**meta, **result})
                cached[(task, dataset, design['contrast'], metric)] = (result, samples)
    estimates = pd.DataFrame(rows)
    # Correct only defined tests, retaining the prespecified family label.
    from .causal_evaluation import holm
    if not estimates.empty:
        estimates['holm_p'] = estimates.groupby(['outcome', 'interaction_family', 'metric']).p_centered_bootstrap.transform(lambda p: holm(p.to_numpy()))
    estimates.to_csv(report / 'interaction_estimates.csv', index=False)
    pd.DataFrame(pending).to_csv(report / 'pending_contrasts.csv', index=False)
    tasks = []
    # Task-specific contrasts use independent item-cluster draws but the same
    # paired environmental/seed indices. No cross-task item identity is assumed.
    for family in ('B1', 'B2'):
        name = family + '_PCA64CI_CI'
        for left, right in [('similarity', 'induction'), ('asymmetry', 'nonmonotonicity'),
                            ('context', 'thematic')]:
            aa = [(key, value) for key, value in cached.items() if key[0] == left and key[2:] == (name, 'paper_statistic')]
            bb = [(key, value) for key, value in cached.items() if key[0] == right and key[2:] == (name, 'paper_statistic')]
            for akey, (a, av) in aa:
                for bkey, (b, bv) in bb:
                    tasks.append(dict(contrast=name, interaction_family='environment_x_mechanism_x_task',
                                      family=family, mechanism='PCA64CI-ISC64CI', stage='CI',
                                      task_a=left, dataset_a=akey[1], task_b=right, dataset_b=bkey[1],
                                      metric='paper_statistic', **uncertainty(a['estimate'] - b['estimate'], av - bv)))
    pd.DataFrame(tasks).to_csv(report / 'task_interactions.csv', index=False)
    pd.DataFrame([dict(outcome='behavioral', task=t, dataset=d, mean_prediction=float(g.prediction.mean()),
                       interpretation='descriptive_only_no_human_outcome')
                  for (t, d), g in behavioral[behavioral.task.eq('phenomena')].groupby(['task', 'dataset'])]).to_csv(
                      report / 'qualitative_descriptive.csv', index=False)
    io.atomic_json(report / 'status.json', dict(complete=not pending,
                   interaction_rows=len(rows), pending_contrasts=len(pending), training_launched=False))
    write_results(record)


def write_results(record):
    """Numerical report fragment; consume validated tables without refitting."""
    _, report = _locations()
    def read_table(name):
        path = report / name
        if not path.exists():
            return pd.DataFrame()
        try:
            return pd.read_csv(path)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()
    estimates = read_table('interaction_estimates.csv')
    pending = read_table('pending_contrasts.csv')
    forecast = record['resource_forecast']
    text = ['# Environment by Mechanism Results', '',
            'The design was frozen before these human outcomes were read. Historical inputs and results remain unchanged.', '',
            f"The minimal extension has {forecast['new_ci_fits']} new CI fits and {forecast['reused_ci_cells']} reused cells; no new ISC training. "
            f"The forecast is {forecast['estimated_cpu_hours']:.3f} CPU-hours (2x timing allowance; evaluation time excluded) and "
            f"{forecast['estimated_disk_bytes'] / 1e9:.3f} GB including fit/evaluation storage allowances. These are shares of the study-wide ceilings.", '',
            f'Completed direct-contrast rows: {len(estimates)}. Unavailable contrast/metric rows: {len(pending)}. '
            'An unavailable row is not evidence of a null interaction. SVD ISC-only and combined interventions are prespecified deferrals, not failures.', '']
    if not estimates.empty:
        primary = estimates[estimates.outcome.eq('behavioral') &
                            estimates.interaction_family.eq('environment_x_mechanism') &
                            estimates.metric.eq('paper_statistic') & estimates.stage.eq('CI') &
                            estimates.mechanism.isin(['PCA64CI', 'SVD64CI', 'explicit_ISC64'])]
        primary = primary.sort_values(['family', 'mechanism', 'task', 'dataset'])
        columns = ['family', 'mechanism', 'task', 'dataset', 'estimate', 'ci_low', 'ci_high',
                   'shared_items', 'finite_replicates', 'requested_replicates']
        text += ['## Direct Behavioral Interactions', '',
                 'Estimate = (null_other - B0_other) - (null_native - B0_native), using the original paper statistic. '
                 'Positive values mean a more positive environmental effect for the named mechanism, not necessarily better human prediction. '
                 'Rows are in prespecified family/mechanism/task order, not selected by effect or significance.', '']
        text += [primary[columns].to_markdown(index=False, floatfmt='.6g') if len(primary) else
                 'No complete primary behavioral mechanism comparison is available yet.', '']
        finite = estimates[np.isfinite(estimates.estimate)]
        text += [f'Defined observed estimates: {len(finite)} / {len(estimates)}. '
                 f'Undefined observed estimates: {len(estimates) - len(finite)}. '
                 'Undefined observed estimates have no inferential p-value or interval. '
                 'Finite bootstrap denominators and maximum/shared-defined coverage remain in the CSV.', '']
    if not pending.empty:
        reasons = pending.reason.value_counts().rename_axis('reason').reset_index(name='rows')
        text += ['## Limitations and Pending Cells', '', reasons.to_markdown(index=False), '',
                 'Untrained PCA/SVD cells block the corresponding stage/factorial conclusions. '
                 'No interactions are inferred from differences in significance. Constant human responses, undefined exact supports, '
                 'and incompatible static context effects can independently prevent inference. '
                 'Aggregate rankings do not establish mechanism-specific dependencies.', '']
    text += ['## Figure 6 Inputs', '',
             '`interaction_estimates.csv`: family, mechanism, stage, task, dataset, metric, estimate, ci_low, ci_high, '
             'shared_items, finite_replicates, requested_replicates, interaction_family, outcome. '
             'Use environment_x_mechanism rows for the primary interaction plot, faceted by task/dataset; do not average correlations across datasets.', '',
             '`task_interactions.csv` contains direct task-moderation estimates and intervals. '
             '`coverage_observed.csv`, `coverage_audit.csv`, and `pending_contrasts.csv` distinguish maximum coverage, '
             'verified checkpoints, planned cells, and unavailable inferences. No plotting is performed by C.', '']
    (report / 'RESULTS.md').write_text('\n'.join(text))
