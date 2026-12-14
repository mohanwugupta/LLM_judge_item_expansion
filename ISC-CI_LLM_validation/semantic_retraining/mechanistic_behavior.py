"""Original human outcomes with paired crossed-noise/seed/cluster uncertainty."""
from pathlib import Path
import numpy as np
import pandas as pd
from . import mechanistic_study as study
from .experience_evaluation import bootstrap_weights
from .foundations_completion_math import stable_weighted_statistics
from .environment_interactions_controls import bootstrap_summary, correct_families
from leuven_expansion import stage1_collection as io


def paired_behavior(frame, a, b, metric='pearson_r', draws=2000, seed=202612204):
    keys = ['training_draw', 'evaluation_draw', 'seed']
    sides = [frame[frame.mechanism.eq(m)] for m in [a, b]]
    cells = [list(f.groupby(keys, sort=True)) for f in sides]
    if not all(cells) or [k for k, _ in cells[0]] != [k for k, _ in cells[1]]:
        raise ValueError('Paired training/evaluation draws and model seeds required')
    ids = set(cells[0][0][1].item_id.astype(str))
    for side in cells:
        for _, part in side:
            if part.item_id.duplicated().any():
                raise ValueError('Duplicate human item within a model/noise cell')
            ids &= set(part.loc[np.isfinite(part.human+part.prediction), 'item_id'].astype(str))
    if len(ids) < 3:
        return dict(bootstrap_summary(np.nan, []), difference=np.nan, paired_items=len(ids), status='insufficient_shared_defined_items')
    ids = sorted(ids)
    align = lambda p: p.assign(item_id=p.item_id.astype(str)).set_index('item_id').loc[ids].reset_index()
    reference = align(cells[0][0][1]); weights = bootstrap_weights(reference, draws, seed)
    axes = [sorted(frame[k].unique()) for k in keys]; shape = tuple(map(len, axes))
    if [k for k, _ in cells[0]] != list(__import__('itertools').product(*axes)):
        raise ValueError('Incomplete crossed human evaluation design')
    values = []; points = []
    for side in cells:
        samples = []; observed = []
        for _, p in side:
            p = align(p)
            if not np.array_equal(p.cluster_id.astype(str), reference.cluster_id.astype(str)) or not np.allclose(p.human, reference.human):
                raise ValueError('Human observation/cluster identity changed across mechanisms')
            if metric == 'mean_prediction':
                samples.append(weights@p.prediction.to_numpy()/weights.sum(1)); observed.append(p.prediction.mean())
            else:
                samples.append(stable_weighted_statistics(p, weights)[metric])
                observed.append(stable_weighted_statistics(p, np.ones((1, len(p))))[metric][0])
        values.append(np.array(samples).reshape(*shape, draws)); points.append(float(np.mean(observed)))
    delta = values[0]-values[1]; rng = np.random.default_rng(seed+1); sample = []
    for i in range(draws):
        chosen = [rng.integers(n, size=n) for n in shape]
        sample.append(float(delta[..., i][np.ix_(*chosen)].mean()))
    observed = points[0]-points[1]
    return dict(bootstrap_summary(observed, sample), difference=observed, a_mean=points[0], b_mean=points[1],
                paired_items=len(ids), human_clusters=reference.cluster_id.nunique(),
                training_corruption_draws=shape[0], evaluation_corruption_draws=shape[1], model_seeds=shape[2],
                noise_draws_crossed_not_flattened=True, metric=metric, a=a, b=b)


def _read(path):
    columns = ['task', 'dataset', 'item_id', 'cluster_id', 'human', 'prediction', 'paper_selected']
    return pd.read_csv(path, usecols=columns, dtype={'item_id': str, 'cluster_id': str})


def select_native_reference(frame, reference):
    result = frame[frame.family.eq(reference['environment']+'_ISC64_Q0_native') & frame.seed.eq(reference['seed'])].copy()
    if result.empty or result.duplicated(['task', 'dataset', 'item_id']).any():
        raise ValueError('Missing or duplicated exact native reference condition/seed')
    return result


def native_behavior(reference):
    """Reuse original saved predictions, not refit or recompute the anchor."""
    folder = study.OUTPUT/'B/native_behavior'/reference['id']
    if study.done(folder):
        return folder/'items.csv.gz'
    original = study.ROOT/'reports/causal_environments_20261210_v1/neural'/reference['id']/'items.csv.gz'
    if original.exists():
        marker = study.read(original.parent/'complete.json')
        if marker['files'].get(str(original)) != io.sha(original):
            raise ValueError('Historical native prediction hash changed')
        frame = _read(original)
    else:
        from .unified_expansion import locations
        original = locations()[1]/'behavior/common_all_items.csv.gz'
        selected = []
        for chunk in pd.read_csv(original, chunksize=25000):
            part = chunk[chunk.condition.eq(reference['id'].rsplit('_seed', 1)[0]) & chunk.seed.eq(reference['seed'])]
            if len(part):
                selected.append(part)
        if not selected:
            raise ValueError('Original native predictions unavailable; do not invent baseline')
        frame = pd.concat(selected, ignore_index=True)
    frame['family'] = reference['environment']+'_ISC64_Q0_native'; frame['seed'] = reference['seed']
    frame = select_native_reference(frame, reference)
    frame.to_csv(folder/'items.csv.gz', index=False)
    io.freeze(folder/'reuse.json', dict(predictions=str(original), prediction_sha256=io.sha(original),
        checkpoint=reference['checkpoint'], checkpoint_sha256=io.sha(Path(reference['checkpoint'])),
        original_predictions_reused=True, native_fit_or_behavioral_recomputation=False))
    study.finish(folder); return folder/'items.csv.gz'


def _groups():
    """Yield small registered analysis families, never a multi-million-row table."""
    from . import mechanistic_noise as noise, mechanistic_context as context, mechanistic_integration as integration
    for env in ['human_original', 'human_unified', 'v6', 'nova']:
        for regime in ['adaptation', 'transfer']:
            for family, level in [('N0', -1), ('N3', 1), ('N6', 1)]:
                jobs = [j for j in noise.jobs() if j['environment'] == env and j['posterior'] == 'learned' and
                        j['family'] == family and j['level'] == level]
                if regime == 'transfer':
                    jobs = [target for job in jobs for target in noise.transfer_jobs(job)]
                frames = []
                for j in jobs:
                    folder = study.OUTPUT/'B/evaluation'/regime/'passes80'/j['id']
                    paths = list(folder.glob('test_draw*/behavior/*/items.csv.gz'))
                    for p in paths:
                        frame = _read(p); frame['seed'] = j['seed']; frame['mechanism'] = p.parent.name
                        frame['training_draw'] = j['corruption_draw']
                        frame['evaluation_draw'] = int(p.parents[2].name.removeprefix('test_draw'))
                        frames.append(frame)
                    if paths:
                        reference = next(r for r in noise.prepare()['references'] if r['id'] == j['reference_id'])
                        base = _read(native_behavior(reference))
                        for draw in sorted({int(p.parents[2].name.removeprefix('test_draw')) for p in paths}):
                            anchor = base.copy(); anchor['mechanism'] = 'M0'; anchor['seed'] = j['seed']
                            anchor['training_draw'] = j['corruption_draw']; anchor['evaluation_draw'] = draw
                            frames.append(anchor)
                if frames:
                    yield dict(workstream='B', environment=env, regime=regime, family=family, level=level), pd.concat(frames, ignore_index=True), [('M3', 'M1'), ('M3', 'M4'), ('M4', 'M1'), ('M5', 'M1'), ('M1', 'M0'), ('M3', 'M0')]
    for env in study.config()['primary_environments']:
        frames = []
        for j in context.readout_jobs():
            if j['environment'] == env:
                p = Path(j['directory'])/'behavior/items.csv.gz'
                if p.exists():
                    frame = _read(p); frame['seed'] = j['seed']; frame['mechanism'] = j['kind']
                    frame['training_draw'] = -1; frame['evaluation_draw'] = -1; frames.append(frame)
        if frames:
            for ref in noise.prepare()['references']:
                if ref['environment'] != env:
                    continue
                frame = _read(native_behavior(ref)); frame['seed'] = ref['seed']; frame['mechanism'] = 'native'
                frame['training_draw'] = -1; frame['evaluation_draw'] = -1; frames.append(frame)
                job = next(j for j in noise.jobs() if j['reference_id'] == ref['id'] and j['family'] == 'N0' and j['posterior'] == 'learned')
                path = study.OUTPUT/'B/evaluation/adaptation/passes80'/job['id']/'test_draw-1/behavior/M1/items.csv.gz'
                frame = _read(path); frame['seed'] = ref['seed']; frame['mechanism'] = 'analytic'
                frame['training_draw'] = -1; frame['evaluation_draw'] = -1; frames.append(frame)
        if frames:
            yield dict(workstream='C', environment=env, regime='matched_query', family='hidden_label', level=-1), pd.concat(frames, ignore_index=True), [('hidden', 'label'), ('hidden', 'native'), ('label', 'native'), ('hidden', 'analytic')]
    path = study.OUTPUT/'D/manifest.json'
    if path.exists():
        record = study.read(path)
        for env in study.config()['primary_environments']:
            for condition in ['R0', 'R5_PCA64', 'R6_SVD64']+record['selected']:
                frames = []
                for j in record['jobs']:
                    if j['environment'] != env or j['condition'] != condition:
                        continue
                    base = Path(j['directory']); paths = list((base/'common_context/behavior').glob('*/items.csv.gz'))
                    native = base/'native_end_to_end/behavior/items.csv.gz'
                    if native.exists():
                        paths.append(native)
                    for p in paths:
                        frame = _read(p); frame['seed'] = j['seed']
                        frame['mechanism'] = 'native' if p == native else p.parent.name
                        frame['training_draw'] = -1; frame['evaluation_draw'] = -1; frames.append(frame)
                if frames:
                    yield dict(workstream='D', environment=env, regime='integrated', family=condition, level=-1), pd.concat(frames, ignore_index=True), [('learned', 'analytic'), ('corrected', 'analytic'), ('native', 'analytic')]


def run():
    from iscci_validation.behavior import metrics_for_items, cross_validated_mapping
    folder = study.OUTPUT/'behavior_statistics'
    if study.done(folder):
        return
    summaries = []; comparisons = []; coverage = []
    for metadata, frame, contrasts in _groups():
        for (task, dataset), part in frame[frame.task.ne('phenomena')].groupby(['task', 'dataset']):
            for key, replicate in part.groupby(['mechanism', 'training_draw', 'evaluation_draw', 'seed']):
                finite = replicate[np.isfinite(replicate.prediction+replicate.human)]
                coverage.append(dict(**metadata, task=task, dataset=dataset, mechanism=key[0], training_draw=key[1],
                    evaluation_draw=key[2], seed=key[3], items=len(replicate), defined=len(finite)))
                if len(finite) >= 3:
                    summaries.append(dict(**metadata, task=task, dataset=dataset, mechanism=key[0], training_draw=key[1],
                        evaluation_draw=key[2], seed=key[3], **metrics_for_items(cross_validated_mapping(finite, 5))))
            for a, b in contrasts:
                if not {a, b} <= set(part.mechanism):
                    continue
                for metric in ['pearson_r', 'paper_statistic', 'mean_prediction']:
                    result = paired_behavior(part[part.mechanism.isin([a, b])], a, b, metric, study.config()['bootstrap_draws'])
                    comparisons.append(dict(**metadata, task=task, dataset=dataset, a=a, b=b, metric=metric,
                        **{k: v for k, v in result.items() if k not in ['a', 'b', 'metric']}))
            study.budget()
    destination = study.REPORT/'behavior'; destination.mkdir(exist_ok=True)
    pd.DataFrame(summaries).to_csv(destination/'per_seed_statistics.csv', index=False)
    pd.DataFrame(coverage).to_csv(destination/'coverage.csv', index=False)
    table = pd.DataFrame(comparisons)
    if len(table):
        table = correct_families(table, ['workstream', 'regime', 'task', 'metric'])
    table.to_csv(destination/'paired_contrasts.csv', index=False)
    study.finish(folder, extra_files=list(destination.glob('*.csv')),
        mapping='existing five-fold cross-validated rating-scale mapping; no in-sample fit',
        no_human_optimization=True, noise_axes='training/evaluation independently crossed; seed/cluster paired')
