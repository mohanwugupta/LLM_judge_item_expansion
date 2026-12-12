"""Read-only saved-output statistics for A and the final four-seed E3 report.

This sidecar never prepares, evaluates, or fits a model. It only writes new
report tables and their provenance; all A/E and historical inputs stay intact.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from leuven_expansion import stage1_collection as io
from . import environment_interactions_study as study
from .environment_interactions_controls import (
    bootstrap_summary, computational_bootstrap, correct_families,
    outcome_inventory, readout_jobs,
)
from .environment_interactions_mechanisms import interaction

SEEDS = (0, 1, 2, 3)
DISTRIBUTIONS = ('own', 'common_uniform')
METRICS = ('excess_brier', 'excess_logloss', 'context_kl',
           'own_prior_excess_brier', 'own_prior_excess_logloss')
PAIRS = (('native', 'uniform_native'), ('explicit', 'native'),
         ('explicit', 'uniform_explicit'),
         ('uniform_posterior_reweighted', 'uniform_explicit'),
         ('explicit', 'uniform_posterior_reweighted'))
BEHAVIOR_METRICS = ('pearson_r', 'paper_statistic', 'mean_prediction')
ITEM_COLUMNS = ['family', 'draw', 'seed', 'task', 'dataset', 'item_id',
                'cluster_id', 'human', 'prediction', 'paper_selected']


def _family(policy):
    return policy.rsplit('_shuffled', 1)[0]+'_shuffled' if '_shuffled' in policy else policy


def sampling_groups(manifest):
    """Use explicit manifest identities; fixed policies never become three draws."""
    grouped = {}
    ids = set()
    for job in manifest['jobs']:
        if job['id'] in ids:
            raise ValueError('Duplicate sampling job identity')
        ids.add(job['id'])
        policy, draw, seed = job['policy'], int(job['draw']), int(job['seed'])
        shuffled = '_shuffled' in policy
        if (not shuffled and draw != -1) or (shuffled and (draw not in [0, 1, 2] or policy.rsplit('_shuffled', 1)[1] != str(draw))):
            raise ValueError('Policy/prior draw identity mismatch')
        if seed not in SEEDS:
            raise ValueError('Unexpected paired network seed')
        key = (job['environment'], _family(policy))
        grouped.setdefault(key, []).append(job)
    result = []
    for (environment, policy), jobs in sorted(grouped.items()):
        draws = [0, 1, 2] if policy.endswith('_shuffled') else [-1]
        units = [(j['draw'], j['seed']) for j in jobs]
        expected = [(d, s) for d in draws for s in SEEDS]
        if sorted(units) != expected:
            raise ValueError('Incomplete or duplicate manifest prior draw/seed grid')
        result.append(dict(environment=environment, policy=policy, draw_ids=draws,
                           seed_ids=list(SEEDS), jobs=sorted(jobs, key=lambda j: (j['draw'], j['seed']))))
    return result


def _layout(frame, distribution):
    part = frame if distribution is None else frame[frame.evaluation_distribution.eq(distribution)]
    if part.empty:
        raise ValueError('Missing evaluation episode distribution')
    columns = [c for c in ['generating_feature', 'support_count'] if c in part]
    for column in columns:
        if part.groupby('episode')[column].nunique(dropna=False).gt(1).any():
            raise ValueError('Within-episode identity mismatch: '+column)
    return part[['episode']+columns].drop_duplicates().sort_values('episode').reset_index(drop=True)


def episode_difference(frame, a, b, metric, distribution=None):
    """Join paired mechanisms by episode identity, separately within each sampler."""
    data = frame if distribution is None else frame[frame.evaluation_distribution.eq(distribution)]
    if data.duplicated(['mechanism', 'episode']).any():
        raise ValueError('Duplicate mechanism episode identity')
    sides = [data[data.mechanism.eq(name)].set_index('episode') for name in [a, b]]
    if any(side.index.duplicated().any() for side in sides):
        raise ValueError('Duplicate mechanism episode identity')
    if not len(sides[0]) or set(sides[0].index) != set(sides[1].index):
        raise ValueError('Unpaired evaluation episode inventory')
    ids = sorted(sides[0].index)
    return np.asarray(ids), sides[0].loc[ids, metric].to_numpy(float)-sides[1].loc[ids, metric].to_numpy(float)


def _pending(status, draws):
    return dict(bootstrap_summary(np.nan, np.full(draws, np.nan)), difference=np.nan, status=status,
                matrix_draws=0, model_seeds=0, episodes=0, undefined_observations=0)


def _paired_cube(group, loaded, a, b, metric, distribution, draws):
    available = [j for j in group['jobs'] if j['id'] in loaded]
    if len(available) != len(group['jobs']):
        return dict(_pending('missing_job', draws), available_models=len(available))
    bydraw = {}
    for d in group['draw_ids']:
        rows, reference_layout, reference_trace, reference_ids = [], None, None, None
        for job in [j for j in available if j['draw'] == d]:
            frame = loaded[job['id']]
            layout = _layout(frame, distribution)
            ids, delta = episode_difference(frame, a, b, metric, distribution)
            if reference_ids is not None and not np.array_equal(reference_ids, ids):
                raise ValueError('Cross-seed episode inventory mismatch')
            if reference_layout is not None and not reference_layout.equals(layout):
                raise ValueError('Cross-seed episode identity mismatch')
            trace = frame.attrs.get('episode_identity', {}).get(distribution)
            if reference_trace is not None and trace != reference_trace:
                raise ValueError('Cross-seed saved support/generating identity mismatch')
            reference_ids, reference_layout, reference_trace = ids, layout, trace
            rows.append(delta)
        bydraw[d] = np.array(rows)
    result = computational_bootstrap(np.array([bydraw[d] for d in group['draw_ids']]), draws=draws)
    return dict(result, available_models=len(available))


def computational_intervals(manifest, loaded, draws=2000):
    """A paired draw/seed/episode intervals; no conditioning away undefined loss."""
    rows = []
    for group in sampling_groups(manifest):
        for distribution in DISTRIBUTIONS:
            for a, b in PAIRS:
                for metric in METRICS:
                    result = _paired_cube(group, loaded, a, b, metric, distribution, draws)
                    rows.append(dict(environment=group['environment'], policy=group['policy'],
                                     evaluation_distribution=distribution,
                                     target_prior='own_training_prior' if metric.startswith('own_prior_') else 'evaluation_distribution_prior',
                                     a=a, b=b, metric=metric, expected_models=len(group['jobs']),
                                     prior_draw_ids=json.dumps(group['draw_ids']),
                                     independent_prior_draws=len(group['draw_ids']) if group['draw_ids'] != [-1] else 0,
                                     fixed_prior_not_independent_replication=group['draw_ids'] == [-1],
                                     interpretation='negative favors a on the stated distribution and target prior', **result))
    return correct_families(pd.DataFrame(rows), ['evaluation_distribution', 'target_prior', 'metric'])


def _canonical_metadata(frame, original):
    """Use original outcomes; allow only sub-1e-12 CSV numeric roundoff."""
    if frame.empty:
        return frame
    columns = list(frame.columns)
    data = frame.merge(original[['item_id', 'human', 'cluster_id', 'paper_selected']],
                       on='item_id', suffixes=('', '_original'), validate='many_to_one')
    if not np.allclose(data.human, data.human_original, rtol=0, atol=1e-12, equal_nan=True):
        raise ValueError('Original human outcome metadata changed')
    for column in ['cluster_id', 'paper_selected']:
        if not np.array_equal(data[column].to_numpy(), data[column+'_original'].to_numpy()):
            raise ValueError('Original item metadata changed: '+column)
    for column in ['human', 'cluster_id', 'paper_selected']:
        data[column] = data[column+'_original']
    return data[columns]


def _behavior_contrast(frame, coefficients, units, original_items, metric, draws):
    def pending(status, shared=0):
        return dict(_pending(status, draws), shared_items=shared, shared_coverage=shared/original_items,
                    environment_draw_ids='[]', network_seed_ids='[]', maximum_available_items='{}')
    data = frame[frame.family.isin(coefficients)].copy()
    if data.empty or any(data[data.family.eq(c)].empty for c in coefficients):
        return pending('missing_cell')
    for cell, expected in units.items():
        actual = set(map(tuple, data.loc[data.family.eq(cell), ['draw', 'seed']].drop_duplicates().to_numpy()))
        if actual != set(expected):
            return pending('missing_paired_unit')
    data['cell'] = data.family
    try:
        result, samples = interaction(data, coefficients, metric=metric, draws=draws, seed=202612115)
    except ValueError as exc:
        if str(exc) != 'Fewer than three shared-defined items':
            raise
        groups = [g for _, g in data.groupby(['family', 'draw', 'seed'])]
        shared = set.intersection(*[set(g.loc[np.isfinite(g.human) & np.isfinite(g.prediction), 'item_id']) for g in groups])
        return pending('insufficient_shared_items', len(shared))
    observed = result.pop('estimate')
    result.pop('metric')
    result.update(bootstrap_summary(observed, samples))
    result.update(difference=observed, model_seeds=len(result['network_seed_ids']),
                  matrix_draws=len(result['environment_draw_ids']) or 1,
                  shared_coverage=result['shared_items']/original_items,
                  maximum_available_items=json.dumps(result['maximum_available_items'], sort_keys=True),
                  environment_draw_ids=json.dumps(result['environment_draw_ids']),
                  network_seed_ids=json.dumps(result['network_seed_ids']))
    return result


def prior_mechanism_interactions(frame, manifest, inventory=None, draws=2000):
    """(native policy-native uniform) - (exact policy-exact uniform), directly."""
    inventory = outcome_inventory() if inventory is None else inventory
    rows = []
    for group in sampling_groups(manifest):
        environment, policy = group['environment'], group['policy']
        native = f'A_{environment}_{policy}_native'
        uniform = f'A_{environment}_A0_uniform_native'
        exact = f'A_exact_{environment}_{policy}'
        exact_uniform = f'A_exact_{environment}_A0_uniform'
        coefficients = {native: 1, uniform: -1, exact: -1, exact_uniform: 1}
        units = {native: [(d, s) for d in group['draw_ids'] for s in SEEDS],
                 uniform: [(-1, s) for s in SEEDS], exact: [(d, -1) for d in group['draw_ids']],
                 exact_uniform: [(-1, -1)]}
        for (task, dataset), original in inventory.groupby(['task', 'dataset'], observed=True):
            data = frame[frame.task.eq(task) & frame.dataset.eq(dataset) & frame.item_id.isin(original.item_id)] if len(frame) else frame
            data = _canonical_metadata(data[data.family.isin(coefficients)], original)
            for metric in BEHAVIOR_METRICS:
                r = _behavior_contrast(data, coefficients, units, len(original), metric, draws)
                rows.append(dict(environment=environment, policy=policy, task=task, dataset=dataset,
                                 metric=metric, original_items=len(original),
                                 contrast='(native_policy-native_uniform)-(exact_policy-exact_uniform)',
                                 coefficients=json.dumps(coefficients, sort_keys=True), **r))
    return correct_families(pd.DataFrame(rows), ['task', 'metric'])


def _verify_files(files):
    for filename, digest in files.items():
        if io.sha(Path(filename)) != digest:
            raise ValueError('Saved source hash changed: '+filename)


def _completed(folder):
    marker = Path(folder)/'complete.json'
    if not marker.exists():
        return False
    _verify_files(study.read(marker)['files'])
    return True


def _sources(paths):
    return {str(p): io.sha(Path(p)) for p in paths}


def _statistical_code_sources():
    return _sources([Path(__file__), Path(computational_bootstrap.__code__.co_filename),
                     Path(interaction.__code__.co_filename)])


def _trace_identity(path, frame=None, distribution=None):
    import hashlib
    with np.load(path) as z:
        h = hashlib.sha256()
        for name in [k for k in ['support', 'generating'] if k in z]:
            a = np.ascontiguousarray(z[name])
            h.update(str(a.shape).encode()+str(a.dtype).encode()+a.tobytes())
        if frame is not None:
            data = frame if distribution is None else frame[frame.evaluation_distribution.eq(distribution)]
            expected = np.arange(len(z['support']))
            for _, part in data.groupby('mechanism'):
                if sorted(part.episode) != list(expected):
                    raise ValueError('Diagnostic episode IDs do not match saved sampler trace')
                part = part.set_index('episode').loc[expected]
                if 'generating' in z and not np.array_equal(part.generating_feature.to_numpy(), z['generating']):
                    raise ValueError('Diagnostic generating context does not match saved trace')
                if 'truth' in z and 'support_count' in part:
                    count = (z['support'] < z['truth'].shape[1]).sum(1)
                    if not np.array_equal(part.support_count.to_numpy(), count):
                        raise ValueError('Diagnostic support cardinality does not match saved trace')
    return h.hexdigest()


def load_sampling_diagnostics(manifest):
    loaded, sources = {}, {}
    for job in manifest['jobs']:
        folder = study.OUTPUT/'A/evaluation'/job['id']
        if not _completed(folder):
            continue
        path = folder/'query_diagnostics.csv'
        frame = pd.read_csv(path)
        traces = {d: folder/(d+'_predictions.npz') for d in DISTRIBUTIONS}
        frame.attrs['episode_identity'] = {d: _trace_identity(p, frame, d) for d, p in traces.items()}
        loaded[job['id']] = frame
        sources.update(_sources([path, folder/'complete.json']+list(traces.values())))
    return loaded, sources


def _read_items(path, families=None):
    parts = []
    for chunk in pd.read_csv(path, usecols=ITEM_COLUMNS, chunksize=100000):
        part = chunk[chunk.task.ne('phenomena')]
        if families is not None:
            part = part[part.family.isin(families)]
        if len(part):
            parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=ITEM_COLUMNS)


def _save_table(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def run():
    """Invoke after A.summarize(); unfinished inputs yield explicit pending rows."""
    study.budget()
    manifest_path = study.OUTPUT/'A/manifest.json'
    if not manifest_path.exists():
        return dict(status='awaiting_sampling_manifest', completed_jobs=0)
    manifest = study.read(manifest_path)
    loaded, sources = load_sampling_diagnostics(manifest)
    sources.update(_sources([manifest_path]))
    sources.update(_statistical_code_sources())
    draws = study.config()['bootstrap_draws']
    computational = computational_intervals(manifest, loaded, draws)
    path = study.OUTPUT/'A/statistics/all_items.csv.gz'
    ready = path.exists() and _completed(path.parent)
    frame = _read_items(path) if ready else pd.DataFrame(columns=ITEM_COLUMNS)
    if ready:
        sources.update(_sources([path, path.parent/'complete.json']))
    behavioral = prior_mechanism_interactions(frame, manifest, draws=draws)
    report = study.REPORT/'A'
    _save_table(computational, report/'paired_computational_intervals.csv')
    _save_table(behavioral, report/'prior_mechanism_interactions.csv')
    result = dict(status='complete' if ready and len(loaded) == len(manifest['jobs']) else 'awaiting_sampling_outputs',
                  expected_jobs=len(manifest['jobs']), completed_jobs=len(loaded),
                  computational_rows=len(computational), behavioral_rows=len(behavioral),
                  computational_defined=int(np.isfinite(computational.difference).sum()),
                  behavioral_defined=int(np.isfinite(behavioral.difference).sum()), sources=sources,
                  source_code_sha256=io.sha(Path(__file__)), no_model_calls=True, no_input_writes=True)
    _verify_files(sources)
    io.atomic_json(report/'sampling_statistics_provenance.json', result)
    study.budget()
    return result


def _baselines(membership):
    return ['Q0_native', 'Q1_explicit', 'Q3_explicit'] if membership == 'explicit' else ['Q0_native', 'Q2_'+membership, 'Q4_'+membership]


def _readout_groups(jobs):
    groups = {}
    for job in jobs:
        groups.setdefault((job['environment'], job['membership']), []).append(job)
    for key, group in groups.items():
        if sorted(j['seed'] for j in group) != list(SEEDS):
            raise ValueError('Four paired readout seeds required for '+str(key))
    return groups


def independent_computational_intervals(jobs, loaded, convergence, draws=2000):
    rows = []
    for (environment, membership), group in sorted(_readout_groups(jobs).items()):
        grouped = dict(jobs=[dict(j, draw=-1) for j in sorted(group, key=lambda j: j['seed'])], draw_ids=[-1])
        converged = all(convergence.get(j['id'], False) for j in group)
        for baseline in _baselines(membership):
            for metric in ['excess_brier', 'excess_logloss']:
                r = _paired_cube(grouped, loaded, 'E3_'+membership, baseline, metric, None, draws)
                interpretable = converged and np.isfinite(r['difference']) and r['valid_bootstrap_draws'] > 0
                rows.append(dict(environment=environment, membership=membership, a='E3_'+membership, b=baseline,
                                 metric=metric, convergence_pass=converged,
                                 analytical_superiority_interpretable=bool(interpretable), **r))
    return correct_families(pd.DataFrame(rows), ['metric'])


def independent_behavior_intervals(frame, jobs, inventory=None, convergence=None, draws=2000):
    inventory = outcome_inventory() if inventory is None else inventory
    convergence = {} if convergence is None else convergence
    rows = []
    for (environment, membership), group in sorted(_readout_groups(jobs).items()):
        learned = environment+'_ISC64_E3_'+membership
        converged = all(convergence.get(j['id'], False) for j in group)
        for baseline in _baselines(membership):
            old = environment+'_ISC64_'+baseline
            coefficients = {learned: 1, old: -1}
            units = {f: [(-1, s) for s in SEEDS] for f in coefficients}
            for (task, dataset), original in inventory.groupby(['task', 'dataset'], observed=True):
                data = frame[frame.task.eq(task) & frame.dataset.eq(dataset) & frame.item_id.isin(original.item_id)]
                data = _canonical_metadata(data[data.family.isin(coefficients)], original)
                for metric in BEHAVIOR_METRICS:
                    r = _behavior_contrast(data, coefficients, units, len(original), metric, draws)
                    rows.append(dict(environment=environment, membership=membership, a='E3_'+membership,
                                     b=baseline, task=task, dataset=dataset, metric=metric, original_items=len(original),
                                     convergence_pass=converged, analytical_superiority_interpretable=bool(
                                         converged and np.isfinite(r['difference']) and r['valid_bootstrap_draws'] > 0), **r))
    return correct_families(pd.DataFrame(rows), ['task', 'metric'])


def independent_query_summary():
    """Final-report-only E3 aggregation; no final tables until all24 are complete."""
    jobs = readout_jobs()
    complete = [j for j in jobs if _completed(Path(j['directory']))]
    if len(jobs) != 24 or len(complete) != 24:
        return dict(status='awaiting_all_24_readouts', expected_jobs=24, completed_jobs=len(complete))
    expected = {(e, m) for e in ['human_unified', 'v6'] for m in ['explicit', 'known', 'oof']}
    if set(_readout_groups(jobs)) != expected:
        raise ValueError('Unexpected independent readout primary coverage')
    study.budget()
    loaded, convergence, frames, sources = {}, {}, [], {}
    for job in jobs:
        folder = Path(job['directory'])
        _verify_files(study.read(folder/'sources.json'))
        path = folder/'query_diagnostics.csv'
        loaded[job['id']] = pd.read_csv(path)
        # Readout jobs reuse the frozen test supports. Match those, not only row counts.
        loaded[job['id']].attrs['episode_identity'] = {None: _trace_identity(
            folder/'query_predictions.npz', loaded[job['id']])}
        convergence[job['id']] = bool(study.read(folder/'fit_information.json')['converged'])
        behavior_path = folder/'behavior/items.csv.gz'
        if not _completed(behavior_path.parent):
            raise ValueError('Independent readout behavioral scoring incomplete')
        frames.append(_read_items(behavior_path))
        sources.update(_sources([folder/'complete.json', folder/'sources.json', path,
                                 folder/'query_predictions.npz', folder/'fit_information.json',
                                 behavior_path, behavior_path.parent/'complete.json']))
    from . import hybrid_improvements_study as historical
    old_path = historical.OUTPUT/'statistics/all_items.csv.gz'
    if not _completed(old_path.parent):
        raise ValueError('Frozen reference statistics incomplete')
    families = {e+'_ISC64_'+b for e, m in expected for b in _baselines(m)}
    frames.append(_read_items(old_path, families))
    sources.update(_sources([old_path]))
    sources.update(_sources([old_path.parent/'complete.json']))
    sources.update(_statistical_code_sources())
    draws = study.config()['bootstrap_draws']
    computational = independent_computational_intervals(jobs, loaded, convergence, draws)
    behavior = independent_behavior_intervals(pd.concat(frames, ignore_index=True), jobs,
                                              convergence=convergence, draws=draws)
    report = study.REPORT/'E'
    _save_table(computational, report/'independent_query_computational.csv')
    _save_table(behavior, report/'independent_query_behavior.csv')
    _verify_files(sources)
    result = dict(status='complete', completed_jobs=24, computational_rows=len(computational),
                  behavioral_rows=len(behavior), sources=sources, source_code_sha256=io.sha(Path(__file__)),
                  no_model_calls=True, no_input_writes=True)
    io.atomic_json(report/'independent_query_statistics_provenance.json', result)
    study.budget()
    return result
