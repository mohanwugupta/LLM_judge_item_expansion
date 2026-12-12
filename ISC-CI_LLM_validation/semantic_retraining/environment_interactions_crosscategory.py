"""Outcome-blind cross-category CI interventions, frozen gates and bounded jobs.

The parent owns preflight, resource profiling and process isolation. Importing this
module or calling prepare/jobs never trains a model or reads behavioral outcomes.
"""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from leuven_expansion import stage1_collection as io
from .experience_math import Experience, InferenceAdapter, entropy
from . import characterization_metrics as metrics


CONDITIONS = ('D0', 'D1cross', 'D2matchedrandom', 'D3within', 'D4categoryconcentration')
_POLICY = dict(version='D_crosscategory_v1', draws=[0, 1, 2], seeds=[0, 1, 2, 3],
    seed=2026121400, removal_fraction=.1, minimum_context_size=4,
    minimum_bridge_drop=.05, minimum_control_separation=.02,
    minimum_control_movement=.25, max_proposals=100000,
    covariance_pairs_per_stratum=64, diagnostic_supports=128,
    neural_conditions=['D1cross', 'D2matchedrandom'])


def policy():
    return deepcopy(_POLICY)


def _study():
    from . import environment_interactions_study
    return environment_interactions_study


def _references():
    return _study().references()


def _verify(files):
    from .environment_interactions_study import verify_recorded_sources
    verify_recorded_sources(files)


def bridge_structure(values, categories):
    """Pair-diversity normalized by the finite-population category null.

    The dominant category uses prevalence within category, not raw membership
    count; this prevents large taxonomic categories from automatically dominating.
    """
    x = metrics.binary_matrix(values)
    cats = np.asarray(categories, object)
    if cats.shape != (len(x),) or pd.isna(cats).any() or (cats == '').any():
        raise ValueError('Complete original category metadata required')
    groups = sorted(pd.unique(cats), key=str)
    if len(groups) < 2:
        raise ValueError('At least two categories required')
    counts = np.stack([x[cats == g].sum(0) for g in groups])
    sizes = np.array([(cats == g).sum() for g in groups])
    rates = counts / sizes[:, None]
    n = x.sum(0)
    diversity = np.divide(n*(n-1) - (counts*(counts-1)).sum(0), n*(n-1),
                          out=np.zeros_like(n), where=n > 1)
    expected = 1 - np.sum(sizes*(sizes-1))/(len(x)*(len(x)-1))
    features, _, _ = metrics.feature_categories(x, cats)
    return dict(dominant=np.asarray(groups)[rates.argmax(0)], counts=counts,
                rates=rates, groups=groups, per_feature_adjusted_bridge=diversity/expected,
                adjusted_bridge=float(np.mean(diversity/expected)),
                bridge_fraction=float(features.bridge.mean()),
                category_entropy_bits=float(features.category_entropy_bits.mean()))


def _remove(x, candidates, count, rng, per_feature=None):
    y = x.copy(); row = y.sum(1); col = y.sum(0); removed_col = np.zeros(x.shape[1], int); total = 0
    for flat in rng.permutation(np.flatnonzero(candidates)):
        i, f = np.unravel_index(flat, x.shape)
        if total >= count:
            break
        if col[f] <= _POLICY['minimum_context_size'] or row[i] <= 1:
            continue
        if per_feature is not None and removed_col[f] >= per_feature[f]:
            continue
        y[i, f] = False; removed_col[f] += 1; total += 1; row[i] -= 1; col[f] -= 1
    return y


def _concentrate(x, cats, fixed, allowed, target, seed):
    """Monotone finite switches; each accepted move displaces two new source edges."""
    rng = np.random.default_rng(seed); y = x.copy()
    groups, labels = np.unique(cats, return_inverse=True)
    sizes = np.bincount(labels).astype(float)
    counts = np.stack([x[labels == k].sum(0) for k in range(len(groups))]).astype(float)
    pair_denominator = np.maximum(x.sum(0)*(x.sum(0)-1), 1)
    donors = np.argwhere(x & ~fixed); accepted = 0; proposals = 0
    for proposals in range(1, _POLICY['max_proposals'] + 1):
        if 2*accepted >= target or len(donors) < 2:
            break
        (i, f), (j, g) = donors[rng.integers(len(donors), size=2)]
        a, b = labels[i], labels[j]
        if i == j or f == g or a == b or not y[i, f] or not y[j, g]:
            continue
        if y[i, g] or y[j, f] or x[i, g] or x[j, f] or not allowed[i, g] or not allowed[j, f]:
            continue
        # Reducing same-category pair loss directly reduces adjusted bridge.
        before = ((counts[[a, b]][:, [f, g]]**2)/pair_denominator[[f, g]]).sum()
        block = counts[np.ix_([a, b], [f, g])].copy()
        block += np.array([[-1, 1], [1, -1]])
        if ((block**2)/pair_denominator[[f, g]]).sum() <= before:
            continue
        y[i, f] = y[j, g] = False; y[i, g] = y[j, f] = True
        counts[a, f] -= 1; counts[b, g] -= 1
        counts[a, g] += 1; counts[b, f] += 1
        accepted += 1
    return y, dict(accepted_swaps=accepted, proposals=proposals,
                   category_sizes=sizes.astype(int).tolist(), not_equilibrium_sample=True)


def construct_draw(matrix, categories, seed, fixed=None, allowed=None):
    """Five candidates from one independent RNG stream; failures are retained."""
    from .nova_ablations import swap_edges
    x = metrics.binary_matrix(matrix.values).astype(bool); cats = np.asarray(categories)
    bridge = bridge_structure(x, cats)
    fixed = np.zeros_like(x) if fixed is None else np.asarray(fixed, bool)
    allowed = np.ones_like(x) if allowed is None else np.asarray(allowed, bool)
    if fixed.shape != x.shape or allowed.shape != x.shape or (fixed & ~x).any() or (x & ~allowed).any():
        raise ValueError('Source/K10 masks do not match original assignments')
    target = 2*max(1, round(x.sum()*_POLICY['removal_fraction']/2))
    cross = cats[:, None] != bridge['dominant'][None, :]
    first = _remove(x, x & cross & ~fixed, target, np.random.default_rng(seed))
    removed = x & ~first
    randomized, control = swap_edges(removed, seed+1, allowed=x & ~fixed,
        swaps_per_edge=5, max_proposals_per_edge=max(1, _POLICY['max_proposals']//max(1, removed.sum())))
    within = _remove(x, x & ~cross & ~fixed, target, np.random.default_rng(seed+2), removed.sum(0))
    concentrated, concentration = _concentrate(x, cats, fixed, allowed, target, seed+3)
    values = [x, first, x & ~randomized, within, concentrated]
    result = {name: pd.DataFrame(y.astype(np.int8), index=matrix.index, columns=matrix.columns)
              for name, y in zip(CONDITIONS, values)}
    return result, dict(seed=int(seed), target_displacement=target, D2matchedrandom=control,
                        D4categoryconcentration=concentration)


def sample_supports(matrix, count=512, seed=20261214):
    """Reuse the existing local-RNG episode generator (native min4 distribution)."""
    from .hybrid_improvements_readouts import episodes
    return episodes(matrix.values, count, seed)[0]


def exact_probes(matrix, categories, supports):
    """Exact per-support posterior diagnostics; finite expectations are MC estimates."""
    e = Experience(matrix.values); cats = np.asarray(categories); rows = []
    for i, support in enumerate(supports):
        real = np.asarray([int(v) for v in support if int(v) != e.N], int)
        z = e.infer(support)
        row = dict(probe=i, support=','.join(map(str, support)), status=z['status'],
            support_stratum='cross_category' if len(set(cats[real])) > 1 else 'within_category',
            support_count=len(real), context_entropy_bits=z['entropy_bits'],
            context_information_bits=z['information_gain_bits'], compatible_contexts=z['compatible_contexts'],
            query_entropy_bits=np.nan, cross_query_probability=np.nan, within_query_probability=np.nan)
        if z['status'] == 'defined':
            p = e.membership(z['posterior'])[:-1]; mask = np.ones(e.N, bool); mask[real] = False
            h = metrics.binary_entropy(p)
            row['query_entropy_bits'] = float(h[mask].mean()) if mask.any() else np.nan
            same = np.isin(cats, cats[real])
            for name, use in [('cross', mask & ~same), ('within', mask & same)]:
                row[name+'_query_probability'] = float(p[use].mean()) if use.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def matrix_diagnostics(original, candidate, categories):
    """Bound covariance memory by sampled feature pairs, not F squared."""
    x = metrics.binary_matrix(original.values); y = metrics.binary_matrix(candidate.values)
    bridge = bridge_structure(y, categories)
    pairs, strata, weights, populations = metrics.feature_pairs(
        x.sum(0), _POLICY['covariance_pairs_per_stratum'], _POLICY['seed'])
    cx = metrics.pair_statistics(x, pairs, categories)['covariance']
    cy = metrics.pair_statistics(y, pairs, categories)['covariance']
    gram = y @ y.T; reference = x @ x.T
    centered = y - y.mean(0); eigen = np.maximum(np.linalg.eigvalsh(centered @ centered.T), 0)
    spectrum = eigen/eigen.sum() if eigen.sum() else eigen
    supports = sample_supports(original, _POLICY['diagnostic_supports'], _POLICY['seed'])
    probes = exact_probes(candidate, categories, supports)
    return dict(density=float(y.mean()), row_margins=y.sum(1).astype(int).tolist(),
        feature_margins=y.sum(0).astype(int).tolist(), row_delta=(y.sum(1)-x.sum(1)).astype(int).tolist(),
        column_delta=(y.sum(0)-x.sum(0)).astype(int).tolist(),
        category_names=list(map(str, bridge['groups'])), category_prevalence=bridge['rates'].tolist(),
        adjusted_bridge=bridge['adjusted_bridge'], bridge_fraction=bridge['bridge_fraction'],
        category_entropy_bits=bridge['category_entropy_bits'],
        covariance_rms_change=float(np.sqrt(np.average((cy-cx)**2, weights=weights))) if len(pairs) else 0.,
        covariance_sample_size=len(pairs), covariance_pairs=pairs.tolist(),
        covariance_strata=strata.tolist(), covariance_weights=weights.tolist(),
        comembership_rms_change=float(np.sqrt(np.mean((gram-reference)**2))),
        effective_dimension=float(2**entropy(spectrum)),
        context_entropy_bits=float(np.log2(candidate.shape[1])),
        eligible_contexts=int((y.sum(0) >= 4).sum()), object_coverage=int((y.sum(1) > 0).sum()),
        query_entropy_bits=float(probes.query_entropy_bits.mean()),
        posterior_entropy_bits=float(probes.context_entropy_bits.mean()),
        diagnostic_defined_supports=int(probes.status.eq('defined').sum()),
        diagnostic_total_supports=len(probes), diagnostic_expectation='MC on fixed D0 supports, exact posterior',
        removed=int(((x == 1) & (y == 0)).sum()), added=int(((x == 0) & (y == 1)).sum()),
        net_displacement=int(((x == 1) & (y == 0)).sum()), hamming=int((x != y).sum()))


def validate_draw(original, result, categories, audit, fixed=None, allowed=None, constrained=True):
    x = original.values.astype(bool); target = audit['target_displacement']
    fixed = np.zeros_like(x) if fixed is None else np.asarray(fixed, bool)
    allowed = np.ones_like(x) if allowed is None else np.asarray(allowed, bool)
    baseline = bridge_structure(x, categories)['adjusted_bridge']; records = {}
    for name in CONDITIONS:
        frame = result[name]; y = frame.values.astype(bool)
        identities = frame.index.equals(original.index) and frame.columns.equals(original.columns)
        lost = int((x & ~y).sum()); added = int((~x & y).sum())
        record = dict(identities=identities, binary=bool(np.isin(frame.values, [0, 1]).all()),
            source_preserved=bool(y[fixed].all()), k10_preserved=bool(not (y & ~allowed).any()),
            eligibility=bool((y.sum(0) >= 4).all() and (y.sum(1) > 0).all()),
            net_displacement=lost, added=added,
            bridge_drop=baseline-bridge_structure(y, categories)['adjusted_bridge'])
        record['valid'] = bool(identities and record['binary'] and record['eligibility'] and
            (not constrained or (record['source_preserved'] and record['k10_preserved'])) and
            (name == 'D0' or lost == target) and (name not in CONDITIONS[1:4] or added == 0))
        if name in ['D1cross', 'D4categoryconcentration']:
            record['valid'] &= record['bridge_drop'] >= _POLICY['minimum_bridge_drop']
        if name == 'D3within':
            record['valid'] &= record['bridge_drop'] < 0
        if name == 'D4categoryconcentration':
            record['valid'] &= bool(np.array_equal(y.sum(0), x.sum(0)) and np.array_equal(y.sum(1), x.sum(1)))
        records[name] = record
    a = x & ~result['D1cross'].values.astype(bool)
    b = x & ~result['D2matchedrandom'].values.astype(bool)
    matched = bool(np.array_equal(a.sum(0), b.sum(0)) and np.array_equal(a.sum(1), b.sum(1)))
    movement = float((a & ~b).sum()/max(1, a.sum()))
    separation = records['D1cross']['bridge_drop'] - records['D2matchedrandom']['bridge_drop']
    reasons = []
    for name in ['D1cross', 'D2matchedrandom']:
        if not records[name]['valid']:
            reasons.append(name+'_invalid_target_or_constraints')
    if not matched:
        reasons.append('removal_margins_unmatched')
    if separation < _POLICY['minimum_control_separation'] or movement < _POLICY['minimum_control_movement'] or not audit['D2matchedrandom']['accepted_swaps']:
        reasons.append('control_not_separated')
    return dict(primary_valid=not reasons, stop_reasons=reasons, conditions=records,
        removal_margins_exact=matched, control_movement=movement, bridge_separation=float(separation),
        thresholds=policy())


def _source_environments():
    from . import causal_study
    s = causal_study.sources(); idx = s['common'].matched_index.to_numpy(int)
    names = s['common'].current_object.tolist(); cats = s['categories']; environments = []
    nova = Path(s['base'])/'semantic_matrices/nova277.csv'
    paths = list(map(Path, s['paths'])) + [nova, Path(s['base'])/'task_labels/nova277.csv']
    for environment, full in [('v6', s['actual']), ('nova', pd.read_csv(nova, index_col=0))]:
        if len(full) != 277 or len(idx) != 228 or not full.index.equals(s['actual'].index):
            raise ValueError('Verified NOVA/V6 277-to-common228 source identity mismatch')
        ctx = full.iloc[idx].copy(); ctx.index = names; ctx = ctx.loc[:, ctx.sum(0).ge(4)].astype(np.int8)
        fixed = s['fixed'].iloc[idx].loc[:, ctx.columns].values.astype(bool) if environment == 'v6' else np.zeros(ctx.shape, bool)
        allowed = (s['pool'][idx][:, s['actual'].columns.get_indexer(ctx.columns)] | fixed) if environment == 'v6' else np.ones(ctx.shape, bool)
        refs = [r for r in _references() if r['environment'] == environment and r['representation'] == 'ISC64']
        if sorted(r['seed'] for r in refs) != policy()['seeds']:
            raise ValueError('Four paired native reference encoders required')
        for ref in refs:
            pd.testing.assert_frame_equal(pd.read_csv(ref['matrix'], index_col=0).astype(np.int8), ctx,
                                          check_names=False)
            paths += [Path(ref['matrix']), Path(ref['checkpoint'])]
        environments.append(dict(environment=environment, matrix=ctx, categories=cats, fixed=fixed, allowed=allowed))
    return environments, sorted(set(paths))


def prepare():
    """Freeze candidates and scientific stops; deliberately no behavioral outcomes."""
    s = _study(); cfg = s.config()
    if cfg['matrix_draws'] != policy()['draws'] or cfg['seeds'] != policy()['seeds']:
        raise ValueError('D requires three independent draws and four paired seeds')
    folder = s.OUTPUT/'D/preparation'; report = s.REPORT/'D'; report.mkdir(parents=True, exist_ok=True)
    marker = folder/'manifest.json'
    if s.done(folder):
        r = s.read(marker); _verify(r['sources'])
        if r['policy'] != policy():
            raise ValueError('Frozen D policy changed')
        return r
    sources, paths = _source_environments()
    spec = s.DOC/'CROSSCATEGORY_SPECIFICATION.md'
    paths += [Path(__file__), spec]
    source_hashes = {str(p): io.sha(p) for p in paths}
    io.freeze(folder/'policy.json', policy())
    entries = []; stops = []; validations = []; diagnostics = []; all_files = []
    for env_index, source in enumerate(sources):
        env = source['environment']; matrix = source['matrix']; cats = source['categories']
        seen = {name: set() for name in policy()['neural_conditions']}
        for draw in policy()['draws']:
            seed = policy()['seed'] + env_index*10000 + draw*100
            variants = [('source_k10' if env == 'v6' else 'unrestricted', True, seed)]
            for variant, constrained, local_seed in variants:
                fixed = source['fixed'] if constrained else np.zeros(matrix.shape, bool)
                allowed = source['allowed'] if constrained else np.ones(matrix.shape, bool)
                result, audit = construct_draw(matrix, cats, local_seed, fixed, allowed)
                validation = validate_draw(matrix, result, cats, audit, source['fixed'], source['allowed'], constrained)
                signatures = tuple(io.digest(result[k].values.tolist()) for k in policy()['neural_conditions'])
                if constrained and any(sig in seen[name] for name, sig in zip(policy()['neural_conditions'], signatures)):
                    validation['primary_valid'] = False; validation['stop_reasons'].append('duplicate_independent_draw')
                if constrained:
                    for name, sig in zip(policy()['neural_conditions'], signatures):
                        seen[name].add(sig)
                if env == 'v6' and constrained and not validation['primary_valid']:
                    variants.append(('relaxed_source_k10', False, seed+500000))
                if constrained and not validation['primary_valid']:
                    stops.append(dict(environment=env, draw=draw, reasons=validation['stop_reasons']))
                prefix = f'{env}_{variant}_draw{draw}'
                io.freeze(folder/(prefix+'_audit.json'), dict(audit=audit, validation=validation))
                for name in CONDITIONS:
                    if name == 'D0' and (draw or not constrained):
                        continue
                    ident = f'{env}_D0' if name == 'D0' else prefix+'_'+name
                    path = folder/'environments'/ident/'matrix.csv'
                    from .causal_study import freeze_matrix
                    frozen = freeze_matrix(path, result[name]); all_files.append(path)
                    valid = validation['conditions'][name]['valid']
                    if name in policy()['neural_conditions']:
                        valid = validation['primary_valid']
                    record = dict(id=ident, environment=env, family=name, draw=-1 if name == 'D0' else draw,
                        variant=variant, matrix=str(path), matrix_sha256=frozen['sha256'],
                        valid=bool(valid), primary_valid=bool(constrained and validation['primary_valid']),
                        source_preserved=validation['conditions'][name]['source_preserved'],
                        k10_preserved=validation['conditions'][name]['k10_preserved'])
                    entries.append(record)
                    diag = matrix_diagnostics(matrix, result[name], cats)
                    io.freeze(path.parent/'diagnostics.json', diag); all_files.append(path.parent/'diagnostics.json')
                    diagnostics.append(dict(id=ident, environment=env, family=name, draw=record['draw'], **diag))
                    validations.append(dict(**record, bridge_drop=validation['conditions'][name]['bridge_drop'],
                        adjusted_bridge=diag['adjusted_bridge'], net_displacement=diag['net_displacement'],
                        target_displacement=audit['target_displacement'], hamming=diag['hamming'],
                        removed=diag['removed'], added=diag['added'], eligible_contexts=diag['eligible_contexts'],
                        stop_reasons=';'.join(validation['stop_reasons']), removal_margins_exact=validation['removal_margins_exact'],
                        control_movement=validation['control_movement'], bridge_separation=validation['bridge_separation']))
                s.budget()
    valid_draws = {source['environment']: sorted({e['draw'] for e in entries
        if e['environment'] == source['environment'] and e['family'] == 'D1cross' and e['primary_valid']}) for source in sources}
    manifest = dict(policy=policy(), sources=source_hashes, environments=entries, scientific_stops=stops,
        attempted_draws=3, valid_primary_draws=valid_draws,
        primary_replication_complete=all(len(v) == 3 for v in valid_draws.values()),
        encoder_fixed=True, context_domain='common228_min4', no_paid_calls=True,
        maximum_new_fits=48, maximum_training_episodes=19660800,
        cost_by_environment={source['environment']: fit_cost(*source['matrix'].shape) for source in sources},
        selection='outcome-blind; invalid and relaxed draws never enter primary fitting')
    io.freeze(marker, manifest)
    pd.DataFrame(validations).to_csv(report/'validity.csv', index=False)
    pd.DataFrame(diagnostics).to_json(report/'matrix_diagnostics.json', orient='records', indent=2)
    _verify(source_hashes)
    s.finish(folder, extra_files=all_files+[report/'validity.csv', report/'matrix_diagnostics.json'])
    return manifest


def jobs():
    """Return only missing, valid primary CI fits, never extra learning stages."""
    s = _study(); record = prepare(); refs = _references(); out = []
    for e in record['environments']:
        if not e['primary_valid'] or e['family'] not in policy()['neural_conditions']:
            continue
        for seed in policy()['seeds']:
            ref = next(j for j in refs if j['environment'] == e['environment'] and
                       j['representation'] == 'ISC64' and j['seed'] == seed)
            ident = e['id']+f'_seed{seed}'
            out.append(dict(id=ident, kind='CI', workstream='D', environment=e['environment'],
                family=e['family'], draw=e['draw'], seed=seed, matrix=e['matrix'], reference=ref['checkpoint'],
                variant=e['variant'], primary_valid=True,
                matrix_sha256=e.get('matrix_sha256'), sources=record.get('sources', {}),
                directory=str(s.OUTPUT/'D/models'/ident), checkpoint=str(s.OUTPUT/'D/models'/ident/'checkpoint.pt'),
                epochs=400, episodes=1024, width=128, encoder_fixed=True, dependencies=[], reuse=False))
    return out


def _verify_job(job):
    if job.get('family') not in policy()['neural_conditions'] or not job.get('primary_valid') or job.get('variant') == 'relaxed_source_k10':
        raise ValueError('Only validated primary D1/D2 jobs may train')
    _verify(job.get('sources', {}))
    if job.get('matrix_sha256') and io.sha(Path(job['matrix'])) != job['matrix_sha256']:
        raise ValueError('D job matrix changed')


def _fit_inputs(job):
    from iscci_validation.training import load_trained_model
    network, metadata = load_trained_model(Path(job['reference']))
    matrix = pd.read_csv(job['matrix'], index_col=0).astype(np.int8)
    if metadata['object_names'] != matrix.index.tolist():
        raise ValueError('Frozen encoder object identity mismatch')
    return matrix, network.input_to_independent.weight.detach().clone()


def fit_cost(objects, features):
    """Native128 parameter/storage forecast; never a substitute for RSS/CPU profiling."""
    trainable = 33280 + 129*features
    frozen = (objects+1)*64
    weights = 4*(trainable+frozen)
    return dict(objects=int(objects), features=int(features), width=128,
        trainable_parameters=int(trainable), frozen_parameters=int(frozen),
        float32_weight_bytes=int(weights), checkpoint_milestones=[2, 400],
        # Two snapshots (weights+Adam+checkpoint), final checkpoint, CSV/RNG overhead.
        estimated_retained_fit_bytes=int(5*weights+16*trainable+8000000),
        training_episodes=400*1024, optimizer_updates=400*8,
        excludes='analytic/behavioral outputs; serialization estimate, not an RSS guarantee')


def fit_job(job):
    """Parent-isolated native CI400 fit with native Adam/RNG checkpoint resumption."""
    import torch
    from .capacity_exposure import fit as native_fit
    from iscci_validation.training import save_checkpoint
    from .transfer_embeddings import SETTINGS
    s = _study(); folder = Path(job['directory']); _verify_job(job)
    if s.done(folder):
        return
    with s.training_lock():
        s.budget(); torch.set_num_threads(1); matrix, embedding = _fit_inputs(job)
        states = sorted(folder.glob('epoch_*/training_state.pt'))
        def hook(epoch, model, rows):
            if not torch.equal(model.input_to_independent.weight, embedding):
                raise ValueError('Frozen D encoder changed')
            s.budget()
        model, curve = native_fit(matrix, embedding, job['seed'], 128, 400, episodes=1024,
            directory=folder, milestones=(2, 400),
            resume=states[-1] if states else None, epoch_hook=hook)
        hook(400, model, curve)
        save_checkpoint(folder/'checkpoint.pt', model, matrix, job['id'], job['seed'], 400,
            SETTINGS, dict(workstream='D', encoder_fixed=True, environment=job['environment'],
                           family=job['family'], draw=job['draw']))
        curve.to_csv(folder/'training_metrics.csv', index=False)
        _verify_job(job)
        retained = list(folder.glob('epoch_*/*'))
        s.finish(folder, extra_files=[p for p in retained if p.is_file()], encoder_fixed=True)


def task_strata(frame, categories):
    """Annotate existing stimuli without guessing missing category/task identities."""
    frame = frame.copy(); labels = []
    for r in frame.to_dict('records'):
        task = r['task']; dataset = str(r.get('dataset', '')).lower()
        if task == 'context':
            label = 'context_effects'
        elif task == 'nonmonotonicity' or (task == 'phenomena' and 'nonmon' in dataset.replace('-', '')):
            label = 'nonmonotonicity'
        elif task in ['thematic', 'asymmetry']:
            label = task
        elif task in ['induction', 'similarity']:
            names = [r.get(k) for k in ['Premise 1', 'Premise 2', 'Premise 3', 'Conclusion'] if pd.notna(r.get(k))]
            known = len(names) >= 2 and all(n in categories for n in names)
            scope = ('within_category' if len({categories[n] for n in names}) == 1 else 'cross_category') if known else 'unclassified'
            label = scope+'_'+task
        else:
            label = 'unclassified_'+str(task)
        labels.append(label)
    frame['analysis_stratum'] = labels
    return frame


def paired_contrast(frame, a, b, metric='pearson_r', draws=2000, seed=20261214, item_seed_offset=0):
    """Established paired hierarchy, with balanced cells and finite inference gates."""
    from .foundations_completion_math import paired_difference
    aa = frame[frame.family.eq(a)]; bb = frame[frame.family.eq(b)]
    cells = [set(map(tuple, side[['draw', 'seed']].drop_duplicates().values)) for side in [aa, bb]]
    if not cells[0] or cells[0] != cells[1]:
        raise ValueError('Unbalanced paired matrix/seed cells')
    ds = sorted(aa.draw.unique()); ss = sorted(aa.seed.unique())
    if cells[0] != {(d, s) for d in ds for s in ss}:
        raise ValueError('Missing paired draw/seed cells')
    if frame.duplicated(['family', 'draw', 'seed', 'item_id']).any():
        raise ValueError('Duplicate paired items')
    for item, part in frame.groupby('item_id', observed=True):
        if part.human.nunique(dropna=False) != 1 or part.cluster_id.nunique() != 1:
            raise ValueError('Paired item metadata changed')
    # Independent item resampling across task strata, but identical draw/seed
    # indices for direct task interactions. The existing paired hierarchy is kept.
    from unittest.mock import patch
    from .experience_evaluation import bootstrap_weights
    def weights(part, n, local_seed):
        return bootstrap_weights(part, n, local_seed+item_seed_offset)
    with patch('semantic_retraining.causal_evaluation.bootstrap_weights', weights):
        result, samples = paired_difference(frame, a, b, metric=metric, draws=draws, seed=seed, return_draws=True)
    finite = samples[np.isfinite(samples)]
    valid = np.isfinite(result['difference']) and len(finite) > 0
    result.update(matrix_draws=len(ds), network_seeds=len([s for s in ss if s >= 0]),
                  valid_bootstrap_draws=len(finite), requested_bootstrap_draws=draws,
                  status='defined' if valid else 'undefined_statistic')
    for label, side in [('a', aa), ('b', bb)]:
        defined = np.isfinite(side.prediction) & np.isfinite(side.human)
        result['maximum_available_'+label] = int(side.loc[defined, 'item_id'].nunique())
    result['total_items'] = int(frame.item_id.nunique())
    result['shared_coverage'] = result['paired_items']/max(1, result['total_items'])
    if not valid:
        result.update(ci_low=np.nan, ci_high=np.nan, p_centered_bootstrap=np.nan)
    return result, samples


def bootstrap_summary(observed, samples):
    """Undefined observations never acquire nominal p-values."""
    values = np.asarray(samples, float); finite = values[np.isfinite(values)]
    valid = np.isfinite(observed) and len(finite) > 0
    return dict(difference=float(observed),
        ci_low=float(np.quantile(finite, .025)) if valid else np.nan,
        ci_high=float(np.quantile(finite, .975)) if valid else np.nan,
        p_centered_bootstrap=float((1+np.count_nonzero(abs(finite-observed) >= abs(observed)))/(1+len(finite))) if valid else np.nan,
        valid_bootstrap_draws=len(finite), requested_bootstrap_draws=len(values),
        status='defined' if valid else 'undefined_statistic')


def exact_context_item(row, adapter, names):
    """All four unique drift supports must be defined before invoking original LCA."""
    from iscci_validation.simulations import model_similarity_context_predictions
    supports = [[names.index(row['Premise 1']), names.index(row[option])]
                for option in ['Conclusion 1', 'Conclusion 2', 'Distractor 1', 'Distractor 2']]
    statuses = [adapter.experience.infer(s)['status'] for s in supports]
    if any(v != 'defined' for v in statuses):
        return dict(model_effect=np.nan, prediction_status=';'.join(sorted(set(statuses)-{'defined'})))
    return dict(model_similarity_context_predictions(row, adapter, names, 20260804), prediction_status='defined')


def behavior_items(model, matrix, categories, folder, entry, seed, mechanism):
    """Original scorers and task identities, with explicit exact-support missingness."""
    from .unified_evaluation import _tasks
    from .hybrid_improvements_application import analytic_task_predictions, scorer_parity
    from . import unified_expansion
    from iscci_validation.behavior import predict_task, item_table
    from iscci_validation.behavior_fidelity import item_fidelity
    s = _study(); folder = Path(folder)
    if s.done(folder):
        return
    names = matrix.index.tolist(); cats = dict(zip(names, categories)); frames = []; trials = []
    tasks = _tasks('common')
    if not tasks:
        raise ValueError('Verified common228 behavioral tasks unavailable')
    analytic = isinstance(model, InferenceAdapter)
    for task, data in tasks.items():
        if analytic and task == 'context':
            a, keys = item_table(task, data)
            output = [exact_context_item(row, model, names) for _, row in a.iterrows()]
            a = pd.concat([a, pd.DataFrame(output, index=a.index)], axis=1)
            a['prediction'] = a.model_effect
            derived = ['model_effect', 'prediction', 'prediction_status'] + [
                c+'-'+d for c in ['c1', 'c2'] for d in ['Distractor 1', 'Distractor 2']]
            for col in derived:
                if col not in a:
                    a[col] = np.nan
            b = data.merge(a[keys+derived], on=keys, how='left', validate='many_to_one')
            for col in ['c1', 'c2']:
                b['predicted_'+col] = np.where(b['Participant Group'].eq('Distractor 1'),
                    b[col+'-Distractor 1'], b[col+'-Distractor 2'])
        elif analytic:
            a, b = analytic_task_predictions(task, data, model, names)
        else:
            a, b = predict_task(task, data, model, names, 20260804)
        for f in [a, b]:
            f['environment'] = entry['environment']; f['family'] = entry['family']
            f['variant'] = entry['variant']; f['draw'] = entry['draw']; f['seed'] = seed
            f['mechanism'] = mechanism; f['environment_id'] = entry['id']
        frames.append(task_strata(a, cats)); trials.append(b)
        s.budget()
    pd.concat(frames, ignore_index=True).to_csv(folder/'items.csv.gz', index=False)
    pd.concat(trials, ignore_index=True).to_csv(folder/'trials.csv.gz', index=False)
    upstream = unified_expansion.previous.previous.UPSTREAM
    check = scorer_parity(model, tasks, names, upstream) if analytic else item_fidelity(model, tasks, names, upstream, 1e-5)
    if check.empty or not check.passed.all():
        raise ValueError('Original D scorer parity failed')
    check.to_csv(folder/'scorer_parity.csv', index=False)
    s.finish(folder, original_scorer_parity=True, fixed_decision_parameters=True)


def _categories(matrix):
    from .causal_study import sources
    source = sources(); names = source['common'].current_object.tolist()
    if matrix.index.tolist() != names:
        raise ValueError('Verified common228 object identities changed')
    return source['categories']


def offline():
    """Exact/static predictions only for valid candidates, no optimizer or paid calls."""
    from .experience_evaluation import static_items
    from .unified_evaluation import _tasks
    from .hybrid_improvements_readouts import exact_probabilities
    s = _study(); record = prepare(); count = s.config()['readout_test_episodes']
    intact = {e['environment']: e for e in record['environments'] if e['family'] == 'D0'}
    for entry in record['environments']:
        if not entry['valid']:
            continue
        folder = s.REPORT/'D/offline'/entry['id']
        if s.done(folder):
            continue
        s.budget(); _verify({entry['matrix']: entry['matrix_sha256']})
        matrix = pd.read_csv(entry['matrix'], index_col=0).astype(np.int8); cats = _categories(matrix)
        original = pd.read_csv(intact[entry['environment']]['matrix'], index_col=0).astype(np.int8)
        adapter = InferenceAdapter(Experience(matrix.values), 'actual')
        behavior_items(adapter, matrix, cats, folder/'exact', entry, -1, 'exact')
        probe_frames = []
        for distribution, generator in [('common_D0', original), ('own', matrix)]:
            support = sample_supports(generator, count, _POLICY['seed']+70)
            probes = exact_probes(matrix, cats, support); probes['distribution'] = distribution
            probe_frames.append(probes)
            posterior = exact_probabilities(matrix.values, support)
            np.savez_compressed(folder/(distribution+'_probabilities.npz'), support=support,
                                query=posterior@matrix.values.T, posterior=posterior)
        pd.concat(probe_frames, ignore_index=True).to_csv(folder/'probes.csv', index=False)
        static = []
        for method in ['raw_overlap', 'weighted_overlap']:
            for task, data in _tasks('common').items():
                f = task_strata(static_items(task, data, matrix, method), dict(zip(matrix.index, cats)))
                for key in ['environment', 'family', 'variant', 'draw']:
                    f[key] = entry[key]
                f['seed'] = -1; f['mechanism'] = method; f['environment_id'] = entry['id']; static.append(f)
        pd.concat(static, ignore_index=True).to_csv(folder/'static_items.csv.gz', index=False)
        s.finish(folder, extra_files=list((folder/'exact').iterdir()), exact_posterior=True,
                 expectation='MC supports, not exhaustive exact expectation')
        s.budget()


def _evaluate_neural(entry, checkpoint, seed, ident):
    from iscci_validation.training import load_trained_model
    from .hybrid_improvements_readouts import probabilities, exact_probabilities
    from .hybrid_improvements_application import diagnostic
    import torch
    s = _study(); folder = s.REPORT/'D/neural'/ident
    if s.done(folder):
        return
    s.budget(); before = io.sha(Path(checkpoint)); network, meta = load_trained_model(Path(checkpoint))
    network.eval(); torch.set_num_threads(1)
    matrix = pd.read_csv(entry['matrix'], index_col=0).astype(np.int8); cats = _categories(matrix)
    if meta['object_names'] != matrix.index.tolist() or meta['task_names'] != matrix.columns.tolist():
        raise ValueError('D evaluation checkpoint identities differ')
    behavior_items(network, matrix, cats, folder/'native', entry, seed, 'native')
    for distribution in ['own', 'common_D0']:
        generator = matrix
        if distribution == 'common_D0':
            baseline = next(e for e in prepare()['environments'] if e['environment'] == entry['environment'] and e['family'] == 'D0')
            generator = pd.read_csv(baseline['matrix'], index_col=0)
        support = sample_supports(generator, s.config()['readout_test_episodes'], _POLICY['seed']+70)
        posterior, _, query = probabilities(network, support, matrix.values)
        exact = exact_probabilities(matrix.values, support); truth = exact@matrix.values.T
        # The shared diagnostic expects defined exact supports. Unsupported common
        # D0 probes remain explicitly missing instead of becoming zero-error rows.
        mask = np.isfinite(exact).all(1)
        ids = np.flatnonzero(mask)
        d, cal = diagnostic(query[mask], truth[mask], support[mask], posterior[mask], exact[mask])
        if len(d):
            d['episode'] = ids[d.episode.to_numpy(int)]
        if len(cal):
            cal['episode'] = ids[cal.episode.to_numpy(int)]
        full = exact_probes(matrix, cats, support).rename(columns={'probe': 'episode'})
        full = full.merge(d, on='episode', how='left', validate='one_to_one') if len(d) else full
        # Brier/logloss are against the exact conditional membership expectation.
        bayes_brier = np.full(len(support), np.nan); bayes_logloss = np.full(len(support), np.nan)
        for i in ids:
            qmask = np.ones(len(matrix), bool); qmask[support[i][support[i] < len(matrix)]] = False
            t = truth[i, qmask]
            bayes_brier[i] = np.mean(t*(1-t)); bayes_logloss[i] = np.mean(metrics.binary_entropy(t))*np.log(2)
        full['bayes_brier'] = bayes_brier; full['bayes_logloss'] = bayes_logloss
        if 'excess_brier' in full:
            full['brier'] = full.excess_brier+bayes_brier; full['logloss'] = full.excess_logloss+bayes_logloss
        full.to_csv(folder/(distribution+'_query_diagnostics.csv'), index=False)
        cal.to_csv(folder/(distribution+'_calibration.csv'), index=False)
        np.savez_compressed(folder/(distribution+'_probabilities.npz'), support=support,
            query=query, exact_query=truth, native_posterior=posterior, exact_posterior=exact)
    if before != io.sha(Path(checkpoint)):
        raise ValueError('D evaluation changed checkpoint')
    s.finish(folder, extra_files=list((folder/'native').iterdir()), checkpoint_sha256=before)
    s.budget()


_CONTRAST_COLUMNS = ['environment', 'mechanism', 'task', 'dataset', 'analysis_stratum', 'a', 'b',
    'metric', 'difference', 'ci_low', 'ci_high', 'p_centered_bootstrap', 'holm_p', 'paired_items',
    'matrix_draws', 'network_seeds', 'valid_bootstrap_draws', 'requested_bootstrap_draws', 'status',
    'maximum_available_a', 'maximum_available_b', 'total_items', 'shared_coverage']
CONTRAST_REPORT_COLUMNS = tuple(_CONTRAST_COLUMNS)
_COVERAGE_COLUMNS = ['environment', 'family', 'variant', 'draw', 'seed', 'mechanism', 'task',
    'dataset', 'analysis_stratum', 'total_items', 'defined_items', 'human_observed_items']


def analyse():
    """Shared-defined primary task effects and direct task-by-intervention effects."""
    from .causal_evaluation import holm
    s = _study(); destination = s.REPORT/'D'; destination.mkdir(parents=True, exist_ok=True)
    record = prepare(); rows = []; probe_summaries = []; coverage = []
    entries = {e['id']: e for e in record['environments']}
    for entry in entries.values():
        folder = destination/'offline'/entry['id']
        if s.done(folder) and entry['valid']:
            for path in [folder/'exact/items.csv.gz', folder/'static_items.csv.gz']:
                rows.append(pd.read_csv(path, low_memory=False))
            probes = pd.read_csv(folder/'probes.csv')
            for (distribution, stratum), part in probes.groupby(['distribution', 'support_stratum']):
                probe_summaries.append(dict(environment=entry['environment'], family=entry['family'],
                    variant=entry['variant'], draw=entry['draw'], distribution=distribution,
                    support_stratum=stratum, total_supports=len(part), defined_supports=int(part.status.eq('defined').sum()),
                    context_entropy_bits=part.context_entropy_bits.mean(), query_entropy_bits=part.query_entropy_bits.mean(),
                    context_information_bits=part.context_information_bits.mean(), exact_posterior=True,
                    expectation='Monte Carlo over supports'))
    for path in sorted((destination/'neural').glob('*/native/items.csv.gz')):
        if s.done(path.parent.parent) and s.done(path.parent):
            rows.append(pd.read_csv(path, low_memory=False))
    frame = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    contrasts = []; interactions = []
    if not frame.empty:
        for key, part in frame.groupby(_COVERAGE_COLUMNS[:9], dropna=False, observed=True):
            coverage.append(dict(zip(_COVERAGE_COLUMNS[:9], key), total_items=len(part),
                defined_items=int(np.isfinite(part.prediction).sum()),
                human_observed_items=int((np.isfinite(part.prediction) & np.isfinite(part.human)).sum())))
        frame.to_csv(destination/'all_items.csv.gz', index=False)
        valid_ids = {e['id'] for e in entries.values() if e['primary_valid'] and e['family'] in policy()['neural_conditions']}
        primary = frame[frame.environment_id.isin(valid_ids)]
        for (env, mechanism), group in primary.groupby(['environment', 'mechanism'], observed=True):
            effects = {}
            task_groups = list(group.groupby(['task', 'dataset', 'analysis_stratum'], observed=True, dropna=False))
            for index, (key, part) in enumerate(task_groups):
                for metric in ['pearson_r', 'paper_statistic', 'mean_prediction']:
                    identity = dict(environment=env, mechanism=mechanism, task=key[0], dataset=key[1],
                                    analysis_stratum=key[2], a='D1cross', b='D2matchedrandom', metric=metric)
                    try:
                        result, samples = paired_contrast(part, 'D1cross', 'D2matchedrandom', metric,
                            draws=s.config()['bootstrap_draws'], item_seed_offset=1000+index)
                    except ValueError as exc:
                        result = dict(bootstrap_summary(np.nan, []), status='unavailable: '+str(exc))
                        samples = np.full(s.config()['bootstrap_draws'], np.nan)
                    result['replication_complete'] = result.get('matrix_draws') == 3 and (mechanism != 'native' or result.get('network_seeds') == 4)
                    if not result['replication_complete'] and result.get('status') == 'defined':
                        result['status'] = 'incomplete_replication'
                    contrasts.append(dict(identity, **result))
                    effects[(key, metric)] = (result, samples)
            # Prespecified direct task interactions: each focal stratum versus
            # conventional within-category similarity, no significance subtraction.
            for (key, metric), (a, adraws) in effects.items():
                if key[2] not in ['cross_category_induction', 'context_effects', 'nonmonotonicity']:
                    continue
                for (reference_key, m), (b, bdraws) in effects.items():
                    if metric != 'pearson_r' or m != metric or reference_key[2] != 'within_category_similarity':
                        continue
                    summary = bootstrap_summary(a.get('difference', np.nan)-b.get('difference', np.nan), adraws-bdraws)
                    interactions.append(dict(environment=env, mechanism=mechanism, task=key[0], dataset=key[1],
                        analysis_stratum=key[2], reference_task=reference_key[0], reference_dataset=reference_key[1],
                        reference_stratum=reference_key[2], metric=metric,
                        matrix_draws=a.get('matrix_draws', 0), network_seeds=a.get('network_seeds', 0),
                        focal_paired_items=a.get('paired_items', 0), reference_paired_items=b.get('paired_items', 0),
                        replication_complete=a.get('replication_complete', False) and b.get('replication_complete', False),
                        estimand='(D1-D2)_focal - (D1-D2)_within_similarity', **summary))
    table = pd.DataFrame(contrasts)
    interaction = pd.DataFrame(interactions)
    for target in [table, interaction]:
        if not target.empty:
            target['holm_p'] = target.groupby(['environment', 'mechanism', 'metric'], observed=True).p_centered_bootstrap.transform(lambda p: holm(p.values))
    for col in _CONTRAST_COLUMNS:
        if col not in table:
            table[col] = pd.Series(dtype=object)
    table.to_csv(destination/'task_contrasts.csv', index=False)
    interaction.reindex(columns=list(dict.fromkeys(_CONTRAST_COLUMNS+['reference_task', 'reference_dataset',
        'reference_stratum', 'estimand'] + interaction.columns.tolist()))).to_csv(destination/'task_interactions.csv', index=False)
    pd.DataFrame(coverage, columns=_COVERAGE_COLUMNS).to_csv(destination/'coverage.csv', index=False)
    pd.DataFrame(probe_summaries, columns=['environment', 'family', 'variant', 'draw', 'distribution',
        'support_stratum', 'total_supports', 'defined_supports', 'context_entropy_bits', 'query_entropy_bits',
        'context_information_bits', 'exact_posterior', 'expectation']).to_csv(destination/'exact_probe_summary.csv', index=False)
    return table


def run(allow_training=False):
    """Parent entry point. Preparation/offline work never grants training authority."""
    s = _study()
    if allow_training:
        s.verify()
    record = prepare(); planned = jobs(); s.budget()
    report = s.REPORT/'D'; report.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(planned, columns=['id', 'kind', 'environment', 'family', 'draw', 'seed', 'matrix',
        'reference', 'directory', 'checkpoint', 'epochs', 'episodes', 'width', 'encoder_fixed', 'reuse']).to_csv(report/'fit_manifest.csv', index=False)
    offline(); trained = []
    if allow_training:
        s.verify()
        for job in planned:
            fit_job(job); trained.append(job['id'])
        for entry in record['environments']:
            if entry['family'] == 'D0':
                for seed in policy()['seeds']:
                    ref = next(j for j in _references() if j['environment'] == entry['environment'] and
                               j['representation'] == 'ISC64' and j['seed'] == seed)
                    _evaluate_neural(entry, ref['checkpoint'], seed, entry['id']+f'_seed{seed}')
        by_id = {e['id']: e for e in record['environments']}
        for job in planned:
            ident = job['id'].rsplit('_seed', 1)[0]
            _evaluate_neural(by_id[ident], job['checkpoint'], job['seed'], job['id'])
    analyse(); s.budget()
    stops = record.get('scientific_stops', [])
    status = 'scientific_stop' if not planned else 'prepared_not_trained' if not allow_training else 'incomplete_replication' if stops else 'evaluated'
    result = dict(status=status, scientific_stops=stops, trained_fits=trained, planned_fits=len(planned),
                  allow_training=allow_training, maximum_fits=48, no_stage_extensions=True)
    io.atomic_json(report/'execution_status.json', result)
    write_results(record, result)
    return result


def _markdown_table(frame, columns):
    columns = [c for c in columns if c in frame]
    if frame.empty or not columns:
        return ''
    def cell(value):
        if isinstance(value, (float, np.floating)):
            return f'{value:.6g}' if np.isfinite(value) else 'undefined'
        return str(value).replace('|', '/').replace('\n', ' ')
    lines = ['| '+' | '.join(columns)+' |', '| '+' | '.join(['---']*len(columns))+' |']
    lines += ['| '+' | '.join(cell(v) for v in row)+' |' for row in frame[columns].itertuples(index=False, name=None)]
    return '\n'.join(lines)


def write_results(record, result):
    """Numerical report fragment for the parent, never substitute method prose for data."""
    import json
    destination = _study().REPORT/'D'
    def table(name):
        path = destination/name
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    validity = table('validity.csv'); exact = table('exact_probe_summary.csv')
    contrasts = table('task_contrasts.csv'); interactions = table('task_interactions.csv')
    text = ['# Experiment 1.4: Cross-Category Structure', '',
        f"Execution status: `{result['status']}`. Eligible primary fits: {result['planned_fits']}; "
        f"completed/reused new-condition fits in this invocation: {len(result['trained_fits'])}.", '',
        'Native models were not trained in this invocation.' if not result['allow_training'] else
        'Only validated primary D1/D2 draws were fitted; D0 models were reused.', '',
        '## Manipulation Validity', '',
        _markdown_table(validity, ['environment', 'family', 'variant', 'draw', 'valid', 'primary_valid',
            'adjusted_bridge', 'bridge_drop', 'net_displacement', 'target_displacement', 'hamming',
            'control_movement', 'bridge_separation', 'source_preserved', 'k10_preserved', 'stop_reasons'])
        or 'No manipulation validity rows are available.', '',
        '## Exact Inference', '',
        _markdown_table(exact, ['environment', 'family', 'variant', 'draw', 'distribution', 'support_stratum',
            'defined_supports', 'total_supports', 'context_entropy_bits', 'query_entropy_bits', 'context_information_bits'])
        or 'No evaluated exact-inference supports are available.', '',
        'Posteriors are exact; distributional averages are Monte Carlo estimates, not exhaustive expectations.', '',
        '## Primary Task Contrasts', '',
        _markdown_table(contrasts, ['environment', 'mechanism', 'task', 'dataset', 'analysis_stratum', 'metric',
            'difference', 'ci_low', 'ci_high', 'holm_p', 'paired_items', 'shared_coverage',
            'matrix_draws', 'network_seeds', 'valid_bootstrap_draws', 'status'])
        or 'No evaluated primary task contrasts. No behavioral effect is claimed.', '',
        '## Task Specificity', '',
        _markdown_table(interactions, ['environment', 'mechanism', 'analysis_stratum', 'reference_stratum',
            'metric', 'difference', 'ci_low', 'ci_high', 'holm_p', 'valid_bootstrap_draws', 'status'])
        or 'No evaluated task-by-intervention contrasts. A selective cross-category role is not established.', '',
        '## Stops And Limitations', '',
        '```json', json.dumps(record.get('scientific_stops', []), indent=2), '```', '',
        'Invalid draws and relaxed V6 candidates never enter primary fits. Fewer than three valid matrices '
        'or four native seeds is incomplete replication. Network seeds are not environmental draws. '
        'Undefined supports/statistics stay undefined; report shared-defined coverage, not only maximum coverage. '
        'D4 relocates assignments and preserves margins; D1-D3 remove assignments. They are not interchangeable. '
        'No outcome-selected thresholds, stage extensions, new responses, or paid calls.', '',
        '## Parent Figure Sources', '',
        '- Figure 7: `D/validity.csv` (bridge change, displacement and constraint audits).',
        '- Figure 8: `D/task_contrasts.csv` and `D/task_interactions.csv` '
        '(task-specific D1-minus-D2 effects and direct specificity contrasts).',
        '- Coverage: `D/coverage.csv`; exact diagnostics: `D/exact_probe_summary.csv`.', '']
    destination.mkdir(parents=True, exist_ok=True)
    path = destination/'RESULTS.md'
    temporary = path.with_suffix('.md.temporary'); temporary.write_text('\n'.join(text)); temporary.replace(path)
