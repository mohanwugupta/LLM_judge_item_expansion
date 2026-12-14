"""B workflow: intact episodes, independent corruption, bounded matched readouts."""
import hashlib
import shutil
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from scipy.special import xlogy
from leuven_expansion import stage1_collection as io
from . import mechanistic_study as study
from .mechanistic_information import (corrupt, information_metrics, observed_cells, fit_reliability,
                                     correct_reliability, bitflip_correction)
from .mechanistic_readouts import fit_application


def planned_jobs(references, config, output):
    rows = []
    for r in references:
        if r['representation'] != 'ISC64':
            continue
        primary = r['environment'] in config['primary_environments']
        combinations = [('N0', -1, -1)] + [(family, level, draw)
            for family in (config['B']['error_families'][1:] if primary else ['N3', 'N6'])
            for level in (range(3) if primary else [1]) for draw in config['B']['corruption_draws']]
        for posterior in (['learned', 'exact'] if primary else ['learned']):
            for family, level, draw in combinations:
                if posterior == 'exact' and family != 'N0' and (family not in ['N3', 'N6'] or level != 1):
                    continue
                ident = f"B_{r['id']}_{family}_level{level}_draw{draw}_{posterior}"
                sensitivity = primary and posterior == 'learned' and family in ['N3', 'N6'] and level == 1
                rows.append(dict(id=ident, reference_id=r['id'], environment=r['environment'], seed=r['seed'],
                    family=family, level=level, corruption_draw=draw, posterior=posterior,
                    kind='readout', new_isc_fits=0, new_ci_fits=0, passes=80, maximum_passes=160,
                    budget_sensitivity=sensitivity, directory=str(Path(output)/'readouts'/ident)))
    return rows


def corruption_seed(environment, family, level, draw, phase):
    text = f'mechanistic_v1|{environment}|{family}|{level}|{draw}|{phase}'
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'little')


def query_split(objects):
    shuffled = np.random.default_rng(202612191).permutation(objects)
    test = np.sort(shuffled[:max(1, round(objects*.2))]); train = np.sort(shuffled[len(test):])
    return train, test


def mask_queries(labels, allowed):
    result = np.asarray(labels, np.float32).copy(); permit = np.zeros(result.shape[1], bool)
    permit[np.asarray(allowed, int)] = True; result[:, ~permit] = np.nan
    return result


def episode_losses(prediction, truth, support, queries):
    p, t = np.asarray(prediction, float), np.asarray(truth, float)
    if p.shape != t.shape or p.ndim != 2 or not np.isfinite(p).all() or not np.isfinite(t).all():
        raise ValueError('Aligned finite query predictions required')
    if t.min() < -1e-12 or t.max() > 1+1e-12 or p.min() < -1e-5 or p.max() > 1+1e-5:
        raise ValueError('Grossly invalid prediction/reference probabilities')
    t = np.clip(t, 0, 1); p = np.clip(p, 1e-7, 1-1e-7)
    mask = np.zeros(p.shape, bool); mask[:, np.asarray(queries, int)] = True
    for i, row in enumerate(np.asarray(support, int)):
        mask[i, row[row < p.shape[1]]] = False
    count = mask.sum(1)
    if not count.min():
        raise ValueError('No permitted query observations in an episode')
    error = (p-t)**2; logloss = -t*np.log(p)-(1-t)*np.log1p(-p)
    entropy = -xlogy(t, t)-xlogy(1-t, 1-t)
    def mean(v):
        return (v*mask).sum(1)/count
    return dict(excess_brier=mean(error), brier=mean(error+t*(1-t)),
                log_loss=mean(logloss), excess_logloss=mean(logloss-entropy),
                calibration_bias=mean(p-t), query_count=count)


def prepare():
    folder = study.OUTPUT/'B'; report = study.REPORT/'B'
    folder.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    path = folder/'manifest.json'
    if path.exists():
        record = study.read(path); study.causal_execution._verify(record['sources']); return record
    from . import hybrid_improvements_study as historical
    refs = [r for r in study.references() if r['representation'] == 'ISC64']
    sources = {}; environments = []
    for environment in ['human_original', 'human_unified', 'v6', 'nova']:
        selected = sorted([r for r in refs if r['environment'] == environment], key=lambda r: r['seed'])
        if [r['seed'] for r in selected] != [0, 1, 2, 3]:
            raise ValueError('Four verified posterior sources per environment required')
        x = pd.read_csv(selected[0]['matrix'], index_col=0)
        errors = []
        for r in selected:
            current = pd.read_csv(r['matrix'], index_col=0)
            if not current.equals(x):
                raise ValueError('Reference seed changes the semantic environment')
            reconstruction = historical.OUTPUT/'application'/r['id']/'reconstruction.npz'
            with np.load(reconstruction) as z:
                if z['oof'].shape != x.shape:
                    raise ValueError('Historical reconstructed membership identities changed')
                errors.append(information_metrics(x.values, z['oof'])['balanced_brier'])
            for p in [Path(r['checkpoint']), Path(r['matrix']), reconstruction,
                      historical.OUTPUT/'application'/r['id']/'test_episodes.npz',
                      historical.OUTPUT/'application'/r['id']/'query_predictions.npz']:
                sources[str(p)] = io.sha(p)
        reference_error = float(np.median(errors))
        if not np.isfinite(reference_error) or reference_error <= 0:
            raise ValueError('No positive empirical reconstruction-error range for graded pilot')
        levels = [float(min(.45, m*reference_error)) for m in study.config()['B']['error_multipliers']]
        train, test = query_split(len(x))
        environments.append(dict(id=environment, matrix=selected[0]['matrix'], levels=levels,
            prior_oof_balanced_errors=errors, empirical_level_reference='median four previous OOF seed errors; no human outcomes',
            query_train=train.tolist(), query_test=test.tolist(),
            empirical_residual_reference=selected[0]['id'],
            empirical_residual_pool='frozen original seed0 OOF residuals, training query donors only'))
    record = dict(references=refs, environments=environments, sources=sources,
                  jobs=planned_jobs(refs, study.config(), folder),
                  no_native_training=True, transfer_source='N3 intermediate; weights never refit at transfer evaluation',
                  matched_behavioral_anchors=['N0', 'N3_intermediate', 'N6_intermediate'],
                  training_corruption_draws=2, independent_evaluation_corruption_draws=2,
                  posterior_replication='N0 and N3/N6 intermediate only')
    io.freeze(path, record)
    pd.DataFrame(record['jobs']).to_csv(report/'fit_manifest.csv', index=False)
    return record


def jobs():
    return prepare()['jobs']


def _reference(job):
    return next(r for r in prepare()['references'] if r['id'] == job['reference_id'])


def _environment(label):
    return next(e for e in prepare()['environments'] if e['id'] == label)


def bank(reference):
    from iscci_validation.training import load_trained_model
    from .hybrid_improvements_readouts import episodes, probabilities, exact_probabilities
    from . import hybrid_improvements_study as historical
    folder = study.OUTPUT/'B/banks'/reference['id']
    if study.done(folder):
        return folder
    matrix = pd.read_csv(reference['matrix'], index_col=0); x = matrix.to_numpy(float)
    network, metadata = load_trained_model(Path(reference['checkpoint'])); torch.set_num_threads(1)
    before = io.sha(Path(reference['checkpoint']))
    if metadata['object_names'] != matrix.index.tolist() or metadata['task_names'] != matrix.columns.tolist():
        raise ValueError('Frozen context-bank identity mismatch')
    arrays = {}; counts = [('train', 2048, 20261212), ('validation', 512, 20261214), ('test', 512, 20261213)]
    for name, count, seed in counts:
        support, generating, labels = episodes(x, count, seed)
        cp, entropy, native = probabilities(network, support, x)
        hidden = []
        with torch.no_grad():
            for i in range(0, len(support), 32):
                hidden.append(network.get_context_rep(torch.tensor(support[i:i+32])).numpy())
        arrays.update({name+'_support': support, name+'_generating': generating, name+'_labels': labels,
                       name+'_cp': cp, name+'_hidden': np.concatenate(hidden), name+'_entropy': entropy,
                       name+'_exact': exact_probabilities(x, support)})
        if name == 'test':
            original = historical.OUTPUT/'application'/reference['id']
            with np.load(original/'test_episodes.npz') as z:
                if not np.array_equal(support, z['support']) or not np.allclose(cp, z['native_posterior'], atol=1e-6, rtol=0):
                    raise ValueError('Original held-out episode/posterior parity failed')
                arrays['test_truth'] = z['truth'].copy(); arrays['test_cp'] = z['native_posterior'].copy()
            with np.load(original/'query_predictions.npz') as z:
                if not np.allclose(native, z['Q0_native'], atol=1e-6, rtol=0):
                    raise ValueError('Original native query parity failed')
                arrays['test_native'] = z['Q0_native'].copy()
    np.savez_compressed(folder/'episodes.npz', **arrays)
    io.freeze(folder/'sources.json', dict(checkpoint=reference['checkpoint'], sha256=before,
        objects=matrix.index.tolist(), features=matrix.columns.tolist(), posterior_source_frozen=True,
        sampler='original one/two-support generating-context membership, without replacement'))
    if io.sha(Path(reference['checkpoint'])) != before:
        raise ValueError('Bank creation modified frozen context checkpoint')
    study.finish(folder, original_episode_and_prediction_parity=True); study.budget()
    return folder


def corruption(environment, family, level, draw, phase):
    e = _environment(environment); matrix = pd.read_csv(e['matrix'], index_col=0); x = matrix.to_numpy(float)
    if family == 'N0':
        level, draw, phase = -1, -1, 'identity'
    folder = study.OUTPUT/'B/corruptions'/environment/f'{family}_{level}_{phase}_draw{draw}'
    if study.done(folder):
        with np.load(folder/'memberships.npz') as z:
            return z['memberships'].copy(), study.read(folder/'parameters.json')
    groups = None; residuals = None
    if family == 'N5':
        old_e = next(v for v in study.read(study.previous.OUTPUT/'B/manifest.json')['environments'] if v['id'] == environment)
        labels = pd.read_csv(Path(old_e['directory'])/'labels.csv').set_index('feature_id').task_id
        if not set(matrix.columns) <= set(labels.index):
            raise ValueError('Structured corruption lacks verified original numeric task grouping')
        groups = labels.loc[matrix.columns].to_numpy()
    if family == 'N6':
        from . import hybrid_improvements_study as historical
        source = historical.OUTPUT/'application'/e['empirical_residual_reference']/'reconstruction.npz'
        with np.load(source) as z:
            residuals = z['oof']-x
    target = 0. if family == 'N0' else e['levels'][level]
    memberships, info = corrupt(x, family, target, corruption_seed(environment, family, level, draw, phase),
        groups=groups, residuals=residuals, donor_rows=e['query_train'])
    memberships = memberships.astype(np.float32)
    info.update(environment=environment, phase=phase, draw=draw, level_index=level,
                noise_shared_across_network_seeds=True, scientific_matrix_unchanged=True)
    np.savez_compressed(folder/'memberships.npz', memberships=memberships,
                        object_ids=np.array(matrix.index, dtype=str), feature_ids=np.array(matrix.columns, dtype=str))
    io.freeze(folder/'parameters.json', info); study.finish(folder)
    return memberships, info


def _posterior_arrays(episode_bank, posterior, phase):
    return episode_bank[phase+('_exact' if posterior == 'exact' else '_cp')].astype(np.float32)


def _predict(readout, p, membership):
    chunks = []
    with torch.no_grad():
        for i in range(0, len(p), 64):
            chunks.append(readout(torch.as_tensor(p[i:i+64], dtype=torch.float32),
                                  torch.as_tensor(membership, dtype=torch.float32)).sigmoid().numpy())
    return np.concatenate(chunks)


def fit_job(job, passes=80, profile_only=False):
    if passes != 80:
        raise ValueError('Use fit_sensitivity to preserve the immutable 80-pass fit')
    study.require_training_gate(); reference = _reference(job); e = _environment(job['environment'])
    folder = Path(job['directory'])
    if passes == 80 and study.done(folder):
        return
    base = bank(reference); z, noise = corruption(job['environment'], job['family'], job['level'], job['corruption_draw'], 'train')
    vz, _ = corruption(job['environment'], job['family'], job['level'], job['corruption_draw'], 'validation')
    with np.load(base/'episodes.npz') as arrays:
        cp, vp = [_posterior_arrays(arrays, job['posterior'], phase) for phase in ['train', 'validation']]
        y, vy = [mask_queries(arrays[phase+'_labels'], e['query_train']) for phase in ['train', 'validation']]
        observed = observed_cells(z.shape[0], z.shape[1], arrays['train_support'], arrays['train_generating'], e['query_train'])
        entropy = arrays['train_entropy'] if job['posterior'] == 'learned' else -np.sum(cp*np.log(np.maximum(cp, 1e-30)), 1)/max(np.log(cp.shape[1]), 1e-20)
    matrix = pd.read_csv(reference['matrix'], index_col=0)
    profile = folder/'profile.json'
    with study.training_lock():
        started = time.process_time()
        initial = 1 if not profile.exists() else passes
        readout, info = fit_application(cp, z, y, vp, vy, folder, seed=job['seed'], passes=initial,
             maximum_passes=160, validation_membership=vz, budget=study.budget)
        if not profile.exists():
            elapsed = time.process_time()-started
            io.freeze(profile, dict(actual_pass1_cpu_seconds=elapsed, prefix_retained=True,
                conservative_remaining_cpu_seconds=elapsed*(passes-1)*2, parameters=info['parameters'],
                known_query_labels=int(np.isfinite(y).sum()), no_reference_training=True))
        measured = study.read(profile); consumed = study.budget()
        if profile_only:
            return measured
        if consumed['cpu_seconds']+measured['conservative_remaining_cpu_seconds'] > study.config()['resource_limits']['cpu_hours']*3600:
            raise ValueError('Actual readout profile exceeds shared CPU safeguard')
        readout, info = fit_application(cp, z, y, vp, vy, folder, seed=job['seed'], passes=passes,
             maximum_passes=160, validation_membership=vz, budget=study.budget)
    if passes != 80:
        return readout, info
    reliability = fit_reliability(matrix.values, z, observed)
    io.freeze(folder/'reliability.json', reliability)
    io.freeze(folder/'estimated_process.json', estimate_process(matrix.values, z, observed, job['family']))
    from .hybrid_improvements_math import fit_recalibration
    weights = fit_recalibration(cp.astype(float)@z.astype(float).T, entropy, y)
    io.freeze(folder/'recalibration.json', dict(weights=weights.tolist(), training_only=True, original_three_parameter_model=True))
    np.savez_compressed(folder/'training_observation_mask.npz', observed=observed,
                        query_train=np.asarray(e['query_train']), query_test=np.asarray(e['query_test']))
    io.freeze(folder/'source_binding.json', dict(reference_checkpoint=reference['checkpoint'],
        reference_sha256=io.sha(Path(reference['checkpoint'])), training_corruption_sha256=io.sha(study.OUTPUT/'B/corruptions'/
            job['environment']/(f"{job['family']}_{job['level']}_train_draw{job['corruption_draw']}" if job['family'] != 'N0' else 'N0_-1_identity_draw-1')/'memberships.npz'),
        generating_X_unchanged=True, hidden_state_not_supplied=True, query_ids_not_supplied=True))
    study.finish(folder, fit_only=True, condition=job, optimization_passes=80)


def load_readout(job, passes=80):
    from .environment_interactions_controls import LearnedQueryReadout
    state = torch.load(Path(job['directory'])/f'epoch_{passes:04d}.pt', weights_only=False, map_location='cpu')
    context_width = len(state['model']['diagonal'])
    model = LearnedQueryReadout(context_width); model.load_state_dict(state['model']); model.eval()
    return model


def estimate_process(x, z, observed, family):
    """Use only sampler-observed training targets, never held-out truth cells."""
    x, z, observed = np.asarray(x, float), np.asarray(z, float), np.asarray(observed, bool)
    histogram = fit_reliability(x, z, observed)
    record = dict(family=family, prevalence=histogram['prevalence'], training_only=True,
                  observed_cells=int(observed.sum()))
    if family == 'N0':
        return record
    if family in ['N1', 'N2', 'N3', 'N5']:
        negative, positive = observed & (x == 0), observed & (x == 1)
        record.update(fp=float((np.count_nonzero(z[negative] >= .5)+.5)/(negative.sum()+1)),
                      fn=float((np.count_nonzero(z[positive] < .5)+.5)/(positive.sum()+1)))
    elif family == 'N4':
        count = observed.sum(0); denom = np.maximum(count, 1)
        xm = (x*observed).sum(0)/denom; zm = (z*observed).sum(0)/denom
        xc = (x-xm)*observed; zc = (z-zm)*observed
        slope = float(np.sum(xc*zc)/max(np.sum(xc*xc), 1e-30))
        alpha = float(np.clip(1-slope, 0, 1))
        pi = np.array(record['prevalence'])
        if alpha > 1e-8:
            pi = np.where(count > 0, np.clip((zm-slope*xm)/alpha, 0, 1), pi)
        record.update(alpha=alpha, prevalence=pi.tolist())
    else:
        record['histogram'] = histogram
    return record


def correct_process(z, record):
    family = record['family']; z = np.asarray(z, float)
    if family == 'N0':
        return z.copy()
    if family in ['N1', 'N2', 'N3', 'N5']:
        return bitflip_correction(z, np.asarray(record['prevalence']), record['fp'], record['fn'])
    if family == 'N4':
        alpha = record['alpha']; pi = np.asarray(record['prevalence'])
        return np.clip((z-alpha*pi)/(1-alpha), 0, 1) if alpha < 1-1e-8 else np.broadcast_to(pi, z.shape).copy()
    return correct_reliability(z, record['histogram'])


def oracle_process(environment, family, noise):
    """Privileged marginal-process oracle, not a joint Bayes-optimal estimator."""
    e = _environment(environment); x = pd.read_csv(e['matrix'], index_col=0).to_numpy(float)
    record = dict(family=family, prevalence=x.mean(0).tolist(), privileged=True)
    if family in ['N1', 'N2', 'N3', 'N5']:
        record.update(fp=noise['false_positive_probability'], fn=noise['false_negative_probability'])
    elif family == 'N4':
        record.update(alpha=noise['alpha'])
    elif family == 'N6':
        # Large deterministic draws integrate the known conditional residual process.
        # This is an approximate ten-bin marginal oracle, explicitly not exact.
        from . import hybrid_improvements_study as historical
        with np.load(historical.OUTPUT/'application'/e['empirical_residual_reference']/'reconstruction.npz') as saved:
            residual = saved['oof']-x
        donors = np.asarray(e['query_train']); bins = 10; density = []
        for truth in [0, 1]:
            counts = np.zeros(bins)
            for f in range(x.shape[1]):
                pool = residual[donors, f][x[donors, f] == truth]
                if not len(pool):
                    pool = residual[donors][x[donors] == truth]
                values = np.clip(truth+noise['scale']*pool, 0, 1)
                h = np.bincount(np.minimum((values*bins).astype(int), bins-1), minlength=bins)
                counts += h/max(h.sum(), 1)
            density.append(((counts+1e-8)/(counts.sum()+bins*1e-8)).tolist())
        record.update(histogram=dict(bins=bins, negative_density=density[0], positive_density=density[1],
                                    prevalence=record['prevalence']),
                      limitation='known-process pooled ten-bin marginal likelihood, not full joint oracle')
    return record


def fork_sensitivity(base, destination):
    base, destination = Path(base), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint = base/'epoch_0080.pt'; target = destination/'optimizer.pt'
    if not target.exists():
        shutil.copy2(checkpoint, target)
        if io.sha(target) != io.sha(checkpoint):
            raise ValueError('80-pass sensitivity prefix parity failed')
        io.freeze(destination/'prefix.json', dict(source=str(checkpoint), sha256=io.sha(checkpoint),
                                                exact_optimizer_rng_prefix=True))
    return destination


def fit_sensitivity(job):
    if not job['budget_sensitivity']:
        raise ValueError('Unregistered optimization sensitivity')
    study.require_training_gate(); fit_job(job)
    folder = study.OUTPUT/'B/sensitivity'/job['id']
    if study.done(folder):
        return dict(job, directory=str(folder))
    fork_sensitivity(job['directory'], folder)
    e = _environment(job['environment']); ref = _reference(job)
    z, _ = corruption(job['environment'], job['family'], job['level'], job['corruption_draw'], 'train')
    vz, _ = corruption(job['environment'], job['family'], job['level'], job['corruption_draw'], 'validation')
    with np.load(bank(ref)/'episodes.npz') as arrays, study.training_lock():
        fit_application(_posterior_arrays(arrays, job['posterior'], 'train'), z,
            mask_queries(arrays['train_labels'], e['query_train']),
            _posterior_arrays(arrays, job['posterior'], 'validation'),
            mask_queries(arrays['validation_labels'], e['query_train']), folder,
            seed=job['seed'], passes=160, maximum_passes=160, validation_membership=vz, budget=study.budget)
    study.finish(folder, optimization_passes=160, independent_fit=False, native_prefix_reused=True)
    return dict(job, directory=str(folder))


def application_predictions(cp, z, native, readout, weights, estimated, oracle):
    from .hybrid_improvements_math import calibrated_probability
    cp, z = np.asarray(cp, float), np.asarray(z, float)
    entropy = -np.sum(cp*np.log(np.maximum(cp, 1e-30)), 1)/max(np.log(cp.shape[1]), 1e-20)
    analytic = cp@z.T
    return dict(M0=np.asarray(native).copy(), M1=analytic,
                M2=calibrated_probability(analytic, entropy, weights), M3=_predict(readout, cp, z),
                M4=cp@correct_process(z, estimated).T, M5=cp@correct_process(z, oracle).T)


def evaluate_job(job, transfer=False, sensitivity=False, human=True):
    from iscci_validation.training import load_trained_model
    from .hybrid_improvements_application import behavior
    from .hybrid_improvements_readouts import QueryAdapter
    from .mechanistic_readouts import ApplicationAdapter
    from .environment_interactions_recovery import RowwiseInference
    ref = _reference(job); e = _environment(job['environment']); train_job = job
    if transfer:
        if job['environment'] not in study.config()['primary_environments'] or job['posterior'] != 'learned':
            return
        train_job = next(j for j in jobs() if j['reference_id'] == job['reference_id'] and
                         j['family'] == 'N3' and j['level'] == 1 and
                         j['corruption_draw'] == max(job['corruption_draw'], 0) and j['posterior'] == 'learned')
    fit_job(train_job)
    fit_folder = Path(train_job['directory']); read_job = train_job
    if sensitivity:
        read_job = fit_sensitivity(train_job)
    regime = 'transfer' if transfer else 'adaptation'
    folder = study.OUTPUT/'B/evaluation'/regime/('passes160' if sensitivity else 'passes80')/job['id']
    if study.done(folder):
        return
    readout = load_readout(read_job, 160 if sensitivity else 80)
    weights = study.read(fit_folder/'recalibration.json')['weights']
    estimated = study.read(fit_folder/'estimated_process.json')
    matrix = pd.read_csv(ref['matrix'], index_col=0)
    network, _ = load_trained_model(Path(ref['checkpoint'])); network.eval(); torch.set_num_threads(1)
    before = io.sha(Path(ref['checkpoint'])); summaries = []
    draws = [-1] if job['family'] == 'N0' else study.config()['B']['corruption_draws']
    with np.load(bank(ref)/'episodes.npz') as arrays:
        cp = _posterior_arrays(arrays, job['posterior'], 'test')
        support, truth, native = arrays['test_support'], arrays['test_truth'], arrays['test_native']
        for draw in draws:
            destination = folder/f'test_draw{draw}'
            if study.done(destination):
                summaries.append(pd.read_csv(destination/'episode_metrics.csv.gz')); continue
            z, parameters = corruption(job['environment'], job['family'], job['level'], draw, 'test')
            oracle = oracle_process(job['environment'], job['family'], parameters)
            predictions = application_predictions(cp, z, native, readout, weights, estimated, oracle)
            records = []
            for name, prediction in predictions.items():
                for scope, queries in [('known_query', e['query_train']), ('heldout_query', e['query_test'])]:
                    losses = episode_losses(prediction, truth, support, queries)
                    frame = pd.DataFrame(losses); frame['episode'] = np.arange(len(frame))
                    frame['scope'] = scope; frame['mechanism'] = name; records.append(frame)
            data = pd.concat(records, ignore_index=True)
            for k in ['environment', 'seed', 'family', 'level', 'corruption_draw', 'posterior']:
                data[k] = job[k]
            data['evaluation_draw'] = draw; data['regime'] = regime; data['passes'] = 160 if sensitivity else 80
            data.to_csv(destination/'episode_metrics.csv.gz', index=False)
            np.savez_compressed(destination/'predictions.npz', support=support, truth=truth, **predictions)
            io.freeze(destination/'information_quality.json', dict(
                **information_metrics(matrix.values, z, cp), parameters=parameters,
                oracle=oracle, estimated_from_training_only=True, checkpoint_sha256=before,
                fitted_source=train_job['id'], no_refitting_at_evaluation=True))
            # Behavioral anchors are registered, never chosen using human accuracy.
            anchor = job['family'] == 'N0' or (job['family'] in ['N3', 'N6'] and job['level'] == 1)
            if human and anchor and job['posterior'] == 'learned' and not sensitivity:
                adapters = dict(M1=QueryAdapter(network, z, matrix.columns.tolist(), matrix.columns.tolist()),
                    M2=QueryAdapter(network, z, matrix.columns.tolist(), matrix.columns.tolist(), weights),
                    M3=ApplicationAdapter(network, z, readout),
                    M4=QueryAdapter(network, correct_process(z, estimated), matrix.columns.tolist(), matrix.columns.tolist()),
                    M5=QueryAdapter(network, correct_process(z, oracle), matrix.columns.tolist(), matrix.columns.tolist()))
                for name, adapter in adapters.items():
                    study.budget()
                    behavior(RowwiseInference(adapter), matrix, destination/'behavior'/name,
                             job['environment']+'_'+regime+'_'+name, job['seed'], job['corruption_draw'])
            study.finish(destination, extra_files=list((destination/'behavior').rglob('*.*')),
                         evaluation_draw=draw, no_native_training=True)
            summaries.append(data); study.budget()
    pd.concat(summaries, ignore_index=True).to_csv(folder/'episode_metrics.csv.gz', index=False)
    if io.sha(Path(ref['checkpoint'])) != before:
        raise ValueError('Noise evaluation modified the context posterior source')
    study.finish(folder, checkpoint_sha256=before, regime=regime,
                 optimization_passes=160 if sensitivity else 80)


def summarize():
    from .mechanistic_statistics import crossed_corruption_bootstrap, crossed_difference, crossover
    from .environment_interactions_controls import correct_families
    folder = study.OUTPUT/'B/statistics'
    if study.done(folder):
        return pd.read_csv(study.REPORT/'B/paired_interactions.csv')
    metric_files = list((study.OUTPUT/'B/evaluation').glob('*/*/*/episode_metrics.csv.gz'))
    if not metric_files:
        raise ValueError('No B evaluations')
    # Load only the compact per-episode losses, not the full query prediction tensors.
    frames = [pd.read_csv(p, usecols=['environment', 'seed', 'family', 'level', 'corruption_draw',
        'evaluation_draw', 'posterior', 'regime', 'passes', 'scope', 'mechanism', 'episode',
        'excess_brier', 'excess_logloss', 'calibration_bias']) for p in metric_files]
    data = pd.concat(frames, ignore_index=True); del frames
    keys = ['environment', 'posterior', 'regime', 'passes', 'scope', 'family', 'level']
    means = data.groupby(keys+['mechanism'], dropna=False)[['excess_brier', 'excess_logloss', 'calibration_bias']].mean().reset_index()
    means.to_csv(study.REPORT/'B/response_functions.csv', index=False)
    cubes = {}; records = []; comparisons = [('M3', 'M1'), ('M3', 'M4'), ('M4', 'M1'), ('M5', 'M1'), ('M2', 'M1')]
    for key, group in data.groupby(keys, sort=True):
        for a, b in comparisons:
            paired = group[group.mechanism.eq(a)].merge(group[group.mechanism.eq(b)],
                on=['corruption_draw', 'evaluation_draw', 'seed', 'episode'], suffixes=('_a', '_b'), validate='one_to_one')
            for metric in ['excess_brier', 'excess_logloss']:
                difference = paired[metric+'_a']-paired[metric+'_b']
                indexed = paired[['corruption_draw', 'evaluation_draw', 'seed', 'episode']].copy(); indexed['v'] = difference
                axes = [sorted(indexed[c].unique()) for c in indexed.columns[:-1]]
                full = pd.MultiIndex.from_product(axes, names=indexed.columns[:-1])
                cube = indexed.set_index(list(indexed.columns[:-1])).reindex(full).v.to_numpy().reshape(*map(len, axes))
                if axes[2] != [0, 1, 2, 3] or axes[3] != list(range(512)):
                    raise ValueError('Incomplete paired B seed/episode inventory')
                cubes[(key, a, b, metric)] = cube
                result = crossed_corruption_bootstrap(cube, study.config()['bootstrap_draws'])
                records.append(dict(zip(keys, key), a=a, b=b, metric=metric, contrast='mechanism_gap', **result))
    for (key, a, b, metric), cube in list(cubes.items()):
        if key[-2] == 'N0':
            continue
        zero_key = key[:-2]+('N0', -1)
        reference = cubes.get((zero_key, a, b, metric))
        if reference is None:
            continue
        result = crossed_difference(cube, reference, study.config()['bootstrap_draws'], paired_training=key[2] == 'transfer')
        records.append(dict(zip(keys, key), a=a, b=b, metric=metric,
                            contrast='noise_minus_zero_gap', **result))
    for (key, a, b, metric), cube in list(cubes.items()):
        candidates = []
        if key[1] == 'learned':
            candidates.append((key[:1]+('exact',)+key[2:], 'learned_minus_exact_posterior_gap', True, True))
        if key[3] == 160:
            candidates.append((key[:3]+(80,)+key[4:], 'passes160_minus80_gap', True, True))
        if key[2] == 'transfer' and key[-2] != 'N0':
            candidates.append((key[:2]+('adaptation',)+key[3:], 'transfer_minus_adaptation_gap', key[-2] == 'N3' and key[-1] == 1, True))
        for refkey, contrast, paired_training, paired_evaluation in candidates:
            reference = cubes.get((refkey, a, b, metric))
            if reference is not None:
                result = crossed_difference(cube, reference, study.config()['bootstrap_draws'],
                    paired_training=paired_training, paired_evaluation=paired_evaluation)
                records.append(dict(zip(keys, key), a=a, b=b, metric=metric, contrast=contrast, **result))
    table = correct_families(pd.DataFrame(records), ['posterior', 'regime', 'passes', 'scope', 'metric', 'contrast'])
    table.to_csv(study.REPORT/'B/paired_interactions.csv', index=False)
    roots = []
    primary = table[table.contrast.eq('mechanism_gap') & table.a.eq('M3') & table.b.eq('M1') &
                    table.passes.eq(80) & table.regime.eq('adaptation') & table.metric.eq('excess_brier')]
    for key, group in primary[~primary.family.eq('N0')].groupby(['environment', 'posterior', 'scope', 'family']):
        zero = primary[primary.environment.eq(key[0]) & primary.posterior.eq(key[1]) & primary.scope.eq(key[2]) & primary.family.eq('N0')]
        if len(zero) != 1:
            continue
        levels = [0.]+[_environment(key[0])['levels'][int(k)] for k in group.level]
        values = [zero.difference.iloc[0]]+group.difference.tolist()
        roots.append(dict(zip(['environment', 'posterior', 'scope', 'family'], key), **crossover(levels, values)))
    io.freeze(folder/'crossover_diagnostics.json', roots)
    study.finish(folder, extra_files=[study.REPORT/'B/response_functions.csv', study.REPORT/'B/paired_interactions.csv'])
    return table


def transfer_jobs(job):
    if job['family'] != 'N0':
        return [job]
    return [dict(job, id=job['id']+f'_transfer_training_draw{draw}', corruption_draw=draw) for draw in [0, 1]]


def run(allow_training=False):
    record = prepare()
    for ref in record['references']:
        bank(ref)
    if not allow_training:
        return dict(complete=False, offline_complete=True)
    for job in record['jobs']:
        fit_job(job); evaluate_job(job)
    for job in record['jobs']:
        if job['posterior'] == 'learned' and job['environment'] in study.config()['primary_environments']:
            for target in transfer_jobs(job):
                evaluate_job(target, transfer=True)
        if job['budget_sensitivity']:
            evaluate_job(job, sensitivity=True, human=False)
    summarize()
    return dict(complete=True, readout_fits=len(record['jobs']), native_fits=0)
