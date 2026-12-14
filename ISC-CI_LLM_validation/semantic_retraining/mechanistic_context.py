"""C learned controls and prospective stimuli; never fit human judgments."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from leuven_expansion import stage1_collection as io
from . import mechanistic_study as study, mechanistic_noise as noise
from .mechanistic_readouts import VectorReadout, ApplicationAdapter, fit_application


def recover_context(weight, bias, probabilities):
    w, b, p = [np.asarray(v, float) for v in [weight, bias, probabilities]]
    centered = w-w.mean(0); bc = b-b.mean()
    if p.ndim != 2 or p.shape[1] != len(w) or b.shape != (len(w),):
        raise ValueError('Aligned label head and actual probability rows required')
    if np.linalg.matrix_rank(centered) != w.shape[1]:
        raise ValueError('Context-label head is rank deficient')
    if not np.isfinite(p).all() or p.min() < 0 or not np.allclose(p.sum(1), 1, atol=1e-5):
        raise ValueError('Invalid actual context probabilities')
    logs = np.log(np.maximum(p, float(np.nextafter(np.float32(0), np.float32(1)))))
    raw = (logs-logs.mean(1, keepdims=True)-bc)@np.linalg.pinv(centered).T
    return np.maximum(raw, 0), dict(zero_probability_cells=int((p == 0).sum()),
        subnormal_probability_cells=int(((p > 0) & (p < np.finfo(np.float32).tiny)).sum()),
        projected_to_nonnegative_context=True, negative_recovered_cells=int((raw < 0).sum()),
        maximum_negative_value=float(min(raw.min(), 0)),
        condition_number=float(np.linalg.cond(centered)),
        decoder='privileged within-model known-head pseudoinverse; not an independently learned readout')


def select_novel(candidates, native_deltas, analytic_deltas, excluded=(), maximum=240):
    candidates = np.asarray(candidates, int); native = np.asarray(native_deltas, float); analytic = np.asarray(analytic_deltas, float)
    if native.shape != analytic.shape or native.shape != (4, len(candidates)):
        raise ValueError('Four paired seeds over the same prospective candidates required')
    rows = []; excluded = set(excluded)
    for i, candidate in enumerate(candidates):
        if tuple(candidate) in excluded or not np.isfinite(native[:, i]).all():
            continue
        mean = float(native[:, i].mean()); direction = 1 if mean > 0 else -1
        agreement = float((native[:, i]*direction > 0).mean())
        if agreement < .75 or abs(mean) < .01:
            continue
        am = float(analytic[:, i].mean())
        rows.append(dict(candidate_index=i, direction='increase' if mean > 0 else 'decrease',
            native_delta=mean, analytic_delta=am, mechanism_difference=mean-am,
            seed_direction_agreement=agreement, analytic_seed_agreement=float((analytic[:, i]*np.sign(am) > 0).mean()),
            seed_minimum=float(native[:, i].min()), seed_maximum=float(native[:, i].max()),
            native_seed_deltas=native[:, i].tolist(), analytic_seed_deltas=analytic[:, i].tolist()))
    chosen = []
    for direction in ['increase', 'decrease']:
        group = [r for r in rows if r['direction'] == direction]
        chosen.extend(sorted(group, key=lambda r: (-abs(r['mechanism_difference']), r['candidate_index']))[:maximum//2])
    return chosen


def readout_jobs():
    return [dict(id=f"C_{r['id']}_{kind}", reference_id=r['id'], environment=r['environment'], seed=r['seed'],
                 kind=kind, directory=str(study.OUTPUT/'C/readouts'/f"{r['id']}_{kind}"))
            for r in noise.prepare()['references'] if r['environment'] in study.config()['primary_environments']
            for kind in ['label', 'hidden']]


def precision_audit():
    from iscci_validation.training import load_trained_model
    for ref in noise.prepare()['references']:
        folder = study.OUTPUT/'C/precision'/ref['id']
        if study.done(folder):
            continue
        network, _ = load_trained_model(Path(ref['checkpoint'])); network.eval(); torch.set_num_threads(1)
        with np.load(noise.bank(ref)/'episodes.npz') as bank:
            cp, hidden = bank['test_cp'], bank['test_hidden']
            recovered, info = recover_context(network.context_to_task_output.weight.detach().numpy(),
                network.context_to_task_output.bias.detach().numpy(), cp)
            errors = np.linalg.norm(recovered-hidden, axis=1); native = bank['test_native']
        with torch.no_grad():
            queries = torch.arange(native.shape[1]).expand(len(recovered), -1)
            predictions = []
            for i in range(0, len(recovered), 32):
                predictions.append(network.get_ft_output(queries[i:i+32], torch.tensor(recovered[i:i+32], dtype=torch.float32)).squeeze(-1).sigmoid().numpy())
        prediction = np.concatenate(predictions)
        info.update(environment=ref['environment'], seed=ref['seed'],
            context_rmse=float(np.sqrt(np.mean((recovered-hidden)**2))),
            maximum_context_error=float(abs(recovered-hidden).max()),
            query_probability_maximum_error=float(abs(prediction-native).max()),
            query_probability_rmse=float(np.sqrt(np.mean((prediction-native)**2))),
            finite_precision_losslessness_established=False)
        np.savez_compressed(folder/'roundtrip.npz', state_errors=errors, native=native, recovered_prediction=prediction)
        io.freeze(folder/'audit.json', info); study.finish(folder); study.budget()
    rows = [study.read(p) for p in (study.OUTPUT/'C/precision').glob('*/audit.json')]
    pd.DataFrame(rows).to_csv(study.REPORT/'C/finite_precision_audit.csv', index=False)


def fit_readout(job):
    from iscci_validation.training import load_trained_model
    from .hybrid_improvements_application import behavior
    from .environment_interactions_recovery import RowwiseInference
    ref = next(r for r in noise.prepare()['references'] if r['id'] == job['reference_id'])
    folder = Path(job['directory'])
    if study.done(folder):
        return
    study.require_training_gate(); matrix = pd.read_csv(ref['matrix'], index_col=0)
    network, _ = load_trained_model(Path(ref['checkpoint'])); network.eval(); torch.set_num_threads(1)
    before = io.sha(Path(ref['checkpoint'])); e = noise._environment(ref['environment'])
    h = network.input_to_independent.weight.detach().numpy()[:-1].copy()
    field = 'hidden' if job['kind'] == 'hidden' else 'cp'
    with np.load(noise.bank(ref)/'episodes.npz') as bank:
        with study.training_lock():
            model, info = fit_application(bank['train_'+field], h,
                noise.mask_queries(bank['train_labels'], e['query_train']), bank['validation_'+field],
                noise.mask_queries(bank['validation_labels'], e['query_train']), folder,
                seed=ref['seed'], passes=80, maximum_passes=80, kind=job['kind'], budget=study.budget)
        pred = noise._predict(model, bank['test_'+field], h); rows = []
        for scope, queries in [('known_query', e['query_train']), ('heldout_query', e['query_test'])]:
            frame = pd.DataFrame(noise.episode_losses(pred, bank['test_truth'], bank['test_support'], queries))
            frame['scope'] = scope; frame['episode'] = np.arange(len(frame)); rows.append(frame)
        pd.concat(rows).to_csv(folder/'episode_metrics.csv.gz', index=False)
        np.savez_compressed(folder/'query_predictions.npz', prediction=pred)
    # Both mechanisms receive exactly the same native semantic query embedding.
    adapter = ApplicationAdapter(network, h, model, kind=job['kind'])
    behavior(RowwiseInference(adapter), matrix, folder/'behavior', ref['environment']+'_'+job['kind'], ref['seed'])
    io.freeze(folder/'matching.json', dict(query_information='same frozen native semantic64 vector',
        context_information=field, rank=8, parameter_count=info['parameters'],
        weights_source_sha256=before, sampler_only_supervision=True,
        caveat='equal bilinear rank does not equal total parameter count; no claim of information erasure'))
    if io.sha(Path(ref['checkpoint'])) != before:
        raise ValueError('C readout fit modified native checkpoint')
    study.finish(folder, extra_files=list((folder/'behavior').rglob('*.*')))


def novel_bank():
    from iscci_validation.training import load_trained_model
    from iscci_validation.simulations import _paired_arguments
    folder = study.OUTPUT/'C/prospective'
    if study.done(folder):
        return
    from .mechanistic_nonmonotonicity import prepare
    items = pd.read_csv(study.OUTPUT/'C/original_items.csv'); first, second = _paired_arguments(items)
    outputs = []; banks = {}
    for env in study.config()['primary_environments']:
        refs = [r for r in prepare()['references'] if r['environment'] == env]
        matrix = pd.read_csv(refs[0]['matrix'], index_col=0); x = matrix.to_numpy(float)
        names = matrix.index.tolist(); lookup = {n: i for i, n in enumerate(names)}; excluded = set()
        for i in range(len(first)):
            a, b = first.iloc[i], second.iloc[i]
            supports = [[lookup[str(r[c])] for c in ['Premise 1', 'Premise 2', 'Premise 3'] if pd.notna(r[c])] for r in [a, b]]
            singleton = min(supports, key=len); pair = max(supports, key=len)
            if len(singleton) == 1 and len(pair) == 2:
                added = next(v for v in pair if v not in singleton); q = lookup[str(a['Conclusion'])]
                excluded.update([(singleton[0], added, q), (added, singleton[0], q)])
        rng = np.random.default_rng(202612202); candidates = set(); attempts = 0
        while len(candidates) < 6000 and attempts < 100000:
            a, b, q = map(int, rng.choice(len(x), 3, replace=False)); attempts += 1
            if np.any(x[a]*x[b]) and (a, b, q) not in excluded:
                candidates.add((a, b, q))
        candidates = np.array(sorted(candidates)); n = len(x)
        support = np.vstack([np.column_stack([candidates[:, 0], np.full(len(candidates), n)]), candidates[:, :2]])
        query = np.tile(candidates[:, 2], 2); native_deltas = []; math_deltas = []
        for ref in refs:
            network, _ = load_trained_model(Path(ref['checkpoint'])); network.eval(); native = []; analytic = []
            with torch.no_grad():
                for start in range(0, len(support), 32):
                    s = torch.tensor(support[start:start+32]); q = query[start:start+32]
                    c = network.get_context_rep(s); cp = network.context_to_task_output(c).softmax(-1).numpy()
                    native.extend(network.get_ft_output(torch.tensor(q[:, None]), c).squeeze(-1).squeeze(-1).sigmoid().numpy())
                    analytic.extend(np.sum(cp*x[q], 1))
            native = np.array(native); analytic = np.array(analytic); count = len(candidates)
            native_deltas.append(native[count:]-native[:count]); math_deltas.append(analytic[count:]-analytic[:count]); study.budget()
        native_deltas, math_deltas = np.array(native_deltas), np.array(math_deltas)
        banks.update({env+'_candidates': candidates, env+'_native_delta': native_deltas, env+'_analytic_delta': math_deltas})
        selected = select_novel(candidates, native_deltas, math_deltas, excluded, maximum=120)
        for row in selected:
            a, b, q = candidates[row['candidate_index']]
            row.update(environment=env, premise=names[a], additional_premise=names[b], conclusion=names[q],
                premise_prevalence=int(x[a].sum()), shared_contexts=int(np.sum(x[a]*x[b])),
                conclusion_shared_contexts=int(np.sum(x[a]*x[b]*x[q])),
                original_human_item=False, human_responses_used=False,
                scientific_question='Does native application change premise-extension effects at fixed context probabilities?',
                competing_accounts='native learned query computation versus mathematical membership application',
                manipulation='add one distinct premise to the same argument and conclusion',
                confounds='familiarity, relation strength, feature redundancy, asymmetric premise roles',
                proposed_measure='within-item change in rated inductive strength; counterbalance presentation',
                falsification='independent human premise-extension effects fail the preregistered signed mechanism contrast')
            outputs.append(row)
    np.savez_compressed(folder/'candidate_predictions.npz', **banks)
    pd.DataFrame(outputs).to_csv(folder/'prediction_bank.csv.gz', index=False)
    io.freeze(folder/'design.json', dict(maximum_items=240, candidate_trials_per_environment=6000,
        seed_agreement=.75, minimum_mean_probability_delta=.01, no_new_responses=True,
        selection='descending absolute native-minus-math delta; separate increase/decrease quotas',
        failed_quota_not_filled_by_unstable_items=True))
    study.finish(folder); study.budget()


def summarize():
    from .environment_interactions_controls import computational_bootstrap, correct_families
    folder = study.OUTPUT/'C/statistics'
    if study.done(folder):
        return
    rows = []
    for env in study.config()['primary_environments']:
        for scope in ['known_query', 'heldout_query']:
            for metric in ['excess_brier', 'excess_logloss']:
                seed_values = []
                for seed in range(4):
                    pair = []
                    for kind in ['hidden', 'label']:
                        job = next(j for j in readout_jobs() if j['environment'] == env and j['seed'] == seed and j['kind'] == kind)
                        frame = pd.read_csv(Path(job['directory'])/'episode_metrics.csv.gz')
                        pair.append(frame[frame.scope.eq(scope)].sort_values('episode')[metric].to_numpy())
                    seed_values.append(pair[0]-pair[1])
                rows.append(dict(environment=env, scope=scope, metric=metric,
                    **computational_bootstrap(np.array(seed_values)[None], draws=study.config()['bootstrap_draws'])))
    table = correct_families(pd.DataFrame(rows), ['scope', 'metric'])
    table.to_csv(study.REPORT/'C/hidden_versus_label.csv', index=False)
    study.finish(folder, extra_files=[study.REPORT/'C/hidden_versus_label.csv'])


def run(allow_training=False):
    from .mechanistic_nonmonotonicity import offline
    offline(); precision_audit(); novel_bank()
    if not allow_training:
        return dict(complete=False, offline_complete=True)
    for job in readout_jobs():
        fit_readout(job)
    summarize()
    return dict(complete=True, readout_fits=16, new_native_fits=0)
