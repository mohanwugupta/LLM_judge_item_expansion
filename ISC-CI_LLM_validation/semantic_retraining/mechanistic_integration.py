"""D: nonhuman-selected encoders, frozen predictions, then native CI400."""
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from leuven_expansion import stage1_collection as io
from . import mechanistic_study as study, mechanistic_noise as noise, mechanistic_semantic as semantic


def response_prediction(error, levels, differences):
    x, y = np.asarray(levels, float), np.asarray(differences, float)
    valid = np.isfinite(x+y); x, y = x[valid], y[valid]; order = np.argsort(x); x, y = x[order], y[order]
    good = np.isfinite(error) and len(x) >= 2 and x[0] <= error <= x[-1] and (np.diff(x) > 0).all()
    return dict(predicted_learned_minus_analytic=float(np.interp(error, x, y)) if good else np.nan,
                status='interpolated_nonhuman_response' if good else 'outside_registered_response_domain',
                reconstruction_balanced_brier=float(error), human_results_used=False,
                extrapolation=False, causal_mediation_percentage=None)


def planned_jobs(selected, references, output):
    if len(selected) > 2 or len(set(selected)) != len(selected):
        raise ValueError('At most two distinct modified semantic interventions')
    if not selected:
        return []
    jobs = []
    for ref in references:
        if ref['environment'] not in ['human_unified', 'v6'] or ref['representation'] != 'ISC64':
            continue
        for condition in ['R0', 'R5_PCA64', 'R6_SVD64']+selected:
            ident = f"D_{ref['environment']}_{condition}_seed{ref['seed']}"
            jobs.append(dict(id=ident, environment=ref['environment'], seed=ref['seed'], condition=condition,
                reference_id=ref['id'], new_ci_fit=condition in selected, epochs=400,
                directory=str(Path(output)/'conditions'/ident)))
    return jobs


def prepare():
    folder = study.OUTPUT/'D'; folder.mkdir(parents=True, exist_ok=True); (study.REPORT/'D').mkdir(parents=True, exist_ok=True)
    path = folder/'manifest.json'
    if path.exists():
        record = study.read(path); study.causal_execution._verify(record['sources']); return record
    selection = study.OUTPUT/'A/statistics/integration_selection.json'
    b = study.REPORT/'B/response_functions.csv'
    if not selection.exists() or not b.exists() or not (study.OUTPUT/'C/statistics/complete.json').exists():
        raise ValueError('A--C primary evidence required before D selection')
    chosen = study.read(selection)['selected']; refs = noise.prepare()['references']
    record = dict(selected=chosen, jobs=planned_jobs(chosen, refs, folder),
        sources={str(p): io.sha(p) for p in [selection, b, study.REPORT/'C/hidden_versus_label.csv']},
        status='targeted_integration' if chosen else 'not_triggered_no_supported_accessibility_intervention',
        selection_uses_human_outcomes=False, maximum_new_ci_fits=16,
        fixed_context_before_native_end_to_end=True, automatic_architecture_adoption=False)
    io.freeze(path, record); return record


def reference(job):
    return next(r for r in noise.prepare()['references'] if r['id'] == job['reference_id'])


def representation(job):
    if job['condition'] == 'R0':
        from iscci_validation.training import load_trained_model
        model, _ = load_trained_model(Path(reference(job)['checkpoint']))
        return model.input_to_independent.weight.detach().numpy()[:-1].copy()
    if job['condition'].startswith(('R5_', 'R6_')):
        from iscci_validation.training import load_trained_model
        label = 'PCA64' if job['condition'].startswith('R5_') else 'SVD64'
        ref = next(r for r in study.references() if r['environment'] == job['environment'] and
                   r['seed'] == job['seed'] and r['representation'] == label)
        model, _ = load_trained_model(Path(ref['checkpoint']))
        return model.input_to_independent.weight.detach().numpy()[:-1].copy()
    a = next(j for j in semantic.jobs() if j['environment'] == job['environment'] and
             j['condition'] == job['condition'] and j['seed'] == job['seed'] and j['scope'] == 'full')
    return semantic.representations(a)[0]


def memberships(job):
    from .hybrid_improvements_math import reconstruction
    folder = Path(job['directory'])/'memberships'
    if study.done(folder):
        return folder
    matrix = pd.read_csv(reference(job)['matrix'], index_col=0); h = representation(job)
    if len(h) != len(matrix) or h.shape[1] != 64:
        raise ValueError('Common object/representation mismatch')
    result = reconstruction(h, matrix.values)
    np.savez_compressed(folder/'reconstruction.npz', **{k: v for k, v in result.items() if k != 'splits'}, hub=h)
    info = noise.information_metrics(matrix.values, result['oof'])
    io.freeze(folder/'information.json', dict(**info, nested_ridge=True, splits=result['splits'],
        inventory=matrix.columns.tolist(), checkpoint_source=reference(job)['checkpoint'],
        interpretation='all-context reconstruction for application, NOT target-excluded recovery'))
    study.finish(folder); study.budget(); return folder


def freeze_predictions():
    folder = study.OUTPUT/'D/predictions'
    if study.done(folder):
        return
    record = prepare(); response = pd.read_csv(study.REPORT/'B/response_functions.csv'); rows = []
    for job in record['jobs']:
        m = memberships(job); error = study.read(m/'information.json')['balanced_brier']
        r = response[response.environment.eq(job['environment']) & response.posterior.eq('learned') &
            response.regime.eq('adaptation') & response.passes.eq(80) & response.scope.eq('heldout_query') &
            response.family.isin(['N0', 'N6'])]
        levels = []; gaps = []
        for (family, level), group in r.groupby(['family', 'level']):
            a = group[group.mechanism.eq('M3')].excess_brier
            b = group[group.mechanism.eq('M1')].excess_brier
            if len(a) == len(b) == 1:
                levels.append(0. if family == 'N0' else noise._environment(job['environment'])['levels'][int(level)])
                gaps.append(float(a.iloc[0]-b.iloc[0]))
        rows.append(dict(job_id=job['id'], environment=job['environment'], condition=job['condition'], seed=job['seed'],
            **response_prediction(error, levels, gaps), reconstruction_sha256=io.sha(m/'reconstruction.npz')))
    pd.DataFrame(rows, columns=None if rows else ['job_id', 'environment', 'condition', 'seed', 'status', 'predicted_learned_minus_analytic']).to_csv(folder/'predictions.csv', index=False)
    io.freeze(folder/'registration.json', dict(no_new_D_behavior_has_been_evaluated=True,
        source_hashes=prepare()['sources'], prediction_basis='B N6 graded response, measured full-context OOF ridge error',
        caveat='N6 marginal corruption need not match reconstruction covariance; prospective generalization test'))
    study.finish(folder)


def common_context(job):
    from iscci_validation.training import load_trained_model
    from .mechanistic_readouts import fit_application, ApplicationAdapter
    from .hybrid_improvements_application import behavior
    from .hybrid_improvements_readouts import QueryAdapter
    from .environment_interactions_recovery import RowwiseInference
    folder = Path(job['directory'])/'common_context'
    if study.done(folder):
        return
    study.require_training_gate()
    if not study.done(study.OUTPUT/'D/predictions'):
        raise ValueError('Prospective predictions must be frozen before D evaluation')
    matrix = pd.read_csv(reference(job)['matrix'], index_col=0); e = noise._environment(job['environment'])
    network, _ = load_trained_model(Path(reference(job)['checkpoint'])); network.eval()
    with np.load(memberships(job)/'reconstruction.npz') as saved:
        z = saved['oof'].astype(np.float32)
    with np.load(noise.bank(reference(job))/'episodes.npz') as bank:
        with study.training_lock():
            readout, info = fit_application(bank['train_cp'], z, noise.mask_queries(bank['train_labels'], e['query_train']),
                bank['validation_cp'], noise.mask_queries(bank['validation_labels'], e['query_train']), folder,
                seed=job['seed'], passes=80, maximum_passes=80, budget=study.budget)
        observed = noise.observed_cells(len(z), z.shape[1], bank['train_support'], bank['train_generating'], e['query_train'])
        estimated = noise.estimate_process(matrix.values, z, observed, 'N6')
        corrected = noise.correct_process(z, estimated)
        predictions = dict(analytic=bank['test_cp']@z.T, learned=noise._predict(readout, bank['test_cp'], z),
            corrected=bank['test_cp']@corrected.T, explicit=bank['test_cp']@matrix.values.T)
        records = []
        for name, pred in predictions.items():
            for scope, queries in [('known_query', e['query_train']), ('heldout_query', e['query_test'])]:
                frame = pd.DataFrame(noise.episode_losses(pred, bank['test_truth'], bank['test_support'], queries))
                frame['mechanism'] = name; frame['scope'] = scope; frame['episode'] = np.arange(len(frame)); records.append(frame)
        pd.concat(records).to_csv(folder/'episode_metrics.csv.gz', index=False)
        np.savez_compressed(folder/'query_predictions.npz', **predictions)
    io.freeze(folder/'reliability.json', estimated)
    adapters = dict(analytic=QueryAdapter(network, z, matrix.columns.tolist(), matrix.columns.tolist()),
        learned=ApplicationAdapter(network, z, readout),
        corrected=QueryAdapter(network, corrected, matrix.columns.tolist(), matrix.columns.tolist()))
    for name, adapter in adapters.items():
        behavior(RowwiseInference(adapter), matrix, folder/'behavior'/name, job['environment']+'_'+job['condition']+'_'+name, job['seed'])
        study.budget()
    study.finish(folder, extra_files=list((folder/'behavior').rglob('*.*')), common_posterior_source=reference(job)['checkpoint'])


def native_end_to_end(job):
    from .hybrid_improvements_application import behavior
    from .hybrid_improvements_analysis import conditional_probe
    from .capacity_exposure import fit
    from .transfer_embeddings import frozen_embedding, SETTINGS
    from .environment_interactions_recovery import RowwiseInference
    from iscci_validation.training import save_checkpoint, load_trained_model
    folder = Path(job['directory'])/'native_end_to_end'
    if study.done(folder):
        return
    matrix = pd.read_csv(reference(job)['matrix'], index_col=0).astype(np.int8)
    if not job['new_ci_fit']:
        label = {'R0': 'ISC64', 'R5_PCA64': 'PCA64', 'R6_SVD64': 'SVD64'}[job['condition']]
        ref = next(r for r in study.references() if r['environment'] == job['environment'] and
                   r['seed'] == job['seed'] and r['representation'] == label)
        network, _ = load_trained_model(Path(ref['checkpoint']))
        io.freeze(folder/'reuse.json', dict(checkpoint=ref['checkpoint'], sha256=io.sha(Path(ref['checkpoint']))))
    else:
        study.require_training_gate()
        embedding = frozen_embedding(representation(job), matrix.index.tolist(), matrix.index.tolist())
        saved = sorted(folder.glob('epoch_*/training_state.pt'))
        with study.training_lock():
            if not (folder/'profile.json').exists():
                start = time.process_time()
                if saved:
                    raise ValueError('Unprofiled preexisting native prefix')
                fit(matrix, embedding, job['seed'], 128, 2, directory=folder, milestones=(2,))
                io.freeze(folder/'profile.json', dict(cpu_seconds=time.process_time()-start, retained_prefix=True))
                saved = sorted(folder.glob('epoch_*/training_state.pt'))
            seconds = study.read(folder/'profile.json')['cpu_seconds']
            if study.budget()['cpu_seconds']+seconds*400 > study.config()['resource_limits']['cpu_hours']*3600:
                raise ValueError('D CI400 forecast exceeds unchanged CPU safeguard')
            network, curve = fit(matrix, embedding, job['seed'], 128, 400, directory=folder,
                milestones=(2, 100, 400), resume=saved[-1] if saved else None,
                epoch_hook=lambda *args: study.budget())
        save_checkpoint(folder/'checkpoint.pt', network, matrix, job['condition'], job['seed'], 400, SETTINGS,
            dict(study='mechanistic_foundations_v1', nonhuman_selected=True))
        curve.to_csv(folder/'training_curve.csv', index=False)
    behavior(RowwiseInference(network), matrix, folder/'behavior', job['environment']+'_'+job['condition']+'_native', job['seed'])
    conditional_probe(network, network, matrix, folder/'computational_probe')
    study.finish(folder, extra_files=list((folder/'behavior').rglob('*.*'))+
        list((folder/'computational_probe').rglob('*.*'))+list(folder.glob('epoch_*/*')), new_ci_fit=job['new_ci_fit'])


def summarize():
    from .environment_interactions_controls import computational_bootstrap, correct_families
    folder = study.OUTPUT/'D/statistics'
    if study.done(folder):
        return
    record = prepare(); frames = []; gaps = []; interactions = []
    for j in record['jobs']:
        frame = pd.read_csv(Path(j['directory'])/'common_context/episode_metrics.csv.gz')
        for name in ['environment', 'condition', 'seed']:
            frame[name] = j[name]
        frames.append(frame)
    if frames:
        data = pd.concat(frames, ignore_index=True)
        data.groupby(['environment', 'condition', 'mechanism', 'scope'])[['excess_brier', 'excess_logloss']].mean().reset_index().to_csv(study.REPORT/'D/response_functions.csv', index=False)
        for (env, condition, scope), group in data.groupby(['environment', 'condition', 'scope']):
            for metric in ['excess_brier', 'excess_logloss']:
                cube = []
                for seed in range(4):
                    s = group[group.seed.eq(seed)]
                    a, b = [s[s.mechanism.eq(m)].sort_values('episode')[metric].to_numpy() for m in ['learned', 'analytic']]
                    cube.append(a-b)
                cube = np.array(cube)
                gaps.append(dict(environment=env, condition=condition, scope=scope, metric=metric,
                                 **computational_bootstrap(cube[None], study.config()['bootstrap_draws'])))
                if condition != 'R0':
                    base = data[data.environment.eq(env) & data.condition.eq('R0') & data.scope.eq(scope)]
                    base_cube = np.array([base[base.seed.eq(s) & base.mechanism.eq('learned')].sort_values('episode')[metric].to_numpy()-
                        base[base.seed.eq(s) & base.mechanism.eq('analytic')].sort_values('episode')[metric].to_numpy() for s in range(4)])
                    interactions.append(dict(environment=env, condition=condition, scope=scope, metric=metric,
                        **computational_bootstrap((cube-base_cube)[None], study.config()['bootstrap_draws'])))
        correct_families(pd.DataFrame(gaps), ['scope', 'metric']).to_csv(study.REPORT/'D/application_gaps.csv', index=False)
        correct_families(pd.DataFrame(interactions), ['scope', 'metric']).to_csv(study.REPORT/'D/representation_application_interactions.csv', index=False)
        pred = pd.read_csv(study.OUTPUT/'D/predictions/predictions.csv')
        actual = pd.DataFrame(gaps); actual = actual[actual.scope.eq('heldout_query') & actual.metric.eq('excess_brier')]
        actual = actual.merge(pred.groupby(['environment', 'condition']).predicted_learned_minus_analytic.mean().reset_index(),
                              on=['environment', 'condition'], validate='one_to_one')
        actual.to_csv(study.REPORT/'D/predicted_versus_observed.csv', index=False)
    io.freeze(folder/'status.json', dict(status=record['status'], conditions=len(record['jobs']),
        new_ci_fits=sum(j['new_ci_fit'] for j in record['jobs']), no_automatic_adoption=True))
    study.finish(folder, extra_files=list((study.REPORT/'D').glob('*.csv')))


def run(allow_training=False):
    record = prepare(); freeze_predictions()
    if not allow_training and record['jobs']:
        return dict(complete=False)
    for job in record['jobs']:
        common_context(job)
    for job in record['jobs']:
        native_end_to_end(job)
    summarize()
    return dict(complete=True, status=record['status'], new_ci_fits=sum(j['new_ci_fit'] for j in record['jobs']))
