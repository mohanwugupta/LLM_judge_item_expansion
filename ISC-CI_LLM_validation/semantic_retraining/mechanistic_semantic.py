"""A workflow: audited reuse, targeted semantic fits, common adequate probes."""
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from leuven_expansion import stage1_collection as io
from . import mechanistic_study as study
from . import environment_interactions_heldout as old
from . import mechanistic_learning as learning
from .mechanistic_decoders import nested_probe


def planned_jobs(environments, config, output):
    result = []
    for e in environments:
        parts = [dict(id='full', family='full', draw=-1)] + [p for p in e['partitions']
                 if p['family'] in config['A']['initial_heldout_families'] and p['draw'] in config['A']['partition_draws']]
        for p in parts:
            for seed in config['seeds']:
                for condition in ['R0']+config['A']['interventions']:
                    ident = f"A_{e['id']}_{p['id']}_{condition}_seed{seed}"
                    reference = e['checkpoints'][seed] if p['id'] == 'full' else str(study.previous.OUTPUT/'B/fits'/f"B_{e['id']}_{p['id']}_seed{seed}/epoch_040/model.pt")
                    result.append(dict(id=ident, kind='ISC40', environment=e['id'], partition=p['id'],
                        scope='full' if p['id'] == 'full' else 'heldout', draw=p['draw'], seed=seed,
                        condition=condition, epochs=40, width=64, reuse=condition == 'R0',
                        checkpoint=reference if condition == 'R0' else str(Path(output)/'models'/ident/'epoch_040/model.pt'),
                        reference=reference, directory=str(Path(output)/'models'/ident),
                        retained_full_states=[1, 40], intermediate_hub_epochs=[5, 10, 20, 30, 40]))
    return result


def reconcile_previous_coverage(frame):
    frame = frame.copy()
    frame['status'] = [study.classify_previous_pending(r.reason, r.outcome) for r in frame.itertuples()]
    frame['repaired'] = False
    frame['historical_fit_completion_is_not_contrast_coverage'] = True
    frame['explanation'] = np.where(frame.status.eq('deferred'),
        'No computational overlap/exact prediction rows were produced; not a failed native fit.',
        'Too few shared-defined applicable context/LCA predictions; not an estimated zero effect.')
    return frame


def select_interventions(table, threshold=.01, maximum=2):
    eligible = []
    for condition, group in table.groupby('condition'):
        if set(group.environment) != {'human_unified', 'v6'} or len(group) != 2:
            continue
        if not (group.model_seeds.eq(4) & group.feature_draws.eq(2) & group.adequate_fraction.ge(.9)).all():
            continue
        if not np.isfinite(group[['difference', 'ci_low', 'ci_high']]).all().all():
            continue
        if not (group.difference.abs().ge(threshold) & ((group.ci_low > 0) | (group.ci_high < 0))).all():
            continue
        if len(set(np.sign(group.difference))) != 1:
            continue
        eligible.append((float(group.difference.abs().mean()), condition))
    return [condition for _, condition in sorted(eligible, key=lambda a: (-a[0], a[1]))[:maximum]]


def capacity_gate(table):
    part = table[table.condition.eq('R6_SVD64') & table.decoder.eq('nonlinear') &
                 table['mode'].eq('oof') & table.scope.eq('heldout') & table.metric.eq('balanced_brier')]
    return bool(len(part) == 2 and set(part.environment) == {'human_unified', 'v6'} and
        (part.difference.le(-.01) & part.ci_high.lt(0) & part.adequate_fraction.ge(.9) &
         part.model_seeds.eq(4) & part.feature_draws.eq(2)).all())


def prepare():
    folder = study.OUTPUT/'A'; report = study.REPORT/'A'
    folder.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    path = folder/'manifest.json'
    if path.exists():
        record = study.read(path); study.causal_execution._verify(record['sources']); return record
    previous_manifest = study.previous.OUTPUT/'B/manifest.json'
    prior = study.read(previous_manifest); environments = [e for e in prior['environments'] if e['id'] in study.config()['primary_environments']]
    if len(environments) != 2:
        raise ValueError('Both original primary semantic environments required')
    sources = {str(previous_manifest): io.sha(previous_manifest)}
    from .unified_expansion import locations
    original_registry_path = locations()[0]/'registry.json'
    original_registry = study.read(original_registry_path)
    sources[str(original_registry_path)] = io.sha(original_registry_path)
    for e in environments:
        _, data = old._full_dataset(e)
        expected = next(v['target_sha256'] for v in original_registry['encoders']
                        if v['condition'] == ('human350' if e['id'] == 'human_unified' else 'v6277'))
        if learning.signature(data, 'R0', 0)['targets'] != expected:
            raise ValueError('Full native reference pair/target fingerprint differs')
        for p in Path(e['directory']).rglob('*'):
            if p.is_file():
                sources[str(p)] = io.sha(p)
        for p in e['checkpoints']:
            sources[p] = io.sha(Path(p))
        for p in e['partitions']:
            if p['family'] in study.config()['A']['initial_heldout_families']:
                for seed in range(4):
                    checkpoint = study.previous.OUTPUT/'B/fits'/f"B_{e['id']}_{p['id']}_seed{seed}/epoch_040/model.pt"
                    sources[str(checkpoint)] = io.sha(checkpoint)
    planned = planned_jobs(environments, study.config(), folder)
    record = dict(environments=environments, sources=sources, jobs=planned,
        new_native_fits=sum(not j['reuse'] for j in planned), reused_native_fits=sum(j['reuse'] for j in planned),
        selected_by_human_performance=False, initial_partitions='existing stratified draws0/1 only',
        conditional_scopes=dict(nova_strongest_replication_maximum_isc=20,
            coherent_matched_followup_maximum_isc=32, downstream_maximum_ci=16,
            nonlinear32_sensitivity='requires >=.01 residual deficit and >=90% stationary16 fits'))
    io.freeze(path, record)
    pending = study.previous.REPORT/'C/pending_contrasts.csv'
    reconciliation = reconcile_previous_coverage(pd.read_csv(pending))
    reconciliation.to_csv(study.REPORT/'previous_coverage_reconciliation.csv', index=False)
    io.freeze(folder/'coverage_reconciliation_sources.json', {str(pending): io.sha(pending)})
    return record


def jobs():
    return prepare()['jobs']


def probe_jobs(record=None):
    record = prepare() if record is None else record
    result = []
    for j in record['jobs']:
        e = next(e for e in record['environments'] if e['id'] == j['environment'])
        targets = [p['id'] for p in e['partitions'] if p['family'] == 'stratified'] if j['scope'] == 'full' else [j['partition']]
        for target in targets:
            for decoder in ['linear', 'logistic', 'nonlinear']:
                result.append(dict(j, target_partition=target, decoder=decoder, new_native_fits=0))
                if j['condition'] != 'R0':
                    continue
                for condition, control in [('R5_PCA64', 'PCA64_matched'), ('R6_SVD64', 'SVD64'), ('R7_RP64', 'RP64_matched')]:
                    if condition != 'R7_RP64' and j['seed'] != 0:
                        continue
                    seed = j['seed'] if condition == 'R7_RP64' else -1
                    ident = j['id'].replace('_R0_', '_'+condition+'_')
                    result.append(dict(j, id=ident, kind='analytic_control', condition=condition,
                        information_control=control, seed=seed, source_seed=j['seed'],
                        directory=str(study.OUTPUT/'A/analytic_controls'/ident),
                        target_partition=target, decoder=decoder, new_native_fits=0))
    return result


def environment(label):
    candidates = list(prepare()['environments'])
    extra = study.OUTPUT/'A/conditional/manifest.json'
    if extra.exists():
        candidates += study.read(extra).get('additional_environments', [])
    return next(e for e in candidates if e['id'] == label)


def dataset_for(job):
    from .training_adapter import TaskDataset
    e = environment(job['environment']); matrix, full = old._full_dataset(e)
    if job['scope'] == 'full':
        return full, dict(semantic_retained=matrix.columns.tolist(), heldout=[])
    partition = next(p for p in e['partitions'] if p['id'] == job['partition'])
    folder = Path(partition['directory']); audit = study.read(folder/'exclusions.json')
    with np.load(folder/'targets.npz') as z:
        frame = pd.DataFrame(z['values'], index=z['object_ids'].tolist(), columns=z['feature_ids'].tolist())
        data = TaskDataset(frame, dict(zip(frame.columns, map(int, z['tasks']))), 36)
        if not np.array_equal(data.pairs, z['pairs']):
            raise ValueError('Original target-excluded sampling order changed')
    if learning.signature(data, job['condition'], job['seed'])['targets'] != partition['target_sha256']:
        raise ValueError('Target-excluded dataset fingerprint changed')
    return data, audit


def fit_job(job, epochs=40):
    if job['reuse']:
        return
    study.require_training_gate(); folder = Path(job['directory'])
    if study.done(folder):
        return
    data, audit = dataset_for(job)
    io.freeze(folder/'training_identity.json', learning.signature(data, job['condition'], job['seed']))
    io.freeze(folder/'information_access.json', audit)
    with study.training_lock():
        profile = folder/'profile.json'
        if not profile.exists():
            start = time.process_time()
            learning.fit(data, job['condition'], job['seed'], folder, epochs=1, milestones=(1,), budget=study.budget)
            measured = time.process_time()-start
            parameters = len(data.object_ids)*64+36*16+80*128+192*len(data.feature_ids)+len(data.feature_ids)
            io.freeze(profile, dict(actual_epoch1_cpu_seconds=measured, prefix_retained=True,
                conservative_remaining_cpu_seconds=39*measured*2,
                estimated_final_bytes=parameters*4*10+len(data.object_ids)*64*4*5,
                object_count=len(data.object_ids), output_count=len(data.feature_ids), task_pairs=len(data)))
        measured = study.read(profile); current = study.budget(); limits = study.config()['resource_limits']
        if (current['cpu_seconds']+measured['conservative_remaining_cpu_seconds'] > limits['cpu_hours']*3600 or
                current['disk_bytes']+measured['estimated_final_bytes'] > limits['disk_bytes']):
            raise ValueError('Actual semantic-fit profile exceeds shared resource bounds')
        model, history = learning.fit(data, job['condition'], job['seed'], folder, epochs=epochs,
            milestones=(1, 40), budget=study.budget)
        if epochs < 40:
            return
        learning.allocation_audit(data, job['condition']).to_csv(folder/'task_allocation.csv', index=False)
        learning.gradient_audit(model, data).to_csv(folder/'task_gradients.csv', index=False)
        study.finish(folder, extra_files=list(folder.glob('epoch_*/*'))+list(folder.glob('hub_epochs/*.npz')), condition=job['condition'],
                     source_targets_unchanged=True, native_schedule40=True)


def audit_existing():
    import shutil
    folder = study.OUTPUT/'A/existing_audit'; report = study.REPORT/'A'
    if study.done(folder):
        return
    prepare(); report.mkdir(parents=True, exist_ok=True)
    old_report = study.previous.REPORT/'B'
    source = pd.read_csv(old_report/'decoder_convergence.csv')
    source.to_csv(report/'previous_decoder_convergence.csv.gz', index=False)
    previous_scores = pd.read_csv(old_report/'reconstruction.csv')
    previous_scores.groupby(['scope', 'environment', 'representation', 'decoder', 'mode'], dropna=False).agg(
        mean_brier=('brier', 'mean'), mean_balanced_brier=('balanced_brier', 'mean'),
        feature_seed_draw_scores=('feature', 'size')).reset_index().to_csv(report/'previous_descriptive_reproduction.csv', index=False)
    shutil.copy2(old_report/'paired_contrasts.csv', report/'previous_paired_contrasts.csv')
    for e in prepare()['environments']:
        matrix, data = old._full_dataset(e)
        for seed, checkpoint in enumerate(e['checkpoints']):
            for epoch in [0, 40]:
                destination = study.OUTPUT/'A/native_objective_audit'/f"{e['id']}_seed{seed}_epoch{epoch}"
                if study.done(destination):
                    continue
                model = learning.ObjectiveModel(data, seed, 'R0')
                before = io.sha(Path(checkpoint))
                if epoch:
                    model.base.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
                learning.allocation_audit(data).to_csv(destination/'allocation.csv', index=False)
                learning.gradient_audit(model, data).to_csv(destination/'gradients.csv', index=False)
                hub = model.hub(); geometry = old.geometry(hub)
                geometry.update(environment=e['id'], seed=seed, epoch=epoch, covariance_trace=float(np.trace(np.cov(hub.T))),
                                hub_mean=float(hub.mean()), hub_sd=float(hub.std()))
                io.freeze(destination/'geometry.json', geometry)
                if before != io.sha(Path(checkpoint)):
                    raise ValueError('Native objective audit changed checkpoint')
                study.finish(destination, checkpoint_sha256=before, no_optimizer_updates=True)
                study.budget()
    source_paths = [old_report/p for p in ['decoder_convergence.csv', 'reconstruction.csv', 'paired_contrasts.csv']]
    io.freeze(folder/'sources.json', {str(p): io.sha(p) for p in source_paths})
    study.finish(folder, extra_files=[report/p for p in ['previous_decoder_convergence.csv.gz',
                  'previous_descriptive_reproduction.csv', 'previous_paired_contrasts.csv']])


def representations(job):
    data, audit = dataset_for(job); e = environment(job['environment'])
    if 'information_control' in job:
        folder = Path(job['directory']); folder.mkdir(parents=True, exist_ok=True)
        path = folder/'representations.npz'
        if not path.exists():
            reps, provenance = old.compression_controls(data, audit, job.get('source_seed', job['seed']))
            values = reps[job['information_control']]
            np.savez_compressed(path, hub=values, object_ids=np.array(data.object_ids, dtype=str))
            io.freeze(folder/'provenance.json', dict(control=job['information_control'],
                permitted_target_sha256=provenance[job['information_control']],
                independent_reference_count=1, no_native_fit=True))
        with np.load(path) as z:
            values = z['hub'].copy()
    elif job['reuse']:
        values = old._hub(job['checkpoint'])
    else:
        if not study.done(Path(job['directory'])):
            raise ValueError('Semantic intervention not complete')
        with np.load(Path(job['directory'])/'epoch_040/representations.npz') as z:
            if z['object_ids'].tolist() != data.object_ids:
                raise ValueError('Saved semantic object order changed')
            values = z['hub'].copy()
    return values[np.asarray(e['common_indices'], int)], data, audit


def decode_one(job, decoder, target_partition=None, hidden=16):
    e = environment(job['environment'])
    target_partition = job['partition'] if target_partition is None else target_partition
    p = next(p for p in e['partitions'] if p['id'] == target_partition)
    label = decoder if decoder != 'nonlinear' or hidden == 16 else f'nonlinear{hidden}'
    folder = study.OUTPUT/job.get('probe_namespace', 'A/probes')/job['id']/target_partition/label
    if study.done(folder):
        return
    matrix, _ = old._full_dataset(e); ids = e['common_indices']
    y = matrix.iloc[ids][p['features']].to_numpy(float)
    values, data, audit = representations(job); plan = study.read(Path(e['directory'])/'splits.json')
    cfg = study.config()['A']; before = io.sha(Path(job['checkpoint']))
    with study.training_lock():
        result = nested_probe(values, y, plan, decoder, cfg['decoder_penalties'],
                              cfg['decoder_iterations'], hidden, budget=study.budget)
    np.savez_compressed(folder/'predictions.npz', **{k: result[k] for k in ['oof', 'known', 'baseline', 'fold']})
    io.freeze(folder/'fits.json', {k: result[k] for k in ['fits', 'selected', 'all_fits_stationary', 'information_absence_established']})
    rows = []
    for mode in ['oof', 'known']:
        baseline = result['baseline'] if mode == 'oof' else np.broadcast_to(y.mean(0), y.shape)
        table, bins = old.reconstruction_metrics(y, result[mode], baseline, p['features'])
        table = table.merge(old._feature_metadata(e, p['features']), on='feature', validate='one_to_one')
        for k, v in dict(condition=job['condition'], environment=job['environment'], scope=job['scope'],
                         seed=job['seed'], draw=p['draw'], partition=p['id'], decoder=label, mode=mode,
                         adequate_fraction=float(np.mean([r['converged'] for r in result['fits']]))).items():
            table[k] = v
        rows.append(table)
    pd.concat(rows, ignore_index=True).to_csv(folder/'reconstruction.csv', index=False)
    if io.sha(Path(job['checkpoint'])) != before:
        raise ValueError('Decoder modified the frozen semantic checkpoint')
    study.finish(folder, checkpoint_sha256=before, object_disjoint_preprocessing=True)


def summarize(final=True):
    from .environment_interactions_controls import computational_bootstrap, correct_families
    folder = study.OUTPUT/('A/statistics' if final else 'A/initial_probe_statistics')
    filename = 'paired_accessibility.csv' if final else 'initial_optimized_accessibility.csv'
    if study.done(folder):
        return pd.read_csv(study.REPORT/'A'/filename)
    frames = []
    for p in (study.OUTPUT/'A/probes').rglob('reconstruction.csv'):
        if study.done(p.parent):
            frames.append(pd.read_csv(p))
    if not frames:
        raise ValueError('No completed adequate probes')
    frame = pd.concat(frames, ignore_index=True)
    if final:
        frame.to_csv(study.REPORT/'A/reconstruction.csv.gz', index=False)
    rows = []
    for (env, scope, decoder, mode), part in frame.groupby(['environment', 'scope', 'decoder', 'mode']):
        baseline = part[part.condition.eq('R0')]
        for condition, target in part[part.condition.ne('R0')].groupby('condition'):
            if set(target.seed) == {-1}:
                merged = baseline.merge(target.drop(columns='seed'), on=['draw', 'feature'], suffixes=('_r0', '_new'))
                merged['seed'] = merged.seed_r0 if 'seed_r0' in merged else merged.seed
            else:
                merged = baseline.merge(target, on=['draw', 'seed', 'feature'], suffixes=('_r0', '_new'))
            for metric in ['brier', 'balanced_brier', 'prevalence_normalized_brier']:
                bydraw = []
                valid = set(merged.draw) == {0, 1} and set(merged.seed) == {0, 1, 2, 3}
                for draw in [0, 1]:
                    seed_values = []
                    for seed in range(4):
                        group = merged[merged.draw.eq(draw) & merged.seed.eq(seed)].sort_values('feature')
                        values = group[metric+'_new'].to_numpy()-group[metric+'_r0'].to_numpy()
                        valid &= len(values) == 8
                        seed_values.append(values)
                    if len({len(v) for v in seed_values}) == 1:
                        bydraw.append(np.array(seed_values))
                if valid:
                    inference = computational_bootstrap(np.array(bydraw), draws=study.config()['bootstrap_draws'])
                else:
                    inference = dict(difference=np.nan, ci_low=np.nan, ci_high=np.nan,
                                     p_centered_bootstrap=np.nan, valid_bootstrap_draws=0, status='incomplete_paired_probe_inventory')
                rows.append(dict(inference, environment=env, scope=scope, decoder=decoder, mode=mode, condition=condition,
                    metric=metric, model_seeds=4 if valid else int(merged.seed.nunique()), feature_draws=2 if valid else int(merged.draw.nunique()),
                    adequate_fraction=float(np.minimum(merged.adequate_fraction_r0, merged.adequate_fraction_new).mean()) if len(merged) else 0.,
                    reference_is_fixed=bool(set(target.seed) == {-1}),
                    uncertainty='paired feature-draw/seed/feature; conditional on the fixed known-object inventory'))
    table = correct_families(pd.DataFrame(rows), ['scope', 'decoder', 'mode', 'metric'])
    table.to_csv(study.REPORT/'A'/filename, index=False)
    if not final:
        io.freeze(folder/'capacity_gate.json', dict(triggered=capacity_gate(table), hidden=32,
                   human_results_used=False, selection='converged residual native-versus-SVD deficit in both primary environments'))
        study.finish(folder, extra_files=[study.REPORT/'A'/filename])
        return table
    capacity = study.read(study.OUTPUT/'A/initial_probe_statistics/capacity_gate.json')['triggered']
    primary_decoder = 'nonlinear32' if capacity else 'nonlinear'
    primary = table[table.scope.eq('heldout') & table.decoder.eq(primary_decoder) & table['mode'].eq('oof') &
                    table.metric.eq('balanced_brier') & table.condition.isin(study.config()['A']['interventions'])]
    selection = select_interventions(primary, study.config()['A']['accessibility_effect_threshold'],
                                    study.config()['A']['maximum_selected_representations'])
    io.freeze(folder/'integration_selection.json', dict(selected=selection, human_scores_used=False,
        criterion='same-direction >=.01 heldout nonlinear balanced-Brier change in both environments; stationary probes; four paired seeds/two feature draws', primary_decoder=primary_decoder,
        selection_source=str(study.REPORT/'A/paired_accessibility.csv'), selection_source_sha256=io.sha(study.REPORT/'A/paired_accessibility.csv')))
    study.finish(folder, extra_files=[study.REPORT/'A/reconstruction.csv.gz', study.REPORT/'A/paired_accessibility.csv'])
    return table


def run(allow_training=False):
    prepare(); audit_existing()
    if not allow_training:
        return dict(complete=False, native_training_started=False)
    all_probes = probe_jobs()
    baseline = lambda p: p['condition'] == 'R0' or 'information_control' in p
    for p in all_probes:
        if baseline(p):
            decode_one(p, p['decoder'], p['target_partition'])
    initial = summarize(final=False); capacity = capacity_gate(initial)
    for j in jobs():
        if not j['reuse']:
            fit_job(j)
    for p in all_probes:
        if not baseline(p):
            decode_one(p, p['decoder'], p['target_partition'])
        if capacity and p['decoder'] == 'nonlinear':
            decode_one(p, p['decoder'], p['target_partition'], hidden=32)
    summarize()
    trajectories()
    conditional_followup()
    return dict(complete=True, primary_native_fits=120, reused_native_fits=24)


def representation_metrics(values, targets, categories):
    from scipy.spatial.distance import pdist
    from scipy.stats import spearmanr
    h, x, c = np.asarray(values, float), np.asarray(targets, float), np.asarray(categories)
    if len(h) != len(x) or c.shape != (len(h),):
        raise ValueError('Object identities must agree across geometry inputs')
    distance, reference = pdist(h, 'cosine'), pdist(x, 'cosine')
    a, b = np.triu_indices(len(x), 1); same = c[a] == c[b]
    result = old.geometry(h)
    for label, use in [('raw', np.ones(len(distance), bool)), ('within_category', same), ('cross_category', ~same)]:
        use &= np.isfinite(distance+reference)
        result[label+'_geometry_spearman'] = float(spearmanr(distance[use], reference[use]).statistic) if use.sum() >= 3 and np.ptp(reference[use]) > 1e-12 and np.ptp(distance[use]) > 1e-12 else np.nan
        result[label+'_pairs'] = int(use.sum())
    return result


def trajectories():
    folder = study.OUTPUT/'A/trajectories'
    if study.done(folder):
        return
    rows = []; spectra = []; curves = []
    for job in jobs():
        if job['scope'] != 'full':
            continue
        e = environment(job['environment']); matrix, _ = old._full_dataset(e)
        ids = np.asarray(e['common_indices']); cats = study.read(Path(e['directory'])/'categories.json')['categories']
        p = next(p for p in e['partitions'] if p['family'] == 'stratified' and p['draw'] == 0)
        plan = study.read(Path(e['directory'])/'splits.json'); target = matrix.iloc[ids][p['features']].to_numpy(float)
        if job['reuse']:
            snapshots = [(s['epoch'], old._hub(s['checkpoint'])[ids]) for s in old.checkpoint_inventory(job['checkpoint'])]
        else:
            snapshots = []
            for path in sorted((Path(job['directory'])/'hub_epochs').glob('*.npz')):
                with np.load(path) as saved:
                    snapshots.append((int(path.stem.split('_')[-1]), saved['hub'][ids]))
        for epoch, hub in snapshots:
            dest = folder/job['id']/f'epoch_{epoch:03d}'
            if not study.done(dest):
                info = representation_metrics(hub, matrix.iloc[ids].values, cats)
                # A fixed linear probe tracks accessibility without a new architecture or duration search.
                with study.training_lock():
                    probe = nested_probe(hub, target, plan, 'linear', study.config()['A']['decoder_penalties'], budget=study.budget)
                np.savez_compressed(dest/'predictions.npz', oof=probe['oof'], known=probe['known'])
                table, _ = old.reconstruction_metrics(target, probe['oof'], probe['baseline'], p['features'])
                io.freeze(dest/'statistics.json', dict(**info, epoch=epoch,
                    object_disjoint_balanced_brier=float(table.balanced_brier.mean()),
                    training_duration_changed=False, existing_hub_snapshot=True))
                study.finish(dest)
            info = study.read(dest/'statistics.json'); row = {k: v for k, v in info.items() if k != 'singular_values'}
            row.update(environment=job['environment'], condition=job['condition'], seed=job['seed']); rows.append(row)
            spectra += [dict(environment=job['environment'], condition=job['condition'], seed=job['seed'], epoch=epoch,
                             dimension=i, singular_value=s) for i, s in enumerate(info['singular_values'])]
        path = Path(job['directory'])/'learning_curves.csv'
        if path.exists():
            frame = pd.read_csv(path); frame['environment'] = job['environment']; frame['condition'] = job['condition']; frame['seed'] = job['seed']; curves.append(frame)
    pd.DataFrame(rows).to_csv(study.REPORT/'A/learning_trajectories.csv', index=False)
    pd.DataFrame(spectra).to_csv(study.REPORT/'A/singular_spectra.csv', index=False)
    pd.concat(curves, ignore_index=True).to_csv(study.REPORT/'A/objective_learning_curves.csv', index=False)
    study.finish(folder, extra_files=[study.REPORT/'A'/name for name in ['learning_trajectories.csv', 'singular_spectra.csv', 'objective_learning_curves.csv']])


def conditional_primary_jobs(selected, environments, output):
    if not selected:
        return []
    cfg = dict(study.config(), A=dict(study.config()['A'], interventions=selected[:1],
        initial_heldout_families=['coherent', 'matched_random']))
    result = [j for j in planned_jobs(environments, cfg, output) if j['scope'] == 'heldout']
    return [dict(j, probe_namespace='A/conditional/probes') for j in result]


def _nova_environment(folder):
    from .unified_registry import dataset_for
    from .unified_expansion import locations
    from . import foundations_study
    _, matrix, labels, auxiliary = dataset_for('nova277')
    registry = study.read(foundations_study.OUTPUT/'registry_v2.json')
    source = next(e for e in registry['environments'] if e['id'] == 'nova277')
    roster = pd.read_csv(locations()[0]/'objects/matched277.csv')
    indices = np.asarray(source['common_indices']); cats = roster.category.to_numpy()[indices]
    assignments = dict(zip(labels.feature_id, map(int, labels.task_id)))
    folder.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(folder/'semantic.csv'); labels.to_csv(folder/'labels.csv', index=False)
    auxiliary.to_csv(folder/'auxiliary.csv', index=False)
    io.freeze(folder/'splits.json', old.nested_splits(matrix.index[indices].tolist()))
    io.freeze(folder/'categories.json', dict(categories=cats.tolist(), common_indices=indices.tolist()))
    partitions = []
    for p in old.feature_partitions(matrix.iloc[indices], assignments, cats):
        if p['family'] != 'stratified':
            continue
        data, audit = old.excluded_dataset(matrix, assignments, auxiliary, p['features'])
        dest = folder/p['id']; dest.mkdir(exist_ok=True)
        io.freeze(dest/'exclusions.json', audit)
        np.savez_compressed(dest/'targets.npz', values=data.values, tasks=data.feature_tasks, pairs=data.pairs,
            object_ids=np.array(data.object_ids, dtype=str), feature_ids=np.array(data.feature_ids, dtype=str))
        partitions.append(dict(p, directory=str(dest), target_sha256=audit['target_sha256']))
    return dict(id='nova', directory=str(folder), partitions=partitions, common_indices=indices.tolist(),
                checkpoints=source['checkpoints'], task_label_status='automated_reconstructed_33class')


def conditional_followup():
    from .environment_interactions_controls import computational_bootstrap, correct_families
    folder = study.OUTPUT/'A/conditional'
    if study.done(folder):
        return
    path = folder/'manifest.json'
    if path.exists():
        record = study.read(path)
    else:
        selection = study.OUTPUT/'A/statistics/integration_selection.json'
        chosen = study.read(selection)['selected'][:1]; envs = prepare()['environments']; extra = []
        new = conditional_primary_jobs(chosen, envs, folder/'models')
        if chosen:
            nova = _nova_environment(folder/'inputs/nova'); extra.append(nova)
            cfg = dict(study.config(), A=dict(study.config()['A'], interventions=chosen))
            for job in planned_jobs([nova], cfg, folder/'models'):
                if job['condition'] == 'R0' and job['scope'] == 'heldout':
                    job = dict(job, reuse=False, checkpoint=str(Path(job['directory'])/'epoch_040/model.pt'))
                new.append(dict(job, probe_namespace='A/conditional/probes'))
        record = dict(selected=chosen, jobs=new, additional_environments=extra,
            selection_sha256=io.sha(selection), selection_uses_human_scores=False,
            status='targeted_replication' if chosen else 'not_triggered',
            maximum_new_isc_fits=52)
        io.freeze(path, record)
    for job in record['jobs']:
        fit_job(job)
    frames = []
    for job in record['jobs']:
        e = environment(job['environment'])
        targets = [p for p in e['partitions'] if p['family'] == 'stratified'] if job['scope'] == 'full' else [next(p for p in e['partitions'] if p['id'] == job['partition'])]
        for target in targets:
            for decoder in ['linear', 'logistic', 'nonlinear']:
                decode_one(job, decoder, target['id'])
                file = study.OUTPUT/'A/conditional/probes'/job['id']/target['id']/decoder/'reconstruction.csv'
                frame = pd.read_csv(file); frame['partition_family'] = target['family']; frames.append(frame)
    rows = []
    if frames:
        data = pd.concat(frames, ignore_index=True)
        data.to_csv(study.REPORT/'A/conditional_reconstruction.csv.gz', index=False)
        for key, group in data.groupby(['environment', 'partition_family', 'scope', 'decoder', 'mode']):
            left, right = [group[group.condition.eq(c)] for c in [record['selected'][0], 'R0']]
            pair = left.merge(right, on=['draw', 'seed', 'feature'], suffixes=('_a', '_b'), validate='one_to_one')
            for metric in ['balanced_brier', 'prevalence_normalized_brier']:
                axes = []
                for draw in [0, 1]:
                    axes.append([pair[pair.draw.eq(draw) & pair.seed.eq(s)].sort_values('feature')[metric+'_a'].to_numpy()-
                                 pair[pair.draw.eq(draw) & pair.seed.eq(s)].sort_values('feature')[metric+'_b'].to_numpy() for s in range(4)])
                cube = np.array(axes)
                if cube.shape != (2, 4, 8):
                    raise ValueError('Conditional paired feature-draw inventory incomplete')
                rows.append(dict(zip(['environment', 'partition_family', 'scope', 'decoder', 'mode'], key),
                    condition=record['selected'][0], metric=metric,
                    **computational_bootstrap(cube, study.config()['bootstrap_draws'])))
        correct_families(pd.DataFrame(rows), ['scope', 'decoder', 'mode', 'metric']).to_csv(study.REPORT/'A/conditional_contrasts.csv', index=False)
    study.finish(folder, extra_files=list((study.REPORT/'A').glob('conditional_*')), status=record['status'],
                 new_native_fits=sum(not j['reuse'] for j in record['jobs']))
