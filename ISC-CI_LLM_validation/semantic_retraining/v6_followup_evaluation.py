"""Original scorers, item/seed bootstrap effects, and follow-up synthesis."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
import torch

from . import v6_followup as study
from . import v6_followup_models as models


def factorial_effects(frame, cells, repetitions=2000, seed=study.SEED):
    """Metric effects share resampled human clusters and seed draws in all four cells."""
    from iscci_validation.behavior import metric_arrays, bootstrap_seed_metrics
    rng = np.random.default_rng(seed); rows = []
    weights = dict(encoder=np.array([-.5, -.5, .5, .5]), context=np.array([-.5, .5, -.5, .5]),
                   interaction=np.array([1., -1., -1., 1.]))
    for (task, dataset), group in frame[frame.condition.isin(cells) & frame.task.ne('phenomena')].groupby(['task', 'dataset']):
        seeds = sorted(set.intersection(*[set(group.loc[group.condition.eq(c), 'seed']) for c in cells]))
        if not seeds: raise ValueError('Missing paired factorial cells')
        arrays = {}; reference = None
        for c in cells:
            arrays[c] = {}
            for s in seeds:
                part = group[group.condition.eq(c) & group.seed.eq(s)].sort_values('item_id').reset_index(drop=True)
                if reference is None: reference = part
                if not part.item_id.equals(reference.item_id): raise ValueError('Factorial item identities differ')
                arrays[c][s] = metric_arrays(part)
        clusters = [np.flatnonzero(reference.cluster_id.to_numpy() == c) for c in reference.cluster_id.unique()]
        actual = {}; draws = []
        for b in range(repetitions + 1):
            indices = np.arange(len(reference)) if b == 0 else np.concatenate([clusters[i] for i in rng.integers(len(clusters), size=len(clusters))])
            chosen = seeds if b == 0 else rng.choice(seeds, len(seeds), replace=True)
            values = {c: bootstrap_seed_metrics(task, arrays[c], indices, chosen) for c in cells}
            names = ['paper_statistic', 'directional_agreement'] if task in ['asymmetry', 'context', 'thematic', 'nonmonotonicity'] else ['paper_statistic']
            effects = {}
            for metric in names:
                statistic = np.array([np.mean([v[metric] for v in values[c]]) for c in cells])
                effects.update({(metric, key): float(weight @ statistic) for key, weight in weights.items()})
            if b == 0: actual = effects
            else: draws.append(effects)
        for metric, effect in actual:
            key = (metric, effect)
            values = np.array([d[key] for d in draws]); values = values[np.isfinite(values)]
            rows.append(dict(task=task, dataset=dataset, effect=effect, metric=metric, mean=actual[key],
                ci_low=float(np.quantile(values, .025)) if len(values) else np.nan,
                ci_high=float(np.quantile(values, .975)) if len(values) else np.nan, seeds=len(seeds),
                items=len(reference), cells=json.dumps(cells), ci_method='shared_crossed_cluster_item_seed_bootstrap'))
    return pd.DataFrame(rows)


def evaluate():
    from run_human_behavior_validation import run_predictions, simple_metrics
    from iscci_validation.behavior import load_tasks
    from iscci_validation.behavior_fidelity import item_fidelity
    from iscci_validation.evaluation import evaluate_model, compare_evaluations
    from iscci_validation.training import load_trained_model
    from .capacity_exposure import feature_probe_plan, feature_predictions, summarize_features
    from .human_evaluation import _statistics_table, contrast_job
    directory = study.REPORT / 'cognitive_evaluation'
    if study.complete(directory): return
    torch.set_num_threads(1)
    original_tasks = load_tasks(study.prior.UPSTREAM / 'data')
    tasks = {k: v for k, v in original_tasks.items() if k != 'phenomena'}
    settings = json.loads((study.ROOT / 'configs/v4_human_behavior_validation.json').read_text())
    parent_out, parent_report = study.prior.locations()
    historical_path = parent_report / 'stage2/all_behavior_items.csv.gz'
    historical = pd.read_csv(historical_path, low_memory=False)
    historical = historical[historical.task.ne('phenomena')]
    probes = dict(np.load(parent_report / 'stage2/evaluation_probes.npz'))
    records = []; checks = []; geometry = []; memberships = []; exposure = []; sources = [historical_path]
    for job in models.training_jobs():
        label, seed = job['condition'], job['seed']
        folder = study.OUTPUT / 'stage2' / label / f'seed_{seed}'
        study.prior.verify(json.loads((folder / 'complete.json').read_text())['files'])
        model, checkpoint = load_trained_model(folder / 'checkpoint.pt')
        matrix = pd.read_csv(study.OUTPUT / 'contexts' / f'{job["context"]}_min{job["minimum"]}.csv', index_col=0).astype(np.int8)
        if checkpoint['task_names'] != matrix.columns.tolist() or checkpoint['object_names'] != matrix.index.tolist():
            raise ValueError('Encoder/context checkpoint inventory differs')
        values = np.load(folder / 'frozen_embeddings.npy')
        if not torch.equal(model.input_to_independent.weight[:-1], torch.from_numpy(values)) or torch.count_nonzero(model.input_to_independent.weight[-1]):
            raise ValueError('Encoder transfer or zero padding changed')
        parity = item_fidelity(model, original_tasks, matrix.index.tolist(), study.prior.UPSTREAM, 1e-5)
        if not parity.passed.all(): raise ValueError('Original scorer parity failed')
        parity['condition'] = label; parity['seed'] = seed; checks.append(parity)
        records.append(run_predictions(model, label, seed, tasks, matrix.index.tolist(), settings, directory / 'behavior', folder / 'checkpoint.pt'))
        cache = directory / 'representations' / f'{label}_seed{seed}.npz'; cache.parent.mkdir(exist_ok=True)
        if cache.exists(): representation = dict(np.load(cache))
        else:
            representation = evaluate_model(model, probes); np.savez_compressed(cache, **representation)
        for reference in [f'{job["context"]}_min{job["minimum"]}', f'{job["encoder"]}_min{job["minimum"]}']:
            ref = parent_report / 'stage2/representations' / f'{reference}_seed{seed}.npz'
            if reference.startswith('human_'):
                ref = (study.prior.PARENT_REPORT if job['minimum'] == 4 else study.prior.RARE_REPORT) / 'model_outputs' / f'human_seed{seed}.npz'
            if ref.exists():
                geometry.append(dict(condition=label, seed=seed, reference=reference,
                    **compare_evaluations(representation, dict(np.load(ref)))))
        path = directory / 'membership' / f'{label}_seed{seed}.csv.gz'; path.parent.mkdir(exist_ok=True)
        if path.exists(): member = pd.read_csv(path)
        else:
            member = feature_predictions(model, matrix, feature_probe_plan(matrix, study.SEED)); member.to_csv(path, index=False)
        metrics = summarize_features(member); metrics['condition'] = label; metrics['seed'] = seed; memberships.append(metrics)
        p = matrix.sum(0)
        exposure.append(dict(**job, context_features=matrix.shape[1], episodes_per_epoch=1024,
            expected_episodes_per_feature=400*1024/matrix.shape[1], singleton_features=int(p.eq(1).sum()),
            two_shot_ineligible=int(p.lt(2).sum()), expected_effective_support_size=float(np.minimum(p, 1).mean()*.5+np.minimum(p, 2).mean()*.5)))
        sources += [folder / 'checkpoint.pt', folder / 'frozen_embeddings.npy']
        print(json.dumps(dict(stage='followup_evaluated', condition=label, seed=seed)), flush=True)
    new = pd.concat(records, ignore_index=True)
    all_items = pd.concat([historical, new], ignore_index=True)
    if all_items.duplicated(['condition', 'seed', 'task', 'item_id']).any(): raise ValueError('Duplicated original human trials')
    all_items.to_csv(directory / 'all_behavior_items.csv.gz', index=False)
    pd.concat(checks).to_csv(directory / 'original_scorer_parity.csv', index=False)
    pd.concat(memberships).to_csv(directory / 'membership_by_prevalence.csv', index=False)
    pd.DataFrame(geometry).to_csv(directory / 'representation_comparisons.csv', index=False)
    pd.DataFrame(exposure).to_csv(directory / 'training_exposure.csv', index=False)
    _statistics_table(new, directory / 'statistics_new', 2, 2000, study.SEED, [])
    previous = pd.read_csv(parent_report / 'stage2/statistics/summary.csv')
    summary = pd.concat([previous, pd.read_csv(directory / 'statistics_new/summary.csv')], ignore_index=True)
    summary.to_csv(directory / 'all_dataset_statistics.csv', index=False)
    simple_metrics(all_items).to_csv(directory / 'all_per_seed_statistics.csv', index=False)
    paired_dir = directory / 'paired'; paired_dir.mkdir(exist_ok=True)
    pairs = []
    for job in models.training_jobs():
        reference = f'{job["context"]}_min{job["minimum"]}'
        if reference.startswith('human_'): reference = 'historical_human_min4'
        if reference not in set(historical.condition): reference = f'v6_k10_min{job["minimum"]}'
        pairs.append((job['condition'], reference))
    pairs = list(dict.fromkeys(pairs))
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = {}
        for pair in pairs:
            path = paired_dir / (study.prior.io.digest(pair) + '.csv')
            if path.exists(): continue
            selected = all_items[all_items.condition.isin(pair)]
            futures[pool.submit(contrast_job, selected, pair, 2000, study.SEED)] = path
        for future in as_completed(futures): future.result().to_csv(futures[future], index=False)
    pd.concat([pd.read_csv(p) for p in paired_dir.glob('*.csv')]).to_csv(directory / 'paired_statistics.csv', index=False)
    factorial_dir = directory / 'factorial'; factorial_dir.mkdir(exist_ok=True)
    factorial_designs = dict(
        v5_v6_min4=['v5_nli_min4', 'v5_nli__v6_k10_min4', 'v6_k10__v5_nli_min4', 'v6_k10_min4'],
        v5_v6_min1=['v5_nli_min1', 'v5_nli__v6_k10_min1', 'v6_k10__v5_nli_min1', 'v6_k10_min1'],
        human_v6_min4=['historical_human_min4', 'human__v6_k10_min4', 'v6_k10__human_min4', 'v6_k10_min4'])
    for name, cells in factorial_designs.items():
        path = factorial_dir / f'{name}.csv'
        if not path.exists(): factorial_effects(all_items[all_items.condition.isin(cells)], cells).to_csv(path, index=False)
    verified = set(json.loads((study.prior.PARENT / 'model_registry.json').read_text())['verified_names'])
    cols = [c for c in new if any(token in c for token in ['Premise', 'Conclusion', 'Distractor']) and c not in ['Conclusion 1 Chosen', 'Conclusion 2 Chosen']]
    subset = new[new[cols].apply(lambda col: col.isna() | col.isin(verified)).all(axis=1)]
    subset.to_csv(directory / 'verified266_items.csv.gz', index=False)
    _statistics_table(subset, directory / 'verified266_statistics', 2, 2000, study.SEED, [])
    study.save_manifest(directory, sources + [Path(__file__)])


def semantic_pilots():
    directory = study.REPORT / 'semantic_pilot_evaluation'
    if study.complete(directory): return
    from . import luna_stage1_figures as figures
    from . import luna_epoch_extension as old
    from isc_cleanroom_independent_scoring import cosine_matrix
    from v5_consolidation_comparison import human_reference
    objects = pd.read_csv(study.prior.PROJECT / 'configs/stage1_collection/objects_template.csv')
    human = human_reference(objects.object_id.tolist(), objects)
    human_path = models.encoder_path('human', 0)
    human_hub = np.load(human_path)['hub']
    trials = figures.original_trials(study.prior.SOURCE / 'data/leuven_triplets_meanagree.csv').to_dict('records')
    variants = json.loads((old.v4.OLD_REPORT / 'source_data/mapping_variants.json').read_text())
    rows = []; geometry = []; sources = [human_path]
    for job in models.training_jobs():
        if job['encoder'] != job['context']: continue
        path = models.encoder_path(job['encoder'], 0)
        hub = models.checked_encoder(path, objects.object_id, np.arange(350))
        distance = pdist(hub, 'cosine')
        geometry.append(dict(condition=job['encoder'], seed=0,
            human_norm_rho=float(spearmanr(distance, human).statistic),
            human_hub_rho=float(spearmanr(distance, pdist(human_hub, 'cosine')).statistic)))
        rows.extend(figures.trial_predictions(cosine_matrix(hub), trials, variants, 'hub:' + job['encoder'], 0))
        sources.append(path)
    predictions = pd.DataFrame(rows)
    predictions.to_csv(directory / 'triplet_items.csv.gz', index=False)
    figures.summarize_trials(predictions, 2000).to_csv(directory / 'triplet_summary.csv', index=False)
    pd.DataFrame(geometry).to_csv(directory / 'semantic_geometry.csv', index=False)
    study.save_manifest(directory, sources + [Path(__file__)])


def report():
    directory = study.REPORT / 'integrated'
    if study.complete(directory): return
    from summarize_full_domain40 import overview
    from .v6_training_evaluation import _matplotlib
    evaluation = study.REPORT / 'cognitive_evaluation'
    summary = pd.read_csv(evaluation / 'all_dataset_statistics.csv')
    table = overview(summary); table.to_csv(directory / 'all_human_task_overview.csv', index=False)
    summary.to_csv(directory / 'all_original_dataset_statistics.csv', index=False)
    thematic = pd.read_csv(study.REPORT / 'experiment1/thematic_summary.csv')
    nova = json.loads((study.REPORT / 'experiment2/coverage_audit.json').read_text())
    factorial = pd.concat([pd.read_csv(p).assign(design=p.stem) for p in (evaluation / 'factorial').glob('*.csv')])
    factorial.to_csv(directory / 'factorial_effects.csv', index=False)
    new_names = {j['condition'] for j in models.training_jobs()}
    show = table[table.condition.isin(new_names | {'v5_nli_min4', 'v6_k10_min4', 'v6_k10_random_min4', 'historical_human_min4', 'released'})]
    plt = _matplotlib(); fig, axes = plt.subplots(2, 3, figsize=(17, 12), layout='constrained')
    metrics = ['induction_macro_r', 'similarity_macro_r', 'asymmetry_agreement', 'context_agreement', 'thematic_agreement', 'nonmonotonicity_agreement']
    for ax, metric in zip(axes.flat, metrics):
        ax.barh(show.condition, show[metric]); ax.set(title=metric, xlim=(0, 1)); ax.tick_params(axis='y', labelsize=6)
    for ext in ['png', 'pdf']: fig.savefig(directory / f'all_human_tasks.{ext}', dpi=200)
    plt.close(fig)
    completion_names = ['v5_nli_min4', 'completion_025_min4', 'completion_050_min4', 'completion_075_min4', 'v6_k10_min4']
    completion = table.set_index('condition').loc[completion_names].copy()
    completion['completion_fraction'] = [0., .25, .5, .75, 1.]
    completion.to_csv(directory / 'completion_behavior_curve.csv')
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout='constrained')
    for ax, metric in zip(axes.flat, metrics):
        ax.plot(completion.completion_fraction, completion[metric], 'o-')
        ax.set(xlabel='Completion fraction', ylabel=metric, title='Exploratory: intermediate seed0 only')
    for ext in ['png', 'pdf']: fig.savefig(directory / f'completion_behavior.{ext}', dpi=200)
    plt.close(fig)
    interpretation = []
    for design, group in factorial[(factorial.task == 'thematic') & (factorial.metric == 'directional_agreement')].groupby('design'):
        significant = group[(group.ci_low > 0) | (group.ci_high < 0)]
        interpretation.append(f'{design}: effects with paired intervals excluding zero: ' +
            (', '.join(f'{r.effect} {r.mean:+.3f} [{r.ci_low:+.3f},{r.ci_high:+.3f}]' for r in significant.itertuples()) or 'none') +
            '. Exploratory, unadjusted across datasets; this does not identify a unique causal percentage.')
    screens = pd.read_csv(study.REPORT / 'experiment6_instruction_extension/all_three_classifier_comparison.csv')
    forecasts = []
    unit_cost = 4.009209375 / 147384
    for count in [15, 30, 100, 350]:
        for features in [1000, 12715]:
            for row in screens[screens.split.eq('test')].itertuples():
                forecasts.append(dict(objects=count, features=features, model=row.model,
                    assumed_forward_fraction=row.forward_fraction, assumed_atomic_verification_usd=count*features*row.forward_fraction*unit_cost,
                    assumption='Sensitivity scenario only: K10 sampled proxy forward rate and past K10 per-cell cost assumed for novel concepts; outside-K10 generalization unknown'))
    pd.DataFrame(forecasts).to_csv(directory / 'novel_concept_drm_cost_scenarios.csv', index=False)
    lines = ['# V6 Follow-up: Semantic Structure and Cognitive Recovery', '',
        'Exploratory, original architectures/objectives and human scoring; no paid API calls. All historical results preserved.',
        '', '## Experiment1: Thematic Diagnostics', thematic.to_markdown(index=False),
        'Humans favor argument2 on57/58 items. A general preference shift and reduced thematic sensitivity are therefore hard to distinguish. Both argument contexts have the original premise structure; full item logits/geometry and new connecting features are saved. No causal stage attribution from raw overlap alone.',
        '', '## Experiment2: NOVA', json.dumps(nova, indent=2),
        'NOVA raw geometry and mean-premise thematic overlap do not establish ISC-CI behavior. Match only explicit original names; no near-synonym substitution. The787/786 title discrepancy remains unresolved, not silently corrected.',
        '', '## Experiment3: Encoder x Context',
        'Twenty-four new fits, four paired seeds:V5/V6 crosses at both cutoffs and human/V6 crosses at the primary cutoff. Effects and interactions use original paper statistics with shared paired item/seed bootstrap draws. Context inventories/exposure differ and are reported, not controlled away.',
        factorial[factorial.task.eq('thematic')].to_markdown(index=False),
        '\n'.join(interpretation),
        '', '## Experiments4/5: Completion and Nulls',
        'Two frozen nested sequences at25/50/75% plus exact existing endpoints. Sequence0/seed0 intermediate pilot only; no automatic multi-seed extension. Fifteen independently seeded null constructions (five per type); draw0/seed0 per type fixed before geometry for cognitive screening. Finite constrained chains are not proven independent stationary draws. One training seed per pilot does not estimate seed uncertainty.',
        '', show.to_markdown(index=False),
        '', '## Experiment6: Local Screening', (study.REPORT / 'experiment6_instruction_extension/RESULTS.md').read_text(),
        '', '## Experiment7: Uncollected Plan', (study.REPORT / 'experiment7_plan_only/RESULTS.md').read_text(),
        '', '## Boundaries and Next Decision',
        'Do not choose an optimal completion level on these external human benchmarks or launch architecture/production sweeps. Use factorial intervals to decide whether a held-constant-stage ablation is warranted; prespecify that follow-up separately. No new feature-first authorization exists.',
        'NOVA cannot become a faithful350-object condition until53 unmatched original objects and automated semantic-task assignments are addressed. Screening performance against Luna insideK10 is proxy validation, not evidence of exhaustive-domain recall.',
        'Provisional next-generation procedure: preserve original identities and feature provenance, generate liberally, consolidate only verified equivalents, then complete associations with explicit uncertain states. Use crossed-stage results to prioritize encoder/task structure versus context-feature distribution. Do not adopt a local screen unless held-out recall and a useful reduction in forwarded cells both hold; confirm performance outsideK10 using the separately authorized feature-first pilot before scaling.',
        'Scaling to novel concepts/DRM requires an explicit concept count and feature vocabulary. Evaluate cost as N_objects x N_features x measured forward fraction x verification unit cost; forwarding outsideK10 is unknown. Budget scenarios are not guarantees. Released293 projection has280 unique source objects,13 repeated rows and27 unverified aliases; verified266 sensitivity is separate.',
        '', '## Reproduction',
        '`PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python ISC-CI_LLM_validation/run_v6_followup.py --background`',
        'All configuration, target/source hashes, exact seeds, model manifests, scorer checks, trials, datasets, confidence intervals and figures are stored under the versioned artifact/report directories.']
    collected = study.REPORT / 'experiment7_collected/RESULTS.md'
    if collected.exists():
        lines += ['', '## Separately Authorized Feature-First Pilot', collected.read_text()]
    else:
        lines += ['', '## Feature-First Status',
            'User subsequently authorized a separate10USD run cap; collection is independently tracked under artifacts/v6_followup_20261208_v1/feature_first_collection. No result is implied here until its collection report completes.']
    (directory / 'RESULTS.md').write_text('\n\n'.join(lines) + '\n')
    study.save_manifest(directory, [Path(__file__), evaluation / 'manifest.json'])
