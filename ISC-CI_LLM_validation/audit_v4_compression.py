"""Explore compact V4 inventories without changing judgments or training models."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

from iscci_validation.compression import (
    cosine_geometry, geometry_metrics, object_bootstrap, sample_order, selection_plan,
)
from iscci_validation.dataio import load_v3_matrix
from iscci_validation.provenance import sha256_file, write_json, environment_record

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT))
DATA = ROOT / 'artifacts/validation_v4_20261002/data_matrices'
METHODS = ['random', 'recurrence', 'short_recurrence', 'balanced_recurrence',
           'profile_unique', 'leverage', 'concise_sample', 'moderate_sample']
LABELS = dict(random='Random features', recurrence='Most recurrent',
              short_recurrence='Short + recurrent', balanced_recurrence='Balanced recurrence',
              profile_unique='Unique-profile sampling', leverage='Geometry-diverse sampling',
              concise_sample='Concise + repeated sampling', moderate_sample='2-50% prevalence sampling')


def split_objects(categories, seed):
    rng = np.random.default_rng(seed)
    train, test = [], []
    for category in np.unique(categories):
        rows = rng.permutation(np.flatnonzero(categories == category))
        count = max(2, int(np.ceil(len(rows) / 4)))
        test.extend(rows[:count]); train.extend(rows[count:])
    return np.sort(train), np.sort(test)


def orders_for_draw(plan, count, seed):
    reps = plan['representatives']
    return dict(random=sample_order(count, seed),
                recurrence=plan['recurrence'], short_recurrence=plan['short_recurrence'],
                balanced_recurrence=plan['balanced_recurrence'],
                profile_unique=reps[sample_order(len(reps), seed + 11)],
                leverage=sample_order(count, seed + 23, plan['leverage']),
                concise_sample=plan['concise_pool'][sample_order(len(plan['concise_pool']), seed + 37)],
                moderate_sample=plan['moderate_pool'][sample_order(len(plan['moderate_pool']), seed + 43)])


def summary_table(rows):
    frame = pd.DataFrame(rows)
    metrics = ['human_rho', 'delta_human_rho', 'v4_rho', 'within_category_human_rho',
               'within_category_v4_rho', 'v4_cosine_mae', 'finite_pair_fraction',
               'zero_feature_objects', 'human_neighbor_overlap', 'v4_neighbor_overlap',
               'density', 'mean_words', 'multiresponse_fraction', 'multisource_fraction']
    # Average subset draws within split first; overlapping object splits are not independent seeds.
    split = frame.groupby(['method', 'budget', 'split'], sort=False)[metrics].mean().reset_index()
    result = split.groupby(['method', 'budget'], sort=False)[metrics].agg(['mean', 'std', 'min', 'max'])
    result.columns = ['_'.join(c) for c in result.columns]
    return result.reset_index(), split


def figures(frame, directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from semantic_retraining.report_results import save_figure

    colors = dict(zip(METHODS, ['#5e656c', '#c04b42', '#b47c16', '#16856b', '#4076b5', '#8755a3',
                              '#cf5687', '#617a23']))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.7), layout='constrained')
    for method in METHODS:
        group = frame[frame.method == method].sort_values('budget')
        for ax, metric in zip(axes, ['human_rho', 'within_category_human_rho', 'v4_rho']):
            x = group.budget.to_numpy()
            y = group[metric + '_mean'].to_numpy()
            sd = group[metric + '_std'].fillna(0).to_numpy()
            ax.plot(x, y, marker='o', ms=4, color=colors[method], label=LABELS[method])
            ax.fill_between(x, y - sd, y + sd, color=colors[method], alpha=.10)
    for ax, metric, title in zip(axes,
            ['human_rho', 'within_category_human_rho', 'v4_rho'],
            ['Human object geometry', 'Within-category human geometry', 'Complete V4 geometry']):
        for method, style in [('complete_v4', '--'), ('fixed_b', ':'), ('source_only', '-.')]:
            baseline = frame[frame.method == method]
            ax.axhline(baseline[metric + '_mean'].iloc[0], color='#333333', linestyle=style,
                       linewidth=1, label=method.replace('_', ' '))
        ax.set(xscale='log', xlabel='Selected features', ylabel='Held-out-object Spearman rho', title=title)
        ax.grid(alpha=.18)
    axes[2].legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=8)
    fig.suptitle('V4 compression: five object splits; shading = split SD, not a confidence interval', fontsize=12)
    save_figure(fig, 'geometry_budget', directory)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout='constrained')
    for method in METHODS:
        group = frame[frame.method == method].sort_values('budget')
        for ax, metric in zip(axes, ['density', 'mean_words', 'v4_neighbor_overlap']):
            ax.plot(group.budget, group[metric + '_mean'], marker='o', ms=4,
                    color=colors[method], label=LABELS[method])
    for ax, title in zip(axes, ['Positive-cell density', 'Words per description', 'V4 top-5 neighbor overlap']):
        ax.set(xscale='log', xlabel='Selected features', ylabel=title)
        ax.grid(alpha=.18)
    axes[-1].legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=8)
    save_figure(fig, 'inventory_tradeoffs', directory)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT / 'reports/v4_compression_20261201_v3')
    p.add_argument('--budgets', type=int, nargs='+', default=[175, 385, 500, 1000, 2500, 5000])
    p.add_argument('--splits', type=int, default=5)
    p.add_argument('--draws', type=int, default=3)
    p.add_argument('--bootstrap', type=int, default=200)
    p.add_argument('--plot-dependency-dir', type=Path)
    args = p.parse_args()
    if args.plot_dependency_dir:
        sys.path.insert(0, str(args.plot_dependency_dir))
    import matplotlib
    if not hasattr(matplotlib, 'use'):
        raise RuntimeError('A complete matplotlib installation is required before analysis')
    if args.output.exists():
        raise ValueError('Use a new versioned output directory; no prior result is overwritten')
    if min(args.budgets) < 1 or min(args.splits, args.draws, args.bootstrap) < 1:
        raise ValueError('Budgets, splits, draws and bootstrap count must be positive')
    args.output.mkdir(parents=True)
    protocol = dict(
        version='v4-compression-exploratory-2', date='2026-12-01',
        budgets=args.budgets, object_split_seeds=list(range(20261201, 20261201 + args.splits)),
        subset_draws=args.draws, bootstrap_repetitions=args.bootstrap, methods=METHODS,
        scope='Existing 293-object ISC-CI V4, not corrected 350-object ISC Stage 1',
        selection='No human norm targets or behavioral data in any selection rule',
        extension='Concise/repeated and moderate-prevalence pools added after inspecting first six exploratory methods; not a preregistered test',
        benchmark='Human 293x385 input norms; complete calibrated V4 geometry; within-category geometry; neighbors',
        holdout='Membership-based choices use 75% training rows, stratified by original category',
        leakage_caveat='Candidate discovery, global retention and recurrence metadata already used all 293 objects; this is not end-to-end unseen-object validation',
        uncertainty='Paired object-bootstrap per held-out result; overlapping split variability is descriptive, not five independent studies',
        production_rules_changed=False, training=False, paid_calls=0)
    write_json(args.output / 'protocol.json', protocol)
    paths = dict(human=DATA / 'human.csv', complete_v4=DATA / 'v4_ensemble_calibrated.csv',
                 fixed_b=DATA / 'v4_b_calibrated.csv', source_only=DATA / 'v4_ensemble_source_only.csv',
                 candidates=PROJECT / 'artifacts/v4/discovery/candidate_bank.csv',
                 categories=ROOT / 'upstream/IntegratedSemanticsControlContextInference/data/leuven_dataset/leuven_categories.csv')
    hashes = {str(path.relative_to(PROJECT)): sha256_file(path) for path in paths.values()}
    write_json(args.output / 'input_hashes.json', hashes)
    human = pd.read_csv(paths['human'], index_col=0)
    words = human.index.tolist()
    complete = load_v3_matrix(paths['complete_v4'], words)
    assert complete.shape == (293, 80699) and complete.sum(0).gt(3).all()
    x = complete.to_numpy(dtype=np.float32)
    categories = pd.read_csv(paths['categories']).set_index('Name').loc[words, 'Category 1'].to_numpy()
    columns = ['candidate_id', 'canonical_feature_text', 'n_independent_responses',
               'n_source_words', 'source_prompt_families', 'source_models', 'member_phrases']
    bank = pd.read_csv(paths['candidates'], usecols=columns).set_index('candidate_id')
    if not bank.index.is_unique:
        raise ValueError('Duplicate candidate IDs')
    metadata = bank.loc[complete.columns].copy()
    if metadata.isna().any().any():
        raise ValueError('Missing candidate metadata')
    metadata['token_count'] = metadata.canonical_feature_text.str.split().str.len()
    metadata['positive_objects'] = x.sum(0).astype(int)
    metadata['candidate_id'] = metadata.index
    meta = {c: metadata[c].to_numpy() for c in metadata.columns}
    human_sim, full_sim = cosine_geometry(human.values), cosine_geometry(x)
    full_metrics = geometry_metrics(full_sim, human_sim, full_sim, categories)
    write_json(args.output / 'full_reference.json', full_metrics)
    if not abs(full_metrics['human_rho'] - .8211918942875969) < 1e-9:
        raise ValueError('Full V4 geometry disagrees with frozen prior report')
    baselines = {name: cosine_geometry(load_v3_matrix(paths[name], words).values)
                 for name in ['fixed_b', 'source_only']}
    baselines['complete_v4'] = full_sim
    all_rows, selections, split_rows = [], [], []
    start = time.monotonic()

    def evaluate(method, budget, selected, split, draw, test, sim):
        ht, ct = [m[np.ix_(test, test)] for m in (human_sim, full_sim)]
        st = sim[np.ix_(test, test)] if len(sim) == len(x) else sim
        record = dict(method=method, budget=int(budget), split=split, draw=draw,
                      **geometry_metrics(st, ht, ct, categories[test]))
        record.update(object_bootstrap(st, ht, ct, repetitions=args.bootstrap,
                                      seed=20261201 + split))
        if selected is not None:
            chosen = metadata.iloc[selected]
            record.update(density=float(x[:, selected].mean()), mean_words=float(chosen.token_count.mean()),
                          multiresponse_fraction=float((chosen.n_independent_responses > 1).mean()),
                          multisource_fraction=float((chosen.n_source_words > 1).mean()))
        else:
            record.update(density=np.nan, mean_words=np.nan,
                          multiresponse_fraction=np.nan, multisource_fraction=np.nan)
        return record

    for split, seed in enumerate(protocol['object_split_seeds']):
        train, test = split_objects(categories, seed)
        split_rows.extend(dict(split=split, object=word, role='train' if i in train else 'test',
                               category=categories[i]) for i, word in enumerate(words))
        print(json.dumps(dict(stage='selection', split=split, train=len(train), test=len(test))), flush=True)
        plan = selection_plan(x, meta, categories, train)
        for method, sim in baselines.items():
            budget = {'fixed_b': 175, 'source_only': 2356, 'complete_v4': 80699}[method]
            all_rows.append(evaluate(method, budget, None, split, 0, test, sim))
        for draw in range(args.draws):
            orders = orders_for_draw(plan, x.shape[1], seed * 10 + draw)
            for method, order in orders.items():
                if draw and method in ['recurrence', 'short_recurrence', 'balanced_recurrence']:
                    continue
                for budget in args.budgets:
                    if len(order) < budget:
                        raise ValueError(f'Insufficient eligible features: {method}, {budget}')
                    selected = order[:budget]
                    sim = cosine_geometry(x[np.ix_(test, selected)])
                    all_rows.append(evaluate(method, budget, selected, split, draw, test, sim))
                    selections.append(dict(split=split, draw=draw, method=method, budget=budget,
                                           candidate_ids=metadata.index[selected].tolist()))
        pd.DataFrame(all_rows).to_csv(args.output / 'heldout_results.csv', index=False)
        print(json.dumps(dict(stage='evaluated', split=split, results=len(all_rows),
                              elapsed_seconds=round(time.monotonic() - start))), flush=True)

    pd.DataFrame(split_rows).to_csv(args.output / 'object_splits.csv', index=False)
    summary, by_split = summary_table(all_rows)
    summary.to_csv(args.output / 'summary.csv', index=False)
    by_split.to_csv(args.output / 'split_means.csv', index=False)
    write_json(args.output / 'selected_ids.json', selections)

    # Descriptive full-census refits provide inspectable vocabularies, not held-out evidence.
    plan = selection_plan(x, meta, categories, np.arange(len(x)))
    refit_rows = []
    refits = args.output / 'full_census_inventories'
    refits.mkdir()
    for method, order in orders_for_draw(plan, x.shape[1], 202612010).items():
        for budget in args.budgets:
            selected = order[:budget]
            sim = cosine_geometry(x[:, selected])
            refit_rows.append(dict(method=method, budget=budget,
                                   **geometry_metrics(sim, human_sim, full_sim, categories),
                                   density=float(x[:, selected].mean())))
            if budget in [500, 1000, 2500]:
                chosen = metadata.iloc[selected].copy()
                chosen['selection_rank'] = np.arange(1, len(chosen) + 1)
                chosen.to_csv(refits / f'{method}_{budget}.csv', index=False)
    pd.DataFrame(refit_rows).to_csv(args.output / 'full_census_results.csv', index=False)
    metadata.to_csv(args.output / 'retained_feature_catalog.csv', index=False)
    write_json(args.output / 'inventory_audit.json', dict(
        retained_features=len(metadata), complete_density=float(x.mean()),
        token_count_quantiles=metadata.token_count.quantile([0, .25, .5, .75, .9, 1]).to_dict(),
        one_response_fraction=float((metadata.n_independent_responses == 1).mean()),
        one_source_word_fraction=float((metadata.n_source_words == 1).mean()),
        prompt_family_feature_counts=dict(Counter(f for cell in metadata.source_prompt_families
                                                   for f in json.loads(cell)))))
    if args.plot_dependency_dir:
        sys.path.insert(0, str(args.plot_dependency_dir))
    figures(summary, args.output / 'figures')
    changed = [p for p, h in hashes.items() if sha256_file(PROJECT / p) != h]
    if changed:
        raise ValueError('Inputs changed: ' + str(changed))
    output_hashes = {str(p.relative_to(args.output)): sha256_file(p)
                     for p in args.output.rglob('*') if p.is_file()}
    write_json(args.output / 'manifest.json', dict(
        complete=True, protocol=protocol, source_hashes=hashes, preserved_inputs=True,
        results=len(all_rows), outputs=output_hashes, environment=environment_record(),
        implementation_hashes={str(p.relative_to(PROJECT)): sha256_file(p) for p in
                               [Path(__file__), ROOT / 'iscci_validation/compression.py']},
        elapsed_seconds=time.monotonic() - start))
    print(json.dumps(dict(complete=True, output=str(args.output), results=len(all_rows))), flush=True)


if __name__ == '__main__':
    main()
