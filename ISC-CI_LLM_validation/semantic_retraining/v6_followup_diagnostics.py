"""Experiments 1/2: existing predictions, structure and strictly matched NOVA."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr, pearsonr
import torch

from . import v6_followup as study


def structural_metrics(values, categories, seed=study.SEED):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or not np.isin(x, [0, 1]).all(): raise ValueError('Binary features required')
    x = x[:, x.sum(0) > 0]
    prevalence = x.sum(0)
    centered = x - x.mean(0)
    eigen = np.maximum(np.linalg.eigvalsh(centered @ centered.T), 0)
    dimension = float(eigen.sum()**2 / np.square(eigen).sum()) if np.square(eigen).sum() else 0.
    shared = x @ x.T; upper = np.triu_indices(len(x), 1)
    category = np.asarray(categories)
    same = category[upper[0]] == category[upper[1]]
    normalized = 1 - pdist(x, 'cosine')
    metrics = dict(objects=len(x), features=x.shape[1], positive_cells=int(x.sum()),
        density=float(x.mean()), singletons=int((prevalence == 1).sum()),
        singleton_fraction=float((prevalence == 1).mean()), effective_dimension=dimension,
        mean_prevalence=float(prevalence.mean()), within_overlap=float(shared[upper][same].mean()) if same.any() else np.nan,
        between_overlap=float(shared[upper][~same].mean()) if (~same).any() else np.nan,
        within_cosine=float(np.nanmean(normalized[same])) if same.any() else np.nan,
        between_cosine=float(np.nanmean(normalized[~same])) if (~same).any() else np.nan)
    rng = np.random.default_rng(seed)
    a = rng.integers(x.shape[1], size=8192); b = rng.integers(x.shape[1], size=8192)
    a, b = a[a != b], b[a != b]
    pair = np.unique(np.sort(np.stack([a, b], axis=1), axis=1), axis=0)[:4096]
    a, b = pair.T
    residual = x.copy()
    for c in np.unique(category): residual[category == c] -= x[category == c].mean(0)
    cooccurrence = (x[:, a] * x[:, b]).mean(0)
    covariance = (centered[:, a] * centered[:, b]).mean(0)
    conditional = (residual[:, a] * residual[:, b]).mean(0)
    pairs = pd.DataFrame(dict(feature_a=a, feature_b=b, cooccurrence=cooccurrence,
                             covariance=covariance, category_residual_covariance=conditional))
    triples = rng.integers(x.shape[1], size=(4096, 3))
    valid = (triples[:, 0] != triples[:, 1]) & (triples[:, 0] != triples[:, 2]) & (triples[:, 1] != triples[:, 2])
    triples = triples[valid]
    metrics['sampled_mean_feature_covariance'] = float(covariance.mean())
    metrics['sampled_mean_absolute_feature_covariance'] = float(abs(covariance).mean())
    metrics['sampled_category_residual_covariance'] = float(conditional.mean())
    metrics['sampled_triple_conjunction_rate'] = float(np.prod(x[:, triples], axis=2).mean())
    metrics['feature_pair_sample_size'] = len(pairs)
    return metrics, pairs


def argument_geometry(values, premises, conclusion):
    x = np.asarray(values, dtype=float)
    vectors = x[premises]; query = x[conclusion]
    norm = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query)
    cosine = np.divide(vectors @ query, norm, out=np.full(len(norm), np.nan), where=norm > 0)
    centroid = vectors.mean(0); denominator = np.linalg.norm(centroid) * np.linalg.norm(query)
    return dict(mean_premise_conclusion_cosine=float(np.nanmean(cosine)),
                centroid_conclusion_cosine=float(centroid @ query / denominator) if denominator else np.nan)


def predictions():
    _, report = study.prior.locations()
    path = report / 'stage2/all_behavior_items.csv.gz'
    # Preserve original item aggregation, rather than manually rebuilding human trials.
    return pd.read_csv(path, low_memory=False), path


def thematic():
    directory = study.REPORT / 'experiment1'
    if study.complete(directory): return
    matrices, objects, labels, projection = study.inputs()
    out, old_report = study.prior.locations()
    f, source = predictions()
    conditions = ['v5_nli_min4', 'v6_k10_min4', 'v6_k10_random_min4',
                  'historical_human_min4', 'original_reconstructed', 'released']
    t = f[f.task.eq('thematic') & f.condition.isin(conditions)].copy()
    t['human_argument2'] = t.human.gt(.5)
    t['agreement'] = t.prediction.gt(0).eq(t.human_argument2)
    t.to_csv(directory / 'all_thematic_item_predictions.csv', index=False)
    wide = t.pivot(index=['seed', 'item_id'], columns='condition', values='prediction')
    human = t.groupby('item_id').human.first()
    transitions = wide.reset_index()
    transitions['human'] = transitions.item_id.map(human)
    v5_ok = transitions.v5_nli_min4.gt(0).eq(transitions.human.gt(.5))
    for c in ['v6_k10', 'v6_k10_random']:
        ok = transitions[c + '_min4'].gt(0).eq(transitions.human.gt(.5))
        transitions[c + '_transition'] = np.select([v5_ok & ~ok, ~v5_ok & ok], ['degraded', 'recovered'], default='unchanged')
        transitions[c + '_margin_change'] = transitions[c + '_min4'] - transitions.v5_nli_min4
    transitions.to_csv(directory / 'paired_item_transitions.csv', index=False)
    summary = t.groupby('condition').agg(agreement=('agreement', 'mean'), argument2_rate=('prediction', lambda v: (v > 0).mean()),
        mean_margin=('prediction', 'mean'), human_argument2_rate=('human_argument2', 'mean'))
    summary.to_csv(directory / 'thematic_summary.csv')
    examples = t[t.condition.eq('v5_nli_min4')][['seed', 'item_id', *[c for c in t if c.startswith('Argument ')]]]
    examples.merge(transitions, on=['seed', 'item_id'], validate='one_to_one').to_csv(directory / 'examples_with_stimuli.csv', index=False)
    sources = [source, out / 'source_hashes.json']
    original_indices = projection.original_index.to_numpy(int)
    names = projection.current_object.tolist(); lookup = {n: i for i, n in enumerate(names)}
    feature_rows = []; geometric = []; task_rows = []; overlap_rows = []; structure_rows = []
    tasks = labels.task_id.to_numpy(int)
    labels['provisional_group'] = labels.task_id.map(study.grouped_feature_ids)
    labels.to_csv(directory / 'feature_grouping_rules_applied.csv', index=False)
    for condition, matrix in matrices.items():
        projected = matrix.iloc[original_indices].to_numpy(float)
        keep = projected.sum(0) >= 4
        raw = matrix.to_numpy(float)
        metrics, covariances = structural_metrics(raw, objects.category)
        structure_rows.append(dict(condition=condition, **metrics))
        covariances.to_csv(directory / f'{condition}_sampled_feature_covariance.csv', index=False)
        pd.DataFrame(dict(feature_id=matrix.columns, prevalence=raw.sum(0))).to_csv(directory / f'{condition}_prevalence.csv', index=False)
        for task in range(33):
            selected = tasks == task; values = raw[:, selected]
            task_rows.append(dict(condition=condition, task_id=task, provisional_group=study.grouped_feature_ids(task),
                features=int(selected.sum()), positive_cells=int(values.sum()),
                singleton_features=int((values.sum(0) == 1).sum())))
            if not selected.any(): continue
            sim = values @ values.T; ij = np.triu_indices(350, 1)
            same = objects.category.to_numpy()[ij[0]] == objects.category.to_numpy()[ij[1]]
            overlap_rows.extend([dict(condition=condition, task_id=task, within_category=within,
                mean_shared_features=float(sim[ij][same if within else ~same].mean())) for within in [True, False]])
        for seed in range(4):
            model_path = out / 'stage2' / f'{condition}_min4' / f'seed_{seed}/checkpoint.pt'
            from iscci_validation.training import load_trained_model
            from iscci_validation.simulations import score_arguments, _paired_arguments
            model, _ = load_trained_model(model_path); sources.append(model_path)
            items = t[t.condition.eq(condition + '_min4') & t.seed.eq(seed)]
            first, second = _paired_arguments(items)
            for argument, trials in enumerate([first, second], 1):
                score = score_arguments(model, trials, names)
                if not np.allclose(score, items[f'argument{argument}_logit'], rtol=0, atol=1e-5):
                    raise ValueError('Existing thematic scorer parity failed')
                for j, (_, row) in enumerate(trials.iterrows()):
                    premise = [lookup[row[c]] for c in ['Premise 1', 'Premise 2'] if pd.notna(row[c])]
                    query = lookup[row.Conclusion]
                    support = torch.tensor([premise + ([293] if len(premise) == 1 else [])])
                    with torch.no_grad():
                        ctx = model.get_context_rep(support)
                        dep = model.get_context_dependent_rep(torch.tensor([premise + [query]]), ctx)[0].numpy()
                        singleton = model.get_context_rep(torch.tensor([[query, 293]])).numpy()[0]
                    rowout = dict(condition=condition, seed=seed, item_id=items.item_id.iloc[j], argument=argument,
                        frozen_argument_logit=float(score[j]),
                        support_context_query_singleton_cosine=float(1 - pdist(np.stack([ctx.numpy()[0], singleton]), 'cosine')[0]))
                    for level, x in [('raw_full', projected), ('raw_retained', projected[:, keep]),
                                     ('hub', model.input_to_independent.weight.detach().numpy()[:293])]:
                        rowout.update({level + '_' + k: v for k, v in argument_geometry(x, premise, query).items()})
                    rowout.update({'dependent_' + k: v for k, v in argument_geometry(dep, list(range(len(premise))), len(premise)).items()})
                    geometric.append(rowout)
                    if seed == 0:
                        for p in premise:
                            shared = (projected[p] > 0) & (projected[query] > 0)
                            base = matrices['v5_nli'].iloc[original_indices].to_numpy(bool)
                            new = shared & ~(base[p] & base[query])
                            for feature in np.flatnonzero(new):
                                feature_rows.append(dict(condition=condition, item_id=items.item_id.iloc[j], argument=argument,
                                    premise=names[p], conclusion=names[query], feature_id=matrix.columns[feature],
                                    description=labels.description.iloc[feature], task_id=int(tasks[feature]),
                                    provisional_group=study.grouped_feature_ids(tasks[feature]),
                                    retained_min4=bool(keep[feature]),
                                    newly_added_premise=not bool(base[p, feature]), newly_added_conclusion=not bool(base[query, feature])))
    pd.DataFrame(geometric).to_csv(directory / 'argument_representation_geometry.csv', index=False)
    pd.DataFrame(feature_rows).to_csv(directory / 'new_associations_connecting_item_objects.csv.gz', index=False)
    pd.DataFrame(task_rows).to_csv(directory / 'semantic_task_coverage.csv', index=False)
    pd.DataFrame(overlap_rows).to_csv(directory / 'task_within_between_overlap.csv', index=False)
    pd.DataFrame(structure_rows).to_csv(directory / 'structure_summary.csv', index=False)
    from .v6_training_evaluation import _matplotlib
    plt = _matplotlib(); fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
    summary[['agreement', 'argument2_rate']].plot.bar(ax=axes[0], rot=30)
    pd.DataFrame(overlap_rows).pivot_table(index='task_id', columns=['condition', 'within_category'], values='mean_shared_features').plot(ax=axes[1])
    axes[0].set(title='Thematic human agreement vs argument preference', ylim=(0, 1)); axes[1].set(title='Shared features by semantic task', ylabel='Mean overlap')
    for ext in ['png', 'pdf']: fig.savefig(directory / f'thematic_diagnostics.{ext}', dpi=200)
    plt.close(fig)
    (directory / 'RESULTS.md').write_text('# Thematic diagnostics\n\n' + summary.to_markdown() + '\n\n'
        'Native argument-score parity passed within 1e-5 for all V5/V6/random items and seeds. '
        'Argument representations are compared only within a model, never by averaging hidden coordinates across networks. '
        'New-association tables include all connecting descriptions and retained-context flags. '
        'Five provisional groups are fixed unions of automated task IDs, not independent thematic ground truth. '
        'Category residual covariance is descriptive, not causal conditional independence.\n\n'
        'Leading hypotheses to test with the frozen crosses: (1) changed context-feature distribution or sampling, '
        '(2) encoder/context interaction, (3) encoder alone. Raw overlap and a preference shift cannot establish '
        'reduced thematic sensitivity; contrast item-specific changes, conclusion relations, and the randomized null. '
        'The future crossed experiment, rather than these observational diagnostics, localizes the stage.\n')
    study.save_manifest(directory, sources + [Path(__file__)])


def nova():
    directory = study.REPORT / 'experiment2'
    if study.complete(directory): return
    matrices, objects, labels, projection = study.inputs()
    path = study.OUTPUT / 'external/nova/verified_matrix_cogsci2025.csv'
    n = pd.read_csv(path, index_col=0)
    if n.index.duplicated().any() or n.isna().any().any() or not np.isin(n.values, [0, 1]).all():
        raise ValueError('NOVA duplicate names, missing values or nonbinary targets')
    coverage = study.exact_mapping(objects.original_name, n.index.tolist())
    coverage['object_id'] = objects.object_id; coverage['category'] = objects.category
    coverage.to_csv(directory / 'nova_isc350_mapping.csv', index=False)
    projected = study.exact_mapping(projection.current_object, n.index.tolist())
    projected['projection_independently_verified'] = projection.independently_verified
    projected.to_csv(directory / 'nova_iscci293_mapping.csv', index=False)
    selected = coverage[coverage.status.eq('exact')]
    rows = selected.source_index.to_numpy(int); indices = selected.target_index.to_numpy(int)
    from .original_isc import original_dataset
    dataset = original_dataset(study.prior.SOURCE, corrected=True)
    human = pd.DataFrame(dataset.values[:, :2541], index=objects.object_id)
    from v5_semantic_feasibility import inventory
    _, raw, _ = inventory()
    if not raw.index.equals(matrices['v5_nli'].index): raise ValueError('V3.1-B object identities differ')
    comparisons = {'human': human, 'v3_1_B': raw.gt(0).astype(np.int8), **matrices}
    values = {c: m.iloc[rows].to_numpy(float) for c, m in comparisons.items()}
    values['nova'] = n.iloc[indices].to_numpy(float)
    distances = {}; summary = []; prevalence = []
    for c, x in values.items():
        metrics, covariance = structural_metrics(x, objects.iloc[rows].category)
        summary.append(dict(condition=c, **metrics))
        covariance.to_csv(directory / f'{c}_sampled_covariance.csv', index=False)
        p = x.sum(0); prevalence.extend([dict(condition=c, feature_index=i, prevalence=int(v)) for i, v in enumerate(p)])
        distances[c] = pdist(x, 'cosine')
    geometry = []
    for a, x in distances.items():
        for b, y in distances.items():
            valid = np.isfinite(x) & np.isfinite(y)
            geometry.append(dict(condition=a, reference=b, objects=len(rows), pairs=int(valid.sum()),
                spearman=float(spearmanr(x[valid], y[valid]).statistic), pearson=float(pearsonr(x[valid], y[valid]).statistic)))
    pd.DataFrame(summary).to_csv(directory / 'matched_structure.csv', index=False)
    pd.DataFrame(prevalence).to_csv(directory / 'prevalence.csv.gz', index=False)
    pd.DataFrame(geometry).to_csv(directory / 'matched_object_geometry.csv', index=False)
    f, source = predictions()
    original_lookup = {study.normalized_name(name): i for i, name in enumerate(objects.original_name)}
    matched_lookup = {study.normalized_name(name): i for i, name in enumerate(selected.source_name)}
    trials = f[f.condition.eq('released') & f.seed.eq(0) & f.task.isin(['similarity', 'thematic'])].copy()
    results = []; item_geometry = []
    for c, x in values.items():
        cosine = squareform(1 - pdist(x, 'cosine')); np.fill_diagonal(cosine, 1)
        for task in ['similarity', 'thematic']:
            records = []
            for row in trials[trials.task.eq(task)].itertuples(index=False, name=None):
                item = dict(zip(trials.columns, row))
                columns = ['Premise 1', 'Conclusion'] if task == 'similarity' else [k for k in trials if k.startswith('Argument ')]
                present = [item[k] for k in columns if pd.notna(item[k])]
                if any(study.normalized_name(name) not in matched_lookup for name in present): continue
                if task == 'similarity':
                    prediction = cosine[matched_lookup[study.normalized_name(item['Premise 1'])], matched_lookup[study.normalized_name(item['Conclusion'])]]
                else:
                    scores = []
                    for arg in [1, 2]:
                        premise = [matched_lookup[study.normalized_name(item[f'Argument {arg}-Premise {j}'])] for j in [1, 2]
                                   if pd.notna(item[f'Argument {arg}-Premise {j}'])]
                        conclusion = matched_lookup[study.normalized_name(item[f'Argument {arg}-Conclusion'])]
                        scores.append(argument_geometry(x, premise, conclusion)['mean_premise_conclusion_cosine'])
                    prediction = scores[1] - scores[0]
                record = dict(condition=c, task=task, dataset=item['dataset'], item_id=item['item_id'], human=item['human'], prediction=prediction)
                records.append(record); item_geometry.append(record)
            frame = pd.DataFrame(records)
            if frame.empty: continue
            for dataset_name, group in frame.groupby('dataset'):
                valid = np.isfinite(group.prediction) & np.isfinite(group.human)
                g = group[valid]
                results.append(dict(condition=c, task=task, dataset=dataset_name, items=len(g),
                    spearman=float(spearmanr(g.prediction, g.human).statistic) if len(g) > 2 else np.nan,
                    pearson=float(pearsonr(g.prediction, g.human).statistic) if len(g) > 2 else np.nan,
                    directional_agreement=float((g.prediction.gt(0) == g.human.gt(.5)).mean()) if task == 'thematic' else np.nan))
    pd.DataFrame(results).to_csv(directory / 'raw_human_judgment_agreement.csv', index=False)
    pd.DataFrame(item_geometry).to_csv(directory / 'raw_similarity_and_thematic_items.csv.gz', index=False)
    from .v6_training_evaluation import _matplotlib
    plt = _matplotlib(); fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
    table = pd.DataFrame(summary).set_index('condition')
    table[['density', 'singleton_fraction']].plot.bar(ax=axes[0], rot=30)
    pd.DataFrame(geometry).pivot(index='condition', columns='reference', values='spearman').plot.bar(ax=axes[1], rot=30)
    axes[0].set(title=f'Structure on {len(rows)} exact shared objects'); axes[1].set(title='Matched-object RDM agreement')
    for ext in ['png', 'pdf']: fig.savefig(directory / f'nova_geometry.{ext}', dpi=200)
    plt.close(fig)
    audit = dict(repository='https://github.com/Knowledge-and-Concepts-Lab/llm-norms-cogsci2025', commit=study.NOVA_COMMIT,
        rows=len(n), features=n.shape[1], duplicate_rows=int(n.index.duplicated().sum()),
        missing_cells=int(n.isna().sum().sum()), paper_title_concepts=786,
        reconciliation='Actual release has 787 distinct nonmissing concepts. No justified extra row is identified; retain all release rows and explicitly report title mismatch.',
        matched_isc350=len(rows), coverage_status=coverage.status.value_counts().to_dict(),
        matched_iscci293=int(projected.status.eq('exact').sum()),
        taxonomy='No NOVA-to-ISC33 task assignments provided. Existing auxiliary targets apply only to exactly mapped original objects.',
        training_recommendation='Not ready for full original-domain training: obtain coverage for missing original objects and automate explicit task labels first. Do not fill absent objects with zero or synonyms.',
        interpretation='Raw cosine/mean-premise thematic diagnostics are not ISC-CI behavior. No NOVA models trained.',
        alias_policy='Only Unicode NFC, case and whitespace normalization; no plural stemming, near-synonyms, manual disambiguation or 293-row inferred alias substitution.')
    study.prior.io.freeze(directory / 'coverage_audit.json', audit)
    (directory / 'RESULTS.md').write_text('# NOVA compatibility\n\n' + json.dumps(audit, indent=2) + '\n\n' + table.to_markdown() + '\n')
    study.save_manifest(directory, [path, source, Path(__file__)])
