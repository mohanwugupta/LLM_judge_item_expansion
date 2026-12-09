"""Prespecified subset/null manipulations; never create semantic judgments."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from . import nova_matched as study
from .v6_followup import grouped_feature_ids


def nested_thinning(values, fractions, seed):
    x = np.asarray(values, bool); rng = np.random.default_rng(seed)
    order = rng.permutation(np.flatnonzero(x)); result = {}
    for fraction in fractions:
        if not 0 <= fraction <= 1: raise ValueError('Thinning fraction outside[0,1]')
        y = np.zeros(x.shape, bool); y.flat[order[:round(len(order)*fraction)]] = True
        result[fraction] = y
    return result


def swap_edges(values, seed, categories=None, allowed=None, swaps_per_edge=5, max_proposals_per_edge=50):
    x = np.array(values, dtype=bool, order='C', copy=True); before = x.copy()
    allowed = np.ones_like(x) if allowed is None else np.asarray(allowed, bool)
    if allowed.shape != x.shape or (x & ~allowed).any(): raise ValueError('Starting edges must satisfy structural zeros')
    r, c = np.where(x); total = len(r); target = int(total*swaps_per_edge)
    category = np.zeros(len(x), int) if categories is None else np.asarray(categories)
    groups = [np.flatnonzero(category[r] == key) for key in np.unique(category)]
    groups = [g for g in groups if len(g) >= 2]
    weights = np.array([len(g)*(len(g)-1) for g in groups], dtype=float)
    if len(weights): weights /= weights.sum()
    rng = np.random.default_rng(seed); accepted = 0; proposals = 0; trace = []
    while groups and accepted < target and proposals < max(1, total*max_proposals_per_edge):
        group = groups[int(rng.choice(len(groups), p=weights))]
        a, b = group[rng.integers(len(group), size=2)]
        i, j, f, g = r[a], r[b], c[a], c[b]; proposals += 1
        if i == j or f == g or x[i, g] or x[j, f] or not allowed[i, g] or not allowed[j, f]: continue
        x[i, f] = x[j, g] = False; x[i, g] = x[j, f] = True
        c[a], c[b] = g, f; accepted += 1
        if accepted % max(1, target//10) == 0:
            trace.append(dict(accepted=accepted, proposals=proposals,
                original_edge_overlap=float((x & before).sum()/max(1, total))))
    if not np.array_equal(before.sum(0), x.sum(0)) or not np.array_equal(before.sum(1), x.sum(1)):
        raise ValueError('Degree-preserving swap changed margins')
    for key in np.unique(category):
        if not np.array_equal(before[category == key].sum(0), x[category == key].sum(0)):
            raise ValueError('Category-specific feature counts changed')
    return x, dict(seed=seed, accepted_swaps=accepted, proposals=proposals, target_swaps=target,
        capped=accepted < target, original_edge_overlap=float((x & before).sum()/max(1, total)),
        exact_object_and_feature_margins=True, category_constrained=categories is not None,
        structural_zeros=int((~allowed).sum()), trace=trace,
        interpretation='Finite symmetric edge-swap chain; independent seeds are not proof of uniform stationary draws or full mixing.')


def cross_category_ablation(values, categories, remove_fraction, seed):
    x = np.asarray(values, bool); categories = np.asarray(categories)
    groups = np.unique(categories)
    counts = np.stack([x[categories == key].sum(0) for key in groups])
    majority = groups[counts.argmax(0)]
    cross = x & (categories[:, None] != majority[None, :])
    cells = np.random.default_rng(seed).permutation(np.flatnonzero(cross))
    removed = np.zeros_like(x); removed.flat[cells[:round(len(cells)*remove_fraction)]] = True
    randomized, audit = swap_edges(removed, seed+1, allowed=x)
    return x & ~removed, x & ~randomized, dict(audit,
        majority_rule='Largest source-category membership count; lexical category order breaks ties',
        original_cross_category_memberships=int(cross.sum()), removed_memberships=int(removed.sum()),
        control='Randomized removal mask restricted to original positives; exact removed row/column margins, finite mixing reported')


def prevalence_match(values, reference_counts, seed):
    x = np.asarray(values, bool); prevalence = x.sum(0); rng = np.random.default_rng(seed)
    order = np.argsort(prevalence, kind='stable')
    quantiles = (np.arange(x.shape[1])+.5)/x.shape[1]
    requested = np.quantile(reference_counts, quantiles, method='nearest').astype(int)
    target = np.minimum(prevalence[order], requested)
    result = np.zeros(x.shape, bool); actual = np.zeros(x.shape[1], int)
    for feature, count in zip(order, target):
        positives = np.flatnonzero(x[:, feature]); chosen = rng.permutation(positives)[:count]
        result[chosen, feature] = True; actual[feature] = len(chosen)
    return result, actual


def feature_removal_control(prevalence, removed, seed):
    rng = np.random.default_rng(seed); selected = np.zeros(len(prevalence), bool)
    for count in np.unique(prevalence[np.asarray(removed, bool)]):
        n = int((np.asarray(removed, bool) & (prevalence == count)).sum())
        pool = np.flatnonzero(prevalence == count)
        selected[rng.choice(pool, n, replace=False)] = True
    return selected


def freeze_plan():
    output, report = study.locations(); report.mkdir(parents=True, exist_ok=True)
    plan = dict(seed_design=study.config()['ablation_seeds'],
        A='Nested retained-positive fractions1,.75,.50,.25,plus human/V6 density targets when feasible; no new positives',
        B='Remove50% of memberships outside each feature majority category; exact removed row/column-margin matched swap control inside original positive mask',
        C='Remove functional,relational,and their union; random feature-removal controls matched on exact prevalence histogram and count,including unavoidable target/control overlap',
        D='Remove physical,taxonomic,and their union; same exact-prevalence histogram controls',
        E='Assign V6 prevalence quantiles to prevalence-ranked NOVA features and retain at most original positives; report residual Wasserstein distance and lost coverage',
        F='Five independently seeded full degree-preserving nulls and five category-constrained degree-preserving nulls; retain finite-chain/mixing diagnostics',
        grouping={str(i): grouped_feature_ids(i) for i in range(33)},
        primary_training_pilots=['A_keep_0.50000000', 'B_cross50', 'B_margin_control',
            'C_functional_relational', 'C_functional_relational_control',
            'D_physical_taxonomic', 'D_physical_taxonomic_control', 'E_prevalence',
            'F_global_draw0', 'F_category_draw0'],
        category_definition='Original metadata category column, not the three auxiliary supercategories',
        primary_pilot_seed=0, primary_context_cutoff=4,
        staging='Construct all offline matrices after matched primary evaluation; only then run the prespecified single-seed primary pilot subset. No automatic localization/replication or outcome-selected best ablation.',
        no_paid_calls=True, no_human_result_feature_selection=True, original_matrices_unchanged=True)
    study.previous.io.freeze(report/'ablation_plan.json', plan)
    return plan


def construct():
    output, report = study.locations(); freeze_plan()
    if not (report/'primary_evaluation/manifest.json').exists():
        raise ValueError('Complete primary matched evaluation before constructing ablations per the PRD execution order')
    from .nova_training import require_labels
    labels = require_labels()['nova']
    nova = pd.read_csv(output/'stage1_matrices/nova.csv', index_col=0).astype(np.int8)
    v6 = pd.read_csv(output/'stage1_matrices/v6.csv', index_col=0)
    human = pd.read_csv(output/'stage1_matrices/human.csv', index_col=0)
    objects = pd.read_csv(output/'objects.csv'); x = nova.to_numpy(bool)
    group = labels.set_index('feature_id').loc[nova.columns].task_id.map(grouped_feature_ids).to_numpy()
    dest = output/'ablations'; dest.mkdir(exist_ok=True); metrics = []
    from .v6_followup_diagnostics import structural_metrics
    from scipy.spatial.distance import pdist
    from scipy.stats import spearmanr
    reference = pdist(human.to_numpy(float), 'cosine')
    def save(name, values, audit=None):
        frame = pd.DataFrame(np.asarray(values, np.int8), index=nova.index, columns=nova.columns)
        path = dest/(name+'.csv')
        if path.exists(): raise ValueError('Do not overwrite existing ablation matrices')
        frame.to_csv(path)
        record, _ = structural_metrics(values, objects.category)
        distance = pdist(np.asarray(values, float), 'cosine'); valid = np.isfinite(distance) & np.isfinite(reference)
        metrics.append(dict(condition=name, **record, empty_objects=int((np.asarray(values).sum(1) == 0).sum()),
            zero_positive_columns=int((np.asarray(values).sum(0) == 0).sum()),
            human_rdm_spearman=float(spearmanr(distance[valid], reference[valid]).statistic)))
        if audit: study.previous.io.freeze(dest/(name+'_audit.json'), audit)
    seed = study.config()['analysis_seed']
    fractions = study.config()['ablation_density_fractions']
    targets = dict(human=float(human.values.mean()), v6=float(v6.values.mean()))
    extra = {name: min(1., density/x.mean()) for name, density in targets.items()}
    for fraction, values in nested_thinning(x, fractions+list(extra.values()), seed).items():
        save(f'A_keep_{fraction:.8f}', values)
    changed, control, audit = cross_category_ablation(x, objects.category, .5, seed)
    save('B_cross50', changed, audit); save('B_margin_control', control, audit)
    groups = dict(C_functional={'functional'}, C_relational={'thematic_relational'},
        C_functional_relational={'functional', 'thematic_relational'}, D_physical={'physical'},
        D_taxonomic={'taxonomic'}, D_physical_taxonomic={'physical', 'taxonomic'})
    for index, (name, removed_groups) in enumerate(groups.items()):
        removed = np.isin(group, list(removed_groups)); control = feature_removal_control(x.sum(0), removed, seed+index)
        for suffix, mask in [('', removed), ('_control', control)]:
            values = x.copy(); values[:, mask] = False
            save(name+suffix, values, dict(removed_features=int(mask.sum()),
                exact_prevalence_histogram_control=True, target_control_feature_overlap=int((removed & control).sum())))
    matched, counts = prevalence_match(x, v6.sum(0).to_numpy(), seed)
    save('E_prevalence', matched, dict(wasserstein_before=float(wasserstein_distance(x.sum(0), v6.sum(0))),
        wasserstein_after=float(wasserstein_distance(counts, v6.sum(0))), only_existing_memberships_retained=True))
    for constrained in [False, True]:
        for draw, draw_seed in enumerate(study.config()['ablation_seeds']):
            values, audit = swap_edges(x, draw_seed, categories=objects.category if constrained else None,
                swaps_per_edge=study.config()['randomization_swaps_per_edge'],
                max_proposals_per_edge=study.config()['randomization_max_proposals_per_edge'])
            save(f'F_{"category" if constrained else "global"}_draw{draw}', values, audit)
    pd.DataFrame(metrics).to_csv(report/'offline_ablation_metrics.csv', index=False)
