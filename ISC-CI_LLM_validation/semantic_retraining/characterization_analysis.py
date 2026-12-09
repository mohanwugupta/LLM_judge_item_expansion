"""Offline Experiment1.1 measurements and synthetic validation; no new ISC/CI fits."""
import argparse
import itertools
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from leuven_expansion import stage1_collection as io
from . import characterization_data as data, characterization_metrics as m


def reconstruct_feature(x, target, predictors, seed, folds=5, C=1.):
    y = np.asarray(x[:, target], int); main = x[:, predictors]
    products = [main[:, i]*main[:, j] for i, j in itertools.combinations(range(len(predictors)), 2)]
    extended = np.column_stack([main]+products) if products else main
    predictions = {}; fold_ids = np.empty(len(x), int)
    splitter = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(main, y))
    for label, features in [('additive', main), ('interaction', extended)]:
        probability = np.empty(len(x))
        for fold, (train, test) in enumerate(splitter):
            model = LogisticRegression(C=C, solver='liblinear', max_iter=2000, random_state=seed)
            model.fit(features[train], y[train]); probability[test] = model.predict_proba(features[test])[:, 1]; fold_ids[test] = fold
        p = np.clip(probability, 1e-12, 1-1e-12)
        predictions[label+'_probability'] = probability
        predictions[label+'_logloss'] = -(y*np.log(p)+(1-y)*np.log(1-p))
        predictions[label+'_brier'] = (y-probability)**2
    return pd.DataFrame(dict(object_index=np.arange(len(x)), target=target, truth=y, fold=fold_ids, **predictions))


def calibrate_triple(x, columns, draws, seed, pseudocount=.5):
    p = m.triple_distribution(x, columns, pseudocount); observed = m.triple_information(p)
    q, error = m.pairwise_maxent(p); rng = np.random.default_rng(seed); residuals = []
    for _ in range(draws):
        counts = rng.multinomial(len(x), q)
        sample = (counts+pseudocount)/(len(x)+8*pseudocount)
        residuals.append(m.triple_information(sample)['connected_bits'])
    residuals = np.array(residuals)
    return dict(draws=draws, observed_connected_bits=observed['connected_bits'], null_mean_bits=float(np.nanmean(residuals)),
        null_low_bits=float(np.nanquantile(residuals, .025)), null_high_bits=float(np.nanquantile(residuals, .975)),
        residual_excess_bits=float(observed['connected_bits']-np.nanmean(residuals)),
        exceedance_fraction=float((1+np.sum(residuals >= observed['connected_bits']))/(1+draws)),
        pairwise_margin_error=error, finite_draws=int(np.isfinite(residuals).sum()))


def _stratified_indices(counts, maximum, seed, minimum=1, max_count=None):
    rng = np.random.default_rng(seed); result = []
    bins = m.prevalence_bins(counts)
    pools = []
    for b in range(3):
        mask = (bins == b) & (counts >= minimum)
        if max_count is not None: mask &= counts <= max_count
        pool = np.flatnonzero(mask)
        pools.append(rng.permutation(pool).tolist())
    while len(result) < maximum and any(pools):
        for pool in pools:
            if pool and len(result) < maximum: result.append(pool.pop())
    return sorted(result)


def calibration_subset(triples, maximum, seed):
    rng = np.random.default_rng(seed); selected = []
    for stratum in range(4):
        available = [i for i, row in enumerate(triples) if row[1] == stratum]
        selected.extend(sorted(rng.choice(available, min(len(available), int(np.ceil(maximum/4))), replace=False).tolist()))
    return selected[:maximum]


def analyze_view(plan):
    cfg = data.config(); output, report = data.locations(); folder = report/'views'/plan['id']
    if (folder/'complete.json').exists():
        data.previous.previous.previous.verify(json.loads((folder/'complete.json').read_text())['files']); return
    folder.mkdir(parents=True, exist_ok=True); started = time.monotonic()
    raw = pd.read_csv(plan['matrix'], index_col=0); objects = pd.read_csv(plan['objects'])
    active = raw.loc[:, raw.sum(0).gt(0)]; x = m.binary_matrix(active.values); counts = x.sum(0)
    labels = pd.read_csv(plan['content'], index_col=0).reindex(active.columns); categories = objects.category.to_numpy(object)
    category, category_counts, category_names = m.feature_categories(x, categories)
    features = category.copy(); features['feature_id'] = active.columns; features['prevalence'] = counts.astype(int)
    features['prevalence_bin'] = m.prevalence_bins(counts)
    for field in ['description', 'task_id', 'uncertain', 'canonical_uncertain', 'out_of_inventory', 'canonical_out_of_inventory', 'member_task_conflict', 'groups_json', 'original_numeric_no_verified_dictionary']:
        if field in labels: features[field] = labels[field].to_numpy()
    features.to_csv(folder/'features.csv.gz', index=False)
    pd.DataFrame(category_counts.T, index=active.columns, columns=category_names).to_csv(folder/'feature_category_memberships.csv.gz')
    objects.assign(feature_count=x.sum(1).astype(int)).to_csv(folder/'objects.csv', index=False)
    summary, spectrum, duplicates = m.global_structure(x)
    spectrum.to_csv(folder/'spectrum.csv', index=False)
    pd.DataFrame([dict(feature_id=active.columns[i], pattern_group=g, pattern_size=n) for i, g, n in duplicates]).to_csv(folder/'duplicate_memberships.csv.gz', index=False)
    clusters = m.coherent_clusters(x, cfg['cluster_features'], cfg['seed']); clusters['feature_id'] = [active.columns[i] for i in clusters.feature_index]
    clusters.to_csv(folder/'sampled_correlation_clusters.csv', index=False)
    geometry = m.object_geometry(x); a, b = np.triu_indices(len(x), 1)
    pairs = pd.DataFrame(dict(object_a=objects.object_id.to_numpy()[a], object_b=objects.object_id.to_numpy()[b],
        category_a=categories[a], category_b=categories[b], overlap=geometry['overlap'][a, b], cosine=geometry['cosine'][a, b], jaccard=geometry['jaccard'][a, b]))
    known = pd.notna(categories[a]) & pd.notna(categories[b]); within = categories[a] == categories[b]
    pairs['category_pair_known'] = known; pairs['within_category'] = within & known
    pairs.to_csv(folder/'object_pairs.csv.gz', index=False)
    indices, strata, weights, populations = m.feature_pairs(counts, cfg['pair_samples_per_stratum'], cfg['seed'])
    stats = m.pair_statistics(x, indices, categories)
    sampled = pd.DataFrame(dict(feature_a=active.columns.to_numpy()[indices[:, 0]], feature_b=active.columns.to_numpy()[indices[:, 1]],
        prevalence_a=counts[indices[:, 0]], prevalence_b=counts[indices[:, 1]], stratum=strata, population_size=populations,
        inverse_inclusion_weight=weights, **stats))
    sampled.to_csv(folder/'feature_pairs.csv.gz', index=False)
    intervals = []
    for name in ['covariance', 'correlation', 'category_covariance']:
        values = sampled[name].to_numpy()
        estimate = m.sampling_interval(values, weights, strata, cfg['sampling_bootstrap_draws'], cfg['seed'])
        intervals.append(dict(metric=name, **estimate, uncertainty_unit='Stratified sampled pairs conditional on fixed matrix, NOT environments'))
        summary['mean_'+name] = estimate['mean']
        valid = np.isfinite(values); summary['mean_abs_'+name] = float(np.average(np.abs(values[valid]), weights=weights[valid])) if valid.any() else np.nan
    pd.DataFrame(intervals).to_csv(folder/'pair_sampling_uncertainty.csv', index=False)
    triples = m.feature_triples(counts, cfg['feature_triples_per_stratum'], cfg['seed']); rows = []
    for columns, stratum, population, weight in triples:
        info = m.triple_information(m.triple_distribution(x, list(columns), cfg['pseudocount_per_cell']))
        rows.append(dict(feature_a=active.columns[columns[0]], feature_b=active.columns[columns[1]], feature_c=active.columns[columns[2]],
            stratum=stratum, population_size=population, inverse_inclusion_weight=weight,
            raw_conjunction_fraction=float(x[:, columns].prod(1).mean()), **info))
    triple_table = pd.DataFrame(rows); triple_table.to_csv(folder/'feature_triples.csv.gz', index=False)
    selected = calibration_subset(triples, cfg['calibrated_triples'], cfg['seed'])
    calibrated = []
    for i in selected:
        columns, stratum, _, _ = triples[i]
        result = calibrate_triple(x, list(columns), cfg['pairwise_null_draws'], cfg['seed']+i, cfg['pseudocount_per_cell'])
        calibrated.append(dict(triple_index=i, stratum=stratum, feature_a=active.columns[columns[0]],
            feature_b=active.columns[columns[1]], feature_c=active.columns[columns[2]], **result))
    calibrated = pd.DataFrame(calibrated); calibrated.to_csv(folder/'pairwise_null_calibration.csv', index=False)
    rng = np.random.default_rng(cfg['seed']); obj_triples = set()
    while len(obj_triples) < min(cfg['object_triples'], __import__('math').comb(len(x), 3)):
        obj_triples.add(tuple(sorted(map(int, rng.choice(len(x), 3, replace=False)))))
    pd.DataFrame([dict(object_a=objects.object_id.iloc[i], object_b=objects.object_id.iloc[j], object_c=objects.object_id.iloc[k],
        shared_features=int((x[i]*x[j]*x[k]).sum()), fraction_features=float((x[i]*x[j]*x[k]).mean()))
        for i, j, k in sorted(obj_triples)]).to_csv(folder/'object_triples.csv', index=False)
    targets = _stratified_indices(counts, cfg['predictability_targets'], cfg['seed'], minimum=5, max_count=len(x)-5)
    predictions = []; predictability = []
    for target in targets:
        pool = np.array([i for i in range(x.shape[1]) if i != target and 0 < counts[i] < len(x)])
        selector = _stratified_indices(counts[pool], cfg['predictability_predictors'], cfg['seed']+target)
        predictors = pool[selector].tolist()
        frame = reconstruct_feature(x, target, predictors, cfg['seed'], cfg['predictability_folds'], cfg['predictability_logistic_C'])
        frame['target_feature_id'] = active.columns[target]; frame['object_id'] = objects.object_id.to_numpy(); predictions.append(frame)
        delta = frame.additive_logloss-frame.interaction_logloss
        interval = m.sampling_interval(delta.to_numpy(), np.ones(len(frame)), frame.fold.to_numpy(), cfg['sampling_bootstrap_draws'], cfg['seed'])
        predictability.append(dict(feature_id=active.columns[target], prevalence=int(counts[target]), predictors=json.dumps(active.columns[predictors].tolist()),
            additive_logloss=float(frame.additive_logloss.mean()), interaction_logloss=float(frame.interaction_logloss.mean()),
            mean_logloss_gain=interval['mean'], sampling_ci_low=interval['sampling_ci_low'], sampling_ci_high=interval['sampling_ci_high'],
            additive_brier=float(frame.additive_brier.mean()), interaction_brier=float(frame.interaction_brier.mean())))
    pd.concat(predictions).to_csv(folder/'heldout_feature_predictions.csv.gz', index=False)
    predictability = pd.DataFrame(predictability); predictability.to_csv(folder/'feature_predictability.csv', index=False)
    for minimum, samples in [(4, cfg['support_samples']), (1, cfg['sensitivity_support_samples'])]:
        context_indices = np.flatnonzero(counts >= minimum); context = x[:, context_indices]
        sampled_support = m.context_samples(context, samples, cfg['seed'])
        sampled_support['generating_feature_id'] = [active.columns[context_indices[i]] for i in sampled_support.generating_feature]
        sampled_support.to_csv(folder/f'context_ambiguity_min{minimum}.csv.gz', index=False)
        for name in ['compatible_contexts', 'log2_compatible_contexts', 'query_entropy_bits', 'disagreement_fraction']:
            estimate = m.sampling_interval(sampled_support[name].to_numpy(), np.ones(len(sampled_support)), sampled_support.requested_support.to_numpy(), cfg['sampling_bootstrap_draws'], cfg['seed'])
            summary[f'min{minimum}_'+name] = estimate['mean']
            intervals.append(dict(metric=f'min{minimum}_'+name, **estimate, uncertainty_unit='Sampled supports under descriptive protocol, NOT environments'))
        summary[f'min{minimum}_features'] = len(context_indices)
        summary[f'min{minimum}_row_coverage'] = float(context.sum(1).gt(0).mean()) if isinstance(context, pd.DataFrame) else float((context.sum(1) > 0).mean())
        summary[f'min{minimum}_nominal_episodes_per_feature'] = 409600/len(context_indices)
    pd.DataFrame(intervals).to_csv(folder/'sampling_uncertainty.csv', index=False)
    groups = []; feature_labels = features.groups_json.map(json.loads)
    for group in sorted({g for part in feature_labels for g in part}):
        mask = feature_labels.map(lambda part: group in part).to_numpy()
        uncertain = np.zeros(len(features), bool)
        for field in ['uncertain', 'canonical_uncertain', 'member_task_conflict']:
            if field in features: uncertain |= features[field].eq(True).to_numpy()
        groups.append(dict(group=group, features=int(mask.sum()), feature_fraction=float(mask.mean()),
            memberships=int(counts[mask].sum()), uncertain_features=int((mask & uncertain).sum()),
            applicability_provenance=plan['assignment_provenance']))
    pd.DataFrame(groups).to_csv(folder/'semantic_content.csv', index=False)
    summary.update(id=plan['id'], environment=plan['environment'], domain=plan['domain'], objects=len(x),
        source_features=raw.shape[1], active_features=x.shape[1], empty_features=raw.shape[1]-x.shape[1],
        density_source=float(raw.to_numpy().mean()), density_active=float(x.mean()),
        mean_object_features=float(x.sum(1).mean()), empty_objects=int((x.sum(1) == 0).sum()),
        singleton_fraction=float((counts == 1).mean()), rare_2_3_fraction=float(((counts >= 2) & (counts <= 3)).mean()),
        mean_prevalence=float(counts.mean()), median_prevalence=float(np.median(counts)),
        known_category_objects=int(pd.notna(categories).sum()), bridge_fraction=float(features.bridge.mean()),
        mean_category_entropy_bits=float(features.category_entropy_bits.mean()),
        mean_cosine=float(np.nanmean(pairs.cosine)), within_cosine=float(np.nanmean(pairs.loc[known & within, 'cosine'])),
        cross_cosine=float(np.nanmean(pairs.loc[known & ~within, 'cosine'])),
        mean_connected_bits=float(triple_table.connected_bits.mean()), mean_cmi_bits=float(triple_table.conditional_mi_bits.mean()),
        calibrated_mean_excess_bits=float(calibrated.residual_excess_bits.mean()),
        calibrated_above_null95_fraction=float((calibrated.observed_connected_bits > calibrated.null_high_bits).mean()),
        higher_order_nonconverged=int((~triple_table.pairwise_converged).sum()),
        mean_feature_logloss_gain=float(predictability.mean_logloss_gain.mean()),
        sampled_clustered_fraction=float(clusters.cluster_size.gt(1).mean()),
        descriptive_not_causal=True, elapsed_seconds=time.monotonic()-started)
    io.freeze(folder/'summary.json', summary)
    io.freeze(folder/'complete.json', dict(complete=True, files={str(p): io.sha(p) for p in folder.iterdir() if p.is_file()}))
    print(json.dumps(dict(stage='characterized', id=plan['id'], seconds=summary['elapsed_seconds'])), flush=True)


def run():
    registry = data.prepare(); output, report = data.locations()
    with io.lock(output/'analysis_lock'):
        summaries = []
        for plan in registry['views']:
            selected = next(p for p in registry['views'] if p['id'] == plan['reuse_analysis']) if plan['reuse_analysis'] else plan
            analyze_view(selected)
            summary = json.loads((report/'views'/selected['id']/'summary.json').read_text())
            summary.update(id=plan['id'], environment=plan['environment'], domain=plan['domain'],
                source_features=plan['source_features'], empty_features=plan['source_features']-plan['active_features'],
                density_source=summary['density_active']*plan['active_features']/plan['source_features'],
                analysis_reused_from=plan['reuse_analysis'])
            summaries.append(summary)
            io.atomic_json(output/'status.json', dict(stage='characterization', completed_views=len(summaries), total_views=len(registry['views']), complete=False))
        pd.DataFrame(summaries).to_csv(report/'feature_space_summary.csv', index=False)
        data.previous.previous.previous.verify(json.loads((output/'source_hashes.json').read_text()))
        io.freeze(output/'measurements_complete.json', dict(complete=True, new_cognitive_fits=0, provider_calls=0))


if __name__ == '__main__': run()
