"""Evidence-led Experiment1.1 synthesis; uses saved outcomes, never tunes environments."""
import itertools
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from leuven_expansion import stage1_collection as io
from . import characterization_data as data, characterization_metrics as m


LABELS = dict(human_isc='Human ISC', human_context='Human contexts', v5='V5-NLI', v6='V6-K10',
    random_v6='Randomized V6', nova277='NOVA277', nova787='NOVA787')
ORDER = ['human_isc', 'human_context', 'v5', 'v6', 'random_v6', 'nova277']


def compare_memberships(a, b):
    if set(a.index) != set(b.index): raise ValueError('Same verified object domain required')
    b = b.loc[a.index]; shared = sorted(set(a.columns) & set(b.columns)); extra = sorted(set(b.columns)-set(a.columns))
    changed = int((a[shared].to_numpy() != b[shared].to_numpy()).sum())
    aa = m.object_geometry(a.to_numpy(float)); bb = m.object_geometry(b.to_numpy(float))
    return dict(shared_features=len(shared), shared_assignment_changes=changed,
        added_features=len(extra), new_positive_assignments=int(b[extra].to_numpy().sum()),
        restricted_geometry_identical=bool(np.allclose(aa['cosine'], bb['cosine'], rtol=0, atol=1e-12, equal_nan=True)),
        cosine_max_absolute_change=float(np.nanmax(np.abs(aa['cosine']-bb['cosine']))))


def prevalence_standardize(source, target, field):
    def bins(frame): return np.floor(np.log2(frame.prevalence.clip(lower=1))).astype(int)
    source = source.copy(); target = target.copy(); source['bin'] = bins(source); target['bin'] = bins(target)
    target_counts = target['bin'].value_counts(); present = source.groupby('bin')[field].mean()
    common = target_counts.index.intersection(present.dropna().index)
    weight = target_counts.loc[common]
    return dict(raw_mean=float(source[field].mean()), standardized_mean=float(np.average(present.loc[common], weights=weight)) if len(common) else np.nan,
        target_covered_fraction=float(weight.sum()/len(target)), target_bins=len(target_counts), matched_bins=len(common),
        method='Exploratory log2-prevalence-bin reweighting of descriptors only; no new matrices or context selection')


def view_folder(plan, report): return report/'views'/(plan['reuse_analysis'] or plan['id'])


def heldout_prevalence_baseline(frame):
    result = frame.copy(); result['baseline_probability'] = np.nan
    for _, group in result.groupby('target_feature_id'):
        for fold in group.fold.unique():
            train = group[group.fold.ne(fold)]
            if train.empty: raise ValueError('A distinct training fold is required')
            result.loc[group[group.fold.eq(fold)].index, 'baseline_probability'] = train.truth.mean()
    p = result.baseline_probability.clip(1e-12, 1-1e-12)
    result['baseline_logloss'] = -(result.truth*np.log(p)+(1-result.truth)*np.log(1-p))
    result['baseline_brier'] = (result.truth-result.baseline_probability)**2
    return result


def measurement_sensitivities(registry):
    _, report = data.locations(); baselines = []; triples = []; content = []
    cfg = data.config()
    for plan in registry['views']:
        folder = view_folder(plan, report)
        predicted = heldout_prevalence_baseline(pd.read_csv(folder/'heldout_feature_predictions.csv.gz'))
        for target, group in predicted.groupby('target_feature_id'):
            baselines.append(dict(id=plan['id'], environment=plan['environment'], domain=plan['domain'], feature_id=target,
                baseline_logloss=group.baseline_logloss.mean(), additive_logloss=group.additive_logloss.mean(),
                interaction_logloss=group.interaction_logloss.mean(), baseline_brier=group.baseline_brier.mean(),
                additive_gain_over_baseline=(group.baseline_logloss-group.additive_logloss).mean(),
                interaction_gain_over_baseline=(group.baseline_logloss-group.interaction_logloss).mean()))
        table = pd.read_csv(folder/'feature_triples.csv.gz')
        for field in ['connected_bits', 'conditional_mi_bits', 'raw_conjunction_fraction']:
            estimate = m.sampling_interval(table[field], table.inverse_inclusion_weight, table.stratum,
                cfg['sampling_bootstrap_draws'], cfg['seed'])
            triples.append(dict(id=plan['id'], metric=field, balanced_strata_sample_mean=table[field].mean(),
                **estimate, uncertainty_unit='Stratified triple retrieval conditional on fixed matrix, not environment replication'))
        table = pd.read_csv(folder/'semantic_content.csv')
        for entry in table.to_dict('records'):
            entry.update(id=plan['id'], uncertain_fraction_within_group=entry['uncertain_features']/entry['features'],
                known_certain_feature_fraction=(entry['features']-entry['uncertain_features'])/plan['active_features'],
                note='Unknown groups are missing classifications, not certified semantic content')
            content.append(entry)
    pd.DataFrame(baselines).to_csv(report/'feature_predictability_baselines.csv', index=False)
    pd.DataFrame(triples).to_csv(report/'triple_design_weighted_estimates.csv', index=False)
    pd.DataFrame(content).to_csv(report/'semantic_content_uncertainty.csv', index=False)


def compile_tables(registry):
    output, report = data.locations(); summary = pd.read_csv(report/'feature_space_summary.csv')
    plans = {p['id']: p for p in registry['views']}; rows = []
    for plan in registry['views']:
        if plan['domain'] not in ['common228', 'matched277']: continue
        ref = plans['human_isc__'+plan['domain']]
        a = pd.read_csv(view_folder(plan, report)/'object_pairs.csv.gz'); b = pd.read_csv(view_folder(ref, report)/'object_pairs.csv.gz')
        pair = a.merge(b[['object_a', 'object_b', 'cosine']], on=['object_a', 'object_b'], suffixes=('', '_human'), validate='one_to_one')
        rows.append(dict(id=plan['id'], environment=plan['environment'], domain=plan['domain'],
            human_norm_rdm_spearman=float(spearmanr(pair.cosine, pair.cosine_human, nan_policy='omit').statistic),
            pairs=len(pair), target='Human semantic NORM geometry, NOT human pairwise judgments',
            p_value_not_reported='Object-pair entries are dependent'))
    pd.DataFrame(rows).to_csv(report/'raw_norm_geometry.csv', index=False)
    differences = []; invariants = []
    for domain in ['common228', 'matched277']:
        a = plans['v6__'+domain]; b = plans['random_v6__'+domain]
        aa = pd.read_csv(a['matrix'], index_col=0); bb = pd.read_csv(b['matrix'], index_col=0)
        if aa.index.tolist() != bb.index.tolist() or aa.columns.tolist() != bb.columns.tolist(): raise ValueError('V6/random axes differ')
        fixed = pd.read_csv(plans['v5__'+domain]['matrix'], index_col=0).reindex(columns=aa.columns, fill_value=0)
        x = aa.to_numpy(bool); y = bb.to_numpy(bool); base = fixed.to_numpy(bool)
        additions = x & ~base
        invariants.append(dict(domain=domain, exact_object_margins=bool(aa.sum(1).equals(bb.sum(1))),
            exact_feature_margins=bool(aa.sum(0).equals(bb.sum(0))), source_v5_positives_preserved=bool((y[base]).all()),
            positive_cells=int(x.sum()), added_cells=int(additions.sum()), lost_positive_cells=int((x & ~y).sum()),
            fraction_all_positives_moved=float((x & ~y).sum()/x.sum()), fraction_added_positives_moved=float((x & ~y).sum()/additions.sum()),
            source_positive_fraction=float(base.sum()/x.sum()), symmetric_cell_changes=int((x != y).sum())))
        pa = pd.read_csv(view_folder(a, report)/'feature_pairs.csv.gz'); pb = pd.read_csv(view_folder(b, report)/'feature_pairs.csv.gz')
        joined = pa.merge(pb, on=['feature_a', 'feature_b'], suffixes=('_actual', '_random'), validate='one_to_one')
        if len(joined) != len(pa): raise ValueError('Paired feature sampling no longer matches the same IDs')
        for field in ['covariance', 'correlation', 'category_covariance']:
            valid = joined[field+'_actual'].notna() & joined[field+'_random'].notna()
            aa_values = joined.loc[valid, field+'_actual']; bb_values = joined.loc[valid, field+'_random']
            differences.append(dict(domain=domain, metric=field,
                weighted_absolute_entry_change=float(np.average(np.abs(aa_values-bb_values), weights=joined.loc[valid, 'inverse_inclusion_weight_actual'])),
                entry_rank_correlation=float(spearmanr(aa_values, bb_values).statistic), sampled_pairs=int(valid.sum())))
        oa = pd.read_csv(view_folder(a, report)/'object_pairs.csv.gz'); ob = pd.read_csv(view_folder(b, report)/'object_pairs.csv.gz')
        for field in ['cosine', 'jaccard', 'overlap']:
            differences.append(dict(domain=domain, metric='object_'+field,
                weighted_absolute_entry_change=float(np.nanmean(np.abs(oa[field]-ob[field]))),
                entry_rank_correlation=float(spearmanr(oa[field], ob[field], nan_policy='omit').statistic), sampled_pairs=len(oa)))
    pd.DataFrame(invariants).to_csv(report/'actual_random_invariants.csv', index=False)
    pd.DataFrame(differences).to_csv(report/'actual_random_statistical_changes.csv', index=False)
    expansion = []
    for domain in ['common228', 'matched277']:
        a = pd.read_csv(plans['nova277__'+domain]['matrix'], index_col=0)
        b = pd.read_csv(plans['nova787__'+domain]['matrix'], index_col=0)
        expansion.append(dict(domain=domain, **compare_memberships(a, b)))
    pd.DataFrame(expansion).to_csv(report/'expansion_restricted_raw_invariants.csv', index=False)
    standard = []; target = pd.read_csv(view_folder(plans['human_context__common228'], report)/'features.csv.gz')
    target = target[target.prevalence.ge(4)]
    for env in ORDER:
        features = pd.read_csv(view_folder(plans[env+'__common228'], report)/'features.csv.gz')
        features = features[features.prevalence.ge(4)]
        for field in ['bridge', 'category_entropy_bits', 'minority_category_fraction']:
            standard.append(dict(environment=env, field=field, **prevalence_standardize(features, target, field)))
    pd.DataFrame(standard).to_csv(report/'prevalence_standardized_descriptors.csv', index=False)
    content = []; examples = []; pair_intervals = []; null_tables = []
    for plan in registry['views']:
        folder = view_folder(plan, report)
        for filename, dest in [('semantic_content.csv', content), ('sampling_uncertainty.csv', pair_intervals), ('pairwise_null_calibration.csv', null_tables)]:
            frame = pd.read_csv(folder/filename); frame['id'] = plan['id']; frame['environment'] = plan['environment']; frame['domain'] = plan['domain']; dest.append(frame)
        if plan['domain'] != 'common228': continue
        features = pd.read_csv(folder/'features.csv.gz').set_index('feature_id'); clusters = pd.read_csv(folder/'sampled_correlation_clusters.csv')
        sizes = clusters.groupby('cluster').size().sort_values(ascending=False)
        for group in sizes[sizes.ge(2)].index[:5]:
            for ident in clusters[clusters.cluster.eq(group)].feature_id.head(8):
                f = features.loc[ident]; text = f.get('description', ident)
                examples.append(dict(environment=plan['environment'], cluster=int(group), feature_id=ident,
                    description=text if pd.notna(text) else ident, prevalence=f.prevalence,
                    semantic_equivalence_not_implied=True, original_description_unavailable=pd.isna(text) or text == ident))
    pd.concat(content).to_csv(report/'semantic_content_summary.csv', index=False)
    pd.concat(pair_intervals).to_csv(report/'descriptor_sampling_intervals.csv', index=False)
    pd.concat(null_tables).to_csv(report/'higher_order_calibration.csv', index=False)
    pd.DataFrame(examples).to_csv(report/'representative_covariance_clusters.csv', index=False)
    summary[summary.domain.eq('full')].to_csv(report/'full_domain_summary.csv', index=False)
    prior = data.previous.locations()[1]
    for name, path in [('existing_behavior_per_seed.csv', 'behavior/common_per_seed.csv'),
            ('existing_behavior_uncertainty.csv', 'statistics/summary.csv'), ('existing_paired_behavior_contrasts.csv', 'statistics/paired_contrasts.csv'),
            ('existing_raw_hub_geometry.csv', 'representations/raw_and_hub_geometry.csv'),
            ('existing_context_geometry.csv', 'representations/context_dependent_geometry.csv'),
            ('existing_isc_triplet_statistics.csv', 'representations/original_triplet_statistics.csv'),
            ('existing_constant_response_baselines.csv', 'constant_response_baselines.csv')]: shutil.copy2(prior/path, report/name)
    behavior = pd.read_csv(report/'existing_behavior_per_seed.csv')
    behavior[behavior.task.isin(['similarity', 'induction'])].groupby(['condition', 'task']).pearson_r.mean().unstack('task').to_csv(report/'descriptive_behavior_macro_correlations.csv')
    synthetic = []
    for name, p in [('independent', np.full(8, 1/8)), ('parity', np.array([.25 if row.sum() % 2 == 0 else 0 for row in m.CELLS]))]:
        synthetic.append(dict(environment=name, **m.triple_information(p)))
    p = np.exp(1.5*(m.CELLS[:, 0]*m.CELLS[:, 1]+m.CELLS[:, 1]*m.CELLS[:, 2])); p /= p.sum()
    synthetic.append(dict(environment='pairwise_Ising', **m.triple_information(p)))
    pd.DataFrame(synthetic).to_csv(report/'synthetic_validation.csv', index=False)


def _contrast(frame, a, b, label):
    part = frame[frame.condition_a.eq(a) & frame.condition_b.eq(b)].copy()
    if part.empty:
        part = frame[frame.condition_a.eq(b) & frame.condition_b.eq(a)].copy()
        part['difference_a_minus_b'] *= -1
        part['ci_low'], part['ci_high'] = -part.ci_high.copy(), -part.ci_low.copy()
    part['comparison'] = label
    # The historical paired table calls Pearson r "paper_statistic" for these tasks.
    result = part[part.metric.eq('paper_statistic') & part.task.isin(['similarity', 'induction'])]
    if result.empty: raise ValueError('Required saved behavioral contrast unavailable: '+label)
    return result


def make_figures(registry):
    from .v6_training_evaluation import _matplotlib
    plt = _matplotlib(); output, report = data.locations(); figures = report/'figures'; figures.mkdir(exist_ok=True)
    sources = report/'figure_source_tables'; sources.mkdir(exist_ok=True)
    summary = pd.read_csv(report/'feature_space_summary.csv'); common = summary[summary.domain.eq('common228')].set_index('environment').loc[ORDER]
    plans = {p['id']: p for p in registry['views']}; colors = ['#375a7f', '#c35757', '#78a384', '#147d64', '#848484', '#d39728']
    manifest = []
    def save(fig, name, table):
        path = figures/(name+'.png'); source = sources/(name+'.csv'); table.to_csv(source, index=False)
        fig.tight_layout(); fig.savefig(path, dpi=190, bbox_inches='tight'); plt.close(fig)
        manifest.append(dict(figure=str(path), figure_sha256=io.sha(path), source_table=str(source), source_sha256=io.sha(source)))
    fig, ax = plt.subplots(figsize=(12, 3)); ax.axis('off')
    boxes = [('X: feature knowledge', 'Margins, covariance,\ncoherence, content'), ('P: experience', 'Inventory and exposure\ncompeting explanations'), ('L / C / R: mechanism', 'Frozen existing learners,\ninference and scoring'), ('B: behavior', 'Existing human tasks;\nnot a training objective')]
    for i, (title, subtitle) in enumerate(boxes):
        xpos = .02+i*.25; ax.text(xpos, .72, title, transform=ax.transAxes, fontsize=11, weight='bold'); ax.text(xpos, .43, subtitle, transform=ax.transAxes, fontsize=10)
        if i < 3: ax.annotate('', xy=(xpos+.245, .63), xytext=(xpos+.21, .63), xycoords='axes fraction', arrowprops=dict(arrowstyle='->', color='#666666'))
    save(fig, '01_framework', pd.DataFrame(boxes, columns=['component', 'measurement_scope']))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, field, title in zip(axes, ['active_features', 'density_active', 'singleton_fraction'], ['Active Features', 'Density (Active Columns)', 'Singleton Fraction']):
        ax.bar(range(len(common)), common[field], color=colors); ax.set_xticks(range(len(common)), [LABELS[e] for e in common.index], rotation=35, ha='right', fontsize=9); ax.set_title(title)
        if field == 'active_features': ax.set_yscale('log')
    save(fig, '02_marginals_common228', common.reset_index())
    prevalence = []; pairs = []; spectra = []; semantic = []
    for env in ORDER:
        folder = view_folder(plans[env+'__common228'], report)
        f = pd.read_csv(folder/'features.csv.gz'); f['environment'] = env; prevalence.append(f[['environment', 'feature_id', 'prevalence']])
        pair = pd.read_csv(folder/'feature_pairs.csv.gz'); pair['environment'] = env; pairs.append(pair)
        sp = pd.read_csv(folder/'spectrum.csv'); sp['environment'] = env; spectra.append(sp)
        sc = pd.read_csv(folder/'semantic_content.csv'); sc['environment'] = env; semantic.append(sc)
    prev = pd.concat(prevalence); fig, ax = plt.subplots(figsize=(10, 5))
    for color, env in zip(colors, ORDER):
        values = np.sort(prev[prev.environment.eq(env)].prevalence)
        ax.step(values, np.arange(1, len(values)+1)/len(values), color=color, label=LABELS[env], where='post')
    ax.set(xscale='log', xlabel='Positive Objects per Feature (228-Object Domain)', ylabel='Cumulative Feature Fraction'); ax.legend(fontsize=9)
    save(fig, '03_prevalence', prev)
    pair = pd.concat(pairs); fig, ax = plt.subplots(figsize=(10, 5))
    for color, env in zip(colors, ORDER):
        part = pair[pair.environment.eq(env) & pair.correlation.notna()]
        weight = part.inverse_inclusion_weight/part.inverse_inclusion_weight.sum()
        ax.hist(part.correlation, bins=np.linspace(-1, 1, 81), weights=weight, histtype='step', color=color, label=LABELS[env])
    ax.set(xlabel='Feature-Feature Correlation', ylabel='Population-Weighted Pair Fraction', yscale='log'); ax.legend(fontsize=9)
    save(fig, '04_pairwise_structure', pair)
    calibrated = pd.read_csv(report/'higher_order_calibration.csv'); calibrated = calibrated[calibrated.domain.eq('common228') & calibrated.environment.isin(ORDER)]
    synthetic = pd.read_csv(report/'synthetic_validation.csv'); fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].bar(synthetic.environment, synthetic.connected_bits, color=['#848484', '#c35757', '#147d64']); axes[0].set(ylabel='Connected Information (Bits)', title='Exact Synthetic Controls')
    for i, (color, env) in enumerate(zip(colors, ORDER)):
        y = calibrated[calibrated.environment.eq(env)].residual_excess_bits
        axes[1].scatter(np.full(len(y), i), y, s=14, alpha=.6, color=color); axes[1].plot([i-.2, i+.2], [y.mean()]*2, color='black')
    axes[1].axhline(0, color='#777777', linewidth=1); axes[1].set_xticks(range(6), [LABELS[e] for e in ORDER], rotation=35, ha='right', fontsize=9)
    axes[1].set(ylabel='Observed Minus Pairwise-Null Mean (Bits)', title='Sampled Triple Diagnostics, Not Environment CIs')
    table = pd.concat([calibrated.assign(table='real_calibration'), synthetic.assign(table='exact_synthetic')], ignore_index=True)
    save(fig, '05_higher_order_validation', table)
    spectrum = pd.concat(spectra); fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for color, env in zip(colors, ORDER):
        part = spectrum[spectrum.environment.eq(env)]; axes[0].plot(part.component+1, part.variance_fraction.cumsum(), color=color, label=LABELS[env])
    axes[0].set(xlabel='Singular Component', ylabel='Cumulative Centered Variance'); axes[0].legend(fontsize=9)
    axes[1].bar(range(6), common.effective_dimension, color=colors); axes[1].set_xticks(range(6), [LABELS[e] for e in ORDER], rotation=35, ha='right', fontsize=9); axes[1].set_ylabel('Participation-Ratio Dimension')
    save(fig, '06_global_structure', spectrum)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, field, title in zip(axes, ['min4_features', 'min4_compatible_contexts', 'min4_query_entropy_bits'], ['Eligible Contexts', 'Compatible Contexts per Support', 'Uniform-Compatible Query Entropy']):
        ax.bar(range(6), common[field], color=colors); ax.set_xticks(range(6), [LABELS[e] for e in ORDER], rotation=35, ha='right', fontsize=9); ax.set_title(title, fontsize=10)
    axes[2].set_ylabel('Bits; NOT Bayesian Posterior Entropy')
    save(fig, '07_context_ambiguity', common.reset_index())
    exposure = pd.read_csv(report/'actual_training_inventory_exposure.csv')
    selected = exposure[exposure.condition.isin(['historical_human_min4', 'human350_restricted293_min4', 'v6277_restricted228_min4', 'nova277_restricted228_min4'])].copy()
    labels = ['Original human293', 'Unified human293', 'V6 matched228', 'NOVA matched228']; selected = selected.set_index('condition').loc[['historical_human_min4', 'human350_restricted293_min4', 'v6277_restricted228_min4', 'nova277_restricted228_min4']].reset_index()
    fig, ax = plt.subplots(figsize=(9, 4.5)); ax.bar(range(4), selected.episodes_per_feature, color=['#c35757', '#375a7f', '#147d64', '#d39728']); ax.set_xticks(range(4), labels, rotation=20, ha='right'); ax.set_ylabel('Nominal Episodes per Context (409,600 / F)'); ax.set_title('Actual Historical Inventories: Different Domains Labeled')
    save(fig, '08_exposure_competitor', selected)
    semantic = pd.concat(semantic); groups = ['physical', 'taxonomic', 'functional', 'behavioral', 'situational', 'relational', 'unknown', 'unknown_original_numeric']
    heat = semantic.pivot(index='environment', columns='group', values='feature_fraction').reindex(index=ORDER, columns=groups).fillna(0)
    fig, ax = plt.subplots(figsize=(11, 5)); im = ax.imshow(heat, aspect='auto', vmin=0, vmax=1, cmap='viridis'); ax.set_xticks(range(len(groups)), [g.replace('_', ' ') for g in groups], rotation=30, ha='right', fontsize=9); ax.set_yticks(range(6), [LABELS[e] for e in ORDER]); ax.set_title('Nonexclusive Content Groups; Unknown Is Not Zero Content'); fig.colorbar(im, ax=ax, label='Active Feature Fraction')
    save(fig, '09_content_and_missing_labels', semantic)
    paired = pd.read_csv(report/'existing_paired_behavior_contrasts.csv')
    contrasts = pd.concat([_contrast(paired, 'v6277_restricted228_min4', 'random277_restricted228_min4', 'V6 minus randomized'),
        _contrast(paired, 'human350_restricted293_min4', 'historical_human_min4', 'Unified minus original human contexts'),
        _contrast(paired, 'nova787_restricted228_min4', 'nova277_restricted228_min4', 'Expanded minus matched NOVA encoder')])
    contrasts.to_csv(report/'observation_behavior_contrasts.csv', index=False)
    fig, axes = plt.subplots(1, 3, figsize=(17, 8))
    for ax, (name, part) in zip(axes, contrasts.groupby('comparison', sort=False)):
        part = part.sort_values(['task', 'dataset']); yy = np.arange(len(part)); ax.hlines(yy, part.ci_low, part.ci_high, color='#888888'); ax.scatter(part.difference_a_minus_b, yy, color='#375a7f', s=20); ax.axvline(0, color='black', linewidth=.8)
        ax.set_yticks(yy, [f'{t}: {d}' for t, d in zip(part.task, part.dataset)], fontsize=8); ax.set_title(name, fontsize=10); ax.set_xlabel('Pearson Difference; Paired 95% Item/Seed Interval')
    save(fig, '10_existing_behavior_contrasts', contrasts)
    triplets = pd.read_csv(report/'existing_isc_triplet_statistics.csv')
    keep = ['raw_features:nova277', 'semantic_activations:nova277', 'semantic_activations:nova787', 'semantic_activations:nova787_matched_vocab']
    part = triplets[triplets.condition.isin(keep)]; fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, variant in zip(axes.flat, sorted(part.variant.unique())):
        values = part[part.variant.eq(variant)].set_index('condition').reindex(keep)
        yy = np.arange(4); ax.hlines(yy, values.ci_low, values.ci_high, color='#888888'); ax.scatter(values.agreement, yy, color='#375a7f'); ax.set_yticks(yy, ['Raw NOVA277', 'ISC NOVA277', 'ISC NOVA787', 'ISC NOVA787, matched vocabulary'], fontsize=8); ax.set_title(f'Original Mapping Variant {variant}'); ax.set_xlim(.5, 1); ax.set_xlabel('Agreement; Existing Within-Condition 95% Interval')
    save(fig, '11_expansion_semantic_triplets', part)
    io.freeze(report/'figure_manifest.json', manifest)


def _markdown(frame, columns=None):
    if columns is not None: frame = frame[columns]
    return '```text\n'+frame.to_string(index=False, float_format=lambda x: f'{x:.4f}')+'\n```\n'


def write_reports(registry):
    output, report = data.locations(); summary = pd.read_csv(report/'feature_space_summary.csv'); common = summary[summary.domain.eq('common228')].set_index('environment')
    changes = pd.read_csv(report/'actual_random_statistical_changes.csv'); invariants = pd.read_csv(report/'actual_random_invariants.csv')
    raw = pd.read_csv(report/'raw_norm_geometry.csv'); macro = pd.read_csv(report/'descriptive_behavior_macro_correlations.csv').set_index('condition')
    standard = pd.read_csv(report/'prevalence_standardized_descriptors.csv'); expansion = pd.read_csv(report/'expansion_restricted_raw_invariants.csv')
    contrasts = pd.read_csv(report/'observation_behavior_contrasts.csv'); old_uncertainty = pd.read_csv(report/'existing_behavior_uncertainty.csv')
    evidence = []
    def row(observation, candidate, precedent, supporting, contrary, alternatives, confounds, intervention, prediction):
        evidence.append(dict(observation=observation, candidate_explanation=candidate, theoretical_precedent=precedent,
            quantitative_support=supporting, contradicting_or_limiting_evidence=contrary, alternative_explanations=alternatives,
            remaining_confounds=confounds, proposed_controlled_intervention=intervention, competing_predictions=prediction))
    v6 = common.loc['v6']; random = common.loc['random_v6']; ctx = common.loc['human_context']; human = common.loc['human_isc']; nova = common.loc['nova277']
    inv = invariants[invariants.domain.eq('matched277')].iloc[0]
    cov = changes[(changes.domain == 'common228') & changes.metric.eq('covariance')].iloc[0]
    v6_b = macro.loc['v6277_restricted228_min4']; random_b = macro.loc['random277_restricted228_min4']
    row('1_actual_vs_random', 'Local/category-conditioned structure beyond margins', 'McRae1997; Billman-Knutson1996; ISC covariance interventions',
        f'Exact row/feature margins; covariance entry MAE={cov.weighted_absolute_entry_change:.6f}. V6/random similarity={v6_b.similarity:.3f}/{random_b.similarity:.3f}; induction={v6_b.induction:.3f}/{random_b.induction:.3f}.',
        f'Global mean absolute correlation is not consistently larger in V6 across domains; common228 {v6.mean_abs_correlation:.4f}/{random.mean_abs_correlation:.4f}.',
        'Feature redundancy, semantic validity, selected completion edges and context learning all change together',
        f'One K10-constrained finite-chain null; only{inv.fraction_all_positives_moved:.2%}of all V6 positives move. Seeds are not matrix draws.',
        'Replicate nulls preserving V5 source assignments, then category and selected pairwise constraints',
        'Recovery after category/pairwise preservation favors lower-order organization; a validated pairwise-controlled residual would motivate higher-order tests')
    row('1_actual_vs_random', 'Irreducible higher-order dependence', 'Schneidman2003 connected information, distinct from coherent covariance',
        f'Raw connected triple estimates common228 V6={v6.mean_connected_bits:.5f},random={random.mean_connected_bits:.5f}bits.',
        f'Calibrated mean excess={v6.calibrated_mean_excess_bits:.5f}/{random.calibrated_mean_excess_bits:.5f}bits; sparse sampled triples and small effects do not establish a reliable environmental difference.',
        'Pairwise coherency, category mixtures, finite-sample bias, incomplete sampled predictor sets',
        '24calibrated triples/source; only3-way dependence tested; smoothing and fixed object populations matter',
        'Only after a pairwise-preserving null is feasible, compare parity-like residual-preserving controls',
        'If pairwise-matched nulls recover behavior, irreducible higher-order necessity is weakened for that task')
    exposure = pd.read_csv(report/'actual_training_inventory_exposure.csv').set_index('condition')
    e0 = exposure.loc['historical_human_min4']; e1 = exposure.loc['human350_restricted293_min4']
    row('2_original_vs_unified_context', 'Inventory exposure and competition', 'ISC-CI training environment; Xu-Tenenbaum2007 sampling dependence',
        f'Actual293-domain contexts={int(e0.features)}/{int(e1.features)}, episodes/context={e0.episodes_per_feature:.1f}/{e1.episodes_per_feature:.1f}. Common228 eligible={int(ctx.min4_features)}/{int(human.min4_features)}, compatible contexts={ctx.min4_compatible_contexts:.1f}/{human.min4_compatible_contexts:.1f}.',
        f'Uniform-compatible query entropy is larger for original contexts ({ctx.min4_query_entropy_bits:.3f}vs{human.min4_query_entropy_bits:.3f}); lower descriptor entropy is not monotonically better human prediction.',
        'Content, prevalence, label reliability, duplicated context memberships and positivity rules',
        'Common228 descriptors are NOT the actual293training inventory. No content/exposure causal separation yet.',
        'Original325 versus random325 and prevalence-matched325 unified contexts with the same frozen encoder and409600episodes',
        'Random size matching sufficient favors exposure/inventory; an original advantage surviving matching favors content or unmeasured structure')
    row('2_original_vs_unified_context', 'Cross-category content and coverage', 'Controlled semantic cognition; ISC-CI context-specific properties',
        f'Common228 bridge fractions original={ctx.bridge_fraction:.3f},unified={human.bridge_fraction:.3f}; category entropy={ctx.mean_category_entropy_bits:.3f}/{human.mean_category_entropy_bits:.3f}. Prevalence-standardized descriptors supplied separately.',
        'Original Stage1 semantic descriptions and numeric-task-name dictionary are unavailable; composition cannot be compared as if every human feature had a verified type.',
        'Prevalence and inventory effects can generate bridge/entropy differences', 'Exact cached context text labels cover only a subset; automated labels remain uncertain',
        'Prevalence/size-matched bridge-enriched versus matched-removal controls',
        'Selective contextual improvement beyond matched controls favors useful bridge structure; no selective effect favors generic overlap/exposure')
    thematic = old_uncertainty[(old_uncertainty.condition == 'nova277_restricted228_min4') & old_uncertainty.task.eq('thematic') & old_uncertainty.metric.eq('pearson_r')].iloc[0]
    baseline = pd.read_csv(report/'existing_constant_response_baselines.csv'); baseline = baseline[(baseline.task == 'thematic') & baseline.constant_argument2.eq(1)].iloc[0]
    row('3_nova_vs_v6_human', 'Broad shared applicability increases context ambiguity', 'Rogers-McClelland coherent structure; ISC-CI inferred contexts',
        f'NOVA/V6 common228 compatible contexts={nova.min4_compatible_contexts:.1f}/{v6.min4_compatible_contexts:.1f}; diagnostic query entropy={nova.min4_query_entropy_bits:.3f}/{v6.min4_query_entropy_bits:.3f}bits; bridge fractions={nova.bridge_fraction:.3f}/{v6.bridge_fraction:.3f}.',
        f'Thematic continuous r={thematic["mean"]:.3f}[{thematic.ci_low:.3f},{thematic.ci_high:.3f}]; constant argument2 majority agreement={baseline.majority_direction_agreement:.3f}. Preference is not thematic sensitivity.',
        'Task labels, operational zeros, density, context count, representation compression and objective saturation',
        'Compatibility weights are uniform descriptors, not a posterior. Higher entropy need not cause poor neural inference.',
        'Inventory-size/prevalence matching before testing context uniqueness or coverage',
        'A matched ambiguity manipulation must affect held-out cognitive tasks specifically; unchanged behavior would weaken ambiguity as the operative explanation')
    row('4_expanded_nova', 'Learning/inference reorganization rather than new restricted raw associations', 'Saxe2019 environmental modes; controlled semantic cognition',
        'NOVA277 versus NOVA787 restricted raw shared assignments and cosine geometry are exactly unchanged; new columns have no positives on matched objects. Existing matched-vocabulary controls are retained.',
        'Existing triplet improvements are point estimates; full-domain object exposure, feature vocabulary, auxiliary targets and context dilution are not one uniquely identified mechanism.',
        'Scale/centering of frozen hubs, optimization under fixed40epochs, auxiliary extension, context-label competition',
        'NOVA787 detailed category coverage only277/787; no causal inference from descriptor associations or four network seeds',
        'Reuse matched-vocabulary checkpoints for a separately authorized common-readout comparison, then fix context inventory',
        'Recoverable information under common readout favors accessibility; persistently weaker readouts motivate bottleneck/learning explanations without proving absence of information')
    pd.DataFrame(evidence).to_csv(report/'evidence_table.csv', index=False)
    supporting_counts = []
    for (comparison, task), part in contrasts.groupby(['comparison', 'task']):
        supporting_counts.append(dict(comparison=comparison, task=task, datasets=len(part), positive_intervals=int(part.ci_low.gt(0).sum()), negative_intervals=int(part.ci_high.lt(0).sum()),
            note='Exploratory existing intervals, not multiplicity-adjusted confirmatory tests; nonsignificance is not equivalence'))
    pd.DataFrame(supporting_counts).to_csv(report/'contrast_directional_summary.csv', index=False)
    text = '# Experiment 1.1 Results\n\n## Research Question and Scope\n\n'
    text += 'Which environmental properties are candidate explanations for the fixed-pipeline behavioral differences? Phase0 and Experiment1.1 only are complete. No new cognitive models, behavioral predictions or provider calls were made. Statistical feature-reconstruction fits are diagnostics, not ISC/ISC-CI training.\n\n'
    text += '## Measurement and Integrity\n\nTwenty requested source/domain views reduce to16distinct active-matrix analyses. Seven named sources are overlapping deterministic environments, not seven independent draws. Original context norms verify385features on293rows and325eligible>=4contexts on228verified objects. Human context norms do not cover all277objects. Full-domain analyses are separate.\n\n'
    text += 'Independent, parity and pairwise-only synthetic controls validate the distinction between covariance and connected information. Stratified pair tables carry inclusion weights. Triple calibration uses24fixed-seed random triples across four prevalence strata with64pairwise-null draws each. All modeling choices are independent of human behavioral outcomes.\n\n'
    text += '## Common228 Characterization\n\n'+_markdown(common.reset_index(), ['environment', 'active_features', 'density_active', 'singleton_fraction', 'effective_dimension', 'min4_features', 'min4_compatible_contexts', 'min4_query_entropy_bits'])+'\n'
    text += 'Compatible contexts and query entropy use equally weighted compatible features under an explicitly descriptive support-sampling protocol. They are NOT the sampler-correct posterior or an analytic experience-distribution solution. Lower entropy is not automatically better cognition.\n\n'
    text += '## Observation1: What Randomization Does Not Preserve\n\n'+_markdown(invariants)+'\n'+_markdown(changes)+'\n'
    text += 'Matching margins does not match individual pairwise entries, redundancy, category relationships or semantic validity. The null keeps V5 source positives fixed and randomizes only completion edges inside K10 constraints. Comparable global human-NORM RDM correlations are therefore compatible with substantial behavioral differences; they are not evidence that the pairwise geometry is exactly matched.\n\n'
    text += '## Higher-Order Evidence and Its Limits\n\n'+_markdown(common.reset_index(), ['environment', 'mean_connected_bits', 'calibrated_mean_excess_bits', 'calibrated_above_null95_fraction', 'mean_feature_logloss_gain'])+'\n'
    text += 'Raw conjunctions, CMI, coherent clusters and spectral modes are not interchangeable with irreducible three-way information. The fitted three-variable maximum-entropy residual is the targeted beyond-pairwise diagnostic. Its finite-sample calibration and sampled coverage do not establish that higher-order information explains the V6/random behavioral gap. Conditional feature-readout gains are small and depend on sampled predictors and regularization. Four-way dependence and category mixtures remain possible.\n\n'
    text += 'The mean_connected_bits column is a deliberately balanced prevalence-stratum sample mean, NOT a population-weighted estimate. See triple_design_weighted_estimates.csv for the design-weighted estimates and conditional sampling intervals. The calibrated subset is likewise a balanced diagnostic; its residual excess is not an environment-wide information total.\n\n'
    readout_baseline = pd.read_csv(report/'feature_predictability_baselines.csv')
    readout_baseline = readout_baseline[readout_baseline.domain.eq('common228')].groupby('environment')[['additive_gain_over_baseline', 'interaction_gain_over_baseline']].mean().reset_index()
    text += 'Held-out feature reconstruction also beats or fails a training-fold prevalence-only reference as follows (natural-log loss gains). The prevalence predictor never sees held-out labels:\n\n'+_markdown(readout_baseline)+'\n'
    text += '## Observation2: Original Versus Unified Human Contexts\n\n'
    text += f'The actual293-row training sets use{int(e0.features)}versus{int(e1.features)}contexts: {e0.episodes_per_feature:.1f}versus{e1.episodes_per_feature:.1f}nominal episodes/context, a{e0.episodes_per_feature/e1.episodes_per_feature:.2f}-fold difference. Common228eligibility is325versus{int(human.min4_features)}; these are descriptive projections, not new training conditions. Exposure, competition, prevalence and content remain confounded.\n\n'
    text += _markdown(standard[standard.environment.isin(['human_context', 'human_isc'])])+'\n'
    text += 'Log2-prevalence reweighting above is an exploratory descriptor standardization, not a context-selection intervention. Coverage is explicit; unsupported target strata are not extrapolated. Original semantic-task IDs are unnamed groups, NOT automatically mapped to the reconstructed collection taxonomy.\n\n'
    text += '## Observation3: NOVA, V6 and Leuven\n\n'
    text += f'NOVA has many more shared cross-category properties and more compatible contexts per support. Its diagnostic query entropy ({nova.min4_query_entropy_bits:.3f}bits) exceeds V6 ({v6.min4_query_entropy_bits:.3f}bits). These facts motivate an ambiguity/exposure hypothesis, not a causal attribution. Thematic correlation is {thematic["mean"]:.3f} [{thematic.ci_low:.3f},{thematic.ci_high:.3f}]; always choosing argument2 already achieves{baseline.majority_direction_agreement:.1%}majority agreement. Thus strong argument preference is not validated thematic understanding.\n\n'
    text += '## Observation4: Expansion Without New Restricted Raw Structure\n\n'+_markdown(expansion)+'\n'
    text += 'Adding NOVA concepts changes global feature prevalence, the population used to learn weights, auxiliary supervision and eligible full-domain contexts. It does not change the restricted raw relationships when added feature columns are empty on those objects. Changes in their learned predictions therefore cannot be attributed to new raw associations among the old objects alone. The existing6993-feature vocabulary control helps separate feature inventory from object exposure but does not identify a unique mechanism. All original ISC triplet mapping variants remain in the source tables.\n\n'
    text += '## Evidence, Alternatives and Falsification\n\nThe evidence table records supporting/contradicting results, precedents, confounds and mutually diagnostic predictions for each account. Margin sufficiency is weakened within the observed fixed pipeline; an irreducible higher-order causal explanation is not established. Inventory/exposure and local pairwise/semantic organization are presently more directly supported candidates for controlled tests. A failed linear/logistic readout does not prove information absence.\n\n'
    text += '## Reproducibility and Next Step\n\nSee SCIENTIFIC_SPECIFICATION.md, THEORETICAL_SYNTHESIS.md, COMPETING_EXPLANATIONS.md and PROPOSED_INTERVENTIONS.md. Every figure has a source CSV; full-domain tables, uncertainty estimands and source hashes are retained. No high-dimensional cross-environment regression was fit and no seeds were treated as independent environments. Proposed interventions are recommendations only. Stop after Experiment1.1.\n'
    text += '\nThe original nonmonotonicity stimuli were selected for model disagreement, not as a random sample of induction problems. This is a limitation of interpreting existing behavioral contrasts, not a reason to revise the stimuli. Consult LITERATURE_REVIEW.md for primary sources and WORKFLOW.md for reproduction.\n'
    (report/'RESULTS.md').write_text(text)
    synthesis = '# Theoretical Synthesis\n\n'
    synthesis += '## What Has Been Learned\n\nA semantic environment is not summarized by how many features it contains or how closely one global RDM resembles a norm-derived RDM. Exact margins can coexist with different individual statistical relationships and different learned behavior. The existing constrained random control is especially informative because it retains source knowledge and a local candidate pool: it is not a complete destruction of semantics.\n\n'
    synthesis += 'The original human context advantage raises a different question. Uniformly selecting contexts from a larger inventory allocates fewer episodes to each label and increases competition among labels. These are computational consequences of inventory design, not evidence that a particular semantic content class is intrinsically superior. The original inventory is more cross-category than the unified human matrix in the common domain, but prevalence and coverage must be accounted for before interpreting that difference.\n\n'
    synthesis += 'NOVA illustrates why broad knowledge and useful context hypotheses are not synonymous. Many shared properties can improve direct similarity or semantic organization yet leave more candidate contexts compatible with a sparse support set. Whether a learned model resolves that ambiguity depends on training exposure, representation and readout. The preliminary entropy measure characterizes disagreement, not an optimal inference rule.\n\n'
    synthesis += '## Coherence Is Not Automatically Irreducibility\n\nThe coherent-covariation tradition motivates looking at structured systems of properties rather than isolated frequencies. However, patterns involving many correlated properties may be captured by a pairwise distribution. Our exact synthetic pairwise-only model has conjunctions and conditional mutual information but no connected three-way residual; parity has identical pairwise margins to independence but a one-bit residual. Natural matrices require finite-sample calibration and still provide limited power. Calling every coherent cluster higher-order would erase the distinction that the next experiments must test.\n\n'
    synthesis += '## What Expansion Localizes\n\nThe raw restricted NOVA matrices are identical, while their learned representations and predictions can change under expanded training. This rules out a simple story in which old objects gained new raw associations with each other in this published matrix. It does not distinguish beneficial organization from changed mean/scale, auxiliary supervision, optimization or context exposure. Existing matched-vocabulary controls narrow the interpretation; they do not by themselves prove a human learning mechanism.\n\n'
    synthesis += '## General Claim and Its Boundary\n\nThe strongest warranted claim is that the usefulness of semantic information depends jointly on environmental organization and the mechanism consuming it. We have identified candidate pathways, not necessary or sufficient statistical laws. The data are deterministic overlapping environments with one randomized realization. Original human behavior remains an external evaluation, not a criterion used to revise feature judgments. The next contribution must be a validated, mutually diagnostic intervention rather than another benchmark ranking.\n'
    (report/'THEORETICAL_SYNTHESIS.md').write_text(synthesis)
    lines = ['# Competing Explanations', '', 'These are exploratory alternatives; none is selected as a uniquely identified causal explanation.', '']
    for i, entry in enumerate(evidence, 1):
        lines += [f'## {i}. {entry["candidate_explanation"]}', '', '**Supporting evidence:** '+entry['quantitative_support'], '', '**Contradicting or limiting evidence:** '+entry['contradicting_or_limiting_evidence'], '', '**Alternatives:** '+entry['alternative_explanations'], '', '**Confounds:** '+entry['remaining_confounds'], '', '**Decisive comparison:** '+entry['proposed_controlled_intervention'], '', '**Competing predictions:** '+entry['competing_predictions'], '']
    (report/'COMPETING_EXPLANATIONS.md').write_text('\n'.join(lines))
    interventions = '''# Proposed Interventions: Recommendations Only

No intervention below was constructed or trained in Experiment1.1.

## 1. Separate Context Inventory/Exposure From Content

Immediate question: does original-context behavior survive when inventory size and
prevalence are matched? Higher-level question: when does experience allocation,
rather than semantic knowledge itself, determine flexible inference?

Compare original325contexts, uniformly sampled325unified contexts and independently
drawn prevalence-matched325unified contexts on the same verified228objects and
frozen human encoder. Hold total409600episodes,40/400reference schedules, widths,
support/query sampler, padding, evaluation items and scoring fixed. Match object
coverage as feasible; report mismatch rather than silently replacing unavailable
contexts. Do not invent semantic labels for original numerical task groups.

If random size matching recovers original behavior, exposure/inventory is favored.
If prevalence matching adds recovery, context generality contributes. An original
advantage surviving those controls weakens the simple exposure account and leaves
content/organization alternatives. Predict changes in induction, context effects
and similarity without assuming uniform improvement. Feasibility is high; multiple
inventory draws are needed, not merely extra network seeds.

## 2. Localize What V6 Completion Randomization Disrupts

Immediate question: do category-conditioned or selected pairwise constraints account
for the V6/random gap? Higher-level question: which organization of semantic
knowledge is needed by the reference learning/inference mechanism?

Keep V5source positives, V6row/column margins, feature IDs/task labels, K10structural
zeros, object identities, thresholds and training settings fixed. Compare independent
feasible null draws with category-conditioned margins, then selected feature- or
object-pair constraints. Do not assert full pairwise preservation until quantified;
nearly unchanged matrices are not informative controls. Retain finite-chain mixing
diagnostics and use independent matrix draws for replication.

Behavioral recovery after restoring category/pairwise structure would weaken the
necessity of irreducible higher-order information for those tasks. Failure after a
validated constraint match would motivate, not prove, a higher-order contribution.
Induction may be more affected than a global norm-RDM correlation. A null that
changes many unintended statistics cannot adjudicate the mechanism. Margin/category
constraints are feasible; simultaneous complete pairwise matching may not be.

## 3. Distinguish Representation Accessibility From Changed Knowledge

Immediate question: why do expanded NOVA encoders change behavior when restricted
raw memberships are identical? Higher-level question: what does semantic learning
make accessible, and what must downstream inference recover?

Reuse NOVA277, NOVA787and existing787matched-vocabulary checkpoints; hold the
228/277object evaluation identities and compatible context feature IDs fixed.
In a separately authorized follow-up, compare prespecified object-disjoint common
readouts with width/normalization controls and identical regularization selection.
Do not tune readouts on the final human test or infer unseen-concept learning from
one-hot models trained on all evaluated concepts.

Recovery under a common readout supports changed accessibility rather than simple
raw-information addition. Failure of a linear readout does not prove absence of
information. If matched-vocabulary expansion removes the discrepancy, vocabulary
and optimization are stronger alternatives to object exposure alone. Predict
task-specific changes in triplet/similarity/induction rather than a universal gain.
Checkpoint reuse makes the initial comparison feasible without new cognitive
training; any subsequent training still requires its own frozen specification.
'''
    (report/'PROPOSED_INTERVENTIONS.md').write_text(interventions)
    (report/'README.md').write_text('# Experiment1.1\n\nStart with RESULTS.md and THEORETICAL_SYNTHESIS.md. Phase0 and1.1 only; no cognitive training or provider calls. Figures have one-to-one source tables. Full-domain analyses are separate from common228/matched277. Sampling intervals are not environmental replication. See reproducibility_manifest.json for hashes and the runner for commands.\n')


def run():
    registry = data.prepare(); output, report = data.locations()
    if not (output/'measurements_complete.json').exists(): raise ValueError('Measurements incomplete')
    compile_tables(registry); measurement_sensitivities(registry); make_figures(registry); write_reports(registry)


if __name__ == '__main__': run()
