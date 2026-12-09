"""Consolidated tables and uncertainty figures using the existing metric schema."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from leuven_expansion import stage1_collection as io
from . import unified_expansion as study


def metric_panel(frame, metric):
    return frame.pivot_table(index='condition', columns=['task', 'dataset'], values=metric, aggfunc='mean')


def quality():
    output, report = study.locations()
    task = pd.read_csv(output/'task_labels/nova787.csv'); auxiliary = pd.read_csv(output/'objects/nova787_aux.csv')
    reused = pd.read_csv(output/'objects/nova787_aux_reused.csv').set_index('object_id')
    final = auxiliary.set_index('object_id').loc[reused.index]
    for field in ['size_label', 'category_label']:
        if not final[field].eq(reused[field]).all(): raise ValueError('Verified source auxiliary labels changed')
    initial = pd.read_csv(output/'task_labels/nova_full_reused.csv').set_index('feature_id')
    if not task.set_index('feature_id').loc[initial.index].task_id.eq(initial.task_id).all(): raise ValueError('Previously classified features changed')
    result = dict(objects=len(auxiliary), semantic_features=len(task), numeric_auxiliary_complete=bool(
        auxiliary.size_label.isin([0, 1]).all() and auxiliary.category_label.isin([0, 1, 2]).all()),
        verified_source_targets_preserved=len(reused), previous_task_assignments_preserved=len(initial),
        semantic_uncertain=int(task.uncertain.sum()), semantic_out_of_inventory=int(task.out_of_inventory.sum()),
        size_uncertain=int(auxiliary.size_uncertain.eq(True).sum()), category_uncertain=int(auxiliary.category_uncertain.eq(True).sum()),
        uncertainty_not_used_to_exclude_primary_objects=True, automated_not_human_validated=True,
        accounted_collection=json.loads((output/'collection/status.json').read_text())['budget'])
    io.freeze(report/'label_quality.json', result)
    return result


def run():
    from .v6_training_evaluation import _matplotlib
    plt = _matplotlib(); output, report = study.locations(); destination = report/'figures'
    record = json.loads((output/'registry.json').read_text()); quality_record = quality()
    per_seed = pd.read_csv(report/'behavior/common_per_seed.csv'); statistics = pd.read_csv(report/'statistics/summary.csv')
    predictions = pd.read_csv(report/'behavior/common_all_items.csv.gz', low_memory=False)
    observed = predictions[predictions.task.isin(['asymmetry', 'thematic', 'nonmonotonicity'])].drop_duplicates(['task', 'dataset', 'item_id'])
    baselines = []
    for (task, dataset), group in observed.groupby(['task', 'dataset']):
        for choice in [0, 1]:
            baselines.append(dict(task=task, dataset=dataset, constant_argument2=choice, items=len(group),
                majority_direction_agreement=float(((group.human > .5) == bool(choice)).mean()),
                observed_choice_agreement=float((group.human if choice else 1-group.human).mean()),
                brier_against_item_mean=float(((group.human-choice)**2).mean())))
    pd.DataFrame(baselines).to_csv(report/'constant_response_baselines.csv', index=False)
    membership = pd.read_csv(report/'representations/membership_by_prevalence.csv')
    geometry = pd.read_csv(report/'representations/raw_and_hub_geometry.csv')
    context_geometry = pd.read_csv(report/'representations/context_dependent_geometry.csv')
    condition_encoder = {c['condition']: next(e['condition'] for e in record['encoders'] if c['encoder_id'] in e['aliases']) for c in record['contexts']}
    seed_table = per_seed.copy(); seed_table['encoder'] = seed_table.condition.map(condition_encoder)
    for level, prefix in [('raw_features', 'input'), ('semantic_activations', 'semantic')]:
        part = geometry[geometry.level.eq(level) & geometry.scope.eq('matched277')]
        part = part[['condition', 'seed', 'human_rdm_spearman']].rename(columns={'condition': 'encoder', 'human_rdm_spearman': prefix+'_human_rdm_spearman'})
        seed_table = seed_table.merge(part, on=['encoder', 'seed'], how='left', validate='many_to_one')
    seed_table = seed_table.merge(context_geometry, on=['condition', 'seed'], how='left', validate='many_to_one')
    seed_table.to_csv(report/'unified_summary_per_seed.csv', index=False)
    # The authoritative uncertainty table uses exactly the original scorer/bootstrap schema.
    statistics.to_csv(report/'unified_summary_with_paired_item_seed_intervals.csv', index=False)
    associations = []
    for task, part in seed_table[seed_table.task.isin(['similarity', 'induction'])].groupby('task'):
        for metric in ['input_human_rdm_spearman', 'semantic_human_rdm_spearman']:
            common = part.groupby('condition')[[metric, 'pearson_r']].mean().dropna()
            associations.append(dict(task=task, representation_metric=metric, conditions=len(common),
                spearman=float(spearmanr(common[metric], common.pearson_r).statistic),
                caution='Descriptive dependent-condition association; shared encoders, feature inventories and training domains preclude an independent causal interpretation'))
    pd.DataFrame(associations).to_csv(report/'rdm_behavior_associations.csv', index=False)
    for metric, title in [('pearson_r', 'Continuous Human-Prediction Correlation'), ('paper_statistic', 'Original Paper Statistic (Task-Specific)'), ('directional_agreement', 'Directional Human Agreement')]:
        panel = metric_panel(per_seed, metric)
        fig, ax = plt.subplots(figsize=(18, max(8, len(panel)*.23)))
        im = ax.imshow(panel.to_numpy(), aspect='auto', vmin=-1 if metric == 'pearson_r' else 0, vmax=1, cmap='RdBu_r' if metric == 'pearson_r' else 'viridis')
        ax.set_yticks(range(len(panel)), panel.index, fontsize=6); ax.set_xticks(range(len(panel.columns)), [f'{a}: {b}' for a, b in panel.columns], rotation=90, fontsize=7)
        ax.set_title(title); fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(destination/(metric+'_all_datasets.png'), dpi=160); plt.close(fig)
    selected = statistics[statistics.metric.eq('pearson_r') & statistics.task.isin(['similarity', 'induction'])]
    for task, part in selected.groupby('task'):
        datasets = sorted(part.dataset.unique()); fig, axes = plt.subplots(1, len(datasets), figsize=(max(12, len(datasets)*3), max(8, part.condition.nunique()*.23)), squeeze=False, sharey=True)
        conditions = sorted(part.condition.unique())
        for ax, dataset in zip(axes[0], datasets):
            frame = part[part.dataset.eq(dataset)].set_index('condition').reindex(conditions)
            yy = np.arange(len(frame)); ax.hlines(yy, frame.ci_low, frame.ci_high, color='#929292', linewidth=.7); ax.scatter(frame['mean'], yy, s=8, color='#256f69')
            ax.set(title=str(dataset), xlim=(-1, 1)); ax.axvline(0, color='#bbbbbb', linewidth=.6)
        axes[0, 0].set_yticks(np.arange(len(conditions)), conditions, fontsize=6); fig.tight_layout(); fig.savefig(destination/(task+'_paired_uncertainty.png'), dpi=160); plt.close(fig)
    macro = per_seed[per_seed.task.isin(['similarity', 'induction'])].groupby(['condition', 'task']).pearson_r.mean().unstack('task')
    for names, filename in [(macro.index.str.contains('nova'), 'matched_expanded_nova'), (macro.index.str.contains('restricted|expanded|intersection'), 'restricted_expanded_contexts')]:
        ax = macro.loc[names].plot.barh(figsize=(12, max(7, sum(names)*.25)), xlabel='Descriptive Macro-Average Dataset Pearson')
        ax.figure.tight_layout(); ax.figure.savefig(destination/(filename+'.png'), dpi=160); plt.close(ax.figure)
    pivot = per_seed.assign(base=per_seed.condition.str.replace(r'_min[14]$', '', regex=True), cutoff=per_seed.condition.str.extract(r'_min([14])$')[0])
    pivot = pivot[pivot.task.isin(['similarity', 'induction'])].pivot_table(index=['base', 'task'], columns='cutoff', values='pearson_r')
    if {'1', '4'} <= set(pivot):
        fig, ax = plt.subplots(figsize=(7, 6)); ax.scatter(pivot['4'], pivot['1']); ax.plot([-1, 1], [-1, 1], color='gray')
        ax.set(xlabel='At Least Four Positive Objects', ylabel='All Nonempty Features', title='Context Eligibility: Human Prediction'); fig.tight_layout(); fig.savefig(destination/'context_eligibility_comparison.png', dpi=160); plt.close(fig)
    # Preserve all behavior metrics, rather than choosing a single favorable condition.
    text = '# Unified and Expanded ISC / ISC-CI\n\n'
    text += 'All registered primary models have completed fixed ISC40 and ISC-CI400 training.\n\n'
    text += '## Reuse and Original Replication\n\n'+json.dumps(record['counts'], indent=2)+'\n\n'
    text += 'Original released/reconstructed references are evaluated on the same common trials. Existing original ISC triplet/control reports remain in the prior NOVA/V6 comparison directories; source mappings and release limitations remain unchanged.\n\n'
    text += '## Unified, Matched, and Expanded Comparisons\n\n'
    text += 'The primary result table is `unified_summary_with_paired_item_seed_intervals.csv`; contrasts are in `statistics/paired_contrasts.csv`. Every dataset is retained separately. `unified_summary_per_seed.csv` joins input, semantic and context-dependent geometry with human predictions. Maximum coverage has separate statistics and cannot be read as paired performance.\n\n'
    descriptive = per_seed[per_seed.task.isin(['similarity', 'induction'])].groupby(['condition', 'task']).pearson_r.mean().unstack('task')
    text += 'Descriptive macro-average correlations across datasets and seeds (uncertainty remains in the dataset tables):\n\n```text\n'+descriptive.to_string(float_format=lambda x: f'{x:.3f}')+'\n```\n\n'
    text += 'See `controls/summary.csv` for original-task control recovery, and `representations/original_triplet_statistics.csv` for ISC triplets. Original size/category supervision and source labels remain fixed on verified overlap.\n\n'
    text += '## Data and Limitations\n\n'+json.dumps(quality_record, indent=2)+'\n\n'
    text += 'NOVA787 is the published row count; the paper reports786.331 globally empty feature columns are audited rather than trained. New auxiliary labels are category-aware automated extensions, not human ground truth. Uncertainty is retained, not a new training category. The verified-only auxiliary sensitivity masks supervision, not concepts.\n\n'
    text += 'The matched randomization preserves margins and K10 constraints but is one finite-chain realization; seed intervals do not quantify random-matrix variation. Expansion changes context exposure per feature under the frozen schedule. Feature-locked comparisons isolate vocabulary where feasible, not every sampler change.\n\n'
    text += 'Thematic and nonmonotonicity preference is not human directional agreement; continuous margins and constant-choice baselines are reported separately. Neither favorable geometry nor a general argument preference proves behavioral recovery. The1424 selected NOVA human triplets were unavailable in the published matrix repository; no responses were reconstructed.\n'
    (report/'CONSOLIDATED_RESULTS.md').write_text(text)
    io.freeze(report/'figure_manifest.json', {str(p): io.sha(p) for p in destination.glob('*.png')})


if __name__ == '__main__': run()
