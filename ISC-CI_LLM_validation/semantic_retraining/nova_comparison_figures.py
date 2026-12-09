"""Scientific figures and cautious synthesis for completed NOVA comparisons."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr, pearsonr

from . import nova_comparisons as study


def behavioral_overview(metrics):
    per_seed = metrics.groupby(['condition', 'seed', 'task']).paper_statistic.mean().reset_index()
    summary = per_seed.groupby(['condition', 'task']).paper_statistic.agg(['mean', 'std'])
    summary.columns = ['mean', 'seed_sd']
    wide = summary.unstack('task')
    wide.columns = [f'{task}_{measure}' for measure, task in wide.columns]
    return wide.reset_index()


def directional_baselines(predictions):
    rows = []
    for task, part in predictions.groupby('task'):
        if task not in ['thematic', 'nonmonotonicity', 'asymmetry', 'context']: continue
        items = part.drop_duplicates('item_id'); threshold = 0 if task == 'context' else .5
        positive = items.human.gt(threshold)
        rows.append(dict(task=task, items=len(items), always_positive_directional_agreement=float(positive.mean()),
            always_negative_directional_agreement=float((~positive).mean()),
            human_mean_argument2_rate=float(items.human.mean()) if task != 'context' else np.nan,
            human_mean_context_effect=float(items.human.mean()) if task == 'context' else np.nan,
            tied_human_items=int(items.human.eq(threshold).sum())))
    return pd.DataFrame(rows)


def label(condition):
    names = dict(released='Released ISC-CI', original_reconstructed='Original reconstruction',
        historical_human='Human', v5_nli='V5-NLI', v6_k10='V6-K10', v6_k10_random='Random-K10', nova='NOVA')
    if '_min' in condition:
        source, cutoff = condition.rsplit('_min', 1)
        return names.get(source, source)+f' (objects >= {cutoff})'
    return names.get(condition, condition)


def color(condition):
    if condition.startswith('nova'): return '#c73858'
    if condition.startswith('historical_human'): return '#202329'
    if condition.startswith('v5'): return '#2f7bb5'
    if condition.startswith('v6_k10_random'): return '#a48022'
    if condition.startswith('v6'): return '#21957b'
    return '#777e88'


def paired_directional(predictions):
    from .encoder_report import mean_interval
    rows = []
    for left, right in study.primary_pairs():
        for task in ['thematic', 'nonmonotonicity', 'asymmetry', 'context']:
            subset = predictions[predictions.task.eq(task)]
            a = subset[subset.condition.eq(left)].pivot(index='seed', columns='item_id', values='prediction')
            b = subset[subset.condition.eq(right)].pivot(index='seed', columns='item_id', values='prediction').reindex(index=a.index, columns=a.columns)
            human = subset.drop_duplicates('item_id').set_index('item_id').human.reindex(a.columns)
            threshold = 0 if task == 'context' else .5
            values = (a.gt(0).eq(human.gt(threshold), axis='columns').astype(int)-b.gt(0).eq(human.gt(threshold), axis='columns').astype(int)).to_numpy(float)
            if a.isna().any().any() or b.isna().any().any(): raise ValueError('Unaligned paired directional trials')
            interval = mean_interval(values, study.REPETITIONS, study.SEED)
            rows.append(dict(condition_a=left, condition_b=right, task=task,
                metric='directional_agreement_all_items', **interval))
    return pd.DataFrame(rows)


def run():
    study.prepare()
    from .v6_training_evaluation import _matplotlib
    for stage in ['behavior', 'statistics', 'representations', 'stage1']:
        if not study.study.followup.complete(study.REPORT/stage): raise ValueError('Complete comparison stage required: '+stage)
    directory = study.REPORT/'figures'
    if study.study.followup.complete(directory): return
    plt = _matplotlib(); plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    sources = [Path(__file__)]
    def read(relative):
        path = study.REPORT/relative; sources.append(path); return pd.read_csv(path, low_memory=False)
    predictions = read('behavior/all_behavior_items.csv.gz'); per_seed = read('behavior/per_seed_metrics.csv')
    summary = read('statistics/summary.csv'); contrasts = read('statistics/paired_contrasts.csv')
    membership = read('representations/nova_membership_by_prevalence.csv')
    semantic = read('representations/all_semantic_geometry_and_learning.csv')
    geometry = read('representations/context_and_dependent_agreement.csv')
    direct = read('representations/direct_similarity_statistics.csv')
    triplets = read('stage1/triplet_summary.csv'); curves = read('stage1/semantic_learning_curves.csv')
    baseline = directional_baselines(predictions); baseline.to_csv(directory/'human_directional_baselines.csv', index=False)
    directional = paired_directional(predictions); directional.to_csv(directory/'paired_directional_agreement.csv', index=False)
    overview = behavioral_overview(per_seed); overview.to_csv(directory/'behavior_overview.csv', index=False)
    order = study.primary_conditions(); n = len(order); positions = np.arange(n)
    titles = dict(similarity='Similarity: mean domain Pearson r', induction='Induction: mean dataset Pearson r',
        asymmetry='Asymmetry: selected-item agreement', context='Context: original positive-effect statistic',
        thematic='Thematic: argument-2 preference', nonmonotonicity='Nonmonotonicity: argument-2 preference')
    def save(figure, name):
        for extension in ['png', 'pdf']: figure.savefig(directory/f'{name}.{extension}', dpi=180, bbox_inches='tight')
        plt.close(figure)
    def points(ax, values, intervals=None):
        for y, condition in enumerate(order):
            part = values[values.condition.eq(condition)]
            if part.empty: continue
            mean = float(part.value.mean())
            if intervals is not None:
                row = intervals[intervals.condition.eq(condition)]
                if len(row) == 1:
                    ax.plot([row.ci_low.iloc[0], row.ci_high.iloc[0]], [y, y], color=color(condition), lw=1.5)
            else:
                ax.scatter(part.value, np.full(len(part), y), s=12, color=color(condition), alpha=.35)
            ax.scatter([mean], [y], s=38, facecolor='white' if condition.endswith('min1') else color(condition),
                edgecolor=color(condition), linewidth=1.3, zorder=3)
        ax.set_yticks(positions, [label(c) for c in order], fontsize=8); ax.set_ylim(n-.5, -.5); ax.grid(axis='x', alpha=.18)
    figure, axes = plt.subplots(2, 3, figsize=(20, 11), layout='constrained')
    for ax, task in zip(axes.flat, titles):
        values = per_seed[per_seed.task.eq(task)].groupby(['condition', 'seed']).paper_statistic.mean().reset_index(name='value')
        interval = None if task in ['similarity', 'induction'] else summary[summary.task.eq(task)&summary.metric.eq('paper_statistic')]
        points(ax, values, interval); ax.set(title=titles[task], xlabel='r' if task in ['similarity', 'induction'] else 'Fraction')
        if task in ['similarity', 'induction']: ax.set_xlim(-.1, 1)
        else: ax.set_xlim(-.03, 1.03)
    figure.suptitle('NOVA and existing models on identical human items\nCorrelation panels: descriptive seed/domain means; other panels: 95% crossed item/seed intervals. Training domains differ.', fontsize=13)
    save(figure, '01_behavior_overview')
    for task, columns in [('similarity', 3), ('induction', 3)]:
        datasets = sorted(summary.loc[summary.task.eq(task), 'dataset'].unique()); rows = int(np.ceil(len(datasets)/columns))
        figure, axes = plt.subplots(rows, columns, figsize=(20, 4.6*rows), squeeze=False, layout='constrained')
        for ax, dataset in zip(axes.flat, datasets):
            values = per_seed[per_seed.task.eq(task)&per_seed.dataset.eq(dataset)].rename(columns={'paper_statistic': 'value'})
            intervals = summary[summary.task.eq(task)&summary.dataset.eq(dataset)&summary.metric.eq('paper_statistic')]
            points(ax, values, intervals); ax.set(title=dataset, xlabel='Pearson r', xlim=(-.6, 1.02))
        for ax in list(axes.flat)[len(datasets):]: ax.set_visible(False)
        figure.suptitle(f'{task.title()}: original dataset statistics with 95% crossed item/seed intervals', fontsize=13)
        save(figure, f'02_{task}_datasets')
    figure, axes = plt.subplots(1, 4, figsize=(24, 6), layout='constrained')
    for ax, task in zip(axes, ['thematic', 'nonmonotonicity', 'asymmetry', 'context']):
        intervals = summary[summary.task.eq(task)&summary.metric.eq('directional_agreement')]
        values = per_seed[per_seed.task.eq(task)].rename(columns={'directional_agreement': 'value'})
        points(ax, values, intervals)
        base = baseline[baseline.task.eq(task)].iloc[0]
        ax.axvline(base.always_positive_directional_agreement, color='#777777', ls='--', lw=1)
        ax.set(title=task.title(), xlabel='Agreement with human item direction', xlim=(-.03, 1.03))
    figure.suptitle('Human directional agreement is not the paper preference statistic\nDashed line: constant positive-direction response. Strong class imbalance can make high agreement misleading.', fontsize=13)
    save(figure, '03_human_directional_agreement')
    figure, axes = plt.subplots(1, 4, figsize=(17, 4), layout='constrained')
    for ax, condition in zip(axes, ['released', 'historical_human_min4', 'v6_k10_min4', 'nova_min4']):
        part = predictions[predictions.condition.eq(condition)&predictions.task.eq('thematic')]
        means = part.groupby('item_id')[['human', 'prediction']].mean()
        ax.scatter(means.human, means.prediction, s=20, color=color(condition)); ax.axhline(0, color='gray', lw=.7)
        r = per_seed[per_seed.condition.eq(condition)&per_seed.task.eq('thematic')].pearson_r.mean()
        ax.set(title=f'{label(condition)}\nMean per-seed r = {r:.3f}', xlabel='Human fraction choosing argument 2', ylabel='Mean model argument-score difference')
    figure.suptitle('Thematic item-level predictions: means of scalar scores across four seeds, not hidden-unit averages')
    save(figure, '04_thematic_continuous_predictions')
    figure, axes = plt.subplots(1, 3, figsize=(17, 5), layout='constrained')
    for ax, task in zip(axes, ['similarity', 'induction', 'thematic']):
        pivot = per_seed[per_seed.task.eq(task)&per_seed.condition.isin(order)].groupby(['condition', 'seed']).pearson_r.mean().unstack('condition')
        for left, right, name in [('nova_min4', 'historical_human_min4', 'NOVA - Human'), ('nova_min4', 'v6_k10_min4', 'NOVA - V6')]:
            y = 0 if 'Human' in name else 1; values = pivot[left]-pivot[right]
            ax.scatter(values, np.full(len(values), y), color='#c73858', s=22)
            ax.scatter(values.mean(), y, marker='D', color='#222222', s=35)
        ax.axvline(0, color='gray', lw=.8); ax.set_yticks([0, 1], ['NOVA - Human', 'NOVA - V6'])
        ax.set(title=task.title(), xlabel='Per-seed difference in mean Pearson r', ylim=(1.5, -.5)); ax.grid(axis='x', alpha=.2)
    figure.suptitle('Continuous human prediction: descriptive seed differences; dataset-level paired intervals are in the tables')
    save(figure, '05_continuous_prediction_differences')
    figure, axes = plt.subplots(1, 4, figsize=(19, 4.5), layout='constrained')
    for ax, metric in zip(axes, ['true_bce', 'semantic_positive_precision', 'semantic_positive_recall', 'auxiliary_positive_recall']):
        for condition, part in curves.groupby('condition'):
            average = part.groupby('epoch')[metric].agg(['mean', 'std'])
            c = color('historical_human_min4' if condition == 'human' else condition)
            ax.plot(average.index, average['mean'], label=condition, color=c)
            ax.fill_between(average.index, average['mean']-average['std'], average['mean']+average['std'], color=c, alpha=.12)
        ax.set(xlabel='ISC epoch', title=metric.replace('_', ' ')); ax.set_yscale('log') if metric == 'true_bce' else None
    axes[-1].legend(fontsize=8); figure.suptitle('ISC learning: bands are seed SD; different output heads make absolute BCE magnitudes noncomparable')
    save(figure, '06_semantic_learning')
    nova_learning = semantic[semantic.condition.eq('nova_stage1')]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4), layout='constrained')
    for ax, metric in zip(axes, ['human_rdm_spearman', 'within_cosine', 'between_cosine']):
        for seed, part in nova_learning.groupby('seed'): ax.plot(part.epoch, part[metric], marker='o', label=f'Seed {seed}')
        ax.set(xlabel='ISC epoch', title=metric.replace('_', ' '))
    axes[-1].legend(); figure.suptitle('NOVA semantic structure across saved checkpoints (same277 objects; no unit-coordinate alignment)')
    save(figure, '07_semantic_structure_learning')
    figure, axes = plt.subplots(1, 2, figsize=(14, 5), layout='constrained')
    for ax, metric in zip(axes, ['precision', 'recall']):
        selected = membership[membership.location.eq('query')&membership.requested.eq(2)]
        groups = ['singleton', '2-3', '4-7', '8+', 'shared>=2']
        for offset, condition in [(-.08, 'nova_min4'), (.08, 'nova_min1')]:
            means = selected[selected.condition.eq(condition)].groupby('stratum')[metric].agg(['mean', 'std']).reindex(groups)
            x = np.arange(len(groups))+offset
            ax.errorbar(x, means['mean'], yerr=means['std'], marker='o', capsize=3, label=label(condition))
        ax.set_xticks(np.arange(len(groups)), groups); ax.set(title=f'Query {metric}', ylim=(-.02, 1.02), xlabel='Feature prevalence within228 objects'); ax.legend(fontsize=8)
    figure.suptitle('NOVA membership diagnostic: held-out queries exclude support; singleton recall is undefined, not zero. Bands: seed SD.')
    save(figure, '08_membership_by_prevalence')
    figure, axes = plt.subplots(1, 3, figsize=(17, 5), layout='constrained')
    for ax, metric in zip(axes, ['context_rdm_spearman', 'context_dependent_rdm_spearman_median', 'membership_logit_spearman']):
        for y, condition in enumerate(order):
            reference = 'historical_human_min1' if condition.endswith('min1') else 'historical_human_min4'
            part = geometry[geometry.condition.eq(condition)&geometry.reference.eq(reference)]
            if condition == reference: values = np.ones(4)
            else: values = part[metric].to_numpy()
            ax.scatter(values, np.full(len(values), y), color=color(condition), s=18, alpha=.65)
        ax.set_yticks(positions, [label(c) for c in order], fontsize=7); ax.set_ylim(n-.5, -.5)
        ax.set(title=metric.replace('_', ' '), xlabel='Agreement with Human at same cutoff', xlim=(-.1, 1.03)); ax.grid(axis='x', alpha=.18)
    figure.suptitle('Identical named context/query probes, model-specific padding. RDMs and scalar predictions only.')
    save(figure, '09_representational_agreement')
    figure, ax = plt.subplots(figsize=(12, 5), layout='constrained')
    chosen = ['hub:released_original_isc', 'hub:human_stage1_350_original_tasks_fulltargets', 'hub:v5_nli', 'hub:v6_k10', 'hub:v6_k10_random', 'hub:nova']
    for i, condition in enumerate(chosen):
        part = triplets[triplets.condition.eq(condition)]
        ax.scatter(np.full(len(part), i), part.agreement, label=condition.removeprefix('hub:'), s=30)
    ax.set_xticks(range(len(chosen)), ['Released ISC', 'Human', 'V5', 'V6', 'Random-K10', 'NOVA'])
    ax.set(ylabel='Human-majority triplet agreement', title='Original ISC triplets: all documented mapping variants, identical retained items per variant')
    save(figure, '10_original_isc_triplets')
    # Consolidated primary table: separate matrix geometry, semantic geometry and ISC-CI geometry.
    inputs, _ = study.study.locations(); projection = pd.read_csv(inputs/'projection.csv'); objects = pd.read_csv(inputs/'objects.csv')
    human = pd.read_csv(inputs/'stage1_matrices/human.csv', index_col=0).to_numpy(float)[projection.matched_index.to_numpy(int)]
    raw_geometry = {}; association = []
    for source in ['human', 'v5', 'v6', 'v6_random', 'nova']:
        x = pd.read_csv(inputs/'stage1_matrices'/f'{source}.csv', index_col=0).to_numpy(float)[projection.matched_index.to_numpy(int)]
        raw_geometry[source] = study.representation_metrics(x, objects.category.to_numpy()[projection.matched_index.to_numpy(int)], human)['human_rdm_spearman']
    rows = []
    source_alias = dict(historical_human='human', v5_nli='v5', v6_k10='v6', v6_k10_random='v6_random', nova='nova')
    semantic_stage2 = semantic[semantic.condition.ne('nova_stage1')]
    for condition in order:
        source = source_alias.get(condition.rsplit('_min', 1)[0]); row = dict(condition=condition, label=label(condition),
            input_human_rdm_228=raw_geometry.get(source, np.nan), semantic_human_rdm_228=semantic_stage2[semantic_stage2.condition.eq(condition)].human_rdm_spearman.mean())
        reference = 'historical_human_min1' if condition.endswith('min1') else 'historical_human_min4'
        part = geometry[geometry.condition.eq(condition)&geometry.reference.eq(reference)]
        row['iscci_context_agreement_with_human_mean'] = 1 if condition == reference else part.context_rdm_spearman.mean()
        row['iscci_dependent_agreement_with_human_mean'] = 1 if condition == reference else part.context_dependent_rdm_spearman_median.mean()
        row['semantic_seed_sd'] = semantic_stage2[semantic_stage2.condition.eq(condition)].human_rdm_spearman.std()
        for _, item in summary[summary.condition.eq(condition)&summary.metric.eq('paper_statistic')].iterrows():
            prefix = f'{item.task}::{item.dataset}'
            row[prefix+'::mean'] = item['mean']; row[prefix+'::ci_low'] = item.ci_low; row[prefix+'::ci_high'] = item.ci_high
        rows.append(row)
    consolidated = pd.DataFrame(rows); consolidated.to_csv(directory/'summary_table.csv', index=False)
    # Small-n descriptive geometry/behavior associations, with human leverage sensitivity.
    for minimum in [4, 1]:
        for task in ['similarity', 'induction', 'thematic', 'nonmonotonicity']:
            for include_human in [True, False]:
                chosen_sources = ['human', 'v5', 'v6', 'v6_random', 'nova'] if include_human else ['v5', 'v6', 'v6_random', 'nova']
                x = []; y = []
                for source in chosen_sources:
                    condition = next(k for k, v in source_alias.items() if v == source)+f'_min{minimum}'
                    metric = 'directional_agreement' if task in ['thematic', 'nonmonotonicity'] else 'pearson_r'
                    x.append(raw_geometry[source]); y.append(per_seed[per_seed.condition.eq(condition)&per_seed.task.eq(task)][metric].mean())
                association.append(dict(minimum=minimum, task=task, include_human_self_reference=include_human, sources=len(x),
                    pearson_r=float(pearsonr(x, y).statistic), spearman_r=float(spearmanr(x, y).statistic),
                    interpretation='Descriptive4/5-source association, not causal or independent replication; training domains differ'))
    pd.DataFrame(association).to_csv(directory/'geometry_behavior_association.csv', index=False)
    # Existing human seed variability provides a descriptive representational ceiling.
    from iscci_validation.evaluation import compare_evaluations
    ceiling = []
    for condition in order:
        for a, b in combinations(range(4), 2):
            left = dict(np.load(study.OUTPUT/'representations'/f'{condition}_seed{a}.npz'))
            right = dict(np.load(study.OUTPUT/'representations'/f'{condition}_seed{b}.npz'))
            ceiling.append(dict(condition=condition, seed_a=a, seed_b=b, **compare_evaluations(left, right)))
    pd.DataFrame(ceiling).to_csv(directory/'within_condition_seed_agreement.csv', index=False)
    selected = overview[overview.condition.isin(['released', 'original_reconstructed', 'historical_human_min4', 'v5_nli_min4', 'v6_k10_min4', 'v6_k10_random_min4', 'nova_min4', 'nova_min1'])]
    report = ['# NOVA Versus Existing ISC and ISC-CI Models', '',
        '## Scope and Methods', '',
        'Evaluated all8 completed NOVA ISC-CI checkpoints on the previously frozen human-item subset; '
        'reused34 historical condition/variant predictions, producing36 conditions with four seeds each. '
        'The12 primary conditions receive same-named support/query representational comparisons. '
        'No retraining, paid calls, feature changes, threshold selection or hidden-unit alignment. '
        'NOVA trained on277 ISC/228 ISC-CI objects; historical models trained on350/293. '
        'This is a common-evaluation-domain comparison, NOT a matched-training-domain causal test.', '',
        'All original six human task families are scored by the existing code, with original paper measures '
        'separate from Pearson/Spearman correlations, CV rating errors and directional agreement. '
        'All8 NOVA original-scorer checks passed. Item predictions are saved before aggregation. '
        'Rating-scale mappings use five-fold CV. Intervals use2000 crossed cluster-item/seed bootstrap draws; '
        'CV predictions stay fixed inside resampling.13 paired primary contrasts are reported. '
        'No equivalence is inferred from overlapping intervals. Comparisons are exploratory and not '
        'multiplicity-adjusted. Original ISC triplets are additionally restricted per all documented '
        'mapping variants; no favorable variant is selected.', '',
        '## Descriptive Overview', '',
        'Similarity/induction are unweighted means across original domains/datasets within each seed, '
        'then means across four seeds. Other columns are original paper preference/selection measures, '
        'NOT all accuracies. Seed SD is descriptive; individual-dataset item/seed intervals are in the statistics tables.', '',
        selected.round(4).to_markdown(index=False), '',
        '## Interpretation', '',
        'The point estimates are mixed, not a uniform NOVA improvement. Filtered NOVA has lower similarity '
        'and induction prediction than the reused human baseline and V6. It strongly restores the '
        'thematic argument-2 preference relative to V6, but that must not be confused with recovering '
        'item-level human judgment structure. NOVA thematic continuous-score correlations are negative '
        'at the point estimate, whereas the released model has a positive correlation. '
        'Nonmonotonicity argument-2 preference remains below the released model. '
        'These findings do not identify a unique mechanism or remove the training-domain confound.', '',
        'Thematic/nonmonotonicity human majorities are strongly imbalanced on the retained subset. '
        'Constant argument-2 response agrees with97.6%/96.2% of those item majorities. '
        'This is a diagnostic baseline, not a proposed model or tuned threshold. '
        'High directional accuracy alone is weak evidence of item-level semantic recovery. '
        'The continuous-prediction figure, correlations and CV errors should be read alongside preference measures.', '',
        baseline.round(4).to_markdown(index=False), '',
        'Raw-feature, semantic-activation and fully trained ISC-CI predictions are kept in separate files. '
        'The consolidated table uses common228-object raw/semantic RDMs and common named context probes '
        'for ISC-CI. Standalone ISC learning analyses also report277-object geometry. '
        'No individual hidden coordinates are aligned or averaged across networks. '
        'Geometry-behavior correlations across4/5 sources are descriptive and too small/confounded '
        'to establish a reliable surrogate benchmark. Human reliability and within-condition model-seed '
        'agreement are reported separately; neither is treated as a guaranteed noise ceiling.', '',
        '## Coverage and Limitations', '',
        'Retained nonmonotonicity52/80, thematic41/58, asymmetry34/50, context14/41. '
        'The context paper statistic uses only13 retained positive-human-effect items. '
        'Similarity tools/weapons lose70.1%/73.7% of original items; retained effects may not '
        'generalize to the full tasks. Full retained/excluded human distributions and exclusions '
        'remain in the frozen preparation report. NOVA3466 uncertain task labels remain automated '
        'and uncertain. The inherited random control is restricted from a350-object margin-matched '
        'null and is not an exact277-object column-margin match.', '',
        'No original ISC control-learning retraining/Experiment2 or3 was launched in this comparison. '
        'The original ISC triplet evaluation and existing control-learning results remain distinct. '
        'No V7 collection, ablation training or exposure extension was launched.', '',
        '## Files', '',
        '- `figures/01_behavior_overview.png`: primary task overview.',
        '- `figures/02_similarity_datasets.png`, `02_induction_datasets.png`: dataset-specific95% intervals.',
        '- `figures/03_human_directional_agreement.png`: human agreement and constant-response baselines.',
        '- `figures/04_thematic_continuous_predictions.png`: thematic item-level structure.',
        '- `figures/05_continuous_prediction_differences.png`: per-seed descriptive correlation differences.',
        '- `figures/06_semantic_learning.png`, `07_semantic_structure_learning.png`: learned semantic trajectories.',
        '- `figures/08_membership_by_prevalence.png`, `09_representational_agreement.png`: shared-feature and representation diagnostics.',
        '- `figures/10_original_isc_triplets.png`: all original mapping-variant results.',
        '- `figures/summary_table.csv`: raw/semantic/ISC-CI agreement plus every primary behavioral dataset and intervals.',
        '- `behavior/all_behavior_items.csv.gz`: all144 condition-seed item predictions; raw model/trial traces in artifacts.',
        '- `statistics/summary.csv`, `paired_contrasts.csv`: all36-condition intervals and13 paired comparisons.',
        '- `figures/paired_directional_agreement.csv`: additional paired item/seed intervals for directional accuracy.',
        '- `representations/direct_similarity_items.csv.gz`: raw/semantic baselines, distinct from trained ISC-CI predictions.',
        '- `behavior/human_reliability.csv`: available participant reliability, not manufactured ceilings.', '',
        '## Reproduction', '',
        '```sh',
        '.venv/bin/python ISC-CI_LLM_validation/run_nova_comparisons.py --stage behavior',
        '.venv/bin/python ISC-CI_LLM_validation/run_nova_comparisons.py --stage statistics --workers 4',
        '.venv/bin/python ISC-CI_LLM_validation/run_nova_comparisons.py --stage geometry',
        'env PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python -m semantic_retraining.nova_stage1_comparisons',
        '.venv/bin/python ISC-CI_LLM_validation/run_nova_comparisons.py --stage figures',
        '```', '']
    (study.REPORT/'RESULTS.md').write_text('\n'.join(report))
    study.study.followup.save_manifest(directory, sources)
    study.study.followup.save_manifest(study.REPORT, [study.OUTPUT/'protocol.json', Path(study.__file__), Path(__file__)])
    print('Completed NOVA comparisons and figures:', study.REPORT, flush=True)
