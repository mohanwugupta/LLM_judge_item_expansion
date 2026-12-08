"""Figures from completed offline summaries; no new predictions or API calls."""
from pathlib import Path
import pandas as pd

from . import v6_followup as study


def run():
    directory = study.REPORT / 'experiment7_figures'
    if study.complete(directory): return
    source = study.REPORT / 'experiment7_collected'
    regions = pd.read_csv(source / 'positive_yield_by_region.csv')
    recall = pd.read_csv(source / 'proxy_relative_recall.csv').set_index('neighborhood')
    intervals = pd.read_csv(source / 'proxy_recall_intervals.csv').set_index('neighborhood')
    bounds = pd.read_csv(study.REPORT / 'experiment7_missingness_sensitivity/unknown_outcome_recall_bounds.csv').set_index('neighborhood')
    order = pd.read_csv(source / 'batch_order_summary.csv')
    from .v6_training_evaluation import _matplotlib
    plt = _matplotlib(); fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout='constrained')
    table = regions.pivot(index='region', columns='same_source_category', values='weighted_binary_yield')
    table = table.reindex(['source', 'k10', 'k20_minus_k10', 'outside_k20']).rename(columns={False: 'Cross-category', True: 'Same category'})
    table.plot.bar(ax=axes[0], color=['#387d78', '#a34149'], rot=20)
    axes[0].set(title='Positive yield among explicit binary labels', ylabel='Survey-weighted fraction', ylim=(0, 1))
    for index, k in enumerate(['k10', 'k20']):
        point = recall.loc[k, 'weighted_feature_first_positive_recall']
        low, high = intervals.loc[k, ['ci_low', 'ci_high']]
        axes[1].vlines(index, bounds.loc[k, 'all_unknown_outcomes_lower'], bounds.loc[k, 'all_unknown_outcomes_upper'], color='#c5c5c5', linewidth=10)
        axes[1].errorbar(index, point, yerr=[[max(0, point-low)], [max(0, high-point)]], fmt='o', capsize=5, color='#222222')
    axes[1].set(xticks=[0, 1], xticklabels=['K10 + sources', 'K20 + sources'], ylim=(0, 1),
        title='Retained feature-first proxy positives', ylabel='Conditional recall')
    axes[1].text(.03, .96, 'Black: conditional95% feature-bootstrap CI\nGray: unresolved-outcome bounds (not CI)',
        transform=axes[1].transAxes, va='top', fontsize=8)
    axes[2].barh(order['check'].str.replace('check_', '', regex=False), order['mean'], color='#586b91')
    axes[2].set(title='Batch/order checks vs main responses', xlabel='Exact three-status agreement', xlim=(0, 1))
    fig.suptitle('Partial feature-first pilot:34,700/35,000 main cells labeled; uncertain and missing remain explicit', fontsize=13)
    for ext in ['png', 'pdf']: fig.savefig(directory / f'feature_first_pilot.{ext}', dpi=200)
    plt.close(fig)
    (directory / 'README.md').write_text('No paid calls or new model predictions. Labels are Luna proxies,not independent human truth. '
        'Recall is conditional on observed positive labels; unresolved-outcome sensitivity and sampling intervals are different quantities. '
        'K10 overlap prompt-direction agreement is reported separately in experiment7_collected.\n')
    study.save_manifest(directory, [source / 'manifest.json', study.REPORT / 'experiment7_missingness_sensitivity/manifest.json', Path(__file__)])


if __name__ == '__main__':
    run()
