"""Readable shortlist plot from already-completed compression results."""
import argparse
from pathlib import Path
import sys

import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--plot-dependency-dir', type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.plot_dependency_dir))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from semantic_retraining.report_results import save_figure

    directory = args.report / 'interpretation_figures'
    if directory.exists():
        raise ValueError('Refusing to overwrite an existing interpretation figure')
    table = pd.read_csv(args.report / 'summary.csv')
    methods = dict(random=('Random retained features', '#53616a'),
                   concise_sample=('Concise, repeated features', '#ba527c'),
                   moderate_sample=('Moderate-prevalence features', '#617d27'))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout='constrained')
    for name, (label, color) in methods.items():
        group = table[table.method == name].sort_values('budget')
        for ax, metric in zip(axes, ['human_rho', 'within_category_human_rho', 'density']):
            x = group.budget.to_numpy()
            mean = group[metric + '_mean'].to_numpy()
            sd = group[metric + '_std'].fillna(0).to_numpy()
            ax.plot(x, mean, marker='o', color=color, label=label)
            ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=.1)
    reference = table[table.method == 'complete_v4'].iloc[0]
    for ax, metric in zip(axes[:2], ['human_rho', 'within_category_human_rho']):
        ax.axhline(reference[metric + '_mean'], linestyle='--', color='#333333',
                   label='Complete V4 (80,699 features)')
    import json
    audit = json.loads((args.report / 'inventory_audit.json').read_text())
    axes[2].axhline(audit['complete_density'], linestyle='--', color='#333333',
                    label='Complete V4 (80,699 features)')
    for ax, title, ylabel in zip(axes,
            ['Global geometry', 'Within-category geometry', 'Matrix density'],
            ['Held-out human-norm Spearman rho', 'Held-out human-norm Spearman rho', 'Positive-cell fraction']):
        ax.set(xscale='log', xlabel='Retained features', title=title, ylabel=ylabel)
        ax.set_xticks([175, 500, 1000, 2500, 5000], ['175', '500', '1,000', '2,500', '5,000'])
        ax.tick_params(axis='x', labelrotation=35)
        ax.grid(alpha=.18)
    axes[2].legend(loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=8)
    fig.suptitle('Compact V4 candidates: mean across five object splits; shading is split SD', fontsize=11)
    save_figure(fig, 'compact_shortlist', directory)


if __name__ == '__main__':
    main()
