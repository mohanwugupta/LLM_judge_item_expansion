"""Retrospectively select discovery candidates BEFORE looking at completed labels."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from audit_v4_compression import DATA, PROJECT, ROOT, split_objects
from iscci_validation.compression import cosine_geometry, geometry_metrics, object_bootstrap, sample_order
from iscci_validation.dataio import load_v3_matrix
from iscci_validation.provenance import sha256_file, write_json


def candidate_order(bank, seed, concise=False):
    """Only discovery metadata; no completed membership/retention argument exists."""
    pool = np.arange(len(bank))
    if concise:
        words = bank.canonical_feature_text.str.split().str.len().to_numpy()
        pool = pool[(words <= 8) & (bank.n_independent_responses.to_numpy() >= 2)]
    return pool[sample_order(len(pool), seed)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--plot-dependency-dir', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('Use a new output directory')
    args.output.mkdir(parents=True)
    protocol = dict(scope='Existing 293-object V4; retrospective, not a new collection',
                    policies=['random_discovery', 'concise_repeated_discovery'],
                    budgets=[1000, 2500, 5000], draws=3, splits=5, bootstrap=200,
                    selection='Sample discovery metadata before looking up completed retention/membership',
                    missing='Exclude known incomplete columns; report counts, never invent negatives',
                    no_human_targets_in_selection=True, no_paid_calls=True, no_training=True)
    write_json(args.output / 'protocol.json', protocol)
    paths = [DATA / 'human.csv', DATA / 'v4_ensemble_calibrated.csv',
             PROJECT / 'artifacts/v4/discovery/candidate_bank.csv',
             ROOT / 'artifacts/v4_matrices/matrix_manifest.json',
             ROOT / 'upstream/IntegratedSemanticsControlContextInference/data/leuven_dataset/leuven_categories.csv']
    hashes = {str(p.relative_to(PROJECT)): sha256_file(p) for p in paths}
    human = pd.read_csv(paths[0], index_col=0)
    matrix = load_v3_matrix(paths[1], human.index)
    x = matrix.to_numpy(dtype=np.float32)
    bank = pd.read_csv(paths[2], usecols=['candidate_id', 'canonical_feature_text', 'n_independent_responses'])
    if bank.candidate_id.duplicated().any():
        raise ValueError('Candidate identities must be unique')
    lookup = {name: i for i, name in enumerate(matrix.columns)}
    incomplete = set(json.loads(paths[3].read_text())['excluded_candidate_ids'])
    categories = pd.read_csv(paths[4]).set_index('Name').loc[human.index, 'Category 1'].to_numpy()
    hs, fs = cosine_geometry(human.values), cosine_geometry(x)
    rows, choices = [], []
    for policy in protocol['policies']:
        for draw in range(3):
            order = candidate_order(bank, 202612010 + draw, concise=policy.startswith('concise'))
            for budget in protocol['budgets']:
                ids = bank.candidate_id.iloc[order[:budget]].tolist()
                selected = np.array([lookup[i] for i in ids if i in lookup])
                missing = sum(i in incomplete for i in ids)
                choices.append(dict(policy=policy, draw=draw, candidate_budget=budget,
                                    retained_features=len(selected), incomplete_candidates=missing,
                                    candidate_ids=ids))
                for split in range(5):
                    _, test = split_objects(categories, 20261201 + split)
                    sim = cosine_geometry(x[np.ix_(test, selected)])
                    h, f = hs[np.ix_(test, test)], fs[np.ix_(test, test)]
                    rows.append(dict(policy=policy, draw=draw, split=split, candidate_budget=budget,
                                     retained_features=len(selected), incomplete_candidates=missing,
                                     **geometry_metrics(sim, h, f, categories[test]),
                                     **object_bootstrap(sim, h, f, repetitions=200, seed=20261201 + split)))
            print(json.dumps(dict(policy=policy, draw=draw, rows=len(rows))), flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(args.output / 'heldout_results.csv', index=False)
    metrics = ['human_rho', 'within_category_human_rho', 'v4_rho', 'finite_pair_fraction',
               'retained_features', 'incomplete_candidates', 'delta_human_rho']
    split = data.groupby(['policy', 'candidate_budget', 'split'])[metrics].mean().reset_index()
    summary = split.groupby(['policy', 'candidate_budget'])[metrics].agg(['mean', 'std']).reset_index()
    summary.columns = ['_'.join(c).rstrip('_') if isinstance(c, tuple) else c for c in summary.columns]
    summary.to_csv(args.output / 'summary.csv', index=False)
    write_json(args.output / 'selected_discovery_ids.json', choices)
    sys.path.insert(0, str(args.plot_dependency_dir))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from semantic_retraining.report_results import save_figure
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout='constrained')
    for policy, group in summary.groupby('policy'):
        for ax, metric in zip(axes, ['retained_features', 'human_rho', 'within_category_human_rho']):
            ax.plot(group.candidate_budget, group[metric + '_mean'], marker='o',
                    label=policy.replace('_', ' '))
    full = geometry_metrics(fs, hs, fs, categories)
    baseline = []
    for split in range(5):
        _, test = split_objects(categories, 20261201 + split)
        f, h = fs[np.ix_(test, test)], hs[np.ix_(test, test)]
        baseline.append(geometry_metrics(f, h, f, categories[test]))
    for ax, metric in zip(axes[1:], ['human_rho', 'within_category_human_rho']):
        ax.axhline(np.mean([r[metric] for r in baseline]), color='#333333',
                   linestyle='--', linewidth=1, label='Complete V4 reference')
    for ax, label in zip(axes, ['Retained features after completion', 'Held-out human geometry rho',
                               'Within-category human geometry rho']):
        ax.set(xlabel='Candidates selected BEFORE completion', ylabel=label)
        ax.grid(alpha=.18)
    axes[-1].legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.02, 1))
    save_figure(fig, 'precompletion_budget', args.output / 'figures')
    assert all(sha256_file(PROJECT / p) == h for p, h in hashes.items())
    write_json(args.output / 'manifest.json', dict(
        complete=True, protocol=protocol, candidate_pool=len(bank), source_hashes=hashes,
        preserved_inputs=True, full_census_reference=full,
        implementation_sha256=sha256_file(Path(__file__)),
        outputs={str(p.relative_to(args.output)): sha256_file(p)
                 for p in args.output.rglob('*') if p.is_file()}))


if __name__ == '__main__':
    main()
