"""Freeze outcome-blind V3-B selections, then evaluate their raw geometry."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

from leuven_expansion import luna_automated_training as training
from semantic_retraining.feature_heuristics import RULES, eligible_features, sample_features
from semantic_retraining.luna_stage1_figures import original_trials
from isc_cleanroom_independent_scoring import score_trials
from iscci_validation.behavior import safe_correlation
from iscci_validation.provenance import sha256_file, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plot-dependency-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Use a new output directory')
    args.output.mkdir(parents=True)
    root = Path(__file__).resolve().parent
    project = root.parent
    run = project / 'artifacts/isc_stage1_luna_automated_20261123_v2'
    source = root / 'upstream/IntegratedSemanticsControl'
    previous = root / 'reports/isc_v3b_compact_pilot_20261201_v1'
    matrix_path = run / 'finalized/generate/v3_B_source_only.csv'
    labels_path = run / 'finalized/classify/task_labels.csv'
    trial_path = source / 'data/leuven_triplets_meanagree.csv'
    sources = [matrix_path, labels_path, trial_path, previous/'mapping_variants.json',
               run/'semantic_matrices_manifest.json', Path(__file__),
               root/'semantic_retraining/feature_heuristics.py']
    sources += [source/n for n in json.loads((project/'configs/stage1_luna_automated.json').read_text())['original_isc_sha256']]
    hashes = {str(p.relative_to(project)):sha256_file(p) for p in sources}
    matrix = pd.read_csv(matrix_path, index_col='object_id')
    labels = pd.read_csv(labels_path).set_index('feature_id').loc[matrix.columns]
    original_protocol = json.loads((previous / 'protocol.json').read_text())
    handoff = json.loads((run / 'semantic_matrices_manifest.json').read_text())
    for path in [matrix_path, labels_path]:
        assert sha256_file(path) == handoff['files'][str(path.relative_to(run))]
    pools = {False: eligible_features(matrix, labels),
             True: eligible_features(matrix, labels, concise=True)}
    protocol = dict(date='2026-12-01', objects=350, source='Luna V3-B source-only',
        budgets=[199,500,1000,2000], draws=5, selection_seed_start=20261201,
        max_words=8, object_quota=3, task_quota=1, rules=list(RULES),
        coverage_algorithm='Greedy unmet-object-quota gain plus one for an unrepresented task; seeded ties',
        soft_weights='1 + log(1 + distinct source objects); applies only to residual sampling',
        deduplication='Case/whitespace normalized identical text AND same task AND identical source membership only',
        training_budget=1000, training_draw=0, training_seed=0,
        training_rule='All four rules; not the best human-performing sample',
        evaluation='Exploratory external evaluation; no human outcomes in selection',
        no_paid_calls=True, no_isc_ci=True, original_pilot_protocol=original_protocol)
    selections = {}
    audit_rows = []
    for budget in protocol['budgets']:
        for draw in range(protocol['draws']):
            for rule in RULES:
                name = f'{rule}_n{budget}_draw{draw}'
                fields, audit = sample_features(matrix, labels, budget, 20261201+draw,
                    rule, eligible=pools[rule != 'uniform'])
                selections[name] = fields
                audit_rows.append(dict(condition=name, rule=rule, budget=budget, draw=draw, **audit))
    # Freeze every selection before loading human features or judgments.
    write_json(args.output / 'protocol.json', protocol)
    write_json(args.output / 'selected_feature_ids.json', selections)
    train_selected = {rule: selections[f'{rule}_n1000_draw0'] for rule in RULES}
    write_json(args.output / 'training_selections.json', dict(
        source_sha256=sha256_file(matrix_path), protocol=protocol, selections=train_selected))
    pd.DataFrame(audit_rows).to_csv(args.output / 'coverage.csv', index=False)
    trials = original_trials(trial_path).to_dict('records')
    variants = json.loads((previous / 'mapping_variants.json').read_text())
    human = training.corrected_human_dataset().values[:, :2541]
    assert matrix.shape[0] == len(human) == 350
    human_rdm = pdist(human, 'cosine')
    full_rdm = pdist(matrix.values, 'cosine')
    summaries, predictions = [], []
    for name, fields in {'full_v3_B':list(matrix.columns), **selections}.items():
        values = matrix.loc[:,fields].values.astype(float)
        rdm = full_rdm if name == 'full_v3_B' else pdist(values, 'cosine')
        valid_pairs = np.isfinite(rdm) & np.isfinite(human_rdm)
        sim = 1 - squareform(rdm)
        rows = score_trials(sim, trials, variants, name, 0)
        for row in rows:
            row['defined'] = bool(np.isfinite(row['margin']))
            if not row['defined']:
                row.update(prediction='', correct=np.nan)
        predictions.extend(rows)
        rho = float(spearmanr(rdm[valid_pairs],human_rdm[valid_pairs]).statistic)
        recovery = float(spearmanr(rdm[valid_pairs],full_rdm[valid_pairs]).statistic)
        for variant in variants:
            group = pd.DataFrame([r for r in rows if r['variant']==int(variant)])
            finite = group[group.defined]
            summaries.append(dict(condition=name, variant=int(variant), features=len(fields),
                human_norm_rho=rho, full_source_rho=recovery,
                object_pair_coverage=float(valid_pairs.mean()),
                human_trials=len(group), defined_trials=len(finite), trial_coverage=len(finite)/len(group),
                conditional_agreement=float(finite.correct.mean()),
                correct_fraction_all_trials=float(finite.correct.sum()/len(group)),
                ties=int((finite.margin==0).sum()),
                margin_pearson=safe_correlation(finite.margin,finite.observed_O1)))
        print(json.dumps(dict(stage='raw_evaluate',condition=name)),flush=True)
    summary = pd.DataFrame(summaries)
    summary.to_csv(args.output/'raw_summary.csv',index=False)
    pd.DataFrame(predictions).to_csv(args.output/'raw_triplet_predictions.csv',index=False)
    # Original training loader verifies the upstream source hashes as well.
    assert all(sha256_file(project/p)==h for p,h in hashes.items())
    sys.path.insert(0,str(args.plot_dependency_dir))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from semantic_retraining.report_results import save_figure
    coverage = pd.DataFrame(audit_rows)
    merged = summary.merge(coverage,on='condition')
    fig, axes = plt.subplots(1,3,figsize=(13,4.5),layout='constrained')
    for rule in RULES:
        sub = merged[(merged.rule==rule)&(merged.variant==0)]
        for ax, metric in zip(axes,['human_norm_rho','empty_objects','correct_fraction_all_trials']):
            means = sub.groupby('budget')[metric].agg(['mean','min','max'])
            ax.errorbar(means.index,means['mean'],yerr=[means['mean']-means['min'],means['max']-means['mean']],label=rule,marker='o')
    for ax,title in zip(axes,['Raw human-feature geometry','Objects with no retained features','Human triplets: correct / all 234']):
        ax.set(title=title,xlabel='Feature budget')
    axes[2].legend(fontsize=7,loc='upper left',bbox_to_anchor=(1.02,1))
    fig.suptitle('V3-B heuristic screen: ranges across five selections, not confidence intervals')
    save_figure(fig,'heuristic_screen',args.output/'figures')
    write_json(args.output/'manifest.json',dict(complete=True, source_hashes=hashes,
        selections_frozen_before_human_evaluation=True, human_outcome_tuning=False,
        original_inputs_unchanged=True, paid_calls=0,
        outputs={str(p.relative_to(args.output)):sha256_file(p) for p in args.output.rglob('*') if p.is_file()}))


if __name__ == '__main__':
    main()
