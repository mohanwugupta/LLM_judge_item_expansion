"""Fixed candidate-first policies evaluated against the original human ratings."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from audit_v4_compression import DATA, PROJECT, ROOT
from iscci_validation.behavior import (load_tasks, item_table, safe_correlation,
                                       cross_validated_mapping, reliability_tables)
from iscci_validation.candidate_sampling import predict_similarity, weighted_discovery, paired_intervals
from iscci_validation.dataio import load_v3_matrix
from iscci_validation.provenance import sha256_file, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT/'reports/v4_candidate_behavior_20261201_v1')
    p.add_argument('--plot-dependency-dir', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('Refusing to overwrite prior results')
    args.output.mkdir(parents=True)
    data_dir = ROOT/'upstream/IntegratedSemanticsControlContextInference/data'
    prior_dir = ROOT/'artifacts/human_behavior_validation_v4_20261002'
    selection_file = ROOT/'reports/v4_compression_20261201_v3/precompletion/selected_discovery_ids.json'
    bank_path = PROJECT/'artifacts/v4/discovery/candidate_bank.csv'
    inputs = [DATA/'human.csv', DATA/'v4_ensemble_calibrated.csv', bank_path, selection_file,
              ROOT/'artifacts/v4_matrices/matrix_manifest.json',
              prior_dir/'similarity_levels_1_2_items.csv',
              *[p for p in data_dir.rglob('*.csv')]]
    hashes = {str(p.relative_to(PROJECT)): sha256_file(p) for p in inputs}
    protocol = dict(date='2026-12-01', scope='293-object V4; raw feature prediction, not trained ISC',
                    policies=['random_discovery','concise_repeated_discovery','sqrt_recurrence'],
                    budgets=[1000,2500,5000], draws=[0,1,2],
                    primary='Original within-domain human rating Pearson correlations; each domain separately',
                    selection='Generation metadata only; no human scores or completed labels',
                    behavioral_policy='Fixed descriptive comparison of all policies; no winner chosen or production rule changed using human outcomes',
                    uncertainty='Paired object bootstrap, 200 draws; subset draws separately reported',
                    missing='Disclose and exclude original incomplete columns, never fill missing judgments',
                    mapping='Existing five-fold GroupKFold linear scale mapping, unordered object-pair clusters',
                    no_training=True, no_paid_calls=True)
    write_json(args.output/'protocol.json',protocol)
    human = pd.read_csv(DATA/'human.csv',index_col=0)
    matrix = load_v3_matrix(DATA/'v4_ensemble_calibrated.csv',human.index)
    x = matrix.to_numpy(np.float32)
    lookup = {v:i for i,v in enumerate(matrix.columns)}
    bank = pd.read_csv(bank_path,usecols=['candidate_id','canonical_feature_text','n_independent_responses'])
    assert len(bank)==133081 and bank.candidate_id.is_unique
    selections = json.loads(selection_file.read_text())
    for draw in range(3):
        order = weighted_discovery(bank,202612010+draw)
        for budget in protocol['budgets']:
            selections.append(dict(policy='sqrt_recurrence',draw=draw,candidate_budget=budget,
                                   candidate_ids=bank.candidate_id.iloc[order[:budget]].tolist()))
    write_json(args.output/'selected_candidate_ids.json',selections)
    tasks = load_tasks(data_dir)
    items,keys = item_table('similarity',tasks['similarity'])
    full = items.copy()
    full['prediction'] = predict_similarity(x,human.index,items)
    prior = pd.read_csv(prior_dir/'similarity_levels_1_2_items.csv')
    prior = prior[(prior.condition=='v4_ensemble_calibrated') & (prior.level=='raw_feature_matrix')]
    parity = full.merge(prior[['item_id','prediction']],on='item_id',suffixes=('','_prior'),validate='one_to_one')
    error = np.nanmax(abs(parity.prediction-parity.prediction_prior))
    assert len(parity)==len(full) and error<1e-12
    write_json(args.output/'native_prediction_parity.json',dict(items=len(full),maximum_error=float(error)))
    reference = full.set_index('item_id').prediction
    incomplete = set(json.loads((ROOT/'artifacts/v4_matrices/matrix_manifest.json').read_text())['excluded_candidate_ids'])
    runs = [('complete_v4',133081,-1,None),('human_norms',385,-1,'human')]
    runs += [(c['policy'],c['candidate_budget'],c['draw'],c['candidate_ids']) for c in selections]
    rows, predictions, trials = [],[],[]
    for policy,budget,draw,ids in runs:
        if ids is None: values=x
        elif isinstance(ids,str): values=human.values
        else: values=x[:,[lookup[v] for v in ids if v in lookup]]
        f=items.copy();f['prediction']=predict_similarity(values,human.index,f)
        f=cross_validated_mapping(f,5)
        f['policy'],f['candidate_budget'],f['draw']=policy,budget,draw
        predictions.append(f)
        # Preserve a mapped prediction for every original participant observation.
        trial=tasks['similarity'].merge(f[[*keys,'item_id','prediction','cv_prediction','cv_fold']],on=keys,validate='many_to_one')
        trial['policy'],trial['candidate_budget'],trial['draw']=policy,budget,draw
        trials.append(trial)
        for domain,g in f.groupby('dataset'):
            r=safe_correlation(g.human,g.prediction)
            baseline=reference.loc[g.item_id].to_numpy()
            finite=np.isfinite(g.cv_prediction)&np.isfinite(g.human)
            rows.append(dict(policy=policy,candidate_budget=budget,draw=draw,domain=domain,
                retained_features=values.shape[1],incomplete_candidates=sum(v in incomplete for v in ids) if isinstance(ids,list) else 0,
                pearson_r=r,spearman_r=safe_correlation(g.human,g.prediction,'spearman'),
                delta_r=r-safe_correlation(g.human,baseline),
                cv_rmse=float(np.sqrt(np.mean((g.cv_prediction[finite]-g.human[finite])**2))),
                coverage=float(np.isfinite(g.prediction).mean()),items=len(g),
                **paired_intervals(g,baseline,200,20261201)))
        print(json.dumps(dict(policy=policy,budget=budget,draw=draw,retained=values.shape[1])),flush=True)
    pd.concat(predictions).to_csv(args.output/'item_predictions.csv',index=False)
    pd.concat(trials).to_csv(args.output/'participant_trial_predictions.csv',index=False)
    scores=pd.DataFrame(rows);scores.to_csv(args.output/'per_draw_domain_results.csv',index=False)
    summary=scores.groupby(['policy','candidate_budget','domain'])[['pearson_r','spearman_r','delta_r','cv_rmse','retained_features','coverage']].agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns];summary.reset_index().to_csv(args.output/'domain_summary.csv',index=False)
    macro=scores.groupby(['policy','candidate_budget','draw'])[['pearson_r','spearman_r','delta_r','cv_rmse']].mean().reset_index()
    macro.to_csv(args.output/'descriptive_domain_average.csv',index=False)
    reliability,participants=reliability_tables({'similarity':tasks['similarity']},100,20261201)
    reliability.to_csv(args.output/'human_reliability.csv',index=False)
    participants.to_csv(args.output/'human_participant_reliability.csv',index=False)
    sys.path.insert(0,str(args.plot_dependency_dir))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from semantic_retraining.report_results import save_figure
    domains=sorted(scores.domain.unique());fig,axes=plt.subplots(3,3,figsize=(13,10),layout='constrained')
    for ax,domain in zip(axes.flat,domains):
        for policy in protocol['policies']:
            g=scores[(scores.domain==domain)&(scores.policy==policy)].groupby('candidate_budget').pearson_r.agg(['mean','std'])
            ax.errorbar(g.index,g['mean'],yerr=g['std'],marker='o',label=policy.replace('_',' '),capsize=3)
        for policy,style in [('complete_v4','--'),('human_norms',':')]:
            ax.axhline(scores[(scores.domain==domain)&(scores.policy==policy)].pearson_r.iloc[0],color='#333333',linestyle=style,label=policy.replace('_',' '))
        ax.set(title=domain,xlabel='Candidates judged',ylabel='Human rating Pearson r');ax.grid(alpha=.15)
    axes[0,-1].legend(loc='upper left',bbox_to_anchor=(1.03,1),fontsize=7)
    fig.suptitle('Candidate-first sampling: original human similarity ratings; bars = subset-draw SD',fontsize=12)
    save_figure(fig,'human_similarity_by_domain',args.output/'figures')
    assert all(sha256_file(PROJECT/p)==h for p,h in hashes.items())
    write_json(args.output/'manifest.json',dict(complete=True,protocol=protocol,source_hashes=hashes,
        source_preservation=True,items_per_run=len(items),runs=len(runs),domain_results=len(scores),
        implementation_hashes={str(p.relative_to(PROJECT)):sha256_file(p) for p in [Path(__file__),ROOT/'iscci_validation/candidate_sampling.py']},
        outputs={str(p.relative_to(args.output)):sha256_file(p) for p in args.output.rglob('*') if p.is_file()}))


if __name__=='__main__':main()
