"""Numerical synthesis after the frozen V6 modeling pipeline; no model selection."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import v6_training as study
from .v6_training_evaluation import _matplotlib,_finish,_done

BEHAVIOR_FIELDS=['induction_macro_r','similarity_macro_r','asymmetry_agreement','context_agreement','thematic_agreement','nonmonotonicity_agreement']


def descriptive_changes(overview,minimum):
    table=overview.set_index('condition');rows=[]
    for comparison,reference in [('completion_vs_consolidation','v5_nli'),('completion_vs_random','v6_k10_random')]:
        a=table.loc[f'v6_k10_min{minimum}'];b=table.loc[f'{reference}_min{minimum}']
        for metric in BEHAVIOR_FIELDS:
            rows.append(dict(comparison=comparison,minimum=minimum,metric=metric,difference=float(a[metric]-b[metric])))
    return pd.DataFrame(rows)


def run():
    from summarize_full_domain40 import overview
    from .encoder_report import mean_interval
    from run_human_behavior_validation import input_geometry
    from .full_domain40 import _human
    output,source=study.locations();report=source.with_name(source.name+'_consolidated_v1')
    if _done(report):return
    record=json.loads((source/'manifest.json').read_text());study.verify(record['files'])
    summary=pd.read_csv(source/'stage2/statistics/summary.csv');table=overview(summary)
    table.to_csv(report/'all_human_task_overview.csv',index=False)
    summary.to_csv(report/'all_dataset_statistics_with_uncertainty.csv',index=False)
    paper=summary[summary.metric.eq('paper_statistic')].pivot(index=['task','dataset'],columns='condition',values='mean')
    paper.to_csv(report/'original_paper_statistics.csv')
    changes=pd.concat([descriptive_changes(table,m) for m in [4,1]],ignore_index=True)
    changes.to_csv(report/'descriptive_primary_comparisons.csv',index=False)
    indexed=table.set_index('condition');gaps=[];penalties=[]
    for c in study.config()['conditions']:
        for m in [4,1]:
            for metric in BEHAVIOR_FIELDS:
                gaps.append(dict(condition=c,minimum=m,metric=metric,
                    human_mean=float(indexed.loc[f'historical_human_min{m}',metric]),
                    model_mean=float(indexed.loc[f'{c}_min{m}',metric]),
                    human_minus_model=float(indexed.loc[f'historical_human_min{m}',metric]-indexed.loc[f'{c}_min{m}',metric])))
        for metric in BEHAVIOR_FIELDS:
            penalties.append(dict(condition=c,metric=metric,
                nonempty_minus_ge4=float(indexed.loc[f'{c}_min1',metric]-indexed.loc[f'{c}_min4',metric])))
    pd.DataFrame(gaps).to_csv(report/'remaining_human_baseline_gap.csv',index=False)
    pd.DataFrame(penalties).to_csv(report/'cutoff_sensitivity.csv',index=False)
    geometry=pd.read_csv(source/'stage1/geometry_per_seed.csv')
    context=pd.read_csv(source/'stage2/representation_comparisons.csv')
    raw=pd.read_csv(source/'feature_geometry.csv').set_index('condition')
    joined=[]
    for c in study.config()['conditions']:
        for minimum in [4,1]:
            label=f'{c}_min{minimum}';sem=geometry[geometry.condition.eq(c)]
            reprs=context[context.condition.eq(label)&context.reference.eq(f'historical_human_min{minimum}')]
            matrix=pd.read_csv(output/'contexts'/f'{label}.csv',index_col=0)
            row=dict(condition=label,source350_features=int(raw.loc[c,'feature_count']),
                source350_human_rdm_spearman=float(raw.loc[c,'human_rdm_spearman']),
                projected_contexts=matrix.shape[1],**input_geometry(matrix,_human()))
            for metric in ['human_norm_rho','human_hub_rho','released_hub_rho']:
                values=mean_interval(sem.sort_values('seed')[metric].to_numpy()[:,None],2000,20261207)
                for key,value in values.items():row['semantic_'+metric+'_'+key]=value
            for metric in ['context_rdm_spearman','context_dependent_rdm_spearman_median','membership_logit_spearman']:
                values=mean_interval(reprs.sort_values('seed')[metric].to_numpy()[:,None],2000,20261207)
                for key,value in values.items():row[metric+'_'+key]=value
            for metric in BEHAVIOR_FIELDS:row[metric]=float(indexed.loc[label,metric])
            joined.append(row)
    pd.DataFrame(joined).to_csv(report/'three_level_summary.csv',index=False)
    plt=_matplotlib();fig,axes=plt.subplots(1,3,figsize=(17,5),layout='constrained')
    for c in study.config()['conditions']:
        for m in [4,1]:
            frames=[]
            for seed in range(4):
                frame=pd.read_csv(output/'stage2'/f'{c}_min{m}'/f'seed_{seed}'/'training_metrics.csv');frame['seed']=seed;frames.append(frame)
            curves=pd.concat(frames).groupby('epoch').mean(numeric_only=True)
            label=f'{c}, prevalence>={m}'
            for ax,key in zip(axes,['loss','task_acc','query_ft_acc']):ax.plot(curves.index+1,curves[key],label=label)
    for ax,title in zip(axes,['Optimized ISC-CI loss','Context-task accuracy','Query-cell accuracy (sparsity-sensitive)']):ax.set(title=title,xlabel='ISC-CI epoch');ax.legend(fontsize=6)
    for ext in ['png','pdf']:fig.savefig(report/f'iscci_learning_curves.{ext}',dpi=180)
    plt.close(fig)
    triplets=pd.read_csv(source/'stage1/triplet_summary.csv')
    control=pd.read_csv(source/'controls/summary.csv')
    header=['# V6: Does Completion Survive Cognitive Model Training?','',
        'Four paired seeds in each ofthree new feature environments. Twelve ISC40 encoders and24 matched ISC-CI400 models. Historical models and human observations reused,not refit or selected. No new API calls.',
        '', '## Methods and Provenance','',
        'Stage1 uses all350 original objects,all12715 nonempty semantic features,existing33 semantic task IDs and355 original size/category/name outputs. Literal original architecture/Adam.05/batch64/full-vector BCE and the approved full-target parser are unchanged. Semantic and auxiliary learning curves and exposure/update counts are saved.',
        'Every exact canonical description reuses its final automated Luna task assignment;544 alias conflicts,5075 uncertain canonical labels and180 out-of-inventory flags remain explicit. No majority relabeling,feature dropping,or unapproved classification calls.',
        'Stage2 uses the frozen64D hubs and original293-row projection (280 unique rows,13 reuses,27 unverified aliases). Both>=4 and all-nonempty contexts retain128D layers,400epochs,1024episodes/epoch,batch128,Adam.001,task-loss weight.5,original zero padding and averaging. The established capped-support sampler is exact-native on eligible features and never duplicates singleton support.',
        'Zero targets retain the original objective:only existing positives and explicit new positive judgments are1. Negative,uncertain,missing and unjudged states stay distinct in a separate provenance matrix,but all are0 for the binary training objective. Thus0 does not mean verified negative. Synthetic randomized positives are explicitly a null condition,not scientific judgments.',
        'The null randomizes only added edges inside K10,preserving full350 row/column degrees and both projected retention variants exactly. Symmetric checkerboard swaps use equal-projection-multiplicity rows and fixed projected-prevalence strata. Finite mixing and structurally locked edges limit randomization;one frozen null matrix does not estimate between-matrix uncertainty.',
        '', '##1. Learned Semantic Representations','']
    for c in study.config()['conditions']:
        g=geometry[geometry.condition.eq(c)]
        header.append(f'- {c}: mean hub RDM agreement with human norms={g.human_norm_rho.mean():.4f};with independently retrained human hubs={g.human_hub_rho.mean():.4f};with released ISC={g.released_hub_rho.mean():.4f}.')
    header += ['', '### Original ISC Human Tasks','',
        'Triplet majority-choice agreement across the four frozen stimulus mappings:']
    for c in [*study.config()['conditions'],'human_stage1_350_original_tasks_fulltargets','released_original_isc']:
        part=triplets[triplets.condition.eq('hub:'+c)].sort_values('variant')
        header.append('- '+c+': '+', '.join(f'mapping{int(r.variant)}={r.agreement:.1%} [{r.ci_low:.1%},{r.ci_high:.1%}]' for r in part.itertuples())+'.')
    header += ['', 'Control-learning agreement with the original human RT/error condition profiles:']
    for c in [*study.config()['conditions'],'human40','released']:
        part=control[control.condition.eq(c)]
        header.append('- '+c+': '+', '.join(f'{r.measure} Pearson={r.pearson:.3f} [{r.pearson_low:.3f},{r.pearson_high:.3f}],converged={int(r.converged_seeds)}/4' for r in part.itertuples())+'.')
    header += ['', 'Input and learned geometry are separate:three_level_summary.csv contains both alongside seed-level uncertainty. No hidden-unit coordinate alignment or averaging.',
        '', '##2. Human Prediction','',
        '| Condition | Induction macro r | Similarity macro r | Asymmetry | Context | Thematic | Nonmonotonicity |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in table.itertuples():
        header.append(f'| {row.condition} | {row.induction_macro_r:.3f} | {row.similarity_macro_r:.3f} | {row.asymmetry_agreement:.1%} | {row.context_agreement:.1%} | {row.thematic_agreement:.1%} | {row.nonmonotonicity_agreement:.1%} |')
    header += ['', 'Induction/similarity macros are descriptive equal-weight means of5/9 original dataset correlations,not pooled correlations or a fitted overall score. Other columns use agreement with observed human direction,NOT argument2 preference. All18 datasets,original dependent measures,CV-only measurement mappings,and crossed item/seed95% intervals remain individually available. Dataset-wise paired intervals are not multiplicity-adjusted confirmatory tests.',
        '', '##3. Completion Versus Consolidation and Random Density','']
    for (comparison,minimum),part in changes.groupby(['comparison','minimum']):
        header.append(f'- {comparison}, prevalence>={minimum}: descriptive improvement in {int(part.difference.gt(0).sum())}/6 overview measures; '+', '.join(f'{r.metric} {r.difference:+.4f}' for r in part.itertuples())+'.')
    header += ['', 'These are descriptive directions,not six independent tests. Formal paired item/seed differences for each original dataset are in stage2/statistics/paired_contrasts.csv. The random control conditions on semantic retrieval and degrees,so its geometry can remain high;inspect actual rewired-edge fractions rather than calling it unconstrained random noise.',
        '', '##4. Does Completion Reduce the No-Cutoff Penalty?','']
    penalties=pd.DataFrame(penalties).pivot(index='metric',columns='condition',values='nonempty_minus_ge4')
    for metric,row in penalties.iterrows():
        delta=float(row.v6_k10-row.v5_nli)
        header.append(f'- {metric}: no-cutoff minus>=4 is {row.v5_nli:+.4f} forV5,{row.v6_k10:+.4f} forV6,{row.v6_k10_random:+.4f} forrandom;completion change in cutoff sensitivity={delta:+.4f}.')
    header += ['', 'A more positive difference is less harmful/more beneficial removal of the cutoff on that measure. Fixed episode budgets and effective one/two-shot mixes are design effects,not reasons to change the frozen training schedule.',
        '', '##5. Remaining Human Gap and ISC Controls','',
        'remaining_human_baseline_gap.csv reports human-minus-model gaps for every overview measure and both cutoff variants. Original ISC234-triplet results with all four frozen stimulus mappings and paired intervals are in stage1/. The control-learning replication uses native stimuli,adaptation,noise,ANOVAs and the original8 factorial human condition cells. Human40 and released models are matched reference control fits;historical30/70 controls are labeled separately.',
        'Controls that hit the inherited200-epoch safety limit are not described as converged. RoundThings contains a different object inventory;no item-level alignment was invented. Human reliability and verified266-object sensitivity accompany the full original293-row analysis.',
        '', '## Uncertainty and Follow-Ups','',
        'Representational table intervals resample model seeds with fixed probes;behavioral intervals resample human item clusters and model seeds using existing utilities. CV mappings are fixed within the inherited bootstrap. Qualitative simulation phenomena are separate from observed human tests. No architecture,epochs,thresholds or labels were tuned using these results.',
        'Any follow-up should be separately specified after inspecting the matched V6-minus-V5 and V6-minus-random contrasts,classification uncertainty and null mixing. No larger architecture,longer training,new labeling or feature judging is automatically launched.',
        '', '## Files','',f'Base frozen methods/checkpoints/item predictions:../{source.name}/ . Consolidated three-level table,descriptive primary comparisons,individual dataset statistics and learning curves are here. Full randomization and source/provenance manifests are in the corresponding artifacts directory.']
    (report/'RESULTS.md').write_text('\n'.join(header)+'\n')
    _finish(report,[source/'manifest.json',Path(__file__),study.CONFIG])
    print('Completed consolidated V6 report:',report)


if __name__=='__main__':run()
