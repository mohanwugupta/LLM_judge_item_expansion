"""Consolidate frozen human-task results; repair only the pooled phenomena report."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import scipy

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from leuven_expansion import stage1_collection as io
from iscci_validation.behavior import phenomenon_statistics
from semantic_retraining.threshold_labels import display_label

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'reports/semantic_retraining_full_domain40_matched_iscci_20261207_v3'
DESTINATION=SOURCE.with_name(SOURCE.name+'_all_tasks_v1')


def name(c):
    if c=='human':return 'Human ISC40'
    if c=='released':return 'Released ISC-CI'
    if c=='original_reconstructed':return 'Original reconstruction'
    if c.startswith('v4_source'):return display_label(c)
    return c.replace('v3_1_','Luna V3.1 ').replace('v3_','Luna V3 ')


def overview(summary):
    rows=[]
    for c,part in summary.groupby('condition',sort=False):
        row=dict(condition=c,condition_label=name(c))
        for task in ['induction','similarity']:
            values=part[(part.task==task)&(part.metric=='pearson_r')]
            row[task+'_macro_r']=values['mean'].mean()
            row[task+'_datasets']=len(values)
        for task in ['asymmetry','context','thematic','nonmonotonicity']:
            values=part[(part.task==task)&(part.metric=='directional_agreement')]
            if len(values)!=1:raise ValueError('Expected one original dataset for '+task)
            row[task+'_agreement']=values['mean'].iloc[0]
        rows.append(row)
    return pd.DataFrame(rows)


def phenomena_by_model(items):
    rows=[]
    for (condition,seed),part in items.groupby(['condition','seed'],sort=False):
        frame=phenomenon_statistics(part)
        frame.insert(0,'seed',seed);frame.insert(0,'condition',condition)
        frame['difference']=frame.high_mean-frame.low_mean
        rows.append(frame)
    return pd.concat(rows,ignore_index=True)


def export():
    if DESTINATION.exists():raise ValueError('Preserve existing consolidated report')
    manifest=json.loads((SOURCE/'manifest.json').read_text())
    inputs=[SOURCE/'statistics/summary.csv',SOURCE/'statistics/per_seed_statistics.csv',
            SOURCE/'all_behavior_items.csv.gz',SOURCE/'manifest.json',Path(__file__)]
    expected={str(p):io.sha(p) for p in inputs}
    for p in inputs[:-2]:
        if manifest['files'][str(p)]!=expected[str(p)]:raise ValueError('Frozen input changed')
    summary=pd.read_csv(inputs[0]);table=overview(summary)
    order=['released','original_reconstructed','human','v3_A','v3_B','v3_C','v3_1_A','v3_1_B','v3_1_C',
        *[f'v4_source_v3_1_{c}_{v}' for c in 'ABC' for v in ['locked','calibrated']]]
    table=table.set_index('condition').loc[order].reset_index()
    DESTINATION.mkdir()
    table.to_csv(DESTINATION/'all_conditions_overview.csv',index=False)
    readable=summary.copy();readable.insert(1,'condition_label',readable.condition.map(name))
    readable.to_csv(DESTINATION/'all_datasets_statistics_with_intervals.csv',index=False)
    paper=summary[summary.metric=='paper_statistic'].pivot(index=['task','dataset'],columns='condition',values='mean').reindex(columns=order)
    paper.rename(columns={c:name(c) for c in order}).to_csv(DESTINATION/'original_paper_statistics_all_datasets.csv')
    columns=['condition','seed','task','Phenomenon','Argument Group','Premise 1','Conclusion','prediction']
    items=pd.read_csv(SOURCE/'all_behavior_items.csv.gz',usecols=columns,low_memory=False)
    simulation=items[items.task=='phenomena']
    by_seed=phenomena_by_model(simulation)
    by_seed.to_csv(DESTINATION/'phenomena_per_condition_seed.csv',index=False)
    # Descriptive seed-level aggregation only; never pool networks as human observations.
    by_seed.groupby(['condition','phenomenon']).agg(mean_effect=('difference','mean'),
        seed_sd=('difference','std'),seed_count=('seed','nunique')).reset_index().to_csv(
        DESTINATION/'phenomena_condition_summary.csv',index=False)
    coverage=items.groupby('task').agg(conditions=('condition','nunique'),seeds=('seed','nunique'),prediction_rows=('seed','size'))
    coverage.to_csv(DESTINATION/'task_coverage.csv')
    _plot(table,summary)
    lines=['# All Human-Task Results: Matched ISC40 to ISC-CI','',
        '52 new matched models plus eight reference models:15 conditions, four seeds each. All six observed-human task families were evaluated, comprising18 task/dataset combinations.',
        'The models were trained on their own semantic feature environments, NOT on these behavioral judgments. Supplemental measurement mappings use cross-validation; the original paper statistics retain their original scoring.',
        '', '## Overview','',
        '| Condition | Induction r* | Similarity r* | Asymmetry agreement | Context agreement | Thematic agreement | Nonmonotonicity agreement |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in table.itertuples():
        lines.append(f'| {r.condition_label} | {r.induction_macro_r:.3f} | {r.similarity_macro_r:.3f} | {r.asymmetry_agreement:.1%} | {r.context_agreement:.1%} | {r.thematic_agreement:.1%} | {r.nonmonotonicity_agreement:.1%} |')
    lines += ['', '*The correlation columns are descriptive equal-weight means of the five induction datasets and nine similarity domains, not pooled correlations or new paper dependent measures. Directional agreement uses all original items:50 asymmetry,41 context,58 thematic and80 nonmonotonicity. It is NOT argument-2 preference. Original selected-item statistics remain separately exported.',
        'Uncertainty and paired comparisons remain in the frozen source statistics directory; individual dataset/metric intervals are copied without numerical changes. This overview does not define a fitted overall performance score or establish equivalence.',
        '', '## Complete Dataset Coverage','',
        '- Induction: Bhatia Experiments1/3, Han Experiment2, Osherson Experiment4, and Rips.',
        '- Similarity: birds, clothing, fish, insects, mammals, reptiles, tools, vehicles and weapons.',
        '- Asymmetry, context effects, thematic inference and context-dependent nonmonotonicity.',
        '', '## Qualitative Simulation Reporting Correction','',
        'The seventh family contains7000 qualitative simulation arguments per model, without observed item-level human judgments. It is not an additional human-rating benchmark.',
        'The original export phenomena_statistics.csv accidentally pooled all conditions and seeds. Its pooled t-tests must NOT be interpreted as condition-specific results. Raw model/item predictions and the six human-task statistics were unaffected.',
        'This supplement reruns the unchanged original phenomenon-statistics helper separately for each condition and seed. The descriptive across-seed effect table is separate. Per-seed t-tests concern simulated arguments, not independent human subjects; no cross-model pooling or model retraining is performed.',
        '', '## Interpretation','',
        'Recovery is mixed across tasks. Luna V3.1B and V4B retain relatively strong induction performance but lower overall similarity prediction than the human-trained models. Some induction datasets are well recovered while others are substantially weaker. V4 pruning does not uniformly improve the parent feature spaces.',
        'The original reference remains stronger on thematic/nonmonotonicity directions. The new human pipeline also fails to fully reproduce those original effects, so differences are not exclusively an LLM-feature failure.',
        'This is a post-hoc40-epoch comparison. Original projection aliases, source-only unjudged zeros, context-prevalence filtering and empty-object caveats remain unchanged. No behavioral data tuned features or thresholds.',
        '', '## Frozen Source','',f'Original predictions, CV errors, uncertainty, reliability and representation comparisons: [{SOURCE.name}]({SOURCE}).']
    (DESTINATION/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    for p,h in expected.items():
        if io.sha(Path(p))!=h:raise ValueError('Protected source changed while reporting')
    io.freeze(DESTINATION/'manifest.json',dict(reporting_only=True,no_retraining=True,original_sources=expected,
        correction='Qualitative simulations grouped per condition/seed; six human-task results unchanged',
        files={str(p.relative_to(DESTINATION)):io.sha(p) for p in DESTINATION.rglob('*') if p.is_file()}))
    print(DESTINATION,flush=True)


def _plot(table,summary):
    sys.path.append(str(ROOT/'artifacts/isc_cleanroom_20261122_v1/venv/lib/python3.11/site-packages'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(18,11),sharey=True,layout='constrained')
    keys=['induction_macro_r','similarity_macro_r','asymmetry_agreement','context_agreement','thematic_agreement','nonmonotonicity_agreement']
    titles=['Induction: mean of5 dataset r values','Similarity: mean of9 domain r values',
            'Asymmetry: all50 items','Context: all41 items','Thematic: all58 items','Nonmonotonicity: all80 items']
    y=np.arange(len(table))
    for i,(ax,key,title) in enumerate(zip(axes.flat,keys,titles)):
        for j,r in enumerate(table.itertuples()):
            color='#222222' if r.condition in ['released','original_reconstructed'] else '#315d9e' if r.condition=='human' else '#267b6c'
            ax.scatter(getattr(r,key),j,color=color,s=25)
            if i>=2:
                task=key.replace('_agreement','')
                q=summary[(summary.condition==r.condition)&(summary.task==task)&(summary.metric=='directional_agreement')].iloc[0]
                ax.plot([q.ci_low,q.ci_high],[j,j],color=color,alpha=.5,linewidth=1)
        ax.set(title=title,xlim=(0,1),yticks=y,yticklabels=table.condition_label,
            xlabel='Descriptive mean Pearson r' if i<2 else 'Agreement with human direction;95% item/seed CI')
        ax.invert_yaxis()
    fig.suptitle('External human prediction across all task families; no behavioral training')
    for ext in ['png','pdf']:fig.savefig(DESTINATION/f'all_human_tasks.{ext}',dpi=180)
    plt.close(fig)


if __name__=='__main__':export()
