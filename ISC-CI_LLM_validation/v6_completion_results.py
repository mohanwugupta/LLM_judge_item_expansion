#!/usr/bin/env python3
"""Separate offline analysis of collected V6 applicability labels; no training."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import v6_completion_collection as collection
import v5_consolidation_comparison as consolidation


def completed_presence(original,predictions):
    if predictions.duplicated(['object_id','feature_id']).any():raise ValueError('Duplicate association')
    codes={'positive':2,'negative':3,'uncertain':4,'missing':5}
    if not set(predictions.final_status)<=set(codes):raise ValueError('Invalid status')
    row=original.index.get_indexer(predictions.object_id);col=original.columns.get_indexer(predictions.feature_id)
    if (row<0).any() or (col<0).any():raise ValueError('Unknown original object or feature ID')
    before=original.to_numpy(bool)
    if before[row,col].any():raise ValueError('Candidate overwrites an assigned original positive')
    after=before.copy();after[row[predictions.final_status.eq('positive')],col[predictions.final_status.eq('positive')]]=True
    state=before.astype(np.int8)
    state[row,col]=predictions.final_status.map(codes).to_numpy(np.int8)
    return pd.DataFrame(after.astype(np.int8),index=original.index,columns=original.columns),pd.DataFrame(state,index=original.index,columns=original.columns)


def run():
    source=collection.OUTPUT
    cfg=json.loads((source/'collection_config.json').read_text());collection.verify(cfg)
    report=collection.core.ROOT/'reports/semantic_retraining_v6_k10_collection_20261208_v2'
    if (report/'manifest.json').exists():
        record=json.loads((report/'manifest.json').read_text())
        for path,digest in {**record['sources'],**record['files']}.items():
            if collection.io.sha(Path(path))!=digest:raise ValueError('Completed collection analysis changed')
        print('Verified existing V6 results:',report);return
    report.mkdir(parents=True,exist_ok=True)
    quality=json.loads((source/'quality_report.json').read_text())
    inputs={name:collection.io.sha(source/name) for name in ['item_predictions.csv.gz','quality_report.json','protocol.json','features.json','objects.json','units.json']}
    baseline_path=collection.core.ROOT/'artifacts/semantic_retraining_v5_consolidation_20261207_v3/bidirectional_nli/presence_matrix.csv'
    original=pd.read_csv(baseline_path,index_col=0)
    predictions=pd.read_csv(source/'item_predictions.csv.gz')
    if len(predictions)!=147384:raise ValueError('Not the complete frozen candidate list')
    updated,state=completed_presence(original,predictions)
    updated.to_csv(report/'provisional_positive_presence.csv',chunksize=len(updated))
    state.to_csv(report/'association_state_codes.csv',chunksize=len(state))
    collection.io.freeze(report/'association_state_schema.json',dict(codes={
        '0':'unjudged outside candidate pool','1':'existing V5 assigned presence,not rejudged',
        '2':'V6 positive','3':'V6 negative','4':'V6 uncertain','5':'requested but missing'},
        binary_export='Presence-only union of original assignments plus explicit V6 positives. Zeros are NOT all verified negatives. No automatic ISC training handoff.'))
    before=original.sum(0);after=updated.sum(0)
    summary=pd.DataFrame(dict(feature_id=original.columns,before_prevalence=before.values,after_prevalence=after.values,new_positive_objects=(after-before).values))
    summary.to_csv(report/'feature_coverage.csv',index=False)
    predictions['original_prevalence']=predictions.feature_id.map(before)
    predictions['prevalence_stratum']=pd.cut(predictions.original_prevalence,[0,1,2,3,9,350],labels=['1','2','3','4-9','10+'])
    stratified=predictions.groupby(['prevalence_stratum','final_status'],observed=False).size().unstack(fill_value=0).reindex(columns=['positive','negative','uncertain','missing'],fill_value=0)
    stratified['requested']=stratified.sum(1)
    stratified['positive_yield_all_requested']=stratified.positive/stratified.requested
    stratified['positive_yield_decisive']=stratified.positive/(stratified.positive+stratified.negative)
    stratified.to_csv(report/'yield_by_prevalence.csv')
    pd.crosstab(predictions.primary_status,predictions.final_status).to_csv(report/'primary_final_transitions.csv')
    metadata=pd.read_csv(collection.io.ASSETS/'objects_template.csv')
    if metadata.object_id.tolist()!=original.index.tolist():raise ValueError('Original object order differs')
    human=consolidation.human_reference(original.index.tolist(),metadata)
    metrics=pd.DataFrame([consolidation.matrix_metrics(original,human,'V5_before'),consolidation.matrix_metrics(updated,human,'V6_K10_presence_only')])
    metrics.to_csv(report/'geometry_summary.csv',index=False)
    coverage=dict(original_singletons=int(before.eq(1).sum()),after_singletons=int(after.eq(1).sum()),
        singleton_features_gaining_objects=int((before.eq(1)&after.gt(1)).sum()),
        originally_ge4_features=int(before.ge(4).sum()),after_ge4_features=int(after.ge(4).sum()),
        positive_associations_added=int((after-before).sum()),features_gaining_objects=int(after.gt(before).sum()),
        original_total_positive_cells=int(before.sum()),after_total_positive_cells=int(after.sum()),
        source_matrix_sha256=collection.io.sha(baseline_path))
    collection.io.freeze(report/'coverage_summary.json',coverage)
    sys.path.append(str(collection.core.ROOT/'artifacts/isc_cleanroom_20261122_v1/venv/lib/python3.11/site-packages'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for values,label in [(before,'V5 original'),(after,'V6 K10 presence')]:
        counts=values.value_counts().sort_index();axes[0].plot(counts.index,counts.values,marker='.',label=label)
    axes[0].set(xscale='log',yscale='log',xlabel='Positive original objects per feature',ylabel='Feature count',title='Feature sharing before/after');axes[0].legend()
    stratified[['positive','negative','uncertain','missing']].div(stratified.requested,axis=0).plot.bar(stacked=True,ax=axes[1],color=['#3a896b','#b15a48','#ba9b3a','#888888'])
    axes[1].set(xlabel='Original feature prevalence',ylabel='Fraction of requested associations',title='K10 judgment outcomes');axes[1].tick_params(axis='x',rotation=0)
    for ext in ['png','pdf']:fig.savefig(report/f'completion_summary.{ext}',dpi=180)
    plt.close(fig)
    geometry_table=['| Condition | Features | Singleton fraction | Density | Human RDM Spearman | Human RDM Pearson |',
                    '|---|---:|---:|---:|---:|---:|']
    geometry_table += [f'| {r.condition} | {r.feature_count} | {r.singleton_fraction:.4f} | {r.density:.6f} | {r.human_rdm_spearman:.4f} | {r.human_rdm_pearson:.4f} |' for r in metrics.itertuples()]
    lines=['# V6 K10 Applicability Completion','',
        'Exploratory one-initial-judge Luna completion on NLI-consolidated V5,all350 objects,all frozen K10 candidates,no feature subsampling. No source matrix edits or ISC/ISC-CI retraining.',
        '', '## Collection','',json.dumps(quality,indent=2),'','## Coverage','',json.dumps(coverage,indent=2),
        '', '## Raw Human Feature-RDM Agreement','','\n'.join(geometry_table),
        '', '## Interpretation','',
        'Positive yield is measured only within a semantic-neighbor shortlist. Without independently judged excluded cells,we cannot estimate missed-positive recall or claim K10 recovers the whole missing matrix. Same-model adjudication is not independent human validation.',
        'The presence-only union and separate state-code matrix preserve negative,uncertain,missing and unjudged cells distinctly. Existing V5 assignments remain untouched,including prior source conflicts. Zeros in the presence-only export are not all verified negatives; no complete ground-truth applicability matrix or automatic training handoff is claimed.',
        'Human reference is the original350x2541 semantic feature matrix,not behavioral ratings or learned ISC representations. Geometry changes may reflect increased density/sharing mechanically. No judgment thresholds,prompts or training settings were selected using this result.',
        '', 'Reproduce: .venv/bin/python ISC-CI_LLM_validation/v6_completion_results.py']
    (report/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    for name,digest in inputs.items():
        if collection.io.sha(source/name)!=digest:raise ValueError('Collection changed during analysis')
    collection.verify(cfg)
    collection.io.freeze(report/'manifest.json',dict(complete=True,collection_complete=quality['complete'],no_training=True,
        sources={**{str(source/name):digest for name,digest in inputs.items()},str(Path(__file__)):collection.io.sha(Path(__file__)),str(baseline_path):collection.io.sha(baseline_path)},
        files={str(p):collection.io.sha(p) for p in report.iterdir() if p.is_file()}))
    print(json.dumps(coverage));print(metrics[['condition','human_rdm_spearman']].to_string(index=False))


if __name__=='__main__':run()
