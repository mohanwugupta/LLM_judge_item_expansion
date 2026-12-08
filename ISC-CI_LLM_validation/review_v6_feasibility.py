#!/usr/bin/env python3
"""Compact, independently versioned V6 interpretation; no production collection."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import v6_completion_feasibility as core


def neighbor_curve_rows(frame):
    return frame[frame.method.eq('A') & frame.feature_scope.eq('neighbor_pool') & frame.embedding_view.eq('name_category')]


def run():
    cfg = json.loads(core.CONFIG.read_text())
    output = core.ROOT / cfg['output_directory']; source = core.ROOT / cfg['report_directory']
    report = source.parent / (source.name + '_review_v1')
    report.mkdir(exist_ok=True)
    if (report / 'manifest.json').exists():
        manifest = json.loads((report / 'manifest.json').read_text())
        for path, digest in {**manifest['sources'], **manifest['files']}.items():
            if core.previous.io.sha(Path(path)) != digest: raise ValueError('Completed review changed')
        print('Verified V6 compact review:', report); return
    manifest = json.loads((source / 'manifest.json').read_text())
    for path, digest in {**manifest['sources'], **manifest['files']}.items():
        if core.previous.io.sha(Path(path)) != digest: raise ValueError('Main V6 source/output changed')
    metrics = pd.read_csv(source / 'cost_coverage.csv')
    primary = metrics[metrics.condition.isin(cfg['primary_conditions'])]
    a = neighbor_curve_rows(primary)
    a = a[a.batching.astype(str).eq('25')]
    b = primary[primary.method.eq('B') & (
        (primary.feature_scope.eq('all') & primary.judges.eq(1)) |
        (primary.batching.astype(str).eq('50') & primary.feature_scope.isin(['ge2','ge4','pilot100'])))]
    pilots_a = primary[primary.method.eq('A') & primary.feature_scope.eq('pilot100') &
        primary.embedding_view.eq('name_category') & primary.k.eq(5) & primary.batching.astype(str).eq('25')]
    selected = pd.concat([a,b,pilots_a], ignore_index=True).drop_duplicates()
    selected.to_csv(report / 'compact_comparison.csv', index=False)
    # Separately cost a 10-feature B smoke/pilot. It does not replace the PRD's
    # requested 100-feature pilot; it exposes a smaller budget-bounded first step.
    settings = json.loads((core.PROJECT / cfg['cost_source']).read_text())
    planner = core.TokenPlanner(settings, cfg, json.loads((output / 'prompt_objects.json').read_text()))
    objects = pd.read_csv(output / 'original_objects.csv')
    micro = []
    for condition in cfg['primary_conditions']:
        table = pd.read_csv(output / condition / 'feature_inventory.csv')
        features = [dict(description=r.description, aliases=json.loads(r.aliases)) for r in table.itertuples()]
        choice = core.prevalence_pilot(table.prevalence.values, 10, cfg['seed'])
        contribution = planner.contributions(features)
        for judges in [1,3]:
            rows = planner.rows_b(choice, features, contribution, core.object_batches(objects,50), judges)
            micro.append(dict(condition=condition, method='B', feature_scope='pilot10', batching=50, judges=judges,
                selected_feature_ids=' | '.join(table.feature_id.iloc[choice]),
                unique_unassigned_unjudged=int(table.unassigned_unjudged_objects.iloc[choice].sum()),
                **core.forecast(rows,judges,settings['prices'],cfg['uncertain_or_disputed_cell_fraction'],cfg['retry_fraction'])))
    pd.DataFrame(micro).to_csv(report / 'minimum_feature_first_pilot.csv', index=False)
    sys.path.append(str(core.ROOT / 'artifacts/isc_cleanroom_20261122_v1/venv/lib/python3.11/site-packages'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(14,6),layout='constrained')
    for ax,condition in zip(axes,cfg['primary_conditions']):
        part = primary[primary.condition.eq(condition) & primary.judges.eq(1)]
        curves = neighbor_curve_rows(part)
        for batch,group in curves.groupby('batching'):
            group = group.sort_values('coverage')
            ax.plot(group.coverage*100,group.expected_usd,marker='o',label=f'A: {batch} features/request')
        points = part[part.method.eq('B') & part.batching.astype(str).eq('50')]
        ax.scatter(points.coverage*100,points.expected_usd,marker='s',color='#a34c3c',label='B: 50 objects/request')
        for r in points.itertuples(): ax.annotate(r.feature_scope,(r.coverage*100,r.expected_usd),xytext=(4,4),textcoords='offset points',fontsize=8)
        ax.set(xlabel='Eligible missing cells covered (%)',ylabel='Expected USD (surrogate)',title=condition,yscale='log')
        ax.legend(fontsize=8)
    for ext in ['png','pdf']: fig.savefig(report / f'cost_coverage.{ext}',dpi=180)
    plt.close(fig)
    budget = json.loads((output / 'ledger_after.json').read_text())
    runtime = json.loads((output / 'runtime.json').read_text())
    checks = pd.read_csv(source / 'token_count_validation.csv')
    lines = ['# V6 Completion: Compact Cost Comparison','',
        'Offline forecasts only: no paid calls, matrix edits or training. Unique coverage is potential missing associations evaluated, NOT positive yield or recall. Primary inventories retain all350 original objects.',
        '', '| Inventory | Method | Scope / k | Batch | Judges | Missing cells | Coverage | Initial calls | Expected USD | Capped upper USD |',
        '|---|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in selected.itertuples():
        lines.append(f'| {r.condition} | {r.method} | {r.feature_scope+" k"+str(r.k) if r.method=="A" else r.feature_scope} | {r.batching} | {r.judges} | {r.unique_unassigned_unjudged:,} | {r.coverage:.2%} | {r.base_requests:,} | ${r.expected_usd:.2f} | ${r.upper_usd:.2f} |')
    lines += ['', '## Minimum Pilots','',
        'A: saved100-feature prevalence-stratified selection, k5,25 features/request,one initial judge. This tests targeted opportunity yield; repeated judges and smaller batches should be audited on a limited overlap before scaling.',
        'B: the PRD100-feature pilot is fully costed above. A smaller10-feature stratified,50-object-batch first step is also costed below for the limited remaining budget; it is not enough to establish overall accuracy or replace the larger pilot.',
        '', '| Inventory | Features | Judges | Distinct cells | Expected USD | Capped upper USD |',
        '|---|---:|---:|---:|---:|---:|']
    for r in pd.DataFrame(micro).itertuples():
        lines.append(f'| {r.condition} | 10 | {r.judges} | {r.unique_associations:,} | ${r.expected_usd:.2f} | ${r.upper_usd:.2f} |')
    lines += ['', f'Remaining project budget is ${budget["remaining_usd"]:.6f}, including outstanding reservations; none spent here. A favorable expected estimate is not authorization to exceed a conservative reservation cap. Pilots across inventories share the same remaining balance, not a fresh balance each.',
        '', '## Interpretation and Scaling','',
        'A trades coverage for targeted candidates. B can cover the full unknown matrix, but includes already assigned cells, may repeatedly label correlated properties/objects, and cannot be presumed equivalent to individual judging. No current cross-object gold judgments establish positive yield, missed-positive recall, or batching accuracy.',
        'For targeted scaling, provisionally use A k10-20 with25 features/request. For broad shared-feature recovery, provisionally use B50-object batches over features already present in>=2 objects, then consider all features only if pilot yield and batching checks justify it. The >=4 subset is cheaper but deliberately excludes singleton and two-/three-object features; it cannot answer whether those features could become shared. These are conditional engineering recommendations, not empirically optimized scientific rules.',
        'Full350/category batching saves repeated prompt overhead but increases list-wise interference and incomplete-output risk. Require exact ID coverage, independent order/batch-size overlap checks, invalid/uncertain rates and positive yield from a separately authorized pilot. Three same-model draws are potentially correlated, not three independent sources of truth. Do not interpret omitted objects as negatives.',
        '', '## Accounting Caveats','',
        'Official Luna rates checked2026-12-08: input .10/M,cache-write .125/M,output .50/M. Reuse existing conservative input .125/M; no discounts. [Official pricing source](https://developers.openai.com/api/docs/models/gpt-6-luna). Future prices/capabilities require re-verification.',
        'Expected costs include synthetic complete-output GPT2 surrogate token counts,256 assumed reasoning tokens/request,20% per-cell uncertainty/dispute, whole-request adjudication probability1-.8^n, and2% retries. Cell independence is an unverified scenario. Dependence-sensitive cost bounds are separate columns. Upper costs use actual UTF8 payload byte bounds,max1024 reasoning-token reserve,capped output,every batch adjudicated and one possibly charged retry per phase. Reasoning is included in the output cap,not charged twice.',
        'The existing700-token output setting must not be reused for these multi-cell responses. Exact Luna input counts and structured-schema support have NOT been tested online; legacy16000-input-ceiling warning counts are saved. GPT2 tokenizer warnings about1024-token sequences do not imply truncation: only the tokenizer is used,never a GPT2 forward pass.',
        f'Local complete analysis: {runtime["seconds"]:.1f}s, peak process RSS {runtime["peak_process_rss_bytes"]/1e9:.2f}GB. Object embedding cosine matrix is350x350; no full feature-feature retrieval needed. {len(checks)} actual-payload byte checks passed; additive GPT2 surrogate error range {int(checks.surrogate_error.min())} to {int(checks.surrogate_error.max())} tokens. These errors and tokenizer mismatch remain forecast uncertainty.',
        'Rate-limit lower-bound and10s-latency/16-worker time scenarios are unmeasured network assumptions in the main table. They are not promised runtimes.',
        '', '## Files and Reproduction','',
        f'All{len(metrics)} configurations: ../{source.name}/cost_coverage.csv . Category sizes, original identities, exact feature/member aliases, packed candidate masks, neighbor ranks, object embeddings, prompts/schemas, synthetic token fixtures, read-only ledger snapshots and hash manifests are preserved in the V6 output directory.',
        'Use this review cost_coverage figure: unlike the inherited main plot,it keeps100-feature pilot points separate from full-neighbor curves. No existing result was overwritten.',
        'Reproduce with .venv/bin/python ISC-CI_LLM_validation/v6_completion_feasibility.py then .venv/bin/python ISC-CI_LLM_validation/review_v6_feasibility.py . Both are offline-only; see docs/iscci_semantic_retraining/V6_COMPLETION_FEASIBILITY.md.']
    (report / 'RESULTS.md').write_text('\n'.join(lines)+'\n')
    core.previous.io.freeze(report / 'manifest.json',dict(complete=True,no_paid_calls=True,
        sources={str(Path(__file__)):core.previous.io.sha(Path(__file__)),str(core.CONFIG):core.previous.io.sha(core.CONFIG),
                 str(source / 'manifest.json'):core.previous.io.sha(source / 'manifest.json')},
        files={str(p):core.previous.io.sha(p) for p in report.iterdir() if p.is_file()}))
    print('Completed V6 compact review:', report)


if __name__ == '__main__':
    run()
