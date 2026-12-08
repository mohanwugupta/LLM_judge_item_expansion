#!/usr/bin/env python3
"""Report illustrative assistant interpretations, never production merge labels."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from v5_semantic_feasibility import ROOT,PROJECT,config,locations,io


def main():
    output,report=locations();destination=report.with_name(report.name+'_interpretation_v1')
    if destination.exists():raise ValueError('Preserve existing interpretation; use a new version')
    specifications=ROOT/'configs/v5_example_interpretations.json'
    sourcefiles=[report/'manifest.json',report/'retrieval_costs.csv',report/'singleton_coverage_opportunities.csv',
        output/'v4_B_active/candidate_pairs.npz',output/'feature_inventory.csv',output/'ledger_before.json',
        output/'embedding_manifest.json',specifications,Path(__file__)]
    hashes={str(p):io.sha(p) for p in sourcefiles}
    catalog=pd.read_csv(output/'feature_inventory.csv').fillna('')
    lookup={text:i for i,text in enumerate(catalog.description)}
    pairs=pd.DataFrame(dict(np.load(output/'v4_B_active/candidate_pairs.npz',allow_pickle=False))).set_index(['a','b'])
    examples=[]
    for spec in json.loads(specifications.read_text()):
        i,j=sorted([lookup[spec['A']],lookup[spec['B']]]);pair=pairs.loc[(i,j)]
        examples.append(dict(a=i,b=j,a_id=catalog.iloc[i].feature_id,b_id=catalog.iloc[j].feature_id,
            A=spec['A'],B=spec['B'],cosine=pair.cosine,provisional_interpretation=spec['interpretation'],reason=spec['reason'],
            A_v4_objects=catalog.iloc[lookup[spec['A']]].v4_objects,B_v4_objects=catalog.iloc[lookup[spec['B']]].v4_objects,
            status='Illustrative assistant interpretation, NOT gold truth or a Luna judgment'))
    destination.mkdir();pd.DataFrame(examples).to_csv(destination/'illustrative_pairs.csv',index=False)
    costs=pd.read_csv(report/'retrieval_costs.csv');op=pd.read_csv(report/'singleton_coverage_opportunities.csv')
    full=costs[(costs.scope=='v3_1_B_full')&costs.method.eq('threshold')]
    active=costs[(costs.scope=='v4_B_active')&costs.method.eq('threshold')]
    selected=op[(op.scope=='v4_B_active')&op.method.eq('threshold')&op.threshold.eq(.9)].iloc[0]
    nn=costs[(costs.scope=='v4_B_active')&costs.method.eq('knn')]
    budget=json.loads((output/'ledger_before.json').read_text());embedding=json.loads((output/'embedding_manifest.json').read_text())
    scenario={};j=pd.read_csv(PROJECT/'artifacts/luna_v4_source_only_v3_1_ABC_20261202_v2/finalized/v4_source_v3_1_B_locked.csv',index_col=0).to_numpy()
    for label,source in [('v3_1_B_full',PROJECT/'artifacts/isc_stage1_luna_automated_20261123_v2/finalized/generate/v3_1_B_source_only.csv'),
                         ('v4_B_active',PROJECT/'artifacts/luna_v4_source_only_v3_1_ABC_20261202_v2/finalized/v4_source_v3_1_B_locked.csv')]:
        hashes[str(source)]=io.sha(source)
        x=pd.read_csv(source,index_col=0).to_numpy();counts=x.sum(0);match=pd.read_csv(report/f'{label}_conditional_disjoint_pairs.csv.gz')
        scenario[label]=dict(unverified_conditional_scenario=True,
            before_features=int((counts>0).sum()),after_features_if_all_selected_edges_confirmed=int((counts>0).sum()-len(match)),
            before_singletons=int((counts==1).sum()),after_singletons_if_all_selected_edges_confirmed=int((counts==1).sum()-match.prevalence_a.eq(1).sum()-match.prevalence_b.eq(1).sum()+match.hypothetical_union_objects.eq(1).sum()),
            before_ge4=int((counts>=4).sum()),after_ge4_if_all_selected_edges_confirmed=int((counts>=4).sum()-match.prevalence_a.ge(4).sum()-match.prevalence_b.ge(4).sum()+match.hypothetical_union_objects.ge(4).sum()))
    io.freeze(destination/'conditional_scenario_counts.json',scenario)
    lines=['# Provisional V5: Interpretation of Offline Feasibility','',
        '**This is not a consolidation run. No paid judgments, merged features, modified matrices or cognitive retraining.**',
        '', '## Feasibility','',
        f'All15,145 descriptions embedded in{embedding["seconds"]:.1f}s on the local CPU, with no truncation. One exhaustive114,677,940-pair pass plus kNN retrieval/token accounting took about8s. Per-scope timings are saved. This inventory is computationally manageable without approximate search.',
        'V3.1-B and full V4-B contain the same15,145 columns, so their all-inventory text-retrieval counts agree. V4 has408 all-zero columns; its14,737-active-feature scope is separately recomputed. Do not call a V4 zero-positive feature a confirmed absent property everywhere.',
        '', '| Threshold | Full-inventory pairs | Active V4 pairs | Active V4 one-pass scenario USD | Active V4 one-pass accounting bound USD |',
        '|---:|---:|---:|---:|---:|']
    for r in full.itertuples():
        a=active[active.threshold.eq(r.threshold)].iloc[0]
        lines.append(f'| {r.threshold:.2f} | {r.candidate_pairs:,} | {int(a.candidate_pairs):,} | {a.one_pass_scenario_usd:.2f} | {a.one_pass_reservation_bound_usd:.2f} |')
    lines += ['', '| k (no cosine cutoff) | Active V4 unique pairs | One-pass scenario USD | Accounting bound USD |','|---:|---:|---:|---:|']
    for r in nn.itertuples():lines.append(f'| {r.k} | {r.candidate_pairs:,} | {r.one_pass_scenario_usd:.2f} | {r.one_pass_reservation_bound_usd:.2f} |')
    lines += ['', f'Ledger uncommitted balance: ${budget["remaining_usd"]:.8f}, with all uncertain charges retained. No new authorization inferred. Tight retrieval is inexpensive as a planning scenario, but NONE of the enumerated complete configurations fits this balance under the all-escalated/all-retried single-judge bound. A future run must retain transactional budget stops, may require additional authorization, and must not interpret a low average-cost scenario as guaranteed completion.',
        'Costs use actual proposed prompts/schema, a cached GPT2 tokenization SURROGATE, and recorded historical rates. They are NOT exact Luna counts or live-verified prices. Offline byte+framing bounds follow the existing planning policy; they are not a provider-certified billing guarantee. Future provider counting and capability checks remain mandatory. Output and20% escalation/2% retry assumptions are unmeasured. Three-judge forecasts mean three first-pass calls plus selective adjudication, not a validated three-prompt scientific protocol.',
        '', '## Candidate Quality','',
        'Examples below are illustrative assistant interpretations, NOT gold-standard equivalence labels or saved Luna decisions. Representative random samples across every requested score range and lexical caution flags are also saved in the base report.',
        '', '| A | B | Cosine | Provisional interpretation |','|---|---|---:|---|']
    for e in examples:lines.append(f'| {e["A"]} | {e["B"]} | {e["cosine"]:.3f} | {e["provisional_interpretation"]} |')
    lines += ['', 'Negation and opposition can remain highly similar. The warm/cold-weather pair exceeds .96; venomous/not-venomous exceeds .91. Conversely, cannot-fly/flightless is a likely paraphrase that the lexical guard flags. Thus no cosine threshold or guard is an equivalence oracle. Degree/specificity differences survive above .95. Never turn this retrieval graph into automatic connected-component merges.',
        '', '## Cross-Object Opportunities, Not Validated Gains','',
        f'Active V4 has12,403 singleton features. At>=.90, {int(selected.retrieval_singletons_with_cross_object_candidate):,} have any retrieved cross-object partner; {int(selected.screened_singletons_with_cross_object_candidate):,} ({selected.screened_singletons_with_cross_object_candidate/12403:.1%}) survive the conservative lexical caution screen. Only{int(selected.screened_singletons_pair_union_ge4):,} have a single screened partner whose conditional union would cover>=4 original objects. These are retrieval-limited possibilities, not true-equivalence bounds or predicted successful merges; actual verified gains may be zero.',
        'The disjoint-pair illustration assumes EVERY selected screened edge is confirmed. It excludes transitive closure and writes no new matrix. Counts are in conditional_scenario_counts.json; reductions mix same-object wording redundancy and potential cross-object sharing, so a smaller inventory does not itself establish improved semantic coverage.',
        '', '## Recommended Next Decision','',
        'Semantic retrieval followed by explicit equivalence judgments is computationally feasible and plausibly costs only a few dollars for tight candidate sets. Full unfiltered kNN or broad .60 retrieval costs substantially more. k5 plus .90 retains almost all pairs in the .90 candidate pool for this embedding, but this is retrieval recall relative to a cosine rule, NOT semantic-equivalence recall. No retrieval rule has been optimized against human behavior.',
        'Before authorizing collection, freeze the equivalence protocol and its treatment of qualifiers, specificity, scope, polysemy, uncertain pairs and contradictions. A small automated pilot could assess response completeness/uncertainty and actual provider token use; the present analysis makes no paid calls and does not authorize that pilot. Any future consolidation must avoid assuming that pairwise equivalence judgments justify unrestricted transitive closure.',
        '', f'Base outputs: `{report}`. Embedding configuration/cache, pair arrays, prompt payloads and full per-configuration forecasts are preserved separately.']
    (destination/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    for p,h in hashes.items():
        if io.sha(Path(p))!=h:raise ValueError('Protected source changed while interpreting')
    io.freeze(destination/'manifest.json',dict(no_paid_calls=True,no_merges=True,sources=hashes,files={p.name:io.sha(p) for p in destination.iterdir() if p.is_file()}))
    print(destination)


if __name__=='__main__':main()
