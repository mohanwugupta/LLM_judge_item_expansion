# Provisional V5: Offline Semantic Consolidation Feasibility

Full350-object Luna V3.1-B and V4-B inventories. No paid calls, merges, matrix edits or ISC retraining. Candidate retrieval is NOT semantic-equivalence adjudication.
## Scope and Model

15,145 exact unique descriptions are shared by the full inventories; V4 has14,737 active columns and408 zero-positive columns after source-only judging. All columns are included in full-inventory counts; active-only V4 is separately recomputed, including its own nearest neighbors.
Cached local all-MiniLM-L6-v2 revision c9745ed1d9f207416be6d2e6f8de32d1f16199bf,384D,float32,L2 normalized,CPU. Exact model/tokenizer hashes and library versions are in embedding_manifest.json. No text truncated; raw descriptions/negation/qualifiers preserved. Dependencies recovered from existing cached wheels with no downloads.
All upper-triangle cosine comparisons computed in bounded blocks; no self or reciprocal duplicates. kNN uses symmetric union, NOT mutual-only retrieval. Threshold comparisons are>=; ties in nearest rank break by feature index. Full below-.60 non-neighbor pairs need not be stored to recover any requested count.

## Exhaustive Candidate Counts

| Cosine >= | Unique pairs | One-pass scenario USD | One-pass byte-bound USD |
|---:|---:|---:|---:|
| 0.60 | 196,181 | 33.74 | 105.31 |
| 0.70 | 64,344 | 11.07 | 34.54 |
| 0.75 | 38,167 | 6.57 | 20.49 |
| 0.80 | 22,652 | 3.90 | 12.16 |
| 0.85 | 12,786 | 2.20 | 6.87 |
| 0.90 | 6,004 | 1.03 | 3.22 |
| 0.95 | 1,631 | 0.28 | 0.88 |

All k3/5/10/20 counts, threshold intersections, selective adjudication/retry scenarios, optional three-judge scenarios and worst-case bounds are in retrieval_costs.csv. Each config has its own pair membership recoverable from cached pair tables (a,b,cosine,min_rank).

## Budget and Token Qualifications

Existing ledger: cap$87.81508975, settled$84.08609187, uncertain reservations$0.08752538, uncommitted$3.64147250. Ledger read-only before/after; no releases, new authorization or spending. Feasibility is not permission to spend even when a scenario fits.
Actual proposed prompts/schema and example Responses payload are saved. Budget bounds use the existing conservative UTF8-payload-bytes+256 framing policy for every actual candidate. Cached GPT2 BPE supplies ONLY an offline surrogate token estimate; it is NOT Luna tokenization. Exact provider input counts cannot be obtained offline.256 actual full-payload tokenization checks validate the additive estimate; errors are exported. Paid execution would still require the original provider-count reservation controls.
Recorded rates (not live-verified): input upper$0.125/million, output$0.5/million. No cache discounts. Planning assumptions:160/200 output tokens,20% escalation,2% retries; these are NOT measured V5 usage. Strict bounds use512/700 output caps, schema-bounded prior responses, all pairs escalated and both stages retried once. Output caps include reasoning; no double counting.

## Singletons and Hypothetical Gains

Raw retrieval counts report singleton features with partners covering another original object. The conservative proxy requires cosine>=.90 and no detected polarity, qualifier, opposition, number or part-term mismatch. It STILL cannot verify equivalent scope/specificity. Rule flags are lexical screening signals, not complete contradiction detection or final decisions.
singleton_coverage_opportunities.csv gives one-edge union opportunities (>=2,>=3,>=4 objects). They are conditional upper opportunities, NOT predicted true equivalence counts. True gains may be zero. No automatic transitive closure is used. Conditional disjoint-pair scenarios illustrate inventory reduction IF every selected edge were confirmed; no matrix is created and no feature is merged.
Remaining ambiguities require an independently evaluated semantic-equivalence judge. Preserve negation, qualifiers, part/whole scope, quantity and specificity; do not merge merely because descriptions are topically close or apply to the same object. Human behavioral outcomes never choose retrieval thresholds.

## Reproduction

`.venv/bin/python ISC-CI_LLM_validation/v5_semantic_feasibility.py`
Requires the locally cached model snapshot and offline dependencies listed in dependency_versions.json. The program exposes no paid execution stage. Embeddings and pairs are cached and hash recorded; all original input hashes checked after analysis.
