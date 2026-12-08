# Provisional V5: Interpretation of Offline Feasibility

**This is not a consolidation run. No paid judgments, merged features, modified matrices or cognitive retraining.**

## Feasibility

All15,145 descriptions embedded in10.6s on the local CPU, with no truncation. One exhaustive114,677,940-pair pass plus kNN retrieval/token accounting took about8s. Per-scope timings are saved. This inventory is computationally manageable without approximate search.
V3.1-B and full V4-B contain the same15,145 columns, so their all-inventory text-retrieval counts agree. V4 has408 all-zero columns; its14,737-active-feature scope is separately recomputed. Do not call a V4 zero-positive feature a confirmed absent property everywhere.

| Threshold | Full-inventory pairs | Active V4 pairs | Active V4 one-pass scenario USD | Active V4 one-pass accounting bound USD |
|---:|---:|---:|---:|---:|
| 0.60 | 196,181 | 191,359 | 32.91 | 102.72 |
| 0.70 | 64,344 | 63,098 | 10.85 | 33.87 |
| 0.75 | 38,167 | 37,483 | 6.45 | 20.12 |
| 0.80 | 22,652 | 22,272 | 3.83 | 11.96 |
| 0.85 | 12,786 | 12,570 | 2.16 | 6.75 |
| 0.90 | 6,004 | 5,899 | 1.02 | 3.17 |
| 0.95 | 1,631 | 1,605 | 0.28 | 0.86 |

| k (no cosine cutoff) | Active V4 unique pairs | One-pass scenario USD | Accounting bound USD |
|---:|---:|---:|---:|
| 3 | 30,279 | 5.21 | 16.25 |
| 5 | 50,014 | 8.60 | 26.84 |
| 10 | 100,916 | 17.36 | 54.16 |
| 20 | 204,852 | 35.23 | 109.94 |

Ledger uncommitted balance: $3.64147250, with all uncertain charges retained. No new authorization inferred. Tight retrieval is inexpensive as a planning scenario, but NONE of the enumerated complete configurations fits this balance under the all-escalated/all-retried single-judge bound. A future run must retain transactional budget stops, may require additional authorization, and must not interpret a low average-cost scenario as guaranteed completion.
Costs use actual proposed prompts/schema, a cached GPT2 tokenization SURROGATE, and recorded historical rates. They are NOT exact Luna counts or live-verified prices. Offline byte+framing bounds follow the existing planning policy; they are not a provider-certified billing guarantee. Future provider counting and capability checks remain mandatory. Output and20% escalation/2% retry assumptions are unmeasured. Three-judge forecasts mean three first-pass calls plus selective adjudication, not a validated three-prompt scientific protocol.

## Candidate Quality

Examples below are illustrative assistant interpretations, NOT gold-standard equivalence labels or saved Luna decisions. Representative random samples across every requested score range and lexical caution flags are also saved in the base report.

| A | B | Cosine | Provisional interpretation |
|---|---|---:|---|
| They are usually made of metal | Usually made of ceramic | 0.645 | related_not_equivalent |
| lives in freshwater streams | It lives in water | 0.628 | related_not_equivalent |
| It cannot fly | It flies | 0.681 | potential_contradiction |
| short leg length | Has short legs | 0.752 | likely_paraphrase |
| often used for cooking | Used for stir-frying | 0.798 | related_not_equivalent |
| sounds reedy | makes a reedy sound | 0.809 | likely_paraphrase |
| It has a strong beak | It has a big beak | 0.861 | related_not_equivalent |
| They’re often eaten with rice | often eaten with rice | 0.894 | likely_paraphrase |
| can have seeds | It can have seeds | 0.919 | likely_paraphrase |
| venomous | not venomous | 0.913 | potential_contradiction |
| A bird that cannot fly | flightless bird | 0.803 | likely_paraphrase_guard_false_positive |
| It swims fast | It swims very fast | 0.977 | specificity_difference |
| Usually worn in warm weather | usually worn in cold weather | 0.964 | potential_opposition_not_equivalent |

Negation and opposition can remain highly similar. The warm/cold-weather pair exceeds .96; venomous/not-venomous exceeds .91. Conversely, cannot-fly/flightless is a likely paraphrase that the lexical guard flags. Thus no cosine threshold or guard is an equivalence oracle. Degree/specificity differences survive above .95. Never turn this retrieval graph into automatic connected-component merges.

## Cross-Object Opportunities, Not Validated Gains

Active V4 has12,403 singleton features. At>=.90, 2,152 have any retrieved cross-object partner; 1,729 (13.9%) survive the conservative lexical caution screen. Only318 have a single screened partner whose conditional union would cover>=4 original objects. These are retrieval-limited possibilities, not true-equivalence bounds or predicted successful merges; actual verified gains may be zero.
The disjoint-pair illustration assumes EVERY selected screened edge is confirmed. It excludes transitive closure and writes no new matrix. Counts are in conditional_scenario_counts.json; reductions mix same-object wording redundancy and potential cross-object sharing, so a smaller inventory does not itself establish improved semantic coverage.

## Recommended Next Decision

Semantic retrieval followed by explicit equivalence judgments is computationally feasible and plausibly costs only a few dollars for tight candidate sets. Full unfiltered kNN or broad .60 retrieval costs substantially more. k5 plus .90 retains almost all pairs in the .90 candidate pool for this embedding, but this is retrieval recall relative to a cosine rule, NOT semantic-equivalence recall. No retrieval rule has been optimized against human behavior.
Before authorizing collection, freeze the equivalence protocol and its treatment of qualifiers, specificity, scope, polysemy, uncertain pairs and contradictions. A small automated pilot could assess response completeness/uncertainty and actual provider token use; the present analysis makes no paid calls and does not authorize that pilot. Any future consolidation must avoid assuming that pairwise equivalence judgments justify unrestricted transitive closure.

Base outputs: `/Users/mg9965/Library/CloudStorage/Box-Box/ResearchProjects/FalseMemoryISC-CI/LLM_judge_item_expansion/ISC-CI_LLM_validation/reports/semantic_retraining_v5_feasibility_20261207_v2`. Embedding configuration/cache, pair arrays, prompt payloads and full per-configuration forecasts are preserved separately.
