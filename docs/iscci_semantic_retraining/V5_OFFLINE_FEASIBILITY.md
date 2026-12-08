# Provisional V5: Offline Consolidation Feasibility

Completed without API calls, feature merges, matrix edits, ISC retraining, or
budget amendments. All inputs use the full350 original object identities.

## Reports

- [Interpretation and representative pairs](../../ISC-CI_LLM_validation/reports/semantic_retraining_v5_feasibility_20261207_v2_interpretation_v1/RESULTS.md)
- [Numerical report](../../ISC-CI_LLM_validation/reports/semantic_retraining_v5_feasibility_20261207_v2/RESULTS.md)
- [All117 retrieval/cost configurations](../../ISC-CI_LLM_validation/reports/semantic_retraining_v5_feasibility_20261207_v2/retrieval_costs.csv)
- [Singleton opportunities](../../ISC-CI_LLM_validation/reports/semantic_retraining_v5_feasibility_20261207_v2/singleton_coverage_opportunities.csv)
- [Illustrative pair interpretations](../../ISC-CI_LLM_validation/reports/semantic_retraining_v5_feasibility_20261207_v2_interpretation_v1/illustrative_pairs.csv)
- [Figure](../../ISC-CI_LLM_validation/reports/semantic_retraining_v5_feasibility_20261207_v2/feasibility.png)

## Main Findings

15,145 unique exact descriptions embedded locally in10.6s. Exact blocked
cosine/kNN retrieval and token accounting took about8s per applicable inventory;
114,677,940 unique unordered comparisons in the full inventory. CPU/float64
cosine search; cached float32 normalized384D sentence embeddings. No sentence
was truncated. Pinned MiniLM revision, every model/tokenizer hash, library
versions and parameters are recorded. This is feasible on the local machine.

Full V3.1-B and V4-B share the same feature descriptions, so semantic pair
judgments can be reused across them; DO NOT add their duplicate cost rows.
V4 has408 all-zero columns after judging, leaving14,737 active features. Its
active-only nearest-neighbor search is recomputed, not incorrectly filtered
from the full-inventory top-k list. Threshold-only active pairs are a subset
of the full pool; nearest-neighbor scopes can differ.

| Cosine threshold | Full unique candidate pairs | One-pass planning USD | One-pass byte-accounting bound USD |
|---:|---:|---:|---:|
| .60 | 196,181 | 33.74 | 105.31 |
| .70 | 64,344 | 11.07 | 34.54 |
| .75 | 38,167 | 6.57 | 20.49 |
| .80 | 22,652 | 3.90 | 12.16 |
| .85 | 12,786 | 2.20 | 6.87 |
| .90 | 6,004 | 1.03 | 3.22 |
| .95 | 1,631 | .28 | .88 |

Active V4 unrestricted k3/5/10/20 symmetric-union pairs:
30,279 /50,014 /100,916 /204,852. Reciprocal pairs and self-pairs excluded.
Full-inventory k3/5/10/20 pairs are31,106 /51,409 /103,751 /210,567.
All k/threshold intersections and optional three-call/adjudication scenarios
are exported. k5+.90 retains99.1% of active V4's .90 cosine candidate pool;
that is NOT semantic-equivalence recall. Some likely paraphrases score below
.80, so tight thresholds cannot be recommended from cost alone.

## Meaning and Potential Gains

Likely paraphrase examples, related-but-distinct properties, negation and
specificity differences appear throughout the score ranges. `venomous` versus
`not venomous` scores .913; warm/cold weather wording .964. `It swims fast`
versus `It swims very fast` scores .977, preserving an important degree contrast.
Lexical caution rules also have false positives: cannot-fly/flightless is likely
equivalent despite a negation flag. Examples are provisional assistant
interpretations, NOT gold truth or Luna judgments.

At>=.90,2,152 of active V4's12,403 singleton features have a retrieved partner
associated with another object. After conservative lexical screening,1,729
(13.9%) remain;318 have a single screened partner whose conditional union
would cover>=4 original objects. The screen checks polarity, qualifiers,
opposition, quantities and part terms; it does NOT establish equivalent scope,
specificity, polysemy or meaning. True gains could be zero; missed equivalences
could exist outside this retrieval/screen. These are not semantic recall bounds.

A disjoint greedy-pair illustration, IF every selected screened edge were
confirmed, reduces active V4 from14,737 to12,142 features and singletons from
12,403 to9,729. Features with>=4 positives rise584->612. This is not an optimal
coverage solution or an upper bound; it shows that removing wording redundancy
need not massively expand shared-feature coverage. No connected components,
transitive merges, canonical features or new matrices are generated.

## Costs and Budget Safeguards

Actual proposed equivalence/adjudication prompts and strict response schema
are saved. Input estimates tokenize the actual serialized payload using a
locally cached GPT2 BPE surrogate; direct256-payload checks per retrieval pool
show zero additive-count error. These are NOT Luna token counts. They include
the existing256-token framing reserve. Exact provider counting is unavailable
offline and remains mandatory for any future paid execution.

Offline accounting bounds apply the existing UTF8-payload-byte policy to each
actual pair, with512/700 output caps including reasoning. Adjudication bounds
include schema-bounded maximum prior responses; full-panel bounds include three
priors. Bounds are conditional on the existing framing/accounting assumptions,
not provider-certified guarantees. Recorded November23 rates are input upper
$.125/million, output$.50/million, no cache discount; not live-verified pricing.
160/200 output tokens,20% escalation and2% retries are unmeasured scenarios.
Three-judge estimates mean three first-pass calls, not a validated three-prompt
scientific procedure. No paid collection code is exposed by this analysis.

Read-only ledger before/after: cap$87.81508975; settled$84.086091875;
reserved uncertain$0.087525375; uncommitted$3.6414725.468,736 jobs and state
counts unchanged. Reservations were NOT released. No enumerated complete
configuration fits this balance under all-escalated/all-retried bounds, even
though some one-pass/planning cases fit. No budget increase or V5 spending
authorization is inferred.

## Reproduction

Embedding cache:
`ISC-CI_LLM_validation/artifacts/semantic_retraining_v5_sentence_cache_20261207_v1/`.
Numerical caches/provenance:
`ISC-CI_LLM_validation/artifacts/semantic_retraining_v5_feasibility_20261207_v2/`.
Numeric candidate NPZ files store canonical a,b indices, cosine, minimum
directional rank, caution flags and per-pair token bounds. Indices resolve
through feature_inventory.csv, which includes text and original-object lists.
Embeddings remain separate from the scientific feature matrices.

This machine's dependencies were recovered from existing pip cached wheels,
without network or root .venv changes. The base environment supplies NumPy,
Pandas, Torch and sklearn. To restore the isolated optional dependencies offline:

```sh
.venv/bin/python ISC-CI_LLM_validation/recover_v5_cached_wheels.py
.venv/bin/python -m pip install --no-index --no-deps \
  --find-links /private/tmp/iscci-v5-wheelhouse-20261207 \
  --target /private/tmp/iscci-v5-deps-20261207 \
  -r ISC-CI_LLM_validation/requirements-v5-offline.txt
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python ISC-CI_LLM_validation/v5_semantic_feasibility.py
```

Pinned model and surrogate tokenizer snapshots must already be cached locally.
Never silently download replacements or present a surrogate as Luna tokenization.
Completed runs verify source/output hashes; changed protocols require new output
versions. v1 preserves an incomplete display/cache-format attempt; the complete
v2 uses NumPy caches and reuses verified sentence embeddings unchanged.

TDD RED missing analysis module; GREEN unit tests cover exact pair counts,
reciprocal/self exclusion, stable ties, caution preservation, no transitive
coverage claims, actual payload accounting, three-prior panel costs and read-only
ledger reservations. Combined tests12 passed2.58s. Source/output manifests
verified; plots visually inspected. No full sweep or paid pilot launched.

Final verification adds the cached-wheel recovery test:13 combined tests passed
2.14s, with the result saved in
`artifacts/semantic_retraining_v5_feasibility_validation_20261207_v1/offline_tests.json`.
A100-pair real-data cosine spot check has maximum error1.23e-15; canonical
pair caches have no self/reciprocal duplicates. Completed-analysis replay
verifies all source/output hashes without another embedding/search pass.
No ISC-CI behavioral improvement is inferred from these retrieval opportunities.
