# V6 Completion: Offline Feasibility

## Scope

This is a cost and retrieval-opportunity analysis, not a completion run. No paid
API calls (including provider token counting), feature edits, ledger mutations,
or ISC/ISC-CI training are permitted or performed.

Use the completed full-350 Luna V3.1-B inventory and all seven final V5
consolidation variants. Primary comparisons are raw V3.1-B and provisional
bidirectional-NLI V5. The additional V5 variants are sensitivities, not a
selection based on human performance. Existing source IDs, exact descriptions,
all consolidated aliases, and original membership remain recoverable.

Final calculation outputs:

- `ISC-CI_LLM_validation/artifacts/semantic_retraining_v6_feasibility_20261208_v2/`
- `ISC-CI_LLM_validation/reports/semantic_retraining_v6_feasibility_20261208_v2/`

V1 was an interrupted startup/development run with no completed report, provider
requests, or scientific-matrix changes. V2 adds directly costed neighbor pilots,
cell-correlation sensitivity, and reuses the raw Boolean matrix during provenance
reconstruction rather than repeatedly allocating it.

## Main Results

The compact report and authoritative figure are in
`ISC-CI_LLM_validation/reports/semantic_retraining_v6_feasibility_20261208_v2_review_v1/`.
The main plot mixed A pilot and full-pool points in the same curves; the
separate review figure corrects that presentation without overwriting data.

One initial judge, including nominal adjudication/retries. A uses25 features per
request; B uses50 objects. Coverage is eligible missing cells, not positive yield.

| Inventory | Method | Scope | Missing cells | Coverage | Expected USD | Upper USD |
|---|---|---|---:|---:|---:|---:|
| Raw V3.1-B | A | k5 | 87,692 | 1.66% | 3.33 | 22.87 |
| Raw V3.1-B | A | k10 | 169,206 | 3.20% | 6.37 | 43.59 |
| Raw V3.1-B | A | k20 | 326,662 | 6.19% | 12.25 | 83.73 |
| Raw V3.1-B | A | k50 | 805,020 | 15.25% | 30.08 | 205.41 |
| NLI V5 | A | k5 | 77,097 | 1.74% | 2.97 | 20.42 |
| NLI V5 | A | k10 | 147,384 | 3.33% | 5.62 | 38.49 |
| NLI V5 | A | k20 | 281,077 | 6.34% | 10.65 | 72.85 |
| NLI V5 | A | k50 | 690,432 | 15.58% | 26.07 | 178.09 |
| Raw V3.1-B | B | All | 5,279,757 | 100% | 199.21 | 1,294.46 |
| Raw V3.1-B | B | Prevalence>=2 | 821,980 | 15.57% | 31.20 | 202.70 |
| Raw V3.1-B | B | Prevalence>=4 | 205,095 | 3.88% | 7.86 | 51.10 |
| NLI V5 | B | All | 4,431,460 | 100% | 167.27 | 1,086.97 |
| NLI V5 | B | Prevalence>=2 | 834,317 | 18.83% | 31.68 | 205.89 |
| NLI V5 | B | Prevalence>=4 | 212,558 | 4.80% | 8.16 | 53.01 |

All1,344 configurations are saved, including all completed V5 variants,
name-only embedding sensitivity and one/three judges. Three-judge NLI V5 k10/A25
costs11.49 expected/77.89 upper; full NLI V5/B50 costs343.26/2215.29. Repeated
judges multiply requests, not unique coverage.

Batching reduces A overhead: raw k10 individual judging costs48.28 expected,
versus10.48/6.37/4.84 for10/25/50-feature batches. This is not evidence that
50-feature batching is equally accurate. Full NLI V5 B costs132.67/207.19/167.27/
149.97/201.49 for350/25/50/100/category batches. The350-object request has about
21,548 surrogate input tokens and exceeds the existing16,000-token controller
ceiling. Category batches contain19-32 objects across13 source categories.

**Recommendation:** begin with A k5/25-feature batches, then conditionally scale
to k10-20;50-feature batching is cheaper if pilot agreement/completeness holds.
For broad recovery, pilot B50-object batches, then consider100-object batching
if ordering/batch-size checks pass. Neither approach has measured positive yield
or missed-positive recall. At matched coverage, dollar efficiency is not
dramatically different: A is cheaper in total largely because it asks fewer
questions. B prevalence>=2 cannot test singleton features becoming shared.

Current budget:87.81508975 cap,84.086091875 settled,.087525375 reserved,
3.6414725 remaining. No budget amendment or release of uncertain charges.
A's100-feature/k5/25-batch pilot costs.15-.16 expected/1.37-1.39 upper,
covering1,602 raw or1,712 NLI V5 missing cells. B's100-feature pilot evaluates
35,000 distinct cells and costs1.32 expected/8.55 upper with one judge, or
2.70/17.42 with three. It does not fit the remaining conservative budget.

A smaller10-feature stratified B first step costs about.13 expected/.85 upper
with one judge, or.27/1.74 with three. For NLI V5 only, A100/one judge plus
B10/three judges has a combined upper estimate3.13, below the remaining3.64.
This is an affordable smoke/mechanistic pilot, not a powered validation study.
Both inventories or the full100-feature B pilot need a separately approved
budget. No calls were launched; an estimate is not authorization.

Full calculation:230.84s,peakRSS0.955GB; both object embedding views took.535s.
All232 complete-payload checks matched the byte bounds and additive GPT2 counts
exactly. GPT2/Luna mismatch and hypothetical reasoning/uncertainty rates remain.
Name-only vs name+category neighbor overlap averages46.9%,46.8%,45.0%,57.5% at
k5/10/20/50. Retrieval is metadata-sensitive; neither view's accuracy is known.

## Methods

V6-A encodes the 350 original object names plus original category metadata using
the already cached MiniLM-L6-v2 model. A name-only embedding view provides a
sensitivity because the original category metadata is sometimes inaccurate.
Neither embedding uses human judgments, original ISC trained activations, or
generated feature text. Both are pretrained-language-model retrieval proxies,
not measured human semantic similarity. All texts, original identities,
automated identity notes/uncertainty, model hashes, and neighbors are saved.

For k=5,10,20,50, each target pools its directed neighbors' positive features.
Candidate masks exclude existing assigned positives and explicit verified
negatives. Reciprocal object neighbors are not interchangeable: (object,feature)
is the unique evaluation unit. Repeated sources and neighbors cannot duplicate
that unit. No candidate is assigned a new positive merely because it was
retrieved. Candidate masks are packed NPZ files; feature indices refer to the
saved per-condition `feature_inventory.csv` and object indices to
`original_objects.csv`.

The prior Luna V4 source-only collection is **not** a full cross-product judgment
matrix. Only completed source judgments with score exactly zero and no audit
flag count as explicit negatives here. Missing generation or missing judgment
is unknown. A consolidated concept is negative only when **every member** has
explicit negative evidence for that object. Existing generated positives can
conflict with the source-only negative audit; these conflicts are counted and
preserved, not silently resolved or used to rewrite matrices.

V6-B evaluates one exact property over all 350 objects, in one list, contiguous
25/50/100-object batches, or original-category partitions. These batches partition
the original IDs exactly once per feature. Each condition tests all features,
prevalence >=2, prevalence >=4, and a reproducible 100-feature pilot.

Pilot selection round-robins five prevalence strata: 1,2,3,4-9,>=10, with fixed
seed 20261208 and deterministic depletion/reallocation for sparse strata. Pilot
IDs and actual prevalences are saved. The A pilot intersects that same selection
with the neighbor candidate masks; B evaluates the selected features over the
whole domain. These pilot coverages are deliberately different.

All A and B variants have one- and three-judge forecasts. Three means three fresh
initial requests with no shared prior evidence, **not proven statistically
independent judgments** from the same model. Unique coverage never triples.

## Prompts and Completion Validation

Actual proposed system prompts live in:

- `configs/v6_neighbor_completion_prompt.txt`
- `configs/v6_feature_first_prompt.txt`
- `configs/v6_adjudication_prompt.txt`

These retain negation, modality, qualifiers, specificity, part scope and logical
connectives. Uncertain object identity or conflicting provisional aliases must
remain uncertain. A uses compact request-local feature IDs with a persisted
mapping to original IDs; B retains original ISC object IDs. No prompt has access
to human behavioral outcomes or instructions to improve agreement with them.

The JSON response has a `judgments` array containing `id` and one status from
`positive`, `negative`, `uncertain` for **every** requested ID. Array cardinality
and enum membership are schema constrained. A separate validator rejects missing,
duplicated, or unexpected IDs: omission is never negative. Full example Responses
payloads, schemas, and explicitly synthetic all-uncertain output token fixtures
are saved. These fixtures are not scientific labels.

## Cost Definitions

Rates reuse the original Luna configuration. The official model page was checked
on 2026-12-08 and matches the stored standard input .10/M, cache-write .125/M,
cached-input .01/M, and output .50/M rates. Use the existing conservative .125/M
input rate with .50/M output; assume no cache, Batch, Flex, regional or other
discounts. Source: [official Luna model page](https://developers.openai.com/api/docs/models/gpt-6-luna).
This verification does not guarantee future prices, provider usage, or unchanged
model capabilities when production is separately authorized.

Expected input tokens use the cached GPT2 tokenizer on serialized proposed
payloads with actual prompt, metadata and schema, plus the existing framing
reserve. Feature-fragment additive estimates are checked against complete
payloads and their error reported. These are **not exact Luna token counts**.
Conservative input bounds reuse the existing `count_payload` byte-plus-framing
utility. Expected output uses complete synthetic JSON token lengths plus an
assumed 256 reasoning tokens. The output cap is full synthetic JSON UTF8 bytes
plus 1,024 reasoning tokens. That is a cost bound if enforced, not a promise of
complete output before the cap. No separate reasoning double charge is added.

Expected escalation assumes a disputed/uncertain probability .20 per cell and
whole-request adjudication. Nominal request probability is `1-.8**n`, assuming
independent cell outcomes. That assumption is unverified: additional columns
bound escalation with arbitrary dependence, from .20 to `min(1,.20*n)`.
This makes large-list adjudication close to universal in the nominal scenario.
Escalating only disputed cells could be cheaper, but is not silently substituted
for the whole-request procedure costed here.

Adjudication receives all initial responses (one or three) as fallible evidence.
Expected retry cost is 2% of both primary and adjudication requests. Conservative
upper cost assumes full capped output, maximum prior responses, adjudication of
every batch and one additional attempt for every primary/adjudication call.
Failures may be charged. No further fallback or unbounded retries are included.
All output-cap, uncertainty, retry and latency assumptions require pilot evidence.

`unique_associations` includes known cells re-evaluated by B. The additional-cell
coverage numerator counts only distinct unassigned, unjudged cells. Its
denominator is the entire condition's eligible missing matrix, not merely the
selected subset. A's requested associations are already filtered to this pool.
Keep those two coverage definitions separate.

The existing local input ceiling is 16,000 tokens, distinct from provider model
context capacity. Columns identify estimates and byte bounds crossing that
ceiling; exact provider counts and schema support must be checked before any
future collection. Larger requests require correspondingly larger output caps;
the previous 700-token per-judgment cap cannot simply be reused.

Wall-time columns are only planning scenarios: request-count/rate-limit is a
lower bound, and 10-second latency with 16 workers is an unmeasured scenario.
Large output lengths, throttling and retries can make real runs slower.

## Reproduction

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 \
OMP_NUM_THREADS=1 MPLCONFIGDIR=/private/tmp/iscci-compression-mpl \
.venv/bin/python ISC-CI_LLM_validation/v6_completion_feasibility.py

OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q \
  ISC-CI_LLM_validation/tests/test_v6_feasibility.py
```

Reuse the original full-domain inputs and published V5 artifact archive; restore
them before this analysis on another machine. Optional local model dependencies
are the existing V5 requirements/environment. The program exposes no live
collection command and imports no provider transport. Re-running a completed
analysis verifies source/output hashes. Read-only ledger snapshots before and
after must match; a forecast is not spending authorization.

The compact review is reproduced separately:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 \
MPLCONFIGDIR=/private/tmp/iscci-compression-mpl \
.venv/bin/python ISC-CI_LLM_validation/review_v6_feasibility.py

OPENBLAS_NUM_THREADS=1 .venv/bin/python ISC-CI_LLM_validation/audit_v6_feasibility.py
```

`semantic_retraining_v6_feasibility_20261208_v2_audit_v1/cost_tokens_expanded.csv`
also provides total expected and capped-upper input/output tokens, including
adjudication/retries, for every configuration. These reproduce the saved USD
totals. The independent audit verified131 source/output hashes,64 packed
candidate masks and monotonic k coverage,all1,344 token/cost rows,and the
unchanged ledger. Category sizes and neighbor-view overlaps are saved alongside.

For full-inventory scaling after a successful pilot, B100-object batches over
all features cost approximately149.97 expected/959.84 upper for NLI V5 with one
initial judge. B50 is the more conservative initial list-size choice;B100 is a
conditional cheaper scaling option,not an established scientific improvement.
The final choice requires exact provider counts and paid-pilot validity evidence
under separate authorization. These are no-production recommendations.

TDD evidence: RED missing module0.63s,then a failing missing-response exception
test; GREEN7 passed0.57s after returning ValueError for invalid structured
responses. Payload/coverage/dependence checks extended this to10 passed0.46s.
Review plot-filter RED0.51s -> combined11 passed0.65s. Token/candidate audit
RED0.47s ->13 V6 tests passed0.62s. The focused V5/V6 regression results are in
the scratchpad; this is not a full-repository-suite claim.
