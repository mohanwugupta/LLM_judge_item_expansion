# Matched ISC40 -> ISC-CI Results

52 matched models and eight frozen released/reconstructed references. Stage1:350 objects,40 epochs. Stage2:original293-object convention, native context filtering and frozen400-epoch protocol.
The 40-epoch choice followed inspection of earlier training and human-triplet results: post-hoc sensitivity analysis, not preregistered confirmation.
Stage2 uses each model's own feature space; no cross-condition training grid. Features are context labels, not the33 Stage1 semantic task categories.
The released projection reuses13 original rows and includes27 aliases without independent semantic verification. It is preserved as release provenance, not new ground truth. Verified-object sensitivity results are separate.
Original zero padding, raw frozen sigmoid embeddings, scoring and external human trials are unchanged. Source-only zeros remain unjudged outside generated membership. Empty-object counts are in coverage.csv, not silently dropped.
Four paired semantic/downstream seeds per new condition. Released and reconstructed-reference downstream seeds share the same released semantic table; their seed uncertainty does not include independent semantic pretraining.

## Nonmonotonicity

| Condition | Argument-2 preference | 95% interval |
|---|---:|---:|
| released | 79.7% | 62.8%-95.6% |
| original_reconstructed | 78.8% | 70.6%-85.9% |
| Human ISC40 -> human ISC-CI | 49.4% | 40.0%-58.8% |
| Luna V3 A | 62.2% | 52.5%-71.3% |
| Luna V3 B | 63.1% | 54.7%-71.9% |
| Luna V3 C | 64.1% | 53.4%-75.3% |
| Luna V3.1 A | 59.7% | 50.0%-68.8% |
| Luna V3.1 B | 64.7% | 56.6%-72.5% |
| Luna V3.1 C | 64.1% | 56.2%-72.8% |
| V4 A - Original threshold (>0) | 66.9% | 57.8%-75.9% |
| V4 A - Stricter threshold (>=1) | 72.2% | 61.6%-82.2% |
| V4 B - Original threshold (>0) | 63.7% | 54.4%-72.5% |
| V4 B - Stricter threshold (>=1) | 60.6% | 51.6%-69.7% |
| V4 C - Original threshold (>0) | 60.3% | 52.2%-68.4% |
| V4 C - Stricter threshold (>=1) | 65.6% | 57.5%-74.1% |

## Three Evaluation Levels

| Condition | Input object RDM vs human | Frozen semantic RDM vs released | ISC-CI context RDM vs released | ISC-CI membership-logit agreement |
|---|---:|---:|---:|---:|
| Human ISC40 -> human ISC-CI | 1.000 | 0.697 | 0.760 | 0.647 |
| Luna V3 A | 0.075 | 0.172 | 0.300 | 0.308 |
| Luna V3 B | 0.048 | 0.110 | 0.315 | 0.298 |
| Luna V3 C | 0.021 | 0.138 | 0.276 | 0.279 |
| Luna V3.1 A | 0.096 | 0.175 | 0.315 | 0.319 |
| Luna V3.1 B | 0.445 | 0.264 | 0.417 | 0.334 |
| Luna V3.1 C | 0.213 | 0.170 | 0.342 | 0.322 |
| V4 A - Original threshold (>0) | 0.079 | 0.168 | 0.304 | 0.294 |
| V4 A - Stricter threshold (>=1) | 0.079 | 0.174 | 0.313 | 0.311 |
| V4 B - Original threshold (>0) | 0.441 | 0.236 | 0.393 | 0.342 |
| V4 B - Stricter threshold (>=1) | 0.441 | 0.236 | 0.391 | 0.345 |
| V4 C - Original threshold (>0) | 0.210 | 0.175 | 0.327 | 0.317 |
| V4 C - Stricter threshold (>=1) | 0.210 | 0.178 | 0.330 | 0.316 |

All original task statistics, CV mapping errors, seed/item intervals, paired contrasts and item predictions are exported. Human feature judgments and behavioral observations never revise feature matrices or training settings.
Representation comparisons use RDMs and predictions only: hidden-unit coordinates are not averaged or aligned across independent networks. No paid calls or new labels were needed.

# ISC-CI Feature Retention: Explicit Methods and Limitations

## Inherited Rule, Not a New Judgment Threshold

Stage 2 retains a binary feature column only when its positive-object count is
**greater than three**: at least four object rows must have value 1. This does
not mean four judges voted for a feature on one object, or that a judgment was
repeated four times. The count is across object rows after the Stage 2 inventory
has been selected, independently of how each individual cell became 0 or 1.

This criterion is documented in the authors' **released implementation and
checkpoint metadata**. In the original ISC-CI `data.py`, line 72 selects
`df.iloc[:, (df.sum(axis=0).values > n_obj_cutoff)]`; the released checkpoints
`models/1and2shot_isc-seed0.pt` through `seed3.pt` record `n_obj_cutoff=3`.
We have verified code and saved settings, not that the printed paper's prose
explicitly states this exact numerical cutoff.

The original human-data pipeline has a separate participant-count operation:
`data.py`, lines 35-37 binarizes human counts using `> n_rater_cutoff`, with
`n_rater_cutoff=3` in the released checkpoints. That first operation counts
humans who produced a feature for one object; the second counts objects with
positive binary assignments. These are distinct criteria.

Luna's existing binary matrices receive **no human participant-count cutoff**.
For V4, the already frozen score >0 / score >=1 rules determine individual cell
assignments; the >3-object rule subsequently determines which columns can be
sampled as ISC-CI contexts. Judge counts, ordinal score thresholds, participant
counts and positive-object prevalence must not be described interchangeably.

## Where It Applies

The >3-object rule applies to **Stage 2 ISC-CI context selection only**. Stage 1
ISC retains its existing full semantic feature inventory. Consequently, a
matched source-to-source pipeline does not imply identical feature columns in
both stages. The human Stage 1 baseline still uses the original 350 objects and
2,541 semantic features; its Stage 2 baseline uses the released 293-object,
385-context human environment. Luna Stage 2 uses its own projected binary
features, filtered using the same positive-object prevalence rule.

The main comparison uses the original released 350-to-293 row projection. It
contains 13 reused original semantic rows and 27 names without independently
verified semantic crosswalks. The threshold therefore counts **293 named object
rows**, not necessarily independent original semantic concepts. For Luna we
also report how many retained contexts meet the cutoff only because of released
row reuse. The primary rule is not silently changed to count unique source IDs.

## Why This Must Be Revisited

Sparse source-only feature generation can produce many narrow, object-specific
or differently phrased features. Requiring prevalence across four object rows
can exclude most of those columns and favor broadly shared features. Objects
can be left with no retained positive contexts; they are reported and retained,
not silently removed or assigned fabricated positives. Unjudged source-only
zeros remain a limitation of the supervision.

Thus reproducing this implementation choice preserves an aspect of the released
procedure, but does **not** establish that the cutoff is scientifically optimal
for LLM-generated matrices, that every excluded feature is uninformative, or
that inherited preprocessing is neutral across human and LLM feature sources.
The investigator explicitly flagged this choice for reconsideration on
2026-12-07. Results must report pre/post feature counts, retained fractions for
Luna, empty-object counts, and the rule's provenance.

For a future sensitivity analysis, specify prevalence rules and any necessary
support/query-sampling changes before examining additional behavioral results.
Keep that analysis separate from the current release-matched comparison. Do
not choose a new cutoff by maximizing agreement with the current human tests.


## Observed Context Retention

| Condition | Luna features before Stage2 | Retained contexts | Retained fraction | Empty objects |
|---|---:|---:|---:|---:|
| Human ISC40 -> human ISC-CI | human baseline | 385 | not comparable | 0 |
| Luna V3 A | 36183 | 212 | 0.59% | 43 |
| Luna V3 B | 34376 | 154 | 0.45% | 52 |
| Luna V3 C | 30656 | 139 | 0.45% | 62 |
| Luna V3.1 A | 35177 | 158 | 0.45% | 39 |
| Luna V3.1 B | 15145 | 501 | 3.31% | 1 |
| Luna V3.1 C | 31168 | 258 | 0.83% | 19 |
| V4 A - Original threshold (>0) | 35177 | 152 | 0.43% | 41 |
| V4 A - Stricter threshold (>=1) | 35177 | 152 | 0.43% | 41 |
| V4 B - Original threshold (>0) | 15145 | 490 | 3.24% | 1 |
| V4 B - Stricter threshold (>=1) | 15145 | 489 | 3.23% | 1 |
| V4 C - Original threshold (>0) | 31168 | 249 | 0.80% | 19 |
| V4 C - Stricter threshold (>=1) | 31168 | 249 | 0.80% | 19 |
