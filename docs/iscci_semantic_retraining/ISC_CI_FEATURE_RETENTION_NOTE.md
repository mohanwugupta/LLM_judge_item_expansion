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
