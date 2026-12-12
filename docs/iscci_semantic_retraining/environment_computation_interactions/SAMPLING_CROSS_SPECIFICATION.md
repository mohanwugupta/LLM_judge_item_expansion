# C6 Conditional Environment x Sampling Cross

## Frozen Scope

This is the targeted conditional cross permitted by PRD C6, not another study.
Freeze prepare() before any actual-V6 A5 training or new human-outcome selection.
Only B1 context draws0-2, the original frozen actual-V6 ISC64 representations,
and paired seeds0-3 are eligible: at most12 new native CI400 fits. Reuse actual
uniform, actual A5, and all12 B1 CI-only uniform references. No ISC retraining,
SVD, other sampling policies, new labels, responses or reference retraining.

Apply the exact saved actual-V6 A5_cross_category prior array, in unchanged
feature order, to every B1 context matrix. Do not recompute bridge weights from
nulls, renormalize subsets, or select favorable environmental draws. Validate
identical ordered object/feature IDs, positive normalized prior, and exact
equality of each B1-uniform checkpoint's frozen embedding to its paired actual
V6 reference. Preserve the native400 epochs,1,024 episodes and existing losses.

## Nonhuman Trigger

Both conditions must hold, without examining human predictions:

1. Absolute A5-minus-A0 exact posterior entropy shift is at least0.1 bit. Use
   the existing actual-V6 A/analytical summaries: exact posteriors averaged over
   the existing8,192 native-sampler episodes under each policy's own prior.
2. The actual-V6 A5 native-minus-uniform_native common_uniform excess-Brier
   contrast has absolute observed magnitude at least0.001 and a finite95%
   interval excluding zero. Use sampling_statistics.computational_intervals
   output, requiring all four matched seeds, all four available models, no
   undefined observed episodes, and a positive finite-bootstrap denominator.
   Excess-Brier differences equal Brier differences on this shared target bank.

The gate's direction is not selected: either signed effect qualifies. Zero at
either interval endpoint does not qualify. Ambiguous duplicate rows are errors.
Missing A outputs are awaiting_A, not an honest completed negative gate. Once A
is complete, freeze decision.json and hashes of completed nonhuman evidence.
If the gate fails, freeze not_triggered, train nothing and claim no new effects.

## Execution and Resources

Parent calls run(allow_training=True) only after all A-E workstreams and before
final reports. run() defaults to no training. prepare() only freezes inputs,
candidate identities and limits; it does not decide the gate or read human
outcomes. Require common source/code verification, passed common preflight and
profile gate, and completion of all A-E before any new prefix or full fit.

Use A.fit() unchanged with reference equal to the matching B1-uniform CI model;
its embedding is exactly the original V6 ISC. Use the existing sampling-prior
binding journal and native Adam/RNG resumption. Retain one measured two-epoch
prefix and binding before full training; never estimate speed from a zero-update
resume. A crash leaving an unmeasured prefix may use a different fresh candidate
for profiling, without adding conditions; if none exists, stop for explicit
resource attestation. Apply a2x timing allowance against remaining study CPU and
the frozen C-width storage estimate against remaining shared storage. The
6GB-process/25GB-study/48CPUh limits and single fit lock remain unchanged.
Finally-account current-process CPU on success, pending, refusal or exception;
no retrospective timing estimates or shared-counter resets.

New checkpoints live at OUTPUT/C_sampling_cross/models/<id>. A.evaluate() writes
its existing native/explicit/diagnostic outputs at OUTPUT/A/evaluation/<id>; each
such path is recorded explicitly in the new manifest. These are new leaf paths,
not additions to A's manifest, historical outputs or A/statistics. The only
optional A report regeneration is the already authorized stats.run() after A
completion when its paired computational table is not ready.

## Direct Interaction

Estimate (B1_A5-B1_uniform)-(actual_A5-actual_uniform). Do not infer interactions
from significance differences. Behavioral outcomes use original common228 item
scoring and decision parameters. Reuse C.interaction through the existing
sampling statistics helper and E's finite-inference policy. Canonicalize only
CSV roundoff against original human/item metadata; reject substantive mismatches.
Require exact draw0-2 and seed0-3 inventories, share item-cluster draws across
all four cells, and treat actual references as fixed, not three new matrices.
Report original paper statistics and Pearson correlations separately by task
and dataset. Preserve undefined statistics and shared/maximum coverage.

A.evaluate's common_uniform episode supports differ between actual and B1
matrices. Never pair those episode numbers as identical trials. For the direct
computational contrast, use one actual-V6 uniform episode bank (seed202612114,
512 episodes), identical support/query object IDs and actual-V6 exact targets
for every cell. Exclude supports from query losses. Reuse frozen-model scoring
and E's strict stable excess-Brier/log-loss diagnostics. Save this bank once
with immutable metadata and SHA; reload and verify it on resumption, never
rewrite its NPZ. This is a common-distribution diagnostic, not own-B1 accuracy.

## Outputs and Completion

OUTPUT/C_sampling_cross contains manifest.json, decision.json, profile.json,
common_bank.npz/json, completed per-cell scoring leaves and analysis_sources.json.
REPORT/C_sampling_cross contains interaction_estimates.csv, RESULTS.md and
status.json. CSV fields include outcome, task, dataset, metric, difference,
ci_low, ci_high, p_centered_bootstrap, holm_p, status, shared_items,
shared_coverage, maximum_available_items, environment_draw_ids, network_seed_ids,
and requested/valid/invalid bootstrap counts. Parent may include this fragment
and table in its C6 report. No plots or shared-pipeline edits are made here.

Terminal scientific statuses are evaluated or not_triggered. awaiting_A and
triggered_pending_fits are nonterminal and never receive a root completion
record. Write final report status before the root completion record, hashing
status and report files together. Cached completed runs verify frozen inputs,
gate evidence, scoring provenance and report hashes without redoing analysis.
