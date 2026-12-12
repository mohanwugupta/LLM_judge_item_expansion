# Workstream D: Frozen Cross-Category Specification

This is an outcome-blind implementation of mega_prd.md Experiment 1.4 and the
implementation PRD Workstream D. Only CI context memberships change. No semantic
encoder fits, provider calls, historical modifications, ISC-only interventions,
combined interventions, or stage extensions are authorized here.

## Inputs And Domain

Use causal_study.sources() for V6, V5 source positives, K10 pool, original category
labels and common228 identities. Read NOVA277 from the same unified semantic
matrix registry. Encoders remain the four corresponding native ISC40 encoders
embedded in the parent's verified ISC64 V6/NOVA CI400 references. Freeze the
reference min4 common228 feature inventory and object order before intervention.
NOVA277 denotes encoder/source inventory, not a different behavioral domain.
Missing categories or identity mismatches stop preparation, never infer labels.

## Conditions And Magnitude

- D0: intact, reuse four existing native references per environment.
- D1cross: remove off-dominant-category memberships. Dominant category maximizes
  category-conditioned prevalence (count/category size); sorted category breaks
  ties. Select randomly within that prespecified mask, keeping every context at
  least size four and every object represented.
- D2matchedrandom: randomize the D1 removal mask with the existing finite swap
  kernel, restricted to removable original positives. Exact removed object and
  feature margins match D1. Independent draw seeds, not equilibrium claims.
- D3within: remove dominant-category memberships, targeting D1 per-feature
  removal counts, capped by eligibility/coverage. Report any matching shortfall.
- D4categoryconcentration: relocate assignments with increasing category
  concentration using degree-preserving two-edge switches. Do not preserve
  category-conditioned margins. Never call this removal.

Magnitude is lost original assignments, not accepted swaps: target the nearest
even integer to 10% of intact positive assignments (minimum two). All conditions
target the same loss count. Report additions, removals, Hamming changes, net
displacement and margins separately. D4 has two changed cells per lost edge;
it is secondary and cannot replace the removal-matched D1/D2 primary contrast.

V6 primary candidates preserve all V5 positives; new D4 edges must lie in the
frozen K10 pool. Removal cannot add out-of-pool edges. If a primary draw fails,
construct a separately named `relaxed_source_k10` offline sensitivity, explicitly
allowing source removal/out-of-pool relocation. Never silently replace primary
candidates or train relaxed candidates. Every draw reports actual source/K10
preservation even for relaxed candidates. NOVA has no V5/K10 restriction.

## Frozen Validity Gates

Three independent draws 0,1,2, paired network seeds 0,1,2,3. Base random seed
2026121400; environment/variant offsets fixed in code. No retries selected using
human outcomes. All thresholds live in policy() and are frozen in the manifest.

Adjusted bridge statistic is mean per-feature cross-category ordered-member-pair
fraction divided by the expected cross-category fraction for uniform sampling
without replacement from the labeled object inventory. Conditioning on feature
prevalence removes its trivial pair-count contribution. Also retain the existing
bridge-feature fraction, category entropy and category-conditioned prevalence.

Primary validity requires target loss count exactly, all contexts >=4, all objects
nonempty, binary original identities, no additions in removal conditions, exact
D1/D2 removed row/column margins, D1 adjusted bridge decrease >=0.05, D1 decrease
minus D2 decrease >=0.02, and >=25% of D1 removed assignments moved in D2 with
at least one accepted swap. Source/K10 constraints must hold when constrained.
No threshold is adapted after preparation. D3/D4 have their own magnitude,
eligibility and directional checks and do not gate a valid D1/D2 pair. Invalid
draws remain in the manifest with explicit reasons and are never fitted.
Fewer than three valid independent draws means incomplete primary replication,
even if valid remaining draws can be evaluated. Equal matrices across draws are
not independent environmental replications and invalidate the duplicate draw.

## Diagnostics And Inference

Record density, row/feature margins and deltas, category-conditioned prevalence,
bridge statistics, exact object co-membership, covariance change on a fixed
prevalence-stratified sample of <=384 feature pairs, effective dimensionality
from the object Gram matrix, context eligibility and uniform prior entropy.
No feature-by-feature dense covariance allocation is permitted.

Experience computes exact posteriors and query probabilities. Retain undefined
supports as undefined, including three-premise arguments unsupported by the
native one/two-shot generator. Exact posterior is not a claim of human optimality.
Sampler-generated fixed supports yield explicitly Monte Carlo expectations of
posterior entropy, query entropy and support-stratified inference. Evaluate both
each intervention's own support distribution and a fixed D0 distribution.
Native probes add posterior KL, Brier/excess, log loss/excess and calibration.

Use the original behavioral scorers, decision/LCA parameters and common228
stimuli. Task strata: cross-category and within-category induction, context
effects, nonmonotonicity, within-category similarity; thematic, asymmetry and
overall induction secondary. Preserve unclassified items rather than inventing
semantic labels. Continuous thematic predictions are retained.

## Primary Analysis And Execution

Only valid D1/D2 pairs enter native CI400 (width128, 1024 episodes/epoch, native
losses, four paired seeds). Maximum 48 new fits and 19,660,800 episodes; no D0
retraining. D3/D4 and relaxed candidates are offline. Parent preflight/profile
and frozen sources are prerequisites for run(); do not launch training here.
Shared training_lock() serializes neural fits, budget() checks every epoch and
before/after heavy work. Limits: 6 GB process RSS, 25 GB total, 48 CPU hours.

Paired cluster/draw/seed bootstrap reuses established statistical helpers with
balanced cells, shared-defined items, explicit maximum coverage, finite replicate
denominators and undefined inference guards. Network seeds never count as matrix
draws. Direct differences of task-specific D1-minus-D2 effects test specificity;
differences in significance do not. Holm correction excludes undefined tests
within prespecified environment/mechanism/metric families. Descriptive correlations
are not inferential conclusions. Report incomplete replication/coverage as stops.

prepare() constructs and freezes matrices/validity without behavioral evaluation.
jobs() returns list[dict] for the parent's deduplicated fit manifest. run() is
parent-invoked only and resumes hash-verified outputs and native Adam/RNG snapshots.
All artifacts are under OUTPUT/D and all reports under REPORT/D.

## Parent Integration And Data Contracts

`run(allow_training=False)` is the default. `run(allow_training=True)` verifies
the parent's frozen sources/code, then uses the shared training lock and budget.
Only checkpoints at epochs **2 and 400** are retained. D0 is represented in the
preparation registry, not as eight new fits in jobs(). jobs() returns list[dict]
with id, kind=`CI`, workstream=`D`, environment, family, variant, draw, seed,
matrix, matrix_sha256, reference, directory, checkpoint, epochs=400,
episodes=1024, width=128, encoder_fixed=true, primary_valid=true, reuse=false,
dependencies and frozen input source hashes. Completed primary jobs remain in
the list for stable deduplication; completion records govern execution skipping.

Observed source dimensions (read-only audit, 2026-12-11): common228 V6 has
3,758 contexts / 36,368 positive assignments; NOVA has 4,872 / 152,484. Native128
has 518,062 / 661,768 trainable parameters and 14,656 frozen parameters.
fit_cost() estimates 26,943,352 / 32,116,768 retained bytes per fit including
two Adam/RNG/checkpoint prefixes, final checkpoint and metrics allowance.
The 48-fit ceiling is about 1.42 GB of training artifacts, excluding matrices,
analyses and behavioral tables. These are serialization forecasts, not measured
CPU/RSS guarantees. The parent's profile gate and shared 25 GB ceiling govern.

Files under **REPORT/D** (empty generated tables retain headers):

- `RESULTS.md`: run-generated numerical fragment including measured validity,
  exact support summaries, primary contrasts, direct task interactions, stops
  and explicit untrained/undefined limitations. Parent may embed this verbatim.
- `validity.csv`: id, environment, family, draw, variant, matrix,
  matrix_sha256, valid, primary_valid, source_preserved, k10_preserved,
  bridge_drop, adjusted_bridge, net_displacement, target_displacement, hamming,
  removed, added, eligible_contexts, stop_reasons, removal_margins_exact,
  control_movement, bridge_separation. **Figure 7 source**. Only constrained V6
  or unrestricted NOVA valid primary rows may train; relaxed rows stay labeled.
- `matrix_diagnostics.json`: records keyed by id/environment/family/draw with
  all row/column margins, category prevalences, sampled covariance diagnostics,
  co-membership change, spectrum effective dimension and support estimates.
- `fit_manifest.csv`: id, kind, environment, family, draw, seed, matrix,
  reference, directory, checkpoint, epochs, episodes, width, encoder_fixed, reuse.
- `exact_probe_summary.csv`: environment, family, variant, draw, distribution
  (`own` or `common_D0`), support_stratum, total_supports, defined_supports,
  context_entropy_bits, query_entropy_bits, context_information_bits,
  exact_posterior, expectation. These expectation values are Monte Carlo.
- `coverage.csv`: environment, family, variant, draw, seed, mechanism, task,
  dataset, analysis_stratum, total_items, defined_items, human_observed_items.
  These are maximum-available cell counts, not shared comparison denominators.
- `task_contrasts.csv`: environment, mechanism (`exact`, `native`, `raw_overlap`,
  `weighted_overlap`), task, dataset, analysis_stratum, a=`D1cross`,
  b=`D2matchedrandom`, metric, difference, ci_low, ci_high,
  p_centered_bootstrap, holm_p, paired_items, matrix_draws, network_seeds,
  valid_bootstrap_draws, requested_bootstrap_draws, status,
  maximum_available_a, maximum_available_b, total_items, shared_coverage,
  replication_complete (and original paired utility diagnostics). **Figure 8
  source**. Positive differences are D1 minus D2 in the original metric, not
  automatically improvement. Mean prediction contrasts are scale dependent.
- `task_interactions.csv`: contrast columns plus reference_task,
  reference_dataset, reference_stratum, focal_paired_items,
  reference_paired_items, replication_complete and estimand. Only Pearson-r
  effects are directly differenced across tasks because native prediction and
  paper-statistic scales differ. Shared matrix/seed bootstrap indices and
  independent task-item resampling support the specificity contrast. This is
  the direct specificity source for **Figure 8**; do not subtract significance.
  Empty/undefined contrasts are not zero effects.
- `execution_status.json`: status, scientific_stops, trained_fits (completed or
  resumed job IDs), planned_fits, allow_training, maximum_fits, no_stage_extensions.
- `all_items.csv.gz`: original identities, stimuli, predictions/human,
  task/dataset, cluster_id/paper_selected plus environment/family/variant/draw/
  seed/mechanism/environment_id/analysis_stratum. Continuous thematic scores
  remain, and exact structurally undefined supports retain statuses.

Per-environment `offline/<id>/` preserves exact/static predictions, original
trial rows, scorer parity, own/common support diagnostics and posterior/query
arrays. `neural/<id>/` preserves original native items/trials/parity plus
`own_query_diagnostics.csv`, `common_D0_query_diagnostics.csv`, corresponding
calibration CSVs and probability arrays. Diagnostics retain unsupported probes
as missing and include posterior KL, Brier/excess, log loss/excess and Bayes risk.
Completion records hash child outputs as well as child completion records.

OUTPUT/D/preparation/manifest.json freezes policy, scientific sources,
matrices/validity decisions, attempted and actually valid draws per environment,
replication completeness and cost forecasts. OUTPUT/D/models/<job>/ retains
native resume signatures, weights, Adam/RNG and metrics. This module does not
own any root reports or shared pipeline files.

## Read-Only Feasibility Audit

The frozen constructor/gates were applied to all six real primary draws without
writing study or historical artifacts, training, or reading human outcomes.
Elapsed time: 15.62 seconds. Zero primary pairs passed: expected D jobs count 0.

| Environment | Draw | Target Loss | Actual D1 Loss | Adjusted Bridge Drop | D1/D2 Separation |
| --- | --- | --- | --- | --- | --- |
| V6 | 0 | 3636 | 2956 | 0.0294230686 | 0.0116517624 |
| V6 | 1 | 3636 | 2956 | 0.0294230686 | 0.0113696324 |
| V6 | 2 | 3636 | 2956 | 0.0294230686 | 0.0104518016 |
| NOVA | 0 | 15248 | 15248 | 0.0232511345 | 0.0067759392 |
| NOVA | 1 | 15248 | 15248 | 0.0230728740 | 0.0066904789 |
| NOVA | 2 | 15248 | 15248 | 0.0237158184 | 0.0072521043 |

V6 is capped by frozen source/eligibility restrictions below required magnitude;
NOVA achieves magnitude but fails the 0.05 bridge-drop and 0.02 separation gates.
These are scientific stops, not evidence that cross-category structure is
behaviorally irrelevant. No threshold or target was changed after this audit.
prepare() additionally retains separately named relaxed V6 candidates and records
duplicate-draw warnings; neither can silently rescue primary training.
