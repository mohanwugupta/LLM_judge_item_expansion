# B: Information Preservation and Generalization

## Frozen Design

Governed by mega PRD Experiment 2.1C and the environment/computation interactions
PRD. Outcomes never select partitions, representations, decoder families or
regularization grids. Historical sources/configurations/artifacts are read only.

Primary environments are human-unified (full human350 semantic learning,
common228 evaluation) and V6 (matched277 learning, common228 evaluation).
Two independent feature partitions (draws 0 and 1) are used per family. The
study's third environmental matrix draw is not another feature draw. Paired
network seeds 0--3 are not independent feature interventions.

Four families, eight eligible features per partition:

- Prevalence stratified: seeded round-robin across positive-prevalence bins
  [0,.05), [.05,.15), [.15,.35), [.35,1]. Eligibility requires at least four
  positives and four negatives on common228.
- Coherent: eight randomly drawn features from one original numeric semantic
  task, selected without outcomes. This is a coherent subset, not removal of the
  complete task inventory. Original human task names are unverified and unnamed.
- Cross-category: eight seeded features supported in at least two frozen
  taxonomic categories. This operationalizes category bridging, not a validated
  contextual meaning classification or a selective causal intervention.
- Matched random: disjoint controls with the coherent subset's exact bin-count
  histogram. Exact prevalence, category structure and redundancy are reported,
  not claimed matched. Cross-category comparisons have no uniquely matched
  cross-category random control and remain stratified/descriptive.

This targeted design freezes 64 ISC40 fits, not a duration/architecture sweep.
There are no CI400 fits, behavioral tuning, paid calls or new semantic labels.
NOVA remains a targeted replication candidate; it is not declared infeasible.

## Exclusion and Information Access

Audit the entire known-object semantic plus auxiliary matrix. Exclude target
columns, exact duplicates, positive Jaccard >= .90 and complement Jaccard >= .90.
Agreement on abundant zeros is not similarity. Detect inverse encodings as well
as duplicate columns. Mask leaking size/category outputs and conservatively mask
ALL auxiliary name-output columns. The one-hot object INPUT remains native.
Retain zero auxiliary output slots to preserve the trainer's native 5+n layout;
the original full-vector BCE loss and ISC40 optimizer/schedule are unchanged.

Rebuild positive object/task pairs from permitted targets AFTER exclusion. Never
reuse pairs derived from heldout columns. The resulting change in positive-pair
exposure is intrinsic to excluding supervision, is recorded per partition, and
does not establish a pure target-value intervention with constant sampling.
Record excluded semantic columns, auxiliary masks, exclusion links, residual
maximum Jaccard/inverse-Jaccard/absolute phi, and final dataset fingerprint.
Genuine remaining statistical predictability is the phenomenon being tested.
These checks do not prove the absence of all linguistic or multivariate aliases.

All representation mechanisms use precisely the same excluded features:

- ISC64: permitted semantic and permitted auxiliary targets, native ISC40.
- PCA64/RP64: permitted semantic targets (native definitions, sensitivity only).
- SVD64: existing task-conditioned target Gram including permitted auxiliaries.
- PCA64_matched/RP64_matched: exactly the same permitted target matrix, task
  assignments and positive-pair distribution as ISC/SVD. Pair-count normalization
  is common. SVD uses the existing analytical sparse task-unfolding Gram, not an
  unweighted unrelated feature matrix. PCA centering is its declared mechanism.

Information-matched comparisons are primary. Width is always 64. Store input
fingerprints, seed and decoder parameter/exposure records. Raw high-dimensional
readouts are not silently compared as width-matched mechanisms.

## Decoder Evaluation

Freeze one five-outer/three-inner object-disjoint split plan per environment;
every representation, decoder and feature partition uses it. No decoder scaler,
regularization selection or fit sees an outer evaluation object's rows/labels.
Representations themselves learn the known object inventory: this is untrained
property recovery and object-disjoint decoder transfer, NOT unseen-concept
encoding. Feature selection and representation fitting are transductive over the
known inventory; they are not decoder preprocessing.

Common decoder families: ridge, L2 logistic and a small learned tanh MLP (16
hidden units, Adam .01, fixed 200 epochs, batches <=32, no early stopping).
Penalty grid [.1,1,10], identical paired initialization seeds and exposure across
representations. Select using inner validation Brier normalized by smoothed
INNER-TRAIN prevalence variance. Constant targets bypass fitting explicitly.
Known-object reconstruction uses a separate full-data fit at the median selected
penalty and is labelled in-sample. It is not pooled with OOF generalization.
Logistic iterations, MLP iterations, warnings, parameters and scaler means are
preserved. A fixed small MLP is not a guarantee of optimization convergence.

Report feature-wise Brier, balanced Brier, balanced accuracy, prevalence-normalized
Brier, skill over outer-training prevalence, AUROC/AP, clipped log loss,
calibration bias, 10-bin calibration and coverage. Undefined balanced metrics for
constant labels remain undefined, never zero. Bins include predictions equal to
one. Stratify by prevalence, numeric semantic task, category bridging/concentration,
redundancy, support surprisal (-log2 prevalence), query entropy and Bernoulli
variance. Support surprisal is not claimed to be exact mutual information.

Paired hierarchical bootstrap samples feature partitions, network seeds and common
objects (2,000 draws by shared configuration); feature sets are the intervention
units, not independent network replicates. Shared-defined complete cells only.
Incomplete replication is explicitly exploratory. Holm families are defined per
environment/metric over the three decoder families, four partition families and
three primary compression controls. Inspect coverage before inferential claims.

## Downstream and Trajectories

For heldout information, reuse the existing without-replacement episodic sampler
and exact posterior. Exact support memberships are supplied in both conditions;
compare exact versus reconstructed QUERY memberships under the SAME posterior.
Remove support objects from query scoring. This isolates application/recovery,
not inferred-context identification. It introduces no CI supervision on heldouts.
Report proper expected Bernoulli Brier/log loss plus excess over the exact oracle.

Historical native CI, learned-label explicit application and exact inference are
also compared on each reference's ORIGINAL supervised context inventory, separately
labelled `frozen_original_CI_supervised_inventory`. These are NOT evidence of
untrained property recovery and must not be directly contrasted against the
eight-target restricted-inventory experiment as if information access matched.

Use existing intermediate checkpoints only. Record source training loss when
available, missing-loss status otherwise; spectrum, effective dimension, rank,
norm, raw-semantic RDM agreement, all three decoders and membership recovery.
Missing snapshots are recorded; no new duration sweep is launched.

## Execution and Resources

`prepare()` is outcome-free and freezes targets, splits, exclusions and sources.
`jobs()` is list-of-dicts: `id, kind, environment, seed, directory,
new_native_fits`; new ISC40/decode entries add `partition, draw`; native fits add
`target_sha256, epochs, width`; decoders identify their `dependency`.
144 jobs = 8 frozen + 8 trajectory + 64 ISC40 + 64 heldout decoders.

`run(allow_training=False, ident=None)` defaults to frozen/available diagnostics.
The parent calls `run(allow_training=True)` only after shared preflight and source
freeze. B calls shared `verify()` before training-enabled execution. Native fits
and decoder fits acquire the common training lock; stage boundaries call shared
`budget()`. Parent process isolation limits native work to one heavy worker.

Before every new native fit, record width/pattern-based estimates; measure an
epoch1 native prefix with checkpoint/Adam/RNG state in the eventual fit directory.
Resume that prefix through 40 unchanged native epochs. Preserve five existing ISC
milestones 5/10/20/30/40 for trajectories, plus profiling epoch1. No CI checkpoints
are created. Native history is never discarded. Profile each new width using real
targets. Forecast from measured CPU, not an unrelated CI timing. Shared limits:
6 GB/process, 25 GB total study disk, 48 total study CPU hours. Runtime is unknown
before profiles; no fit has been launched by this implementation session.

Preparation's width-based checkpoint forecast: human 1,286,558,336 bytes and V6
4,696,954,880 bytes (about 5.98 GB total). Estimated per-fit working sets 444,654,320
and 857,516,104 bytes respectively. These are estimates, not measured RSS limits
or independent allocations within the shared budget. Decoder/CSV overhead is
additional. Actual prefix timings and shared accounting govern continuation.

Each real job writes its own atomic completion/hash record. Pending jobs remain
pending; they are not scientific stops. Resuming validates completed artifacts.
The parent owns frozen source hash verification and independent-workstream status.

## Reporting Contract

All tables below live under `REPORT/B/`. Parent owns figures and consolidated HTML.

| File | Columns / use |
|---|---|
| `reconstruction.csv` | `scope, environment, partition, draw, seed, representation, decoder, mode, feature, coverage, prevalence, prevalence_bin, brier, baseline_brier, brier_skill, balanced_brier, balanced_accuracy, prevalence_normalized_brier, auroc, average_precision, log_loss, calibration_error, calibration_bias`; task/category/redundancy/informativeness annotations. Figure 3: scope=heldout, mode=oof. Figure 4: scope=frozen or heldout separately, mode=oof, compare decoder=linear/nonlinear. |
| `query_diagnostics.csv` | `scope, environment, partition, draw, seed, representation, decoder, mode, episode, pathway, generating_feature, query_brier, query_brier_excess, query_log_loss, query_log_loss_excess, defined_query_objects, contexts, posterior_source, ci_supervision`. Figure 5: join aggregate accessibility by the condition keys; use pathway=reconstructed_memberships, scope=heldout, mode=oof. Exact memberships are the reference, not another fitted model. |
| `calibration.csv` | Condition keys above, `feature, bin, n, prediction, observed`. |
| `stratified_reconstruction.csv` | `scope, environment, partition_family, representation, decoder, mode, task_label_status, stratum, stratum_bin, mean_balanced_brier, mean_brier_skill, feature_count, feature_draw_count, seed_count, draw_count, score_rows, defined_balanced_brier_rows, defined_skill_rows`. Descriptive metadata-only subgroup means. |
| `decoder_convergence.csv` | `scope, job_id, environment, partition, draw, seed, representation, decoder, role, outer, inner, penalty, parameters, train_objects, target_features, constant_features, iterations, iterations_max, warning_count, warnings, optimization_status, interpretation`. One row per recorded fit, not one independent experiment. |
| `native_query_diagnostics.csv` | `environment, seed, representation, episode, pathway, scope, query_brier_excess, query_log_loss, contexts, ci_supervision`; original-inventory control only. |
| `learning_trajectories.csv` | `environment, seed, epoch, training_loss, training_loss_status, effective_dimension, rank, mean_norm, raw_geometry_spearman, checkpoint`. Accessibility rows are in reconstruction.csv with scope=trajectory and representation=ISC64_epochNNN. |
| `singular_spectrum.csv` | `environment, seed, epoch, mode, singular_value`. |
| `object_losses.csv.gz` | `environment, partition, draw, seed, representation, decoder, scope, object_id, brier, normalized_brier`; OOF object-level averages across the frozen target subset, source of paired uncertainty. |
| `paired_contrasts.csv` | `environment, partition_family, decoder, comparison, metric, difference, ci_low, ci_high, p_centered_bootstrap, holm_p, valid_bootstrap_draws, partition_draws, seeds, shared_objects, replication_status`. Positive ISC-minus-control Brier means ISC is worse. |
| `cost_estimates.csv` | `environment, partition, new_isc40_fits, objects, outputs, patterns, estimated_peak_bytes, estimated_disk_bytes, estimated_cpu_hours, requires_measured_profile_before_full_fit, method, no_ci_fits`. |
| `job_manifest.csv` | The listdict jobs contract above. |
| `RESULTS.md` | Actual numerical completed results, completeness counts, limitations. |
| `EXPERIMENT_2_1C_HELD_OUT_INFORMATION.md` | Same report fragment for the required experiment title. |

Uncomputed result tables are absent, not populated with fabricated outcomes.
Completed tables are rebuilt only from completed hashed job folders. `RESULTS.md`
distinguishes preparation, partial evidence and completed fits. A negative result
is scientifically useful; decoding failure is never a proof of absent information.

## Descriptive Strata and Optimizer Diagnostics

`stratified_reconstruction(frame)` uses feature metadata only. Fixed left-closed
boundaries: prevalence .05/.15/.35; redundancy Jaccard .5/.9; context-information
bits 1/2/4; downstream Bernoulli variance .05/.15/.225. Upper endpoints 1
(prevalence/redundancy) and .25 (variance) are included. Task-family names and
numeric task IDs are separate strata. Taxonomic-versus-cross-category is a JOINT
stratum: taxonomic features can bridge categories. Unknown original human task
semantics remain unknown, never silently non-taxonomic. Missing metadata gets a
separate bin. No thresholds depend on scores or empirical quantiles.

Aggregate separately by scope, environment, partition family, representation,
decoder, known/OOF mode and task-label provenance. Each feature/seed/draw score
has equal descriptive weight. Report unique features, unique (draw,feature)
units, network seeds, nonnegative intervention draws, total rows and finite-score
denominators. Diagnostic draw=-1 does not count as a feature draw. Missing or
nonfinite metrics are not zero-filled. These summaries add no inferential claims.

`decoder_convergence(records)` flattens existing JSON diagnostics without fitting.
Preserve exact iteration lists/warnings and fit roles. Nonlinear fits remain
`fixed_budget_convergence_unverified` (except entirely constant targets, which
bypass fitting). Logistic stopping before its 2000-iteration cap records optimizer
termination, not representation sufficiency. Inspect warning text; a warning is
not automatically numerical failure. Undertraining remains a possible explanation
for poor nonlinear performance.
