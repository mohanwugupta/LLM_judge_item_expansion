# V6-K10: ISC40 to ISC-CI400

## Scope

Implementation of `PRD_V6_K10_FULL_PIPELINE.md`. Three new semantic conditions:
V5-NLI before completion, V6-K10 after completion, and a constrained randomized
completion. Each has four paired semantic seeds (0-3), followed by four matched
ISC-CI seeds under each of two context-retention rules. Total: **12 ISC models
and 24 ISC-CI models**, not a cross-condition training grid.

Original historical experiments are read-only. No feature generation,
applicability judging, paid API calls, threshold fitting, or architecture/epoch
selection is performed. The earlier investigator-selected 40-epoch setting is
retained as requested; this remains an exploratory comparison.

## Features, Labels, and Unknown States

All three conditions share the same 12,715 consolidated feature IDs across the
350 original objects. The completed matrix adds only the 50,495 explicitly
positive V6 judgments. Original positive, negative, uncertain, missing and
unjudged association provenance remains in the original state-code artifact.

The native binary objective is not changed to mask unknown cells: only assigned
positive presence is 1; negative, uncertain, missing and unjudged cells contribute
0. This preserves the established full-vector BCE procedure, but **zero is not
verified negative ground truth**. Synthetic positive cells in the random control
are null-model targets, not fabricated or overwritten applicability judgments.
No source matrices or judgments are modified.

Every exact canonical description has an existing automated final task ID.
These existing assignments are reused unchanged across all three conditions:
33 semantic categories plus the original three auxiliary tasks. No new
classification calls or missing-label cost authorization is needed. The label
audit preserves **544 alias-cluster conflicts, 5,075 uncertain canonical labels,
and 180 out-of-inventory flags**. We do not take a majority vote, resolve these
flags using human outcomes, or drop nonempty features. Classifications are
automated, not human-validated; sensitivity to classification uncertainty is a
remaining limitation, not an unannounced additional experiment.

## Density-Matched Random Completion

Start from the actual V6 added-positive mask and perform symmetric checkerboard
switches inside the frozen K10 candidate pool. Existing V5 positives cannot move.
Each switch preserves the number of additions per object and per feature exactly.

The original 293-row projection uses 280 unique Stage1 objects, including 13 row
reuses and 27 unverified name mappings. Swaps are restricted to object rows with
equal projection multiplicity, preserving projected feature counts. Features are
also stratified by projected prevalence (0, 1-3, >=4), and swaps remain within
these strata. Therefore both projected context inventories and row/column
positive counts match V6 exactly under **both** retention variants. This prevents
different retained matrix sizes from confounding the randomized comparison.

One fixed matrix uses seed 20261208, a target of 10 accepted switches per added
edge, and a maximum of 10 million proposals. The mixing trace, accepted proposals,
fraction of edges changed, and exact marginal checks are saved. Structural zeros
and degree constraints can lock edges; the finite chain is not claimed to be an
independent uniform sample over every feasible graph. Four model seeds do not
estimate uncertainty across independently randomized feature matrices.

A pretraining v1 preparation passed full/projected column checks but caught a
within-filtered-row mismatch. No models were trained on it. The final **v2**
adds the retention-stratum constraint and preserves the partial v1 preparation
without treating it as a scientific result.

## Stage1

Reuse the original ISC constructor and its actual `train` method: 350 objects,
64 hub units, 16 task units, 128 dependent units, biases, Adam learning rate .05,
batch64, full-vector BCE, and 40 epochs. Existing approved full-feature targets
and positive object-task sampling avoid the previously identified dropped-final-
feature parsing bug. Original 355 size/category/name auxiliary outputs remain.

Original metric callbacks have no effect on updates and include a known reversed
BCE logging argument. They are replaced only for logging by the established
batched true-BCE, semantic/auxiliary precision and recall diagnostics. Exact
native training-prefix parity is tested. Adam and Torch/NumPy RNG state are saved
each epoch; resume does not silently restart optimization.

All nonempty semantic features are retained. Changes in positive object-task
pattern counts and resulting optimizer-update exposure are reported rather than
compensated by changing epochs. Historical human models use the full original
350-object/2,541-feature dataset; the reduced ISC-CI data are not used for ISC.

Evaluation reuses the 234 original similarity trials, all four frozen stimulus
mappings, item/seed bootstrap utilities, and learned-hub RDM comparisons. Original
ISC control experiments reuse the released adaptation, scoring, output noise,
ANOVAs, human exclusions, and full-output targets. Their literal all-network
updates and partial bias transfer remain unchanged. The inherited 200-epoch
safety cap is not called convergence. Original RoundThings data have a different
object inventory and are not artificially matched to the 350 objects.

## Stage2

Each newly learned 64D sigmoid semantic table is frozen and projected using the
unchanged released 293-row convention. Two feature rules: projected prevalence
>=4, and all projected nonempty features. Widths remain128, training400 epochs,
1,024 episodes/epoch, batch128, Adam .001, task-loss weight .5. Original zero
padding, two support slots, averaging and downstream scoring are unchanged.

The established capped-support sampler uses distinct positive objects and zero
padding when a requested second positive is unavailable. It has exact episode/
RNG and training-prefix parity with the native sampler on eligible features.
The checkpointed trainer is reused from the capacity pilot without changing
width or exposure. Intermediate Adam/RNG checkpoints every25 epochs are retained
locally. Final checkpoints, training metrics, and frozen embeddings are published.

Fixed episode budgets mean more contexts dilute per-feature exposure and change
the effective one-/two-shot mix. These are part of this frozen comparison, not
grounds to extend epochs or increase width based on human results.

## Evaluation and Interpretation

Reuse all six original ISC-CI human task families and 18 task/dataset combinations;
the original qualitative simulations remain separate. Raw item predictions are
saved before aggregation and any supplemental cross-validated rating mapping.
Original scorer parity is required for each new checkpoint. Historical human,
released, reconstructed, V3/V3.1 and V4 results are reused from frozen caches under
their original protocols; no old models are retrained just for plotting.

The existing paired item/seed bootstrap and 266-verified-object sensitivity are
preserved. Original paper measures, auxiliary correlations/errors/directional
agreement, and argument2 preference are not conflated. Reliability/noise-ceiling
tables are reused or recomputed by the same original utilities. Seed-level RDM
and membership comparisons do not align or average independent hidden units.

The consolidated report contains the three evaluation levels, individual task
statistics, matched V6-minus-V5 and V6-minus-random comparisons, cutoff penalties,
and human-baseline gaps. Macro correlations are descriptive dataset averages,
not an overall fitted behavioral score. More human-like input geometry alone
does not establish behavioral recovery or a unique causal mechanism.

## Run and Monitor

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MPLCONFIGDIR=/private/tmp/iscci-v6-training-mpl
.venv/bin/python ISC-CI_LLM_validation/run_v6_training.py --stage preflight
.venv/bin/python ISC-CI_LLM_validation/run_v6_training.py --stage prepare
.venv/bin/python ISC-CI_LLM_validation/run_v6_full_study.py \
  --background --workers 2 --publish-when-complete
```

Artifacts: `artifacts/semantic_retraining_v6_training_20261208_v2/` under the
validation directory. Monitor `controller_status.json`, `status.json`,
`controller.log`, and per-job `logs/`. Model completion manifests and optimizer/
RNG checkpoints make the same commands resumable. Do not launch a duplicate
controller or edit frozen scientific sources while training is active.

Reports: `reports/semantic_retraining_v6_training_20261208_v2/` and the companion
`_consolidated_v1/` directory. Runtime profiles are saved before the longer jobs.
The controller stops on errors and preserves completed work; it never changes
scientific settings to get past a failed gate.

## Publication

The PRD explicitly requests publication of completed results. After all gates,
training and evaluations succeed, the controller synthesizes the numerical
report and invokes the publication helper. It publishes code/tests, methods,
figures, raw model predictions, label/randomization provenance, matrices and
final checkpoints through Git LFS. No credentials, API receipts, live budget
ledger or historical ledger backup are included. Intermediate ISC-CI optimizer
snapshots remain local to avoid publishing many redundant gigabytes.

Publication refuses to switch branches, reset/rebase/stash work, commit unrelated
staged changes, overwrite changed history, or exceed the configured safe archive
size. If repository/network permissions or remote changes block publication,
scientific results remain intact and publication is explicitly left pending.
No additional experiment, API collection or parameter sweep follows completion.

## CPU Evaluation Recovery

All 12 ISC and 24 ISC-CI final checkpoints completed on December 8. The subsequent
control-learning evaluation initially stopped because the released stimulus
factories auto-selected MPS while the control models explicitly used CPU.
No training checkpoint was lost or changed. The original frozen source files
and hash manifest remain unchanged.

The additive recovery wrapper scopes the original `data.set_torch_device`
selector to CPU for control stimulus generation, then restores it. Regression
tests verify exact stimulus values and unchanged NumPy/Torch random states.
The native control objective, stimuli, optimizer and scoring remain unchanged.
To resume only evaluations and reports (no retraining):

```sh
PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python -m semantic_retraining.v6_training_recovery --background
```

Append `--publish-when-complete` only with authorization to upload new raw
predictions and checkpoints; the user explicitly provided this authorization
for this study. Monitor `evaluation_recovery_status.json` and
`evaluation_recovery.log` in the study artifact directory. The recovery runner
verifies all completed checkpoint files before continuing and records the
device override and checkpoint hashes in `evaluation_recovery_provenance.json`.
The earlier stopped controller/watch status remains as historical evidence;
the recovery runner owns subsequent evaluation/publication status.
