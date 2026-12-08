# ISC-CI LLM Validation

## Latest Results and Sensitivity Run

See [December 7 results](../docs/iscci_semantic_retraining/RESULTS_20261207.md)
for the completed ISC40/matched ISC-CI comparisons and all human-task figures.
The separate [no-prevalence sensitivity](../docs/iscci_semantic_retraining/NO_PREVALENCE_SENSITIVITY.md)
retains singleton features without overwriting those results.

The separate [single-seed capacity/exposure pilot](../docs/iscci_semantic_retraining/CAPACITY_EXPOSURE_PILOT.md)
tests V4-B (>0), frozen ISC40 embeddings,128/512-dimensional ISC-CI layers and
400/1600 epochs. It does not change the production defaults or authorize a sweep.

## Current Production Default: ISC40 and Matched ISC-CI

The default `run_semantic_retraining.py` profile now uses full-domain40-epoch ISC
checkpoints and matched source-to-source ISC-CI only. No cross-condition grid or
new paid calls. See [FULL_DOMAIN40_MATCHED_ISCCI.md](../docs/iscci_semantic_retraining/FULL_DOMAIN40_MATCHED_ISCCI.md)
for commands, post-hoc epoch selection, original projection, context filtering
and evaluation. The >3-positive-object criterion is explicitly flagged for
revisiting; it is not a judge-count rule. Historical commands below require an
explicit `--profile native-isc`, `--profile archived-native`, or `--profile legacy`.

## Current Full-Domain Results

The full 350-object Luna V3/V3.1 and source-only V4 semantic training and original
ISC control-learning comparisons are complete. All 168 control fits finished;
all 56 Experiment 3 fits reached the original stopping criterion. These are ISC,
not new ISC-CI experiments. Start with
[RESULTS_20261206.md](../docs/iscci_semantic_retraining/RESULTS_20261206.md)
for current figures, inputs, item-level outputs and reproduction instructions.
Reader-facing figures now state "Original threshold (>0)" and "Stricter
threshold (>=1)"; internal condition IDs and numerical results are unchanged.
Older dated readiness and authorization statements below describe historical
workflows, not the completion status of these new full-domain runs.

## Luna API Collection

The automated hosted Luna backend is documented in
[LUNA_AUTOMATED.md](../docs/iscci_semantic_retraining/LUNA_AUTOMATED.md).
It uses all original 350 object IDs, six prompts, automated 33-class labels/QC
and the existing shared ledger with its separately recorded authorizations.
No scientific human-review stage remains. V3/V3.1 collection has completed.
New data live under `artifacts/isc_stage1_luna_automated_20261123_v2/`.
Qwen outputs and original ISC training code remain separate and unchanged.
The preserved v1 smoke/history is in
[LUNA_COLLECTION.md](../docs/iscci_semantic_retraining/LUNA_COLLECTION.md).

## Stage 1 Collection

The separate V2/V3/V3.1 full-domain collection workflow is implemented in
`leuven_expansion/stage1_collection.py`, with GPU launcher
`run_stage1_collection.sh`. See
[STAGE1_COLLECTION.md](../docs/iscci_semantic_retraining/STAGE1_COLLECTION.md)
for input review, smoke/production commands, retries and export. It preserves
the original 350 objects, collects no V4 ensembles and never trains a model.
Production waits for 26 identity reviews; V2 also requires a verified original
2541-feature text dictionary. Smoke can run first in an isolated namespace.

## Current ISC Training

**Stage 1 correction pending (2026-11-22):** the adapted 293-object matrices below
are restricted-data diagnostics, not a matched replacement for original semantic
pretraining. The separate `original_human` reference already uses all 350 objects.
Do not launch another adapted run for the source-only comparison until the
[dataset correction plan](../docs/iscci_semantic_retraining/STAGE1_DATASET_CORRECTION_PLAN.md)
is reviewed and implemented. The commands below document the frozen v1 workflow;
no training code/configuration has been changed by the audit.

Use the **original ISC training engine** through `isc_training.py`, with
`configs/isc_training.json`. The model constructor, initialization, optimizer,
loss and training method are imported directly from the pinned original release.
Only the data adapter changes for our feature spaces. No ISC-CI stage runs here.

```bash
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage reference
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage train --allow-unreviewed
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage report
```

The first command trains ten original-human references and checks core RSA.
The second trains four seeds per enabled feature space using the same original
trainer. Qwen labels are complete but unreviewed; the flag makes that explicit.
Full V4 ensembles remain deferred. Default stage is `plan`, not training.

Setup, exact scope and cluster commands:
[`ISC_TRAINING.md`](../docs/iscci_semantic_retraining/ISC_TRAINING.md).
Historical ISC outputs have moved into
[`archive/isc_history_20261122/`](archive/isc_history_20261122/INDEX.md), with
compatibility links and checksums; the old code/docs are snapshotted there.
Frozen source modules remain at recorded paths only for data helpers and
historical reproducibility. Older workflows require explicit legacy profiles.

## Earlier ISC-CI Results

The results below are historical ISC-CI validation, not the current ISC trainer.
Their inputs, checkpoints and reported results are preserved.

The latest figures add the investigator-approved four-seed human-sized random-feature
control: `reports/v4_20261028_random_control/figures_final/INDEX.md`.
See `RANDOM_FEATURE_CONTROL.md` for the fixed shuffle, original-code reuse, results
locations, limitations, and one-command replay. The original 13-condition run and
figures remain unchanged.

This directory contains the complete human-v2-v3-v3.1 ISC-CI validation and paper-simulation
reproduction. Prompt variants A, B, and C are separate conditions within each generation
version.

## Finalized V4

The completed October 2 run adds 20 four-seed V4 models: fixed-B and ensemble,
locked and calibrated, plus the investigator-approved ensemble source-only control.
The cumulative comparison has 52 trained models and four released references.
See `reports/v4_20261002/RESULTS.md` for results, uncertainty, and limitations,
`reports/v4_20261002/all_condition_summary.csv` for every condition/task, and
`V4_20261002_RUN.md` for decisions and reproduction commands.

All finalized inputs passed coverage/hash checks, with the disclosed exclusion of
64 columns containing 127 unrecoverable judgments. The fidelity gate passes, but
V4 completion does not uniformly improve human-behavior prediction. Input geometry,
shared semantic activations, and fully trained behavior remain separate results.
The earlier V3/V3.1 and October 1 partial behavior reports are preserved as history.

The reporting-only figure package is in `reports/v4_20261002/figures_final/`.
See `FINAL_FIGURES.md` for the one-command renderer, source-data exports, and
uncertainty definitions. It does not run judgments, training, or model inference.

## Historical ISC-CI Run Order

```bash
python consolidate_v3.py
python run_validation.py
python evaluate_validation.py
python run_paper_simulations.py
python audit_consolidation_rules.py
python summarize_results.py
pytest -q tests
```

For the cumulative V3.1 comparison, run the exact commands recorded in
`reports/v3_1/RESULTS.md`. The V3.1 training stage initializes
`artifacts/validation_v3_1/` from the completed V3 validation, verifies and reuses those
checkpoints, and adds only the 12 new V3.1 models.

Each stage writes a manifest with input hashes and is resumable. Use `--force` only when the
relevant source, configuration, or implementation intentionally changed.

## Key Files

- `HUMAN_BEHAVIOR_VALIDATION.md`: gated external human-behavior protocol, original
  measures, source discrepancies, uncertainty, and run commands.
- `run_human_behavior_validation.py`: shared downstream stage for all available
  models; refuses new training or candidate behavioral tests when fidelity fails.
- `configs/human_behavior_validation.json`: locked downstream configuration.

- `DECISIONS.md`: methodological decisions and reconstruction caveats.
- `configs/v3_validation.json`: locked consolidation, training, and evaluation parameters.
- `configs/v3_consolidation_manual_review.csv`: required review of retained semantic merges.
- `configs/v3_1_validation.json`: V3.1 protocol with parameters locked equal to V3.
- `configs/v3_1_consolidation_manual_review.csv`: required V3.1 semantic-merge review.
- `artifacts/v3_consolidation/`: phrase assignments, matrices, sensitivity analysis, manifest.
- `artifacts/v3_1_consolidation/`: V3.1 assignments, matrices, sensitivity, and manifest.
- `artifacts/validation_v3/`: 20 retrained checkpoints, fixed-context evaluation, and all paper
  simulation outputs.
- `artifacts/validation_v3_1/`: cumulative V3.1 validation with 32 retrained checkpoints and
  four released checkpoints.
- `reports/RESULTS.md`: scientific interpretation and main tables.
- `reports/v3_1/RESULTS.md`: prompt-matched V3.1 versus V3 results and paper simulations.
- `reports/consolidation_audit/CONSOLIDATION_AUDIT.md`: embedding/profile/lexical rule
  sensitivity and retained-cluster audit.
- `reports/report_manifest.json`: hashes linking the report to every analysis stage.

Source code, configurations, tests, and documentation are tracked. Generated artifacts,
reports, and upstream checkouts are generally ignored. Exceptions include V3.1
consolidation, the 14 frozen semantic input matrices (Git LFS), and the complete
frozen-input bundle `inputs/semantic_frozen_inputs.tar.gz` (Git LFS). On a fresh
cluster checkout, fetch that bundle and run
`python ISC-CI_LLM_validation/run_semantic_inputs.py --install` from the repository
root before prepare/preflight. See the semantic-retraining WORKFLOW for the exact
commands and conflict safeguards. Other generated outputs are not uploaded merely
by pushing code; preserve them before cleanup.
