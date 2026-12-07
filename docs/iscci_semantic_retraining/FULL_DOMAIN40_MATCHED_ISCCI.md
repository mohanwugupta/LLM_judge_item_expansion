# Current ISC40 to Matched ISC-CI Pipeline

## Scope

Production Stage1 now defaults to40 epochs via `configs/full_domain40.json` and
`run_semantic_retraining.py`. Historical30/70-epoch workflows remain preserved.
The investigator chose40 after inspecting training and human-triplet curves:
post-hoc sensitivity analysis, not a preregistered epoch choice.

Adopt52 existing verified epoch40 checkpoints: full human and12 Luna V3/V3.1/
source-pruned-V4 conditions, four seeds each. Train only source->same-source
ISC-CI pairs, never a cross-condition grid. A missing Stage1 source is trained
through the original native engine for exactly40 epochs, not70. Architecture,
optimizer, auxiliary targets and approved complete-target correction stay fixed.

Stage2 reuses existing Luna binary matrices. No new paid calls, classification
or applicability judgments are needed. Context labels are feature columns,
not the33 Stage1 semantic task categories. Preserve the downstream recipe:
400epochs,1024episodes/epoch,batch128,Adam .001,task-loss weight .5,support sizes
1/2,frozen raw64D sigmoid hubs,128D ReLU context/dependent layers,zero padding.

## Inventory and Context Filtering

Stage1 uses350 objects. The main Stage2 comparison uses the original293-object
convention. Recover the original row projection by unique coordinate matches
between the released table and its actual original ISC model0 source (maximum
error1.2e-7,tolerance1e-6), not semantic-neighbor matching across new networks.
All266 independently verified mappings agree. The projection reuses13 original
source rows and has27 unverified aliases: release provenance, not newly approved
concept identity. Apply the same projection to all new hubs and matrices and
report a verified-object sensitivity. An all350-object ISC-CI extension is not
silently mixed into this comparison. Never align/average hidden coordinates.

The original >3-positive-object criterion is documented in
[ISC_CI_FEATURE_RETENTION_NOTE.md](ISC_CI_FEATURE_RETENTION_NOTE.md) and copied
into results. This counts at least four object rows, not four judges. Verification
comes from code/checkpoints, not confirmed paper prose. Luna receives no human
rater-count cutoff. Report pre/post feature counts, Luna retained fractions,
empty objects, and contexts passing only due to released row reuse. Do not drop
empty objects or manufacture positives. Source-only zeros are unjudged outside
generated membership. The investigator flagged this rule for a separately
planned sensitivity analysis, not tuning to current human outcomes.

## Baselines and Evaluation

Reuse four released checkpoints and four original reconstructions. Verify the
existing exact deterministic/statistical reconstructed fidelity gate first;
check original scorer parity and frozen embedding identities. New human ISC40
is a new scientific outcome, not required to numerically match another encoder.
Reference downstream seeds share one original semantic table; new paired seeds
include both semantic and downstream variation.

Run the original seven human tasks/preprocessing/scoring, save item predictions,
paper statistics,CV scale mappings,item/seed intervals,paired contrasts and human
reliability. Report the verified-object subset separately. Compare context/
dependent RDMs and logits on the fixed1317-support probe set; keep raw input,
frozen semantic and trained ISC-CI geometry separate. Never revise feature
judgments or training settings from these human outcomes.

## Run

```bash
.venv/bin/python ISC-CI_LLM_validation/run_semantic_retraining.py --stage plan
.venv/bin/python ISC-CI_LLM_validation/run_semantic_retraining.py --stage prepare
.venv/bin/python ISC-CI_LLM_validation/run_semantic_retraining.py --stage all --workers 2
```

`prepare`/`train` adopt Stage1 checkpoints (native40 training only if missing).
`downstream` trains matched ISC-CI; `evaluate` runs reports. One active process.
Completed downstream fits reuse only matching manifests/hashes. An unfinished
Stage2 fit restarts from its fixed seed; this native trainer saves no mid-fit
optimizer state. No automatic push or new paid calls.

Artifacts: `ISC-CI_LLM_validation/artifacts/semantic_retraining_full_domain40_matched_iscci_20261207_v3/`

Reports: `ISC-CI_LLM_validation/reports/semantic_retraining_full_domain40_matched_iscci_20261207_v3/`

Progress: `status.json`, `run.log` and per-model manifests. V1 was preparation
only. V2 passed a real short transfer smoke but ran no production fits. V3 adds
the requested explicit retention methods note/audit. Prior results untouched.

## Consolidated All-Task Results

Run `python ISC-CI_LLM_validation/summarize_full_domain40.py` for the reporting-
only supplement `semantic_retraining_full_domain40_matched_iscci_20261207_v3_all_tasks_v1`.
It includes all15 conditions across18 observed-human task/dataset combinations,
the individual dataset statistics/intervals and an explicitly descriptive macro
overview. Directional agreement is not argument-2 preference. No behavioral
judgments trained model weights; supplemental scale mappings are cross-validated.

Reporting correction: the original `phenomena_statistics.csv` pooled conditions
and seeds and must not be used for condition-specific inference. The supplement
reruns the original helper separately per condition/seed (420 summaries) using
unchanged predictions, and provides descriptive seed-level effects separately.
These qualitative simulations have no item-level human judgments. The six human
task families were already grouped correctly and are unchanged. All old report
files remain preserved; the corrected qualitative summary supersedes the pooled
export. This correction requires no retraining or changes to scientific inputs.
