# Original ISC Training

**Correction notice, 2026-11-22:** using the original trainer with the reduced
293-object Stage 2 matrices does not isolate semantic feature source. The full
`original_human` reference is correct, but the adapted cohort is confounded.
Further source-comparison retraining awaits review/implementation of
[STAGE1_DATASET_CORRECTION_PLAN.md](STAGE1_DATASET_CORRECTION_PLAN.md).
The commands below describe frozen v1, not an approved corrected 350-object LLM
pipeline. No runnable settings or old results were altered by this notice.

This is the primary workflow. It trains **ISC only**, not ISC-CI. Older designs,
diagnostics and repaired controls are history, not competing default pipelines.

Completed-cohort verification (2026-11-22): all 48 adapted fits and ten original-
human reference fits are verified. The current read-only results, including
underfitting and weak adapted-human hub recovery, are in
`ISC-CI_LLM_validation/reports/isc_training_completed_20261122_v1/RESULTS.md`.
This supersedes the earlier 11-model progress snapshot, not the frozen training
protocol. Completion does not establish full-paper behavioral replication.

## What Runs

`ISC-CI_LLM_validation/isc_training.py` imports the pinned original `models.py`,
`data.py`, `analysis.py` and `utils.py` as ordinary Python modules. Their hashes
are fixed in `configs/isc_training.json`. It directly invokes the original
`ISCModel` constructor and `train` method. There is no replacement neural network,
gradient implementation, optimizer, convergence rule or new behavioral benchmark.

| Setting | Original and primary workflow |
| --- | --- |
| Hidden units | 64 semantic hub, 16 task context, 128 context-dependent |
| Activations/output paths | Original sigmoid layers and summed output projections |
| Initialization | Original constructor and uniform initialization |
| Hidden biases | Enabled, matching the released main-model constructor |
| Optimizer/loss | Original Adam .05 and mean BCEWithLogitsLoss |
| Training | Original shuffled minibatches, batch64, fixed30epochs |
| Backend/seeds | CPU, one thread; explicitly recorded independent seeds |

Recorded seeds differ from unrecovered historical RNG streams; exact released
weights are not promised. The earlier clean-room audit establishes direct-update
and scorer parity, while also documenting real manuscript/release differences.
See `ISC_CLEANROOM_AUDIT.md`; not every paper behavioral/control result is claimed
replicated. Do not tune settings or Qwen labels against external human behavior.

## Two Data Paths, One Trainer

1. **Original-human reference:** exact released loader,350objects,36tasks,
   2541semantic plus355auxiliary outputs,7057rows. Original numeric task IDs
   already exist; no Qwen labels are needed. Historical final-feature parsing
   omission is retained only here for literal release replication.
2. **Our feature spaces:** existing frozen matrices and Qwen32task labels are
   converted to object/task inputs and full feature targets. The original trainer
   is unchanged; input/task/output sizes necessarily reflect these inventories.
   Size/category supervision uses verified metadata for266of293objects; naming
   uses known IDs for all293. Missing metadata are not invented. The approved
   complete-target correction remains explicit, not hidden in the reference.

Pure data/provenance helpers are reused from the frozen `semantic_retraining/`
modules. Their old trainers, full-paper gates, diagnostics and downstream stages
are not called by the primary workflow.

Enabled: human-sized human/random controls, V2, V3A/B/C, V3.1A/B/C, V4fixed-B
locked/calibrated and V4ensemble source-only. **Full V4ensembles remain deferred.**
All enabled descriptions already have Qwen labels. Their human review remains
pending, so scientific use requires `--allow-unreviewed` explicitly.

## Setup

From the project root, use a dedicated environment rather than altering an old
frozen audit environment:

```bash
python -m venv ISC-CI_LLM_validation/.venv
ISC-CI_LLM_validation/.venv/bin/python -m pip install -r ISC-CI_LLM_validation/requirements-isc.txt
```

For a fresh cluster checkout, retrieve and install the existing frozen bundles:

```bash
git lfs pull
python ISC-CI_LLM_validation/run_semantic_inputs.py --install
python ISC-CI_LLM_validation/run_semantic_inputs.py --install \
  --manifest ISC-CI_LLM_validation/configs/isc_native_metadata.json \
  --bundle ISC-CI_LLM_validation/inputs/isc_native_metadata.tar.gz
```

These restore inputs, not labels generated anew. Missing/mismatched source files,
matrices, descriptions or classification provenance fail before training.

## Local Commands

```bash
PY=ISC-CI_LLM_validation/.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" ISC-CI_LLM_validation/run_semantic_retraining.py --stage plan
"$PY" ISC-CI_LLM_validation/run_semantic_retraining.py --stage smoke
"$PY" ISC-CI_LLM_validation/run_semantic_retraining.py --stage reference
"$PY" ISC-CI_LLM_validation/run_semantic_retraining.py --stage train --allow-unreviewed
"$PY" ISC-CI_LLM_validation/run_semantic_retraining.py --stage report
```

`reference` trains ten original-human seeds0-9 and evaluates the original core
RSA against ten supplied checkpoints. The previously frozen absolute tolerance
is .05 for independent/dependent RSA; this is not a new full-paper gate or a
formal equivalence test. New feature-space training requires that this reference
check describes the current source/checkpoints. Unresolved full-paper differences
do not force an unrelated repaired control or stale practical-review override.

`train` prepares/validates the existing data and trains seeds0-3 per enabled
condition. To run one condition/seed:

```bash
"$PY" ISC-CI_LLM_validation/run_semantic_retraining.py \
  --stage train --conditions v2 --seed 0 --allow-unreviewed
```

`all --allow-unreviewed` explicitly runs reference, replication, data preparation,
selected feature-space fits and report. Nothing expensive runs from the default
`plan` command. `--dry-run` does not fit. There is no CLI epoch/LR sweep.

Outputs: `ISC-CI_LLM_validation/artifacts/isc_training_20261122_v1/`.
Use a new `--output-dir .../artifacts/isc_training_<version>` for intentional
changes. Protocols freeze engine/data hashes, targets, seed cohort and recipe.
Completed seeds are skipped only after output-hash checks. An interrupted seed
restarts from its recorded initial seed; there is no hidden mid-epoch resume or
extra training beyond30epochs. Reports include true loss/recall, not the original
reversed logging metric. No unit coordinates are aligned/averaged across networks.

## Cluster

`run_native_isc.sh` uses the existing Conda environment,2CPUs/16GB and no GPU.
Install the pinned requirements there first. It runs one explicit stage:

```bash
sbatch --export=ALL,PIPELINE_STAGE=smoke ISC-CI_LLM_validation/run_native_isc.sh
sbatch --export=ALL,PIPELINE_STAGE=reference ISC-CI_LLM_validation/run_native_isc.sh
# After reference and its core-RSA check pass:
sbatch --export=ALL,PIPELINE_STAGE=train,CONDITIONS=all,ALLOW_UNREVIEWED=1 ISC-CI_LLM_validation/run_native_isc.sh
sbatch --export=ALL,PIPELINE_STAGE=report ISC-CI_LLM_validation/run_native_isc.sh
```

Jobs are not automatically dependent. To split reference seeds, set `SEED=0`
through9, then run `PIPELINE_STAGE=replicate` after all ten finish. To split new
conditions, use `CONDITIONS=v2,SEED=0` and the explicit unreviewed-label flag.
The original four80GB GPU V4judgment jobs are unrelated and unchanged.

## Archive

Twenty-five old generated ISC directories were moved to
`ISC-CI_LLM_validation/archive/isc_history_20261122/`, retaining verified relative
links at the old paths. Code/docs/configs have a checksum-indexed77file snapshot.
Some frozen source files stay in place because old manifests and module-root
logic depend on them. They are compatibility history, not active alternatives.
Old outputs are protected from new writes through archive links. No labels,
checkpoint bytes or earlier numerical findings were deleted or rewritten.

## Verified Implementation

Executed the new entry point locally: ten original-human references and one
adapted-human seed, all fixed30epochs. The ten reference weight sets and the
adapted-human seed match their earlier verified native counterparts bit-for-bit.
Core RSA passes: released .376653/.524020, newly trained .367482/.507964.
Completed-seed resume was checked and skipped training after verifying hashes.

All12enabled conditions have complete existing task labels; no cluster labeling
rerun is needed for this cohort. The remaining feature-space fits were not
automatically launched. The full validation test suite passes321tests. The new
run's `final_verification.json` records archive/input integrity and these checks.
