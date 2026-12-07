# Independent ISC Semantic Retraining

**Historical workflow.** The current primary implementation uses the original
ISC trainer directly. Use [ISC_TRAINING.md](ISC_TRAINING.md) for commands and
current scope. Pre-cleanup code/configs/docs are snapshotted under
`ISC-CI_LLM_validation/archive/isc_history_20261122/`; older results remain
available through compatibility links. Gates and commands below describe older
experiments, not the current default training path.

## Full ISC Replication Check

At the investigator's request, further alternative-feature training is on hold
until the complete original ISC experiment check is reviewed. See
[ISC_PAPER_REPLICATION.md](ISC_PAPER_REPLICATION.md): available statistical
reanalyses pass, but control-training and manuscript/release provenance gaps
prevent claiming full-paper replication. The default native `train` command now
fails closed on this separate full-ISC gate. Prior fits and core-RSA results
remain unchanged; this is not an ISC-CI requirement.

## Current Scope: ISC Only

The investigator clarified on 2026-11-22 that the present correction concerns
**ISC training, not downstream ISC-CI**. Core native ISC RSA has reproduced;
downstream gate failures are not failures of that ISC result. Other original
ISC control/behavioral simulations are listed separately in the native report.
See [ISC_TRAINING_PIPELINE_DIFF.md](ISC_TRAINING_PIPELINE_DIFF.md) for the
source-level comparison and recommended small upstream-native training boundary.
The subsequent authorized implementation now makes **native ISC-only training
the default**. See [NATIVE_ISC_WORKFLOW.md](NATIVE_ISC_WORKFLOW.md) for current
commands, complete Qwen coverage, independent original-human replication and
archive compatibility. Historical scientific gates/configurations remain unchanged.

## Historical Joint Profile

The preserved joint study uses `run_semantic_retraining.py --profile upstream-faithful`.
This reconstructs native original ISC before fresh downstream ISC-CI, then permits
separately labeled current-matrix/Qwen-label training only after replication gates
pass. See [UPSTREAM_FAITHFUL_PIPELINE.md](UPSTREAM_FAITHFUL_PIPELINE.md).
Old commands and frozen configurations below remain reproducibility references;
they are not silently changed to mean the new profile.

**Historical joint-study status:** original ISC core RSA reproduced with ten fresh native
fits. Fresh ISC -> ISC-CI failed three of 33 frozen behavioral checks, so new
adapted human/Qwen training in that joint profile remains blocked. All original scorer parity checks
passed. This does not block the newly authorized ISC-only profile or establish
its success/failure on the original ISC simulations.

## Provisional Training Completed

The investigator authorized training before human task-label verification on
2026-11-03. The separate provisional arm now has **48/48 converged models**, four
seeds for each enabled source. Historical original-ISC controls were also trained
through the same pipeline, with an explicitly labeled matched-ten-seed follow-up.
Standard reviewed gates remain unchanged. See
[Provisional Training](PROVISIONAL_TRAINING.md) for approvals, budgets, source
parity, original-RSA replication, limitations and reproducible commands.

Primary results:
`ISC-CI_LLM_validation/reports/semantic_retraining_20261103_provisional_convergence/RESULTS.md`.
This is semantic ISC training, not yet downstream ISC-CI behavioral validation.
The input installer now also verifies/restores a separate 14-file original-ISC
reference supplement; the old 345-file bundle itself is unchanged.

## Scope and Status

This is a separate, versioned extension, not a replacement of completed results.
The implementation uses the investigator-approved **32-class reconstruction** and
**corrected complete targets**. The original 33-class numeric dictionary remains
unresolved. See AUDIT.md and SCRATCHPAD.md for source evidence and approvals.

The code supports classification, training, exact resume, transfer, all 196
crossings, original human evaluation, and saved-result reporting. The legacy Qwen
run saved only 128/2,751 labels; it is not a completed classification. R2 is a
fresh source-grounded rerun, not a continuation of those labels. Human review
and the new cluster smoke/production run remain pending. The full semantic schedule is
intentionally **unlocked** until a training-only human pilot and resource checks
justify it. Code completion is not completion of the scientific experiment.

## Current R2 Rerun

**Latest retrieved run (2026-11-03):** task classification completed all 2,751
enabled descriptions, but no human reviews are filled. The read-only audit found
43 targeted confident-label concerns (not an error-rate estimate), including 15
outside the existing 649-item template. Review those too before freeze/training.
Report: `ISC-CI_LLM_validation/reports/semantic_retraining_r2_label_audit_20261103_144630/AUDIT.md`.
Reproduce the inspection without extracting or modifying the source archive:

```bash
python ISC-CI_LLM_validation/audit_semantic_classification_r2.py \
  --archive ISC-CI_LLM_validation/inputs/semantic_classification_r2_20261103_144630.tar.gz \
  --expected-sha256 7fe7e9ffc7cbaed52a56387b559a305c5f3708042e06b851139d3b105d10bf34 \
  --output-dir ISC-CI_LLM_validation/reports/semantic_retraining_r2_label_audit_recheck
```

Use a fresh output directory for each audit; it refuses to overwrite an existing
report. The supplemental_review.csv is a separate blank approval template for
the fifteen additional cases, not approved assignments or a replaced archive.

The CLI and both Slurm launchers default to
`configs/semantic_retraining_r2.json`, writing to
`ISC-CI_LLM_validation/artifacts/semantic_retraining_20261103_classifier_r2/`.
The legacy config and old outputs remain unchanged and require explicit selection
to resume. Do not override R2's output to the legacy directory. See
[source evidence and rule decisions](CLASSIFIER_R2_SOURCE_RULES.md).

Keep 32 classes as requested. Figure A1 identifies the omitted Associated object
class; those descriptions are flagged for review, not assigned a new class.
Stable feature IDs and schema-constrained responses remove description-echo
failures. Every successful batch is checkpointed; resubmission retries missing
items only. Invalid output is never replaced by a default label.

Run the **new** source-rule smoke first; the old eight-item smoke does not qualify:

```bash
sbatch --export=ALL,SMOKE_TEST=1,INCLUDE_DEFERRED=0 ISC-CI_LLM_validation/run_semantic_classification.sh
# After that job reports passed=true:
sbatch --export=ALL,SMOKE_TEST=0,CLASSIFY_CONDITION=all,INCLUDE_DEFERRED=0 ISC-CI_LLM_validation/run_semantic_classification.sh
```

This classifies all 12 enabled conditions (2,751 unique descriptions), not the
two deferred completed V4 ensembles. It does not start training. Review all 385
human descriptions, stratified samples from other sources and every unresolved
or inventory-gap item before freezing. Fill `task_id` and `reviewer` in the new
`classification/human_review.csv`, without changing its description keys. Consult
`classified_descriptions.json` for model explanations and uncertainty; provisional
IDs for inventory gaps are not validated annotations.

The new protocol saves `feature_registry.json`, `protocol.json`, per-phase
`progress.json`, SQLite caches, all raw attempts, and `completion.json`.
Completion is scoped to its `requested_conditions`; training authorization stays
false until separate review/pilot/schedule gates succeed. If a singleton fails,
inspect `classification/initial/progress.json` or `adjudication/progress.json`
and resubmit the same production command after resolving the failure.

For legacy diagnosis, use `--config ISC-CI_LLM_validation/configs/semantic_retraining.json`.
The archived-run audit below refers to that V1 run, not R2 accuracy.

## Active Cohort and Deferred Ensembles

The investigator deferred full V4 ensemble task classification for computational
cost on 2026-10-30, before new behavioral evaluation. Default classify/freeze,
semantic training, downstream training and evaluation now use **12 sources**:
human, random_human, V2, all three V3 and V3.1 prompts, both fixed-B V4 matrices,
and V4 ensemble source-only. Only `v4_ensemble_locked_v2` (87,315 features) and
`v4_ensemble_calibrated` (80,699 features) are temporarily deferred.

The active sources require **2,751 unique descriptions**, versus 87,679 for the
full design (96.9% fewer descriptions, not a measured runtime saving). Existing
exact-description caches remain reusable only within their own protocol; V1
labels are not reused by R2. No feature is removed from any saved
matrix and no threshold is changed. Inventory and preservation still verify all
14 frozen sources; that CPU check does not classify the deferred features.

`CLASSIFY_CONDITION=all` means all **enabled** sources. The default production
launcher still starts with human only, allowing review and the human pilot first.
After that gate, the following covers all currently enabled labels:

```bash
sbatch --export=ALL,SMOKE_TEST=0,CLASSIFY_CONDITION=all ISC-CI_LLM_validation/run_semantic_classification.sh
```

With four seeds, the active factorial has 48 semantic models and 576 downstream
models across 144 pairs. Phase 4 has 54 pairs; phase 5 adds the remaining 90.
Reports retain all 196 original pairs and 840 models, marking unscheduled cells
`deferred` rather than missing, failed or completed. Active-cohort completion is
reported separately from completion of the full 14-source design. The original
full-factorial analysis is not silently redefined as a 12-source analysis.

Do not resume the large ensembles unless explicitly intended. Opt in with
`--include-deferred` in the CLI, or `INCLUDE_DEFERRED=1` in either Slurm launcher.
Explicitly selecting a deferred source without that flag fails. This is a
scheduling decision only: all review, fidelity and training gates remain active.
After a code/configuration update, refresh preflight before running new work;
the locked-run safeguards still reject incompatible resumes.

Run commands from `LLM_judge_item_expansion`. The verified local interpreter is
`/Users/mg9965/.pyenv/versions/3.11.8/bin/python3`. Commands below use `python`
for the existing scientific/cluster environment.

## Required Inputs

Preserve/materialize these existing inputs on the execution machine:

- Thirteen retained matrices under
  `ISC-CI_LLM_validation/artifacts/validation_v4_20261002/data_matrices/`.
- The saved `random_human.csv` under
  `artifacts/random_feature_control_20261028/validation/data_matrices/` inside the
  validation folder. Do not regenerate it.
- V3/V3.1 `*_cluster_labels.csv` files in their existing consolidation directories.
- Materialized `artifacts/v4/discovery/candidate_bank.csv`, for descriptions only.
- Original-paper data/code under validation `upstream/`. ISC revision:
  `4ecc76d4817fb927d2ad79dfbe1ff44ea72affc0`; ISC-CI revision:
  `29e1c672215b8cbe3dc6bfbfd1d414fbf8915d14`.
- The frozen behavior manifest, existing model checkpoints, and files referenced
  by the original and random-control figure manifests, for fidelity/preservation.

The 14 frozen input matrices are explicitly tracked with Git LFS, despite the
general artifacts ignore rule. The complete frozen dependency set is also
distributed as the LFS bundle `inputs/semantic_frozen_inputs.tar.gz` under the
validation directory, with `configs/semantic_frozen_inputs.json` recording every
relative path, byte size and SHA-256. Historical directories remain ignored;
the installer materializes their required inputs without regenerating results.
Preflight reports missing files before loading Qwen or training. The 10-GB raw V4 judgment
payload is not needed for this extension. Old checkpoints are historical fidelity
inputs only; no old semantic weights enter new semantic learning.

Python dependencies are the existing NumPy, pandas, PyTorch, SciPy, scikit-learn,
matplotlib, Pillow, PyArrow, and pytest stack. Cluster classification additionally uses the
already established vLLM/Transformers environment. No new API account is needed.

## Cluster Python Environment

Login-node commands must use the same `PromptControlText` environment as the
Slurm launcher, not whichever system Python is initially on PATH:

```bash
module load anaconda3/2025.6
eval "$(conda shell.bash hook)"
conda activate PromptControlText
python -c 'import sys; print(sys.executable); print(sys.version)'
python -c 'import pyarrow.parquet; print("PyArrow Parquet import OK")'
```

If the final import fails, install the missing dependency **inside that activated
environment**, using its interpreter:

```bash
python -m pip install pyarrow
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage prepare
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage preflight
```

PyArrow is needed because the complete regression suite imports the existing
`audit_v4_feature_profiles.py` Parquet helper during test collection. Deferring
large V4 categorization does not disable these regressions or run a full V4 audit.
Do not remove the test or bypass the fidelity gate to work around a missing
package. No scientific code or dataset needs to change for this environment fix.
The locally verified interpreter is Python 3.11.8 with PyArrow 26.0.0; the
previous cluster logs used Python 3.13 in PromptControlText. The reported failure
showed `/usr/lib64/python3.9/`, so check the actual interpreter before installing.
See [official PyArrow installation instructions](https://arrow.apache.org/docs/python/install.html).

### pandas Compatibility

If preflight raises `AttributeError: module 'pandas.errors' has no attribute
'SettingWithCopyWarning'`, the original fidelity helper is running against an
incompatible pandas API. pandas 3 removed that warning class. Keep the frozen
helper and its checksum unchanged; use pandas 2.3.2, the version in the passing
local validation environment:

```bash
conda activate PromptControlText
python -m pip install 'pandas==2.3.2'
python -c 'import pandas as pd; print(pd.__version__, pd.__file__); assert hasattr(pd.errors, "SettingWithCopyWarning")'
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage preflight
```

This pin has Linux CPython 3.13 wheels. The reusable compatibility constraint is
`ISC-CI_LLM_validation/configs/semantic_compat_constraints.txt`; for future installs
use `python -m pip install -c ISC-CI_LLM_validation/configs/semantic_compat_constraints.txt pandas pyarrow`.
This is a targeted compatibility constraint, not a full environment lockfile.
Confirm the actual imported version/path, especially when user-site packages
under `~/.local/lib/python3.13/` are also visible in the Conda environment.
Do not remove warnings code, change original source checksums, skip graph-drift
tests, or loosen the 1e-5 fidelity tolerance to bypass this environment mismatch.
See [pandas 3 release notes](https://pandas.pydata.org/docs/whatsnew/v3.0.0.html)
and [pandas 2.3.2 distributions](https://pypi.org/project/pandas/2.3.2/).

## Install the Complete Frozen Inputs

Run this on the cluster login node, from the repository root, before submitting
another GPU job. This addresses missing cluster-label files, figure manifests,
human-task data, upstream reference code, and saved fidelity inputs together:

```bash
git pull --ff-only
git lfs pull --include='ISC-CI_LLM_validation/inputs/semantic_frozen_inputs.tar.gz' --exclude=''
python ISC-CI_LLM_validation/run_semantic_inputs.py --install
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage prepare
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage preflight
```

The installer needs only the Python standard library. It validates the bundle
hash and every archive payload before writing inputs. It skips matching files,
materializes exactly matching LFS pointers, and **refuses to replace existing
files with different contents**. On a conflict, stop and compare the cluster
file with the saved reference; do not delete experimental results to make the
check pass. Interrupted installation can be rerun. It never trains a model,
recreates a random matrix, changes a judgment, or recomputes a behavioral result.

Use `python ISC-CI_LLM_validation/run_semantic_inputs.py --check` to list all
missing/changed inputs. The Qwen Slurm launcher runs the same installer before
prepare/preflight and before loading the model. Running the commands above on
the login node avoids occupying four GPUs to discover a missing input.

Historical manifests contain absolute original-machine paths. Preservation checks
prefer the corresponding current-checkout path. A byte-exact external reference
is retained under `inputs/reference_sources/` where needed: the original category
CSV used CRLF, whereas the upstream checkout copy uses LF. Both are preserved
unchanged; no checksum tolerance or line-ending normalization is substituted.

The bundle includes only existing inputs for preparation, regression/fidelity,
and downstream evaluation. It excludes Qwen weights, new classifications/reviews,
new semantic experiment outputs, raw 32-shard judgment logs, and unrelated files.
Its deterministic build command is
`python ISC-CI_LLM_validation/run_semantic_inputs.py --build` on the machine with
all frozen source data. Build is not a repair command for an incomplete cluster.

## Transfer Missing Matrices

An error for `validation_v4_20261002/data_matrices/human.csv` means the cluster
checkout lacks saved validation inputs. This is not a Qwen failure. Even the
classification smoke prepares all 14 conditions. These exact frozen matrices
are now tracked with Git LFS. On the cluster login node, retrieve them with:

```bash
git pull --ff-only
git lfs pull --include='ISC-CI_LLM_validation/artifacts/validation_v4_20261002/data_matrices/*.csv,ISC-CI_LLM_validation/artifacts/random_feature_control_20261028/validation/data_matrices/random_human.csv' --exclude=''
```

Git LFS must be installed in the cluster checkout. The explicit include avoids
downloading unrelated large raw judgment payloads. Do not regenerate matrices,
recreate the randomized control, or rerun old training to fix missing inputs.

If direct transfer is preferable, use the existing saved files as follows.

From a terminal **on the Mac**, change to this repository. Set `CLUSTER` to your
actual SSH login destination (replace the placeholder), then run:

```bash
CLUSTER='mg9965@YOUR_CLUSTER_LOGIN_HOST'
DEST='/scratch/gpfs/JORDANAT/mg9965/FalseMemoryISC-CI/LLM_judge_item_expansion/'
rsync -avR --ignore-existing \
  ISC-CI_LLM_validation/artifacts/validation_v4_20261002/data_matrices/ \
  ISC-CI_LLM_validation/artifacts/random_feature_control_20261028/validation/data_matrices/random_human.csv \
  "$CLUSTER:$DEST"
```

The source matrices currently occupy about 100 MiB. `-R` retains the relative
directory hierarchy; `--ignore-existing` avoids replacing cluster files. No
delete option is used. Existing-but-different files still need comparison, not
blind overwriting: the usual source/hash gates remain in effect.

Then, on the cluster login node, activate `PromptControlText`, change to the
repository, and check inputs **before reserving GPUs**:

```bash
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage prepare
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage preflight
```

Preparation now lists every missing matrix at once and writes no inventory if
any are absent. Matrix-only transfer does not include label metadata or frozen
history: install the complete bundle above to supply those dependencies.
Once both checks pass, submit the Qwen smoke job below. No thresholds, feature
memberships, or existing model results need to change to fix this error.

## Diagnose a Failed Preflight

`Tests or preservation failed` is a summary, not a diagnosis. Before resubmitting
GPUs, print the saved pytest output from the failed cluster run. From the project
root, this command uses only the standard library and works with older records:

```bash
python - <<'PY'
import json
from pathlib import Path
root = Path("ISC-CI_LLM_validation")
config = json.loads((root / "configs/semantic_retraining_r2.json").read_text())
path = root / config["output_directory"] / "gates/preflight.json"
record = json.loads(path.read_text())
print("Record:", path)
print("Pytest exit code:", record.get("returncode"))
print("Tests passed:", record.get("tests_passed", "not recorded"))
print("Preservation passed:", record.get("preservation_passed", "not recorded"))
print(record.get("stdout", ""))
print(record.get("stderr", ""))
print("Preservation error:", record.get("preservation_error"))
print("Changed files:", record.get("preservation_changes", []))
PY
```

If the job used `OUTPUT_DIR` / `--output-dir`, use that directory instead when
locating the record. Provide this output, not the much larger full JSON containing
all preserved source hashes. Do not set passed=true or bypass the check.

The current implementation also prints failed pytest output directly to stderr,
records separate test/preservation status and changed-file hashes, and includes
the full record path in the error. These diagnostics do not change pass criteria.

## Initial Checks

```bash
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage plan --phase 3 --dry-run
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage prepare
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage preflight
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage smoke
```

`prepare` verifies all 14 matrices and writes ordered inventory/description
metadata, never memberships. `preflight` runs the test suite and rechecks frozen
inputs, scientific implementation, human data, and the original fidelity gate.
`smoke` learns a tiny synthetic task, extracts sigmoid activations, transfers them,
and runs a two-epoch CICO diagnostic. It is not a real human model and does not
count toward the 56/784 scientific runs.

Default output:
`ISC-CI_LLM_validation/artifacts/semantic_retraining_20261103_classifier_r2/`.
Default reports:
`ISC-CI_LLM_validation/reports/semantic_retraining_20261103_classifier_r2/`.
`--output-dir` and `--report-dir` can select new namespaces. Writes inside old
experiment directories are rejected. Dry-run does not create output directories.

## Qwen Classification on the Cluster

Use the same Qwen2.5-72B-Instruct checkpoint used for the feature spaces. The
launcher copies the existing environment/cache/server conventions and requests
**four 80-GB GPUs, 8 CPUs, and 32 GB RAM**. It does not submit subsequent jobs.

First run an isolated eight-description source-rule and API smoke:

```bash
sbatch --export=ALL,SMOKE_TEST=1 ISC-CI_LLM_validation/run_semantic_classification.sh
```

The script installs/verifies the frozen inputs, performs prepare/preflight, and hashes the actual local model shards
before vLLM startup. Fingerprinting 72B weights requires reading those files and
can take several minutes. This identifies the actual checkpoint rather than
guessing a revision from its name. The smoke cache is separate from production.

Then classify just the human vocabulary for the initial pilot:

```bash
sbatch --export=ALL,SMOKE_TEST=0,CLASSIFY_CONDITION=human ISC-CI_LLM_validation/run_semantic_classification.sh
```

Overrides include `PROJECT_DIR`, `MODEL_PATH`, `CONDA_ENV`, `VLLM_PORT`, `CONFIG_PATH`, and
`OUTPUT_DIR`. The default model path is the same
`/scratch/gpfs/JORDANAT/mg9965/models/Qwen--Qwen2.5-72B-Instruct` used previously.
Initial and ambiguity passes use fixed temperature 0 and seed 0, separate
instructions/caches, and complete request/response records. Only feature
descriptions and taxonomy definitions are sent; no memberships or human behavior.

Exact descriptions share metadata labels, not object assignments. Batches commit
transactionally to SQLite; resubmission continues completed work. A changed
model fingerprint/protocol cannot silently reuse the cache. Malformed responses
are retried and split with bounded attempts; unresolved items remain missing and
the stage fails explicitly. Prior valid batches remain reusable.

### Legacy Description Echo Formatting

This subsection describes V1 only. R2 uses IDs and does not echo descriptions or
reuse V1 labels. The read-only archive audit script currently targets V1 evidence.

The 2026-10-30 production run stopped because the source description
`"has big claws "` contains a trailing space and Qwen echoed `"has big claws"`.
All eight records were present. This is an identifier-format mismatch, not missing
features or a failed semantic model comparison.

The validator now accepts only a unique leading/trailing-whitespace match back
to a requested description. It restores the **original exact source key**, never
strips a matrix column or pools distinct feature memberships. Task IDs,
uncertainty flags and explanations are unchanged by this parser repair. Exact
matches take precedence. Ambiguous trimmed identities, duplicate/missing rows,
case/punctuation/internal-whitespace changes and invalid task IDs still fail.

Every repaired batch gets a `format_recoveries/*.json` record under the initial
or adjudication cache directory, containing received/accepted rows and the
`unambiguous-outer-whitespace-only-v1` policy. All batch validation precedes any
cache insert. These records document validation; they are not a substitute for
the SQLite transaction or the planned human review of substantive category choices.

On resumed production classification, existing raw responses are copied byte for
byte to content-hashed files under `classification/request_history/` before a
repeated request can replace its transport-log filename. Original logs remain
in place; identical archived evidence is skipped, changed archives are rejected.
Existing accepted cache rows and classifier signature remain valid because the
model, prompt, taxonomy, transport implementation and batch settings are unchanged.
The failed uncached batch is requested again; this does not replay its saved
response offline. Resubmit the same production job using the same OUTPUT_DIR:

```bash
git pull --ff-only
sbatch --export=ALL,SMOKE_TEST=0,CLASSIFY_CONDITION=all,INCLUDE_DEFERRED=0 ISC-CI_LLM_validation/run_semantic_classification.sh
```

Only submit after the pull succeeds. The launcher refreshes preflight and skips
accepted cached descriptions. Keep the SQLite databases and request evidence.

## Human Review and Freezing

### Inspect a Retrieved Snapshot First

A successful preflight or smoke test is not proof that production classification
finished. The 2026-11-03 retrieved snapshot contained only 128 / 2,751 labels and
no final classified_descriptions.json, adjudication cache, protocol.json or
human_review.csv. The new stop was a source typo (`has large theeth`) being
corrected by Qwen (`has large teeth`), which the validator correctly rejects as
more than an outer-whitespace change. Do not train from that partial cache.

Use the read-only snapshot auditor from the repository root:

```bash
python ISC-CI_LLM_validation/audit_semantic_classification.py \
  --archive ISC-CI_LLM_validation/inputs/semantic_classification_20261103_085111.tar.gz \
  --expected-sha256 4089c8762d51d9b56f764645ea1ae6f2e10a34ad101522044556b5ccaf910ac2 \
  --output-dir ISC-CI_LLM_validation/reports/semantic_retraining_label_audit_20261103
```

Select a new audit output directory on reruns; existing audit outputs are not
overwritten. The auditor reads the archive directly, deserializes SQLite into
memory and checks catalog/matrix/taxonomy identities, cached-label/raw-response
agreement, model-fingerprint consistency, request hashes, whitespace-recovery
and raw-history evidence, and coverage. It never extracts over an existing run,
changes labels, calls an LLM or authorizes training. Actual model weights are not
rehash-verified by this offline audit.

The saved audit includes original labels, per-condition coverage, task counts,
targeted assistant review flags, uncertainty flags and repeated-request changes.
Flags are not gold annotations, an accuracy estimate, or a substitute for human
review. The latest snapshot has ten high-priority flags (exterior body parts
called internal parts; entity behaviors called associated actions) plus six
model-uncertain records. All source labels remain unchanged. Stable response IDs
and clearer class-boundary instructions are possible next changes, but require
a recorded classifier/protocol decision rather than silently fixing spellings
or rewriting task assignments.

Review `classification/human_review.csv` within the new output directory.
Fill `task_id` (0-31) and `reviewer` for the selected descriptions. The template
samples nonempty task/source strata and includes unresolved ambiguities. It is
not sufficient to approve one unrelated label: every nonempty class in a source
needs reviewed coverage, and every still-uncertain assignment needs resolution.
Review uses descriptions and taxonomy, not applicability patterns or behavior.

```bash
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage freeze --condition human
```

This freezes human and random_human together with identical task assignments.
The random matrix remains the single saved realization. Frozen files include
classification evidence, human review, source/model hashes, and class/object/
feature coverage audits. No sparse class or feature is discarded. Inactive class
IDs remain stable and generate no empty-positive training examples.

Later classify V3.1-B for the matched pilot, or all enabled descriptions:

```bash
sbatch --export=ALL,SMOKE_TEST=0,CLASSIFY_CONDITION=v3_1_B ISC-CI_LLM_validation/run_semantic_classification.sh
# Or, after the initial pilot is satisfactory:
sbatch --export=ALL,SMOKE_TEST=0,CLASSIFY_CONDITION=all ISC-CI_LLM_validation/run_semantic_classification.sh
```

The review template appends new descriptions without overwriting earlier review.
Freeze another condition with `--stage freeze --condition v3_1_B`, or the entire
inventory with `--stage freeze` once all conditions are ready. Existing frozen
assignments cannot be revised in place. An unresolved label blocks pretraining; no convenient fallback class
or membership/feature filtering is applied.

## Human Pilot and Schedule Lock

```bash
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage pilot --phase 1 --resume
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage context --phase 1 --resume
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage benchmark --device cpu
```

The pilot uses only reviewed human features, no pretrained weights, and no
size/category/naming supervision. Provisional pilot parameters are in
`configs/semantic_retraining_r2.json`: these are not an approved full schedule.
Inspect native loss, positive recall, worst absolute error, negative baseline,
updates, and exposure. The convergence criterion is maximum error <0.1 over the
complete output vector. The code never substitutes CICO's 400 epochs for ISC.

The benchmark performs bounded synthetic updates at 88, 385, and 87,315 outputs.
It uses the same full BCE objective, streamed in chunks; equivalence of loss and
all gradients is tested. It records throughput and memory. Process RSS is a
high-water mark, not incremental model allocation. A GPU semantic schedule needs
a benchmark on that device (`--device cuda`), not a CPU benchmark substituted for
GPU evidence. The CPU launcher below assumes a CPU training configuration.

Before full training, set `semantic.full` to explicit TrainingConfig parameters,
`semantic.schedule_rationale` to the training-only evidence, and
`semantic.schedule_locked` to true. Choose limits/stopping/failure policy before
inspecting new human behavioral outcomes. Do not automatically copy the synthetic
fixture's learning rate or assume the provisional pilot budget is adequate.

The first full run freezes an experiment lock. Later changes require a new
experiment namespace. Code, taxonomy, mappings, matrix, configuration, and
completion criteria are checked on resume. A resource-limited or nonconverged
convergence-mode run cannot publish transfer activations. Fixed-budget comparisons
can be specified explicitly, with convergence status still reported; the human
reference must learn its own environment before downstream expansion.

Semantic training resumes optimizer, RNG, minibatch order/cursor, and exposure.
Representations are canonical CPU sigmoid activations, not weights or preactivations.
Downstream incomplete seeds restart the original deterministic learning loop;
completed seeds are validated and skipped. No completed run is silently replaced.
Plotting-only edits do not invalidate training weights, but substantive training
changes do. Preflight must be refreshed when its code signature changes.

## Phased Production

Every stage is explicit. No command below automatically runs its successor.
Four seeds are paired across stages and conditions; they are not four random
feature matrices. V3.1-B is the prespecified LLM pilot by design correspondence.

```bash
# Phase 2: human, fixed random_human, and V3.1-B, four seeds each.
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage semantic --phase 2 --workers 4 --resume
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage semantic-evaluate --phase 2
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage context --phase 2 --workers 4 --resume
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage evaluate --phase 2

# Phase 3: all 12 enabled semantic sources and matched diagonal pairs.
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage semantic --phase 3 --workers 4 --resume
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage semantic-evaluate --phase 3
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage context --phase 3 --workers 4 --resume
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage evaluate --phase 3

# Phase 4: diagonals plus either-axis human/random controls, 54 enabled pairs.
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage context --phase 4 --workers 4 --resume
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage evaluate --phase 4

# Phase 5: train the remaining 90 enabled pairs; evaluate all 144 enabled pairs.
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage context --phase 5 --workers 4 --resume
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage evaluate --phase 5
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage report --phase 5
```

`--condition`, `--semantic-source`, `--context-source`, and `--seed` allow bounded
subsets. The entire requested source cohort is checked before training workers
start. Stage 1 evaluation must exist for each semantic source before full CICO
training. CICO retains 400 epochs, 1024 episodes/epoch, batch 128, Adam .001,
task-loss weight .5, one/two supports, zero padding, and frozen transferred hubs.
Other CICO weights initialize fresh for each (S,C,seed).

A separate CPU launcher requests 8 CPUs / 32 GB RAM and defaults to synthetic
smoke. For example:

```bash
sbatch --export=ALL,PIPELINE_STAGE=smoke ISC-CI_LLM_validation/run_semantic_stage.sh
sbatch --export=ALL,PIPELINE_STAGE=pilot,PHASE=1 ISC-CI_LLM_validation/run_semantic_stage.sh
sbatch --export=ALL,PIPELINE_STAGE=semantic,PHASE=2,WORKERS=4 ISC-CI_LLM_validation/run_semantic_stage.sh
```

Optional `CONDITION`, `SEMANTIC_SOURCE`, `CONTEXT_SOURCE`, `SEED`, `CONFIG_PATH`,
and `OUTPUT_DIR` are forwarded. Explicit seed arrays must be 0-3. Classification
uses the four-GPU launcher; CPU scientific stages do not reserve those GPUs.

## Evaluation and Outputs

Original human datasets, aliases, queries, probes, scoring, CV folds, common LCA,
and 2000-draw item/seed procedure are unchanged. Changed behavioral settings are
rejected against the frozen protocol. Every model gets item/trial predictions and
an original graph/scorer parity check. Available human reliability is reused.

Separate outputs cover raw features, pretrained semantic activations, and full
ISC-CI behavior. Reports include all 196 cells and all 840 planned scientific
models, even when not run. Planned, partial, diagnostic, failed, and completed
states are not interchangeable. Stage 1 covers source RDMs, category geometry,
cross-seed stability, task-sensitive control, and transfer across feature spaces.
Raw/semantic geometry uses common defined pairs with coverage reporting. Original
CICO common-probe comparisons retain the historical zero fallback for undefined
values rather than silently changing the existing evaluation convention.

Main effects/interactions are descriptive within paired seeds and require a
balanced finite factorial. Unbalanced phases explicitly report nonestimability;
prespecified controlled source-axis and matched-pipeline contrasts retain the
original paired item/seed intervals. The 196 cells are not independent datasets.
Preference is not accuracy; averaged domain correlations are not pooled r.
Exploratory geometry-behavior associations retain these limitations.

Figures are saved-data-only SVG/PDF/300-dpi PNG with hashed source tables. They
include native learning, task coverage/control, raw and semantic RDMs, human
similarity, feature-space transfer, crossed human behavior, and prespecified
contrast intervals. Semantic RDM panels display ranked cosine dissimilarity so
the sigmoid offset does not obscure relative structure. Missing results stay
missing; reports do not invent plots or numerical outcomes.

## November 2026 Human Comparisons

`PRD_ISC_Human_comps.md` defines a separate frozen study using existing converged
Stage1 encoders, not the earlier196-pair factorial plan. Its entry point is
`run_isc_human_comparisons.py`; see [HUMAN_COMPARISONS.md](HUMAN_COMPARISONS.md).
The new original behavioral fidelity gate passed before cohort training.
This study pins12 matched sources (48 paired seeds) and six focused crosses
(24 paired seeds), with no Stage1 retraining or deferred large V4 ensembles.
Outputs are versioned under `semantic_retraining_human_behavior_20261103`.
Do not use the older factorial launcher to reproduce this narrower design.

## Encoder Mechanism Diagnostics

`PRD_ISC_encoder_diff.md` is implemented by `run_isc_encoder_diagnostics.py` in
the separate `semantic_retraining_encoder_diagnostics_20261103` namespace.
See [ENCODER_DIAGNOSTICS.md](ENCODER_DIAGNOSTICS.md) for diagnostic-only,
training, evaluation-only and report commands, verified-metadata limitations,
blocked taxonomy restoration and the separately labeled exploratory probes.
The default command performs diagnostics only; it does not train models.
