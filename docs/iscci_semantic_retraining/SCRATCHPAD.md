# ISC Semantic Retraining Scratchpad

## 2026-10-28: Initialization / M0 RED preparation

Goal: implement PRD-isc-creation.md as a separate, gated extension. No existing
judgments, matrices, checkpoints, predictions, or figure outputs may change.

Inspected: validation README, RANDOM_FEATURE_CONTROL.md, DECISIONS.md,
V4_20261002_RUN.md, FINAL_FIGURES.md; run_validation.py; dataio.py; modeling.py;
training.py; existing evaluation and human-behavior interfaces. The original ISC
checkout is present at upstream/IntegratedSemanticsControl (not the adjacent
ISC-CI repository). Its revision is 4ecc76d4817fb927d2ad79dfbe1ff44ea72affc0.
Read its models.py and data.py. No downloaded code or pretrained weights are
needed to initialize a new semantic model.

Known issues to resolve: Appendix A taxonomy and original task-ID ordering;
authoritative human feature mapping; frozen classifier identity; classification
human review; a training-only resource/convergence pilot. Full training is blocked
until these gates pass. No behavioral outcomes will select these settings.

M0 test command (from project root):
`/Users/mg9965/.pyenv/versions/3.11.8/bin/python3 -m pytest -q ISC-CI_LLM_validation/tests/test_semantic_inventory.py`

Next: run the new inventory tests before implementing the module; record RED,
then implement strict ordered binary loading and immutable source inventory.

M0 outcome: RED collection failed as intended with ModuleNotFoundError for
semantic_retraining. Implemented inventory.py. Same command GREEN: 3 passed
(6.70 s). `git check-ignore docs/iscci_semantic_retraining/SCRATCHPAD.md`
returned 1 with no output: this log is not ignored. No existing inputs changed.

## 2026-10-28: Taxonomy source investigation and approved deviation

Visually inspected Appendix A, Table A1, PDF pages 111-113 of the original ISC
manuscript hosted by Princeton. The prose claims 33 semantic classes, but there
are 32 named rows. Released data use all 33 numeric contexts. The public source
contains no task-name dictionary. Original Wu-Barsalou (2009) uses 37 subtypes,
not this modified inventory. Downloaded the original Leuven archive linked from
Gert Storms' KU Leuven resources page. Inspected all 58 XLS workbooks / 590 sheets:
no taxonomy-header matches or feature-type dictionary found. Parsing uses xlrd
2.0.2 installed only in /private/tmp/iscci-taxonomy-audit-deps.

Investigator decision: **Prepare explicit 32-class reconstruction**. This changes
the primary task vocabulary from the PRD's unresolved 33 to the 32 documented
classes. Do not claim original numeric ID correspondence or exact released
350-object encoder reproduction. A future verified 33-class run must use a new
protocol/output namespace. All conditions, including human/random_human, use
the same reconstructed vocabulary. Human assignments are reconstructed, not
ground-truth annotations. This decision precedes any new behavioral evaluation.

Next: M1 strict taxonomy validation and versioned 32-class specification; then
classification infrastructure. No real feature classifications or training yet.

M1 RED: `python3 -m pytest -q ISC-CI_LLM_validation/tests/test_task_taxonomy.py`
failed collection with missing semantic_retraining.taxonomy. Implemented strict
taxonomy.py and the investigator-approved task_taxonomy_32_reconstructed.json.
M1 + M0 GREEN: same interpreter as M0, `-m pytest -q
ISC-CI_LLM_validation/tests/test_task_taxonomy.py
ISC-CI_LLM_validation/tests/test_semantic_inventory.py`: 5 passed (6.57 s).
New stable IDs are Table A1 row order, explicitly not original context IDs.
Descriptions/neighbor guidance are reconstruction metadata. No extra class added.

## M2: Metadata classification infrastructure

RED: `python3 -m pytest -q ISC-CI_LLM_validation/tests/test_feature_classification.py`
failed on missing semantic_retraining.classify_features. Implemented exact-text,
batched transactional SQLite cache, fixed classifier configuration, full response
validation, uncertainty and human-review freeze gates, and strict retained-ID
description joins. GREEN: 3 passed (9.55 s), including all real retained IDs in
all 14 inventories. No LLM requests performed. Actual classifications, separate
ambiguity adjudication, and stratified human review remain pending; this is an
infrastructure gate, not a claim that M2's scientific deliverable is complete.
M3 onward may be fixture-tested but cannot train real models before M2 is ready.

Additional audit finding: data.load_leuven parses output tokens with `[:-1]`,
but the terminator is attached to the last ID (e.g. `351;`). This discards one
true output in every semantic row. 1,532 / 6,007 rows become all-zero. The input
file itself preselects nonempty object-task pairs; adding 1,050 auxiliary rows
gives the paper's 7,057 examples. Requested an explicit decision about preserving
the PRD target formula versus reproducing this parsing bug. Fixture tests use
the stated PRD formula; no real data adapter is authorized for training yet.

## 2026-10-28: Investigator approval of target correction / M3

Investigator: "Well let's correct it. It's likely an actual bug from the original
programmer." Decision: use complete semantic targets and positive object-task
pairs for the new 32-class experiment. Do not reproduce the final-ID deletion.
Preserve the released checkout and all completed experiments, and clearly label
the new adapter as corrected rather than byte-equivalent to the released parser.
This approval does not establish how every historical checkpoint was trained.

Expanded regression tests before implementing training_adapter.py: attached and
separate semicolon; singleton positives; malformed text; all 6,007 real semantic
patterns; task-irrelevant zero targets; exact feature slices; immutable matrix
snapshot; invalid assignments; inactive tasks and objects without examples.

RED command: `/Users/mg9965/.pyenv/versions/3.11.8/bin/python3 -m pytest -q
ISC-CI_LLM_validation/tests/test_isc_training_targets.py`.
Outcome: intended ModuleNotFoundError for semantic_retraining.training_adapter.
Implemented corrected legacy-ID parser plus matrix-native TaskDataset. No input
matrix or legacy source file is rewritten. Targets retain all positive features
of the selected task and explicitly suppress all other feature classes.

M3 GREEN: same command, **8 passed (1.29 s)**. All 6,007 corrected released rows
retain their final feature; all 1,532 singleton-positive rows remain positive.
New matrix-native targets follow the complete target formula, not legacy token
deletion. No real training was started.

## M4: Architecture fidelity infrastructure

RED: `/Users/mg9965/.pyenv/versions/3.11.8/bin/python3 -m pytest -q
ISC-CI_LLM_validation/tests/test_isc_architecture.py` failed with the intended
missing semantic_retraining.modeling module. Tests execute the ISCModel class AST
from the unedited local upstream file, avoiding unrelated imports and training
side effects. Both bias modes must have identical initialized state dictionaries
and bitwise-identical logits and activations. Tests additionally require a
task-independent 64D sigmoid hub, 16D task and 128D dependent layers, full-vector
BCE gradients, and ordinary PyTorch train/eval modes.

Implemented modeling.py without reading pretrained weights. Default no-hidden-
bias mode matches the published hidden architecture and released no-bias model;
the direct output bias remains trainable, initialized at -2, as in executable
upstream. The alternate biased mode is supported only for parity testing, not
silently mixed into an experiment. Optimizer/training orchestration will remain
separate rather than shadow nn.Module.train as the old class does.

M4 GREEN: same interpreter, `-m pytest -q
ISC-CI_LLM_validation/tests/test_isc_architecture.py
ISC-CI_LLM_validation/tests/test_isc_training_targets.py`: **12 passed (2.22 s)**.
Both bias variants match the unedited reference bitwise at initialization and
forward evaluation. These are architecture checks, not a completed semantic
learning or behavioral-reproduction claim.

Refactor: ran `python3 -m black ISC-CI_LLM_validation/semantic_retraining` and the
five new test modules. Added AUDIT.md and archived the original PRD alongside
this log. No original source was patched. Original upstream `git status
--porcelain` returns no changes. Rehashed both completed figure manifests:
**236 distinct frozen input files match their recorded SHA-256 values**.

`git diff --check` over the entire worktree encountered the pre-existing Git LFS
clean filter trying to write .git/lfs/tmp, which this sandbox disallows. Scoped
`git diff --check -- ISC-CI_LLM_validation/README.md` passes. No LFS shard files
were changed or repaired. `git check-ignore` for the three documentation files
and training_adapter.py returns 1 with no output: none is excluded.

Regression in progress: `python3 -m pytest -q ISC-CI_LLM_validation/tests` using
the same verified interpreter. Full semantic training remains blocked on actual
classifications/review and a separately locked training-only pilot schedule.

Regression complete: `/Users/mg9965/.pyenv/versions/3.11.8/bin/python3 -m pytest
-q ISC-CI_LLM_validation/tests`: **74 passed in 22.67 s**. This includes every
existing validation test plus inventory, taxonomy, classification-cache, corrected
target, real released-pattern, and architecture-parity tests. No tests skipped.

Next concrete action for the remaining PRD: freeze the classifier model/revision
and execution endpoint, classify the real descriptions, adjudicate ambiguity,
and obtain stratified human review before freezing mappings. Then implement and
test training-only convergence/resource diagnostics. M5-M12 scientific execution,
full semantic training, crossing jobs, and new behavioral results are not complete.

## M5: Semantic Learning and Exact Resume (2026-10-28)

New tests first: `python3 -m pytest -q
ISC-CI_LLM_validation/tests/test_isc_training.py` (same verified interpreter as
above). RED: missing semantic_retraining.train_isc. Implemented random-only
initialization, full-vector BCE/Adam, explicit convergence versus fixed budgets,
maximum-error diagnostics, negative baseline, exposure, and mid-epoch resume of
optimizer, RNG and minibatch cursor.

Initial synthetic fixture at upstream constructor LR .05 failed the unchanged
max-error <.1 criterion: error ~.5000, with task cues collapsed. Training-only
diagnostic on this four-pattern fixture: LR .01 reached .08155 in 92 epochs;
.005 reached .09904 in 124; .001 reached .09957 in 354. The fixture test now
explicitly uses LR .01, retaining all success assertions and the 800-epoch cap.
This is not a selected real-data training schedule, nor a behavioral-data fit.
The public constructor's .05 default is retained in TrainingConfig for audit
transparency; real settings still require a human-reference training-only pilot.

M5 GREEN: focused training tests: 3 passed (2.24 s). Interrupted mid-epoch
continuation matches uninterrupted weights, optimizer updates, and exposure.
Investigator selected the same Qwen 72B model used to generate the feature spaces
for classification. Existing cluster scripts identify Qwen2.5-72B-Instruct; record
its actual local model revision rather than guessing a Hugging Face commit.

## M6: Exact Large-Output Objective

RED: `python3 -m pytest -q ISC-CI_LLM_validation/tests/test_large_output_equivalence.py`
failed importing missing backward_bce and estimate_memory. Implemented output
streaming with summed BCE normalized by the full batch-by-feature count; all
features remain in both the objective and evaluation. No negative sampling,
class weighting, or task-only loss. Tests compare dense loss and every parameter
gradient in float64 for nondivisible chunks, and assert bounded target requests.

M6 GREEN: dense/chunked equivalence plus training regressions: 7 passed (2.12 s).
No real ensemble training executed. Resource estimates explicitly identify their
lower-bound nature; measured device benchmarks remain necessary before full jobs.

## M7: Checkpoints and Sigmoid Extraction

RED: `python3 -m pytest -q ISC-CI_LLM_validation/tests/test_semantic_representations.py`
failed importing missing extract_representations. Implemented atomic checkpoint
and progress writes, run locking, complete/incomplete manifests, source/taxonomy/
classification/config/code/version signatures, exact-state resume, and ordered
sigmoid activation export. Nonconverged convergence-mode runs cannot publish
transfer representations. Reuse validates every artifact hash and recomputes
activations from the checkpoint, without reading old pretrained weights.

M7 GREEN: 2 passed (2.19 s), including corruption, changed-source rejection,
explicit resume, and no embeddings for failed convergence.

## M8/M9: Frozen Transfer and Original CICO Training

RED: `python3 -m pytest -q ISC-CI_LLM_validation/tests/test_embedding_transfer.py`
failed importing missing transfer_embeddings. Implemented exact float32 transfer,
strict identity/order checks, original zero padding row, and reuse of the existing
train_model and save_checkpoint functions with unchanged production settings.
Two-epoch diagnostics are explicitly incomplete scientifically and cannot become
400-epoch models. Other weights initialize freshly from each paired seed.
Interrupted downstream seeds restart the existing deterministic learning loop;
semantic-stage optimizer/cursor resume remains exact. Output guards refuse old
workspace artifact directories before writing. Both stages use new namespaces.

GREEN with semantic extraction and original training protocol regressions:
8 passed (4.84 s). Tests check exact transferred bits, order failures, gradient
freezing, source labels, and existing sampler/spawn equivalence. No real model
training performed. All new fits so far use tiny synthetic fixtures.

## M2 Completion Infrastructure: Qwen, Adjudication, Human Review

RED regression command: `python3 -m pytest -q
ISC-CI_LLM_validation/tests/test_feature_classification.py -k
'reviews_cover or separate_adjudication'`: 2 failures, as intended (unstratified
review accepted; separate instruction unsupported). Added strict per-source,
nonempty-class review coverage and an independently logged ambiguity prompt.

New workflow tests first failed collection on missing classification_workflow.
Implemented full local weight-shard/config fingerprinting, deterministic Qwen
transport, raw request/response audit, incremental exact-description caches,
separate adjudication, append-only review templates, and immutable per-condition
freezes. Human/random share assignments. Reviewing/freezing human first does not
require classifying all 87k ensemble features. Later conditions append without
changing the human freeze or invalidating its per-condition source hash.

One sampling fixture initially omitted the required uncertainty flag and failed
with KeyError. Corrected the fixture to supply complete classification metadata;
no review assertion or uncertainty requirement was weakened. Combined workflow,
classification, and crossing tests: **10 passed (8.41 s)**.

Additional RED: incremental freeze test failed on the missing task-coverage CSV.
Added all 32 class rows, positive associations, valid object-task counts, sparse
and inactive flags, reviewed agreement, original uncertainty, object coverage,
and feature coverage. Freeze snapshots retain classification evidence and human
reviews, not just their hashes. Combined workflow/report tests: **5 passed
(19.25 s)**. Real Qwen labels and human reviews remain pending.

## M10: Registry and Readonly Planning

RED: test_semantic_crosses.py failed importing run_crosses. Implemented the full
56-semantic / 784-context registry and explicit phased subsets: 14 diagonals,
64 configurations through controls, 132 remaining LLM off-diagonals. Dry-run
includes source IDs, seeds, output locations, config hash, memory estimates, and
blocking gates without creating output directories. No phase auto-promotes.
The investigator's 32-class and corrected-target approvals are encoded in the
separate protocol/configuration. The prespecified pilot LLM source is V3.1-B,
chosen by design correspondence, not new behavioral performance.

## M11: Original Human Evaluation and Reporting

RED: test_semantic_evaluation.py failed importing evaluate_crosses. Implemented
original nine-domain similarity items and CV, common-defined RDM coverage,
within/between-category agreement, all class-dependent versus independent
geometry, cross-seed stability, and feature-space transfer. New context evaluation
calls the existing run_predictions, summarize_behavior, paired contrasts, and
original graph/scorer fidelity without changing their scientific code.

GREEN: **4 passed (2.96 s)**, including scorer identity, missingness, and paired-
seed factorial decomposition. Stage 1 outputs remain separate from full ISC-CI
human outcomes. Reuse the original 2000 crossed item/seed draws, common LCA and
original human reliability. Main source/context effects and interactions are
descriptive within paired seeds; controlled source-axis contrasts use the frozen
paired bootstrap, not an independence assumption across 196 cells.

Reporting RED: missing report_results module. Added all-196 condition and all-840
model tables, explicit planned/partial/complete states, three evaluation levels,
saved-data-only figures and hash manifests, and fixed-cohort geometry/behavior
associations. Combined report/evaluation/CLI checks: **8 passed (20.21 s)**.
These tests do not claim actual human trial predictions have been generated.

## Execution and Cluster Infrastructure

CLI RED: missing cli module. Added stage, source, condition, paired seed, dry-run,
resume, worker, device benchmark, output, classification, and review arguments.
Synthetic end-to-end smoke stays outside real model directories. CLI tests:
**3 passed (3.05 s)**. Missing scientific gates fail before training writes.

Cluster script RED: test_semantic_cluster.py failed because the script was absent.
Added run_semantic_classification.sh, matching the existing module/conda/cache/
vLLM launch pattern and 4 x 80-GB GPU, 8 CPU, 32-GB RAM request. It defaults to an
isolated eight-description Qwen smoke; non-smoke defaults to human labels, not
the full inventory. Prepare/preflight and actual-weight fingerprinting precede
server startup. Uses SQLite resume, health checks, and server cleanup. Cluster
static/syntax plus CLI tests: **4 passed (2.96 s)**. Nothing submitted to Slurm.

## M12: Preservation and Strict Gates

RED: test_semantic_retraining_regression.py failed importing gates. Implemented
frozen-history/hash verification, portable saved-path resolution, strict current-
code/inventory/taxonomy gates, and reviewed per-matrix assignment checks. Tests
reject corrupted inputs, stale/failed gates, and old artifact output paths.
Combined preservation/registry GREEN: **5 passed (1.23 s)**.

Next: finish integration verification, run the full regression suite and bounded
synthetic benchmark, write reproduction instructions, and audit remaining gaps.
No full Qwen classification, real semantic pilot, real model retraining, or new
human behavioral evaluation has been performed during implementation.

## 2026-10-28: Integration Hardening / Final RED-to-GREEN Checks

Commands below use the M0 interpreter and `-m pytest -q`; test paths are under
`ISC-CI_LLM_validation/tests/`. Each regression was written before its fix.

- `test_embedding_transfer.py -k relabelled`: RED rejected the unsupported
  expected_identity argument. Added strict semantic/context/seed identity checks;
  GREEN: 3 passed (1.89 s).
- `test_semantic_retraining_regression.py -k plotting_only`: RED unsupported
  code_hashes scope. Scoped immutable training dependencies separately from the
  complete preflight code signature; combined GREEN: 9 passed (3.26 s).
- `test_semantic_evaluation.py -k modified_behavioral`: RED did not reject
  changed behavioral settings. Enforced equality to frozen original evaluation;
  GREEN: 5 passed (2.45 s), then integration 6 passed (2.71 s). Finite-only means
  avoid empty-cell warnings without inventing outcomes.
- `test_semantic_reporting.py -k saved_behavior`: RED missing matched-pipeline
  contrast figures. Added saved-data-only comparison intervals and control axes;
  GREEN: 2 passed (19.61 s). Interval endpoints are plotted directly, not clipped
  to means. Synthetic PNG/PDF fixture was visually inspected: labels/intervals
  fit; this is not a scientific-results figure.
- `test_semantic_cluster.py -k cpu_stage`: RED absent CPU launcher. Added explicit
  one-stage CPU job with condition/seed/config forwarding and no auto-promotion;
  combined GREEN: 4 passed (4.74 s).
- `test_semantic_crosses.py -k canonical`: RED absent default chunk_size in the
  locked config. Canonicalized TrainingConfig before signatures; combined
  crossing/CLI GREEN: 7 passed (2.87 s).
- `test_semantic_cli.py -k entire_requested`: RED allowed workers to start when
  another requested mapping was missing. Validate the entire cohort first.
- `test_semantic_crosses.py -k context_memory`: RED estimated 103809 parameters
  instead of actual 101761 for human CICO. Separate exact downstream graph and
  sampler memory estimates; GREEN: 4 passed (1.42 s).
- `test_semantic_cli.py -k unconverged`: RED returned process status 0 instead of
  2 for unsuccessful convergence. Aggregate stage success now requires complete
  scientific runs (or explicit diagnostic completion), so Slurm sees failure.
  Final complete-suite GREEN below includes this regression.

Canonical CPU sigmoid extraction prevents a GPU/CPU one-ULP restore mismatch.
Every context evaluation validates the expected source pair/seed. Full phase-5
evaluation covers all 196 pairs, not only the last 132 newly trained pairs.
Unbalanced/nonfinite factorial cells report not_estimable. Output tables include
all 196 pairs and 840 planned models; missing runs remain explicit. Synthetic
smokes use code-versioned directories, preserving earlier toy checkpoints.

## 2026-10-28: Local Verification and Scientific Handoff

No Qwen API calls, real semantic training, real CICO training, or Slurm submissions
were performed. Real task mappings still require investigator review.

Executed from project root with the M0 interpreter, MPLCONFIGDIR under
`/private/tmp`, and OMP/MKL/OpenBLAS thread counts set to 1:

1. `ISC-CI_LLM_validation/run_semantic_retraining.py --stage prepare`: all
   fourteen frozen inventories resolved; 87,679 unique semantic descriptions.
2. `ISC-CI_LLM_validation/run_semantic_retraining.py --stage preflight`: final
   **115 passed (25.47 s)**, no warnings/stderr; **316 frozen files unchanged**.
   Full-code gate signature:
   `f8490530c9a5412fe01c21306cb2c361a8c86990f4f11f24fc3a41c301c0d574`.
   Historical fidelity manifest SHA:
   `bd1a3d078106cc73944b7bbba42771b31721cbe88352e92fe9648f38e1b810be`.
3. `ISC-CI_LLM_validation/run_semantic_retraining.py --stage benchmark --device cpu`:
   passed finite full-BCE updates at 88, 385 and 87,315 outputs. Largest update
   took 0.225 s with process high-water RSS 711,802,880 bytes (about 0.663 GiB).
   One bounded synthetic update is not proof of real-model convergence or a
   forecast of full runtime; cold/warm timing differences are not scaling claims.
4. `ISC-CI_LLM_validation/run_semantic_retraining.py --stage smoke`: bounded
   five-object synthetic ISC-to-CICO integration only; result recorded below.
5. `ISC-CI_LLM_validation/run_semantic_retraining.py --stage report --phase 3`:
   saved planned tables for all 196 conditions, zero scientific models, no fake
   figures, experiment_complete false. Original reports are not modified.

`bash -n` passed for both new Slurm launchers. Scoped `git diff --check` passed.
`git check-ignore` for scratchpad, workflow, CLI and classification launcher
returned 1/no output: these files are not silently ignored. They are new worktree
files, not committed automatically. Existing 32 V4 shard-resolution modifications
and the unrelated recovery script were left untouched.

Documentation: AUDIT.md now distinguishes implemented infrastructure from pending
scientific gates. WORKFLOW.md records exact cluster commands, required ignored
inputs, review/freeze protocol, pilot/schedule lock, staged training, resume
semantics, three evaluation levels, and historical CICO missing-value convention.

Next action: cluster Qwen eight-description smoke, then human-vocabulary
classification and stratified review. Freeze reviewed human/random mappings,
run the training-only human pilot, document and lock its full schedule before
expanding. No human behavioral results may select labels, filters, or settings.

Final versioned synthetic smoke: passed, 91 semantic epochs, maximum error
0.0802, positive recall 1.0, followed by the unchanged two-epoch downstream
diagnostic. Saved gate explicitly records real_models_trained = 0. A post-smoke
readonly preservation command initially used the nonexistent config key
output_root; corrected to output_directory (no pipeline code change).
Corrected post-smoke check passed: all 316 historical files still match the
preflight snapshot.

## 2026-10-29: Missing Cluster Matrices / Input Transfer

Investigator's isc_task_classes_1640624 job stopped at prepare because the cluster
lacked validation_v4_20261002/data_matrices/human.csv. Confirmed all saved matrices
exist locally; the 13-condition matrix directory is about 100 MiB. They are
Git-ignored generated inputs and are not delivered by git pull. No model or
judgment changes are appropriate, and old training must not be rerun to fix this.

RED command: M0 interpreter `-m pytest -q
ISC-CI_LLM_validation/tests/test_semantic_inventory.py -k missing_inventory`.
Two failures: empty checkout reported only the first missing file; partial
checkout attempted to parse the existing file before reporting other absences.
Added initial all-condition existence validation with explicit transfer guidance.
Regression fixtures preserve every existing byte and assert no files are created.
WORKFLOW.md now gives Mac-to-cluster rsync for the frozen matrices and the saved
random control, preserving paths without replacing existing files. It also
requires login-node prepare/preflight before another GPU allocation and notes
that additional ignored historical inputs may need transfer as well.

No network transfers, cluster submissions, regenerated matrices, or model calls
were performed during this repair. GREEN/full regression results follow below.

GREEN: inventory tests 5 passed (4.04 s). Full CLI preflight: **117 passed
(17.72 s)**, no stderr, 316 historical files unchanged. Signature:
`63398b16c4997892b9a22fcbce01482e233caa97009bd231a3f6fc74986e8db7`.
`git diff --check` passed. Local benchmark and versioned synthetic smoke were
refreshed against this code revision; these never authorize real training.

## 2026-10-29: Investigator-Requested Git LFS Publication

Investigator asked to push the missing matrices to the repository instead of
requiring a separate transfer. Publish exactly the 14 saved matrices with scoped
Git LFS attributes, force-adding these ignored files only. No force push or
history rewrite is needed; GitHub main was confirmed at local parent 96416d5.
Other generated artifacts remain ignored. No matrices were regenerated.

RED regression: M0 interpreter `-m pytest -q
ISC-CI_LLM_validation/tests/test_semantic_inventory.py -k configured_for_git_lfs`
first exposed a test transport error (Git's -z stdin also requires NUL-delimited
input); corrected the fixture, then confirmed the intended failure: filter
unspecified rather than lfs for the frozen matrices. Added the two narrow
.gitattributes patterns. Updated missing-input instructions to git pull plus
filtered git lfs pull, retaining rsync as an optional fallback.

GREEN full CLI preflight: **118 passed (19.76 s)**, no stderr, **316 historical
files unchanged**. Signature:
`17fdc1965517dd97ed66d370d8ffe9e6101bb038d06473d11ddec5964b7294fb`.
Inspected staged human and largest ensemble files: both are three-line LFS
pointers, not CSV payloads in ordinary Git objects. Largest payload is 52,915,127
bytes. Staged diff whitespace check passed. Commit/push contains this publication
and the immediately preceding missing-input diagnostic/tests/documentation fix.

## 2026-10-30: Complete Cluster Input Closure

Investigator retrieved all 14 matrices successfully. Prepare then failed on
v3_A_cluster_labels.csv; preflight independently failed on the original figure
manifest. The preceding matrix-only publication was insufficient for a fresh
checkout. Audited the complete dependency closure: frozen history and its source
files/checkpoints, all retained feature-description joins, original human tasks
and references, semantic graph/target fixtures, and downstream reliability tables.

Added a deterministic Git LFS input bundle and relative-path/checksum manifest.
run_semantic_inputs.py --install uses only the standard library, validates all
payloads before writing, skips matching files, accepts only exact LFS pointers,
and stops on conflicting scientific files. It does not regenerate data or weaken
fidelity gates. The classification launcher calls it before prepare/preflight.
All scientific outputs remain separate from these existing reference inputs.

TDD RED: `python -m pytest -q ISC-CI_LLM_validation/tests/test_semantic_inputs.py`
failed collection on missing semantic_inputs. Implemented payload/hash validation,
idempotence, conflict protection, traversal/link/duplicate-member rejection and
CLI installation. Initial GREEN: 13 passed (0.17 s).

First real bundle build correctly stopped on a byte-level category-file mismatch:
the historical adjacent-repository file uses CRLF; the upstream checkout copy
uses LF. They must not be substituted under an exact SHA gate. Package the exact
historical bytes in inputs/reference_sources without changing either original.
Additional fixture tests cover reference aliases and deterministic output.

Portable path regression first failed because an original-machine absolute path
was preferred even when the current checkout had its own file. Another RED
showed no support for the byte-exact packaged external reference. Prefer current
checkout paths and packaged references before legacy fallbacks. Combined initial
GREEN: 20 passed (1.60 s). Validation and isolated-checkout results follow below.

Final frozen package: **345 files**, 378,994,665 compressed bytes (about 361 MiB),
SHA-256 `a29d404e23f48fe5922946719a02c702ebd7db374f790f667ef7f6476d1e6948`.
Manifest includes all 14 matrices, six prompt-specific label tables, candidate
descriptions, frozen figure/history sources and prior checkpoints, original
upstream task data/code/notebooks, and the exact external category reference.
It excludes raw shard judgments, Qwen weights, and new experiment results.

Verified bootstrap with `python -S` (no scientific site packages). The existing
workspace needed only the new byte-exact reference copy; no pre-existing file was
replaced. Repeated install is idempotent. Original-workspace preflight:
**137 passed (35.81 s)**; 316 historical files unchanged, no stderr.

Fresh-checkout reproduction under `/private/tmp/iscci-clean-inputs-fvfHk5`:
created local clone metadata without checkout, exported staged tracked files with
GIT_LFS_SKIP_SMUDGE=1, and materialized only the published bundle. No ignored
original-workspace artifacts were copied separately. Standard-library installer
restored 331 files and verified all 345. Second invocation installed 0.
Prepare resolved all 14 conditions / 87,679 descriptions. **Preflight passed all
137 tests (33.14 s)** with 316 preserved files, no stderr. Both environments have
the same gate signature:
`66faef6b785e65d7aeb18d8337e787681fea052cd90382783b3821c97567050b`.
Historical fidelity manifest SHA remains
`bd1a3d078106cc73944b7bbba42771b31721cbe88352e92fe9648f38e1b810be`.

Additional tests cover all missing/changed paths, stdlib-only CLI, deterministic
reference-alias packaging, complete real input closure, unsafe paths (including
root), symlink destinations, corrupt archive/hash/payload, duplicate members and
non-overwrite on conflicts. `bash -n` and whitespace checks passed. The staged
archive is a three-line LFS pointer. No Qwen calls, new judgments, scientific
model training, altered evaluation settings, or Slurm submissions occurred.

Next cluster action: pull the fix and only the frozen-input LFS bundle, run
run_semantic_inputs.py --install, then prepare/preflight on the login node before
submitting the Qwen smoke job. Do not delete differing cluster results: the
installer intentionally stops for a comparison instead of overwriting them.

## 2026-10-30: Investigator Defers Full V4 Categorization

Investigator requested postponing the full V4 task-categorization workload while
running other conditions. Interpreted full V4 as the two 80k-plus completed
ensemble inventories, not the smaller fixed-B or source-only controls. Explicit
default config defers v4_ensemble_locked_v2 and v4_ensemble_calibrated. All 14
frozen matrices, original checkpoints and scientific results remain unchanged.
This is a compute-driven scheduling decision, not behavioral model selection.

Readonly exact-text count: enabled 12 sources require 2,751 descriptions versus
87,679 in the full design, a 96.86% reduction in descriptions, not a runtime
benchmark. Human-only pilot default remains unchanged. CLASSIFY_CONDITION=all
now means enabled sources; INCLUDE_DEFERRED=1 / --include-deferred is a deliberate
override. Freeze, training, Phase-5 cumulative evaluation and reporting use the
same cohort. Never wait for ensemble classifications to freeze the active set.

RED command: M0 interpreter `-m pytest -q
ISC-CI_LLM_validation/tests/test_semantic_crosses.py
ISC-CI_LLM_validation/tests/test_semantic_cli.py -k
'defer or default_cohort or default_classification or invalid_deferral'`.
Ten failures confirmed missing cohort selection, unguarded deferred sources,
classify/freeze requesting all labels and phase-5 evaluation reintroducing all
784 downstream models. Added shared validated source selection and explicit
override; targeted GREEN: 10 passed (2.56 s).

Reporting RED: unrun report listed only planned; partial geometry crashed on an
absent source's iloc[0]. Reports now retain deferred rows and missing geometry,
with active-cohort completeness separate from full-design completeness. Full
registry remains 56 semantic / 784 context models; 8 / 208 respectively are
deferred. Active design: 48 semantic / 576 context, 144 pairs; staged control
phase 54 pairs and remaining phase 90. Prespecified 14-source factorial statistics
are not silently redefined. Combined planner/CLI/report GREEN: 22 passed (5.59 s).

Updated the old default dry-plan expectation from 56 to 48 to match the approved
schedule; the original full-design dry-run assertion is retained under explicit
include_deferred=True. Added guards against removing human/random/pilot baselines,
unknown IDs or duplicate deferrals. Classification workflow/prompts/cache schema
are unchanged, preserving existing exact-description cache provenance. No model
requests, real training or cluster submissions were performed. Full regression
and actual plan/report checks follow below.

Final full preflight GREEN: **148 passed (33.21 s)**, no stderr; all 316 frozen
historical files unchanged. Gate signature:
`0e36b0b347043b751fe21552610b047ce01ec104c0419939253b9a0303a51c6f`.
Both Slurm launchers pass bash -n; git diff --check passes. Actual CLI dry-run
selects 48 semantic jobs with 12 active sources and both large ensembles listed
as deferred; no scientific artifacts are written by planning. Planned-only
report generation retains 196 pairs and shows the 144-pair active cohort,
without claiming any new model completion. Changes are local, not committed or
pushed in this turn; no production job has been launched.

## 2026-10-30: Expose Cluster Preflight Failure Details

Investigator reported only the generic Tests or preservation failed message.
This does not identify a failed test or prove a changed scientific input. The
cluster's saved stdout/stderr/returncode are still required to diagnose the real
failure; do not assume a dependency or numerical-tolerance issue without them.

Added failing regressions before changes for three outcomes: pytest failure,
before/after preservation mismatch, and preservation verification raising after
tests. RED command: M0 interpreter `-m pytest -q
ISC-CI_LLM_validation/tests/test_semantic_retraining_regression.py -k preflight_failure`.
All three failed because the raised error omitted the actual record path; tests
also require captured failure details and an explicit failed saved gate.

gates.preflight now records separate tests_passed/preservation_passed flags,
changed paths and before/after hashes, a preservation error if any, and Python
identity. It prints actual pytest failure output to stderr and cites the full
record path. Post-test preservation exceptions persist a failed gate rather than
leaving an older successful record. No acceptance criterion or tolerance changed.
WORKFLOW.md supplies an older-version-compatible standard-library command to
print the failed cluster record without dumping all source hashes.

These diagnostics and the prior compute-driven V4 deferral remain local/unpushed.
No claim that the user's underlying cluster failure is fixed is justified until
the saved test output is inspected. Verification results follow below.

GREEN preservation/diagnostic regressions: 9 passed (1.40 s). Full actual local
preflight: **151 passed (33.46 s)**, no stderr, preservation_passed true with
zero changed files and all 316 frozen sources preserved. Signature:
`702d9ccdf41e69c8f04bba4101f63d91c5e0ec5212b0b82dff0f61e2659f6e36`.
The local success does not reproduce or diagnose the cluster's failure. Next:
obtain the cluster's saved stdout/stderr/returncode before choosing any fix.

## 2026-10-30: Cluster Failure Identified as Missing PyArrow

Investigator supplied saved pytest output: returncode 2, collection aborted in
test_v4_downstream_reports.py -> audit_v4_feature_profiles.py -> import
pyarrow.parquet, raising ModuleNotFoundError: No module named pyarrow. This is
a test-collection/environment failure, not evidence of a scientific tolerance
failure. Old records' None preservation fields do not certify a new check.

The traceback uses `/usr/lib64/python3.9/`; earlier cluster model logs used Python
3.13 under PromptControlText. Verified launcher explicitly activates that Conda
environment. First activate it and inspect sys.executable/version, then install
PyArrow there if missing. Use python -m pip, not system pip or sudo. Do not
upgrade Torch/vLLM or change scientific acceptance criteria to fix this import.

Inspected pyproject.toml: only pytest settings, no dependency declaration. Updated
WORKFLOW dependency list and explicit login-node activation/import/install
commands. Deferred V4 task classification does not remove legacy Parquet audit
tests from full preflight. No frozen scientific helper was edited or test skipped.
Local pip metadata confirms PyArrow 26.0.0 / Python 3.11.8; checked Apache Arrow's
official installation documentation. This is an environment-only remedy requiring
no repository update on the cluster. No cluster package installation or job
submission can be claimed from this Mac; investigator must rerun the import and
preflight in the activated cluster environment. Existing code verification remains
151 local tests / 316 preserved inputs; this turn changes documentation only.

## 2026-10-30: Two Cluster Fidelity Tests Hit pandas API Removal

Read investigator attachment 64970fac-2bbe-4b84-8c3e-597ee56e46cf/Pasted text.txt.
Conda interpreter is now correct. Cluster preflight collected tests and reported
135 passed / 2 failed: test_item_probe_matches_unedited_original and
test_fidelity_detects_model_graph_drift. Both raise AttributeError at
pd.errors.SettingWithCopyWarning before the original/reconstructed comparison.
This is a pandas compatibility failure, not observed prediction disagreement.

Verified unchanged behavior_fidelity.py references the warning at line 56 and
that the passing local runtime is Python 3.11.8 / pandas 2.3.2 with that attribute.
Official pandas 3 release notes document removal; pandas 2.3.2 publishes Linux
CPython 3.13 wheels. Do not alter this hash-frozen scientific helper or the saved
manifest to handle the environment mismatch. Pin pandas to 2.3.2 in the activated
cluster environment and verify the actual imported path/version before preflight.

Added a narrow reusable constraints file and documented immediate pip command,
including the risk that visible user-site packages can differ from the Conda
prefix. This is not a full environment lock. No Torch/vLLM upgrade, scientific
source edit, skipped test or changed tolerance is authorized by this fix. The
cluster remedy uses a direct package pin and needs no repository update. Local
recheck of the two reported failing tests follows below; cluster verification
remains the investigator's next action.

Local targeted recheck with pandas 2.3.2: **2 passed (5.21 s)**. The drift test
still rejects deliberately altered predictions; the unchanged reference probe
passes with the original 1e-5 tolerance. Whitespace check passed. No cluster
package change or successful cluster preflight has been claimed.

## 2026-10-30: Investigator Confirms Successful Cluster Preflight

Investigator installed pandas 2.3.2 and verified its imported path under
`/home/mg9965/.conda/envs/PromptControlText/lib/python3.13/site-packages/`.
The subsequently supplied cluster record reports **137 passed (119.73 s)**,
pytest returncode 0, empty stderr, passed true and **316 preserved sources**.
Published-code signature:
`66faef6b785e65d7aeb18d8337e787681fea052cd90382783b3821c97567050b`.
Historical fidelity manifest SHA remains
`bd1a3d078106cc73944b7bbba42771b31721cbe88352e92fe9648f38e1b810be`.
This confirms the cluster environment remedy without changing frozen scientific
code, tolerance or inputs. It is not a completed classification or training run.

Next: eight-description Qwen smoke via SMOKE_TEST=1. The compute-driven V4
deferral, improved failure diagnostics and compatibility constraint remain
local/unpushed; avoid CLASSIFY_CONDITION=all on the current cluster revision
until the deferral update has been published and retrieved. Human-only smoke
and human-only classification do not request the full V4 ensembles. No Slurm
job was submitted by this agent and no new model calls were made in this turn.

## 2026-10-30: Qwen Smoke Passed / Publish Production Cohort

Investigator reported the cluster eight-description Qwen smoke passed, with
smoke_only true, features 8, and production_labels_modified false. HTTP health
and completion calls returned 200; server/worker shutdown is normal cleanup.
This validates the endpoint, output parsing and isolated smoke transport, not
the full classification/review or scientific training stages.

Investigator now requests the production command. Checked published HEAD:
CLASSIFY_CONDITION=all still selects all 14 there; therefore publish the already
requested/tested deferral changes before recommending that command. Publication
also includes the accumulated actionable preflight diagnostics and pandas
compatibility constraint/documentation. No frozen scientific helper, checkpoint,
feature membership or numeric tolerance is changed.

Production command after a successful pull uses SMOKE_TEST=0,
CLASSIFY_CONDITION=all, INCLUDE_DEFERRED=0: all 12 enabled conditions / 2,751
unique descriptions, not the two large completed V4 ensembles. Four 80-GB GPUs,
8 CPUs, 32-GB RAM and existing job time limit remain unchanged. The launcher
refreshes inputs/preflight before model startup and resumes valid cached batches.
The job only classifies/adjudicates features; stratified human review and freeze,
training-only pilot, and explicit full-schedule lock still precede real training.
No cluster job is submitted by this agent. Current regression confirmation is
recorded below before commit/push.

Publication preflight: **151 passed (24.52 s)**, no stderr, preservation passed
with zero changes across 316 sources. Gate signature remains
`702d9ccdf41e69c8f04bba4101f63d91c5e0ec5212b0b82dff0f61e2659f6e36`.
Both Slurm launchers passed bash -n, and whitespace checks passed. GitHub main
was confirmed at ed51a40 before publication; use a normal fast-forward push.

## 2026-11-02: Production Stopped on a Trailing-Space Description Echo

Read investigator attachment d49176e9-ceec-49f0-a796-265d32df9f8c/Pasted text.txt.
The cluster passed bootstrap (345 inputs), preparation (14 inventories), all
151 preflight tests, model fingerprinting and Qwen startup. Initial classification
targeted the intended 2,751 descriptions, not the deferred full V4 inventories.
The last printed progress confirms at least 88 descriptions committed. Progress
prints only every ten batches, so the exact saved count requires the SQLite DB.
The error occurred before adjudication, review or scientific model training.
Shutdown/resource-tracker warnings followed cleanup and are not the fatal error.

Investigator provided request dff7fd6521613ac0368bea5ab554db3923663bcf89e91148ba1fd158c43d3541:
eight features, finish_reason stop, eight response records. Requested
`"has big claws "` versus returned `"has big claws"` is the sole identity mismatch.
Do not change feature memberships, taxonomy assignments or task IDs to fix this.

TDD RED command: M0 interpreter `-m pytest -q
ISC-CI_LLM_validation/tests/test_feature_classification.py -k
'whitespace or trimmed or failed_batch or saved_raw'`.
Six intended failures exposed strict whitespace rejection, absent ambiguity
diagnostic, validation stopping before the invalid-task check, and absent raw
request archiving. No existing implementation was deliberately broken.

Added unambiguous outer-whitespace-only response reconciliation, preserving exact
source keys and all model-provided task/uncertainty/explanation fields. A complete
batch must still cover every original identity once, with valid task labels.
Repair audits preserve received and accepted rows and the versioned policy before
cache commit. No fuzzy matching, positional assignment, semantic rewriting or
normalization of the original matrices is introduced. Added raw-request archival
inside the existing production run lock to retain prior attempts when the
transport reuses a request-hash log filename.

The classifier transport module, prompts, sampling/model settings and cache
signature schema are unchanged. Existing accepted labels remain reusable; the
failed batch is re-requested on resume, not silently repaired offline. Production
request archives are content-hashed and idempotent. Test fixtures confirm no
partial cache commit, prior-cache/signature preservation, original response
immutability and no extra model call on cached keys. Added strict rejection tests
for malformed/missing/extra/duplicate rows and substantive text changes, and a
test preserving distinct exact whitespace variants when returned exactly.

Initial combined classification/workflow/CLI GREEN: **27 passed (19.67 s)**.
Full regression results follow below. No real Qwen call, cache modification on
the cluster, scientific training, or new judgment was performed by this agent.

Final full preflight: **167 passed (87.93 s)**, no stderr, preservation passed
with zero changed files across all 316 frozen sources. Gate signature:
`e2bf12a50585f5101ceaaeeffc460270876cd1567062cde13bc5c96ba80ea688`.
Whitespace check passed. Diff is limited to classify_features.py, its CLI hook,
focused tests, and these workflow/audit notes. In particular,
classification_workflow.py and frozen scientific evaluation modules are unchanged,
so existing classifier-client fingerprints and accepted cache entries remain valid.
Publish this narrow repair and resubmit the same production command after a
successful pull; keep the existing output directory and caches.

## 2026-11-03: Read-Only Audit of Retrieved Labels and New Failure

Investigator retrieved semantic_classification_20261103_085111.tar.gz (Git commit
a2b7095). Its actual SHA-256 matches the LFS object:
`4089c8762d51d9b56f764645ea1ae6f2e10a34ad101522044556b5ccaf910ac2`.
The investigator explicitly confirmed this is the latest run, not an older
snapshot. Standard git status initially attempted a disallowed LFS tmp write;
used read-only filter-disabled status and independently verified archive bytes.
No artifact was reverted, restaged or modified.

The snapshot is incomplete: **128 / 2,751** active descriptions (4.65%), with
**2,623 remaining**. SQLite integrity is OK. All cached records have valid task
IDs, original exact description keys, uncertainty fields and explanations and
match accepted raw response evidence. All 14 matrix records and the complete
catalog match local frozen sources. All **316** archived preservation hashes
verify locally. Preflight's 167 tests passed at job startup, which does not imply
completion. No final combined labels, protocol.json, adjudication cache or human
review CSV exists in the snapshot. Six cached descriptions are uncertain.

Current raw requests: 16 accepted batches / 128 descriptions plus one rejected
eight-feature batch. Whitespace-only recovery is correctly audited once; the
earlier 15 raw attempts are preserved in content-hashed history. One genuine
repeated failed request changed the on/off-switch label from task 14 to task 6
between calls; the accepted cache matches the later response. Byte-identical
backups are not independent repeats. This selected retry is not a general
stability estimate or evidence of an overwritten accepted label.

Latest raw request fdaf48ec04b3c2c091c46382677321b29f2f43b6f122f609281c19997cd5f8b3:
source `has large theeth` -> returned `has large teeth`, finish_reason stop.
The current parser intentionally rejects this substantive spelling difference.
Investigator then supplied SLURM job 16650321 logs (attachment
093790a5-a778-4b0d-b66d-efedb9b6bfe1), confirming the same error after three
HTTP-200 requests in the resumed job, not GPU exhaustion or test failure.
The two validated batches added sixteen descriptions to the prior 112 saved
records. Resource-tracker warnings follow cleanup. No raw data should be renamed
or fuzzy matched merely to make this response pass.

Semantic review found **10 targeted high-priority concerns**, all uncertain=false:
has a tail / has claws -> internal part despite exterior-component definitions;
builds nests, drinks water and six eats-* labels -> associated action despite
describing behavior performed by the entity. Suggestions follow only the saved
32-class definitions, not object applicability or human behavioral performance.
They remain separate assistant flags, not human gold, an exhaustive error count
or an accuracy estimate. No task assignment, matrix, official review or freeze
was changed. Identity robustness and semantic classification quality are separate
problems; stable IDs and clearer class instructions would require an explicitly
recorded new protocol decision before any revised run.

Added audit_semantic_classification.py and fixture tests. TDD RED:
`python -m pytest -q ISC-CI_LLM_validation/tests/test_semantic_classification_audit.py`
failed collection on the missing auditor. GREEN: **3 passed (2.32 s)**. Tests
show a successful preflight cannot certify incomplete labels, invalid cached
tasks cannot pass integrity checks, expected archive hashes are enforced, original
label assignments survive qualitative flagging and source archive bytes do not
change. Full preflight: **170 passed (36.42 s)** with 316 frozen files unchanged;
signature remains e2bf12a50585f5101ceaaeeffc460270876cd1567062cde13bc5c96ba80ea688.

Saved report and auditable JSON/CSV tables under
`ISC-CI_LLM_validation/reports/semantic_retraining_label_audit_20261103/`.
The report was generated with the exact archive hash above and uses memory-only
SQLite. Raw archive and recorded scientific files are unchanged. Read-only
auditor source/tests/docs are local/unpushed; no classifier implementation,
sampling, taxonomy, feature judgments, accepted labels or training setting was
changed and no cluster jobs or model API calls were made in this inspection.

## 2026-11-03: Source-Grounded R2, Explicitly Retaining 32 Classes

Investigator requested that new classification rules come from the original
Leuven dataset and ISC paper, then rerun classification after transport fixes.
Revisited Table A1, **visually inspected Figure A1** (PDF page 114 / printed 113),
and checked the semantic-training example, Wu and Barsalou Appendix A, original
`.ex` targets, and the Leuven XLS archive. Figure A1 names **Associated object**:
the earlier table-only source audit missed this. Disclosed the correction and
asked whether to restore 33 named classes. Investigator explicitly answered:
**"Keep 32 classes for this run."** No taxonomy ID, matrix or training dimension
was changed. The numeric name-to-ID dictionary remains unrecovered.

Fresh source checks: 58 XLS books / 590 sheets; no taxonomy-like sheet names.
The animal Type-II first sheet's English column B contains `has large theeth`
at row 171 and `has big claws ` at row 543. These are genuine source strings,
not corrupt downloads. The corrected terminator parse finds 2,541 semantic
features, all 33 released numeric tasks, and zero features assigned to multiple
tasks. This supports retaining whole-feature targets, not importing Wu's
word-level multi-code annotation scheme. See CLASSIFIER_R2_SOURCE_RULES.md for
sources/pages, operational versus reconstruction rules, and limitations.

Added configs/semantic_classifier_r2_prompt.txt and separate
configs/semantic_retraining_r2.json. The model-facing prompt distinguishes
intrinsic behavior / action performed on the entity / customary purpose;
normal outside/internal components / non-component attributes; quantity / size;
causal dependencies; and situational neighbors. Compounds without a clear primary
assertion require uncertainty, not an invented universal priority rule. The known
Associated object gap requires out_of_inventory=true, uncertain=true and review;
any allowed ID is provisional, not an authorized class merge or feature deletion.

New stable-feature-id-v2 uses a frozen sorted registry of exact descriptions,
server-side JSON Schema output, and independent strict client-side checks.
IDs, not model-echoed strings, are response identifiers. No fuzzy spelling repair
or source normalization is added. Both raw transport logs and validation-attempt
logs retain distinct files per attempt. Two attempts per batch, then bounded
binary splitting for malformed output; good leaves commit transactionally.
Missing singleton labels remain missing and fail the stage. Network retries are
bounded without expanding into every singleton; permanent HTTP errors fail fast.
Resumes request only uncached descriptions. Protocol/registry/model changes reject
cache reuse. Prompt text is snapshotted per process and included in preflight's
hashes as well as classification manifests.

An isolated eight-item source-rule smoke covers six anchor distinctions, the
known missing class, and misspelling transport. A matching passing smoke is
required before production. It is conformance evidence, not measured classifier
accuracy. Review now requires all 385 human descriptions plus the existing
stratified and uncertain/gap sample; no human reviews were filled by the agent.
Legacy implementation and taxonomy remain unchanged. The V1 archive auditor
explicitly rejects R2 instead of misinterpreting ID-based evidence.

CLI and both Slurm launchers default to R2, deriving output from selected config
and forwarding CONFIG_PATH consistently. GPU resource/model/server settings
remain four 80-GB GPUs, 8 CPUs, 32 GB RAM, Qwen2.5-72B-Instruct and 24 hours.
Fresh output is artifacts/semantic_retraining_20261103_classifier_r2 under the
validation root. The old 128 labels and archive are not reused or edited.
The two large V4 completed ensembles remain deferred. All 12 enabled sources
still total **2,751** unique descriptions; maximum exact description length 82.
Inventory preparation still verifies all 14 sources (87,679 descriptions).

TDD RED: new test_semantic_classifier_r2.py failed collection because the R2
module did not exist. GREEN fixture checks cover exact strings/ID order,
unknown/duplicate/missing IDs, strict types, inventory-gap uncertainty, retry
splitting/checkpoint/resume, protocol mismatch, bounded network failure, complete
raw-attempt retention, JSON Schema requests, smoke/production separation,
all-human review gating, default config and training/cohort preservation.
Existing CLI legacy dispatch remains tested explicitly. Slurm bash syntax and
git diff whitespace checks pass; formatting uses the existing Black tool.

Final R2 preflight: **186 passed (24.88 s)**, no stderr, no preservation changes
across **316** frozen files. Gate signature:
`013939f1b614fb891d283b69c8609f4847280bf065a2b523471a18090961a080`.
Historical fidelity manifest still:
`bd1a3d078106cc73944b7bbba42771b31721cbe88352e92fe9648f38e1b810be`.
Original label archive still:
`4089c8762d51d9b56f764645ea1ae6f2e10a34ad101522044556b5ccaf910ac2`.
Prompt SHA-256:
`970973e37fa77b1ffb4cfa97b0b477b436a1ddb62d8af70c3fa0a5ab7ba913c6`.
Unmodified 32-class taxonomy SHA-256:
`8cb2b973e19230d7c59f58cf91be9c6b2646495fb466b992bd215dbf58531c67`.

Only local inventory preparation, dry planning, fixtures and preflight ran.
No real Qwen request, production cache, cluster submission, human review,
scientific training or new behavioral evaluation was performed. Local changes
have not been pushed. Next: sync code, run the new cluster smoke, then production
with SMOKE_TEST=0, CLASSIFY_CONDITION=all, INCLUDE_DEFERRED=0. Classification
completion does not bypass review, human pilot, or the still-unlocked full schedule.

## 2026-11-03: Completed R2 Snapshot, Read-Only Quality Audit

Investigator requested inspection of the newest completed run. Local HEAD
6fe3f07 contains inputs/semantic_classification_r2_20261103_144630.tar.gz;
its bytes match the committed Git LFS SHA-256 exactly:
`7fe7e9ffc7cbaed52a56387b559a305c5f3708042e06b851139d3b105d10bf34`
(8,376,146 bytes). Initial filter-disabled git status showed the materialized
archive as modified relative to its pointer; independent hash verification ruled
out a data change. No archive/LFS entry was reverted or rewritten.

The enabled 12-source task classification is genuinely complete: **2,751 / 2,751**
exact descriptions, 344 initial requests, 12 ambiguous descriptions in two
adjudication requests, and one isolated eight-item smoke request. All **347** raw
responses finished normally and passed identity/schema checks. Every SQLite row
matches both a raw model response and an accepted validation-attempt record.
No contradictory raw labels or posthoc merge discrepancies were found. Protocol,
model fingerprint records, registry binding, prompts and taxonomy match. Actual
cluster weight files were not independently downloaded/rehashed.

All 14 archived matrix/catalog records match frozen local inputs; all **316**
archived preservation hashes independently verify locally. Final requested scope
is the intended 12 conditions. The two large completed V4 ensembles remain
deferred; 2,387 overlapping described features in each are shared annotations,
not completion of either large inventory. No feature memberships were changed.
Human/random_human remain on the same exact description mapping.

Initial uncertainty: 12/2,751. Adjudication changes seven task IDs and resolves
nine uncertainty flags, leaving **three compound source-only descriptions**:
`varies in style and material`, `varies in thickness and material`, and
`varies in thickness and warmth`. The smoke's known missing-class example is
properly flagged. Production reports zero inventory gaps, but that is not an
independent assessment of recall for the omitted Associated object class.

The original ten targeted failures are all corrected: tail/claws are now outside
parts, and the eating/drinking/nest-building examples are behaviors. The typo
and trailing-space descriptions are preserved exactly by the ID protocol.
Nevertheless a targeted source-definition audit flags **43 confident labels**,
including **21 human-feature descriptions**. Examples: `is a reptile` -> State;
`has an on/off switch` -> Function; `found in a tool box` -> Building;
`aquatic`/`arboreal` -> invisible interior property; person-specific use phrases
-> Function. Seven selected near-paraphrase pairs disagree, including
`is a herbivore` -> More general category versus `is an herbivore` -> More
specific category. These selected concerns are **not** a measured error rate,
independent human gold, exhaustive annotation, or evidence about behavioral fit.
The existing prompt/taxonomy files and official assignments were not edited.

Review template has **649** distinct items, including all 385 human descriptions,
with **zero completed human reviews**. Fifteen targeted confident flags fall
outside that template. Saved a separate supplemental_review.csv with those
15 rows, blank approved task/reviewer fields, and explicit assistant-flag strata.
It is not a modified official review file or an automatic relabeling. Recommended
next action: complete source-grounded review, including these extra cases, before
freeze/pilot/training. Inactive classes are retained: human has 29 occupied tasks,
and smaller inventories have 18-22; do not invent labels to force 32 occupied tasks.

Initial raw-response timestamps span 5,453 seconds (~91 minutes), excluding
first-request latency, model loading and job setup. Total recorded usage including
smoke/adjudication: 1,066,888 prompt tokens and 170,485 completion tokens. These
are logged usage/span diagnostics, not a controlled runtime/cost benchmark.
Sorted batch examples are available for inspection; no causal claim about batch
anchoring is possible from this single run.

Added audit_semantic_classification_r2.py and five portable fixture tests.
TDD RED: missing module collection failure; GREEN: **5 passed (1.58 s)**.
Tests cover safe memory-only archive/SQLite reads, no mutation during qualitative
flagging, complete-snapshot verification without training authorization, mismatched
raw predictions and final-label tampering. No real Qwen calls occur in tests.
Full local preflight: **191 passed (34.27 s)**, no stderr or preservation changes;
316 preserved files. Classifier/scientific implementation signature unchanged:
`013939f1b614fb891d283b69c8609f4847280bf065a2b523471a18090961a080`.

Final report, machine-readable checks and analysis tables:
`ISC-CI_LLM_validation/reports/semantic_retraining_r2_label_audit_20261103_144630/`.
The earlier same-day working audit directory is exploratory; use this timestamped
report, which adds the supplemental review coverage. Code/tests/docs are local,
not pushed. No production cache, label, human review, frozen mapping, prompt,
training setting, human behavioral result or model weight was modified; no new
cluster job or scientific training was started.

## 2026-11-03: Authorized Provisional Training and Original ISC Replication

The investigator explicitly changed review order: train first, human feature-task
verification afterward, and retrain OG ISC through our pipeline. Implemented a
separate opt-in provisional runner; **standard reviewed gates are unchanged**.
No human approvals were fabricated and no current feature-task assignment,
uncertainty flag, membership matrix or human behavioral result was revised.
Source classification archive remains SHA-256
`7fe7e9ffc7cbaed52a56387b559a305c5f3708042e06b851139d3b105d10bf34`.

New original_isc.py reconstructs the released 350-object/36-task/2,896-output
environment, including its size/category/naming auxiliary tasks and original
row order. Six thousand twenty-one raw semantic rows include 14 viger rows;
the released loader excludes those, leaving 6,007 semantic + 1,050 auxiliary
patterns = **7,057**. Feature-task identity is recovered from the full numeric
file before that exclusion, preserving output units unique to excluded viger.
The legacy reference deliberately drops the final feature token and retains
the resulting **1,532** zero-target rows. A corrected original-environment control
fixes only that parsing behavior. Neither reference uses Qwen task annotations.
All new 293-object models retain approved 32 classes and corrected full targets,
with no imported auxiliary tasks and the approved no-hidden-bias graph.

TrainingConfig adds an explicit biases flag, default false; historical reference
uses true, matching the actual notebook/checkpoints. Row/pair hashes now enter
fit/checkpoint signatures. train_run accepts explicit experiment protocols;
ordinary load_run rejects provisional/reference protocols unless explicitly
requested. Saved model_params include bias mode. Existing initialization,
forward, dense/chunked gradient and exact-resume tests remain passing.

TDD RED: new original/provisional tests failed collection on missing modules.
Early failures exposed omitted task identities for viger-only features and an
unnecessary Numba dependency in non-analysis helpers; both were corrected before
scientific training. GREEN original checks compare **every original input/target
row** against unedited released loader definitions and compare same-seed optimizer
updates in both bias modes. No upstream source file was edited.

Sequence and outputs (all inside validation artifacts/reports):

- `semantic_retraining_20261103_provisional_fixed30`: 48 feature-space fits and
  eight original-environment controls, four seeds each. Original executable
  schedule: 30 epochs, batch 64, Adam .05, fixed budget. All 56 completed, none
  met strict maximum-error .1; several V3/V3.1 models substantially underfit.
- `semantic_retraining_20261103_provisional_convergence_pilot`: human seed 0,
  pre-existing PRD pilot rate .01, batch 64, max 1,000 epochs / 900 seconds,
  convergence max error <.1. Converged at **epoch 93**, max error **.0982335**,
  positive recall and binary accuracy 1.0.
- `semantic_retraining_20261103_provisional_convergence`: same settings/limits
  across all 12 enabled sources and four seeds: **48/48 converged**, epochs
  **92-487**, largest final max error **.0999360**, every positive recall 1.0.
  The two large completed V4 ensembles remain deferred. No behavioral data or
  RDM score was used to select rate, stopping, labels or cohort.

Original notebook Analysis 2 was re-executed with original feature representations,
filtering, cosine/correlation definitions and the unmodified 10,000-draw bootstrap.
The source's padded-index sampling and empirical directional p=0 were retained
for fidelity, not silently corrected. One Numba thread and compiled seed 20261103
give reproducible sampling within this runtime. Released ten-model results:
**independent .376614 / dependent .524012**, reproducing the notebook's rounded
**.38 / .52**. Four retrained historical seeds gave **.339654 / .473232**:
the dependent result narrowly missed the already specified +/- .05 tolerance.
That failure remains reported; no threshold was changed.

A separately declared **posthoc ensemble-size diagnostic** extended only the
historical reference to all seeds 0..9, adding six models with the same training
settings. No seeds were selected by score. Ten retrained models gave
**.367799 / .507822**, passing the unchanged descriptive tolerance. This is not
a formal equivalence test, exact checkpoint match or full-paper behavioral
replication. The original fixed-30 controls are not claimed to satisfy the
paper's strict max-error stopping criterion. Both initial and extended results
are preserved under fixed30 reports (`ORIGINAL_REFERENCE10.md` and JSON/NPZ).

The convergence comparison reuses the existing eight four-seed reference
checkpoints and hash-pinned original-RSA cache; these are references only, never
initialization for new feature models. Independently seeded coordinates are not
averaged; RDMs are. Case/space/underscore matching with category consistency yields
**266/293** common objects. Excluded apparent exact matches: bowl, axe, rope
(category conflict). Another 24 names remain unmatched; no semantic aliases were
guessed or training objects removed. Per-seed results, seed intervals, crosswalk,
pairwise RDM vectors and original self-agreement are saved. These are semantic
representational comparisons, not new human behavioral prediction scores.

Selected converged hub-RDM vs human-feature-norm correlations (four-seed means):
human .6079, random -.0004, V2 .4727, V3.1-B .0845, fixed-B locked .4382,
fixed-B calibrated .4183, source-only .3045. Different conditions can fit targets
perfectly but produce different hub geometry; this is not evidence about final
ISC-CI behavior. No downstream ISC-CI training or new human behavioral evaluation
was performed in this phase. Human review remains pending; changed assignments
require a new namespace and new training.

New original-analysis dependency issue: installed Numba required llvmlite >=.45
but global environment had .44. Downloaded llvmlite **.45.1 only into**
`/private/tmp/iscci-original-rsa-deps`, using PYTHONPATH for original analyses.
No global scientific package was modified. Training/fixtures do not import Numba
unless decorated original analysis functions are explicitly loaded.

Portability: original 345-file bundle lacked the CSV, feature pickle, original
analysis/notebook and ten released checkpoints required by new integration tests.
Added separate deterministic **14-file** `original_isc_reference_inputs.tar.gz`
(21,619,399 bytes), SHA-256
`1fcd37d183a6d16cb34aef17ebf78e197470fd35b77ffd480c5f6679d845e3d2`,
its JSON manifest and builder; marked bundle for Git LFS. Default stdlib input
install/check now also handles this supplement. Old 345-file bundle is unchanged.
Fresh isolated restoration installed 345+14 files, reconstructed the exact 7,057
original rows, then verified idempotent supplement install (14 verified, 0 writes).
Actual local `python -S run_semantic_inputs.py --install`: **359 verified, 0 writes**.
Existing-file conflicts still fail without replacement; missing-bundle errors
now name the requested bundle, not a hardcoded unrelated archive.

Final full preflight: **202 passed (34.81 s)**, no stderr, no preservation changes
across **316** protected files. Focused original/provisional/installer suite:
**28 passed (13.64 s)**. Checkpoint verification additionally loads all **111**
saved fits, verifies file hashes/signatures and exact canonical saved activation
extraction. Count includes 56 fixed-budget, six extra historical seeds, one pilot
and 48 converged fits; it is not 111 statistically independent experimental units.

Tracked methodology/commands: PROVISIONAL_TRAINING.md. Main results:
`ISC-CI_LLM_validation/reports/semantic_retraining_20261103_provisional_convergence/RESULTS.md`.
Model roots are the three separate artifact namespaces above. No previous
completed experiment, frozen evaluation implementation, source weights or inputs
was overwritten. No cluster job was submitted. New code, inputs supplement and
docs remain local/unpushed; generated model/report directories remain ignored.

## Human Behavioral Validation — November 2026

### November 3: M1–M2, audit and original behavioral gate

Objective: implement `PRD_ISC_Human_comps.md` without retraining Stage 1,
changing annotations, or replacing the external human test. Read local original
model graph, dataset loader, frozen protocol 1.1.0, behavioral scoring, fidelity,
CV/bootstrap, transfer/training utilities and previous provisional reports.

New adapters: `semantic_retraining/human_registry.py`, `human_semantics.py`,
`human_study.py`; CLI `run_isc_human_comparisons.py`; tests
`test_isc_human_study.py`. Outputs use the validator-compatible namespace
`artifacts/semantic_retraining_human_behavior_20261103`. The PRD's shorter
suggested namespace does not satisfy the existing output-directory guard.

M1 RED: initial test collection failed on missing adapter module. GREEN:
five tests passed (3.60 s), checking exact object ordering, duplicate/missing
object rejection, cosine/missingness, original RSA formula, approved 12+6 pairs
and failed-baseline blocking. Regression: **207 passed (35.97 s)**.
Audited all 48 converged new encoders and 24 original350 references, including
checkpoint, source matrix, taxonomy, classification, configuration and ordering.
Original350 mapping remains exactly 266 matched / 24 unmatched / 3 conflicts.

Independently verified an authoritative full293 semantic table in all four
released ISC-CI checkpoints: all four tensors are bit-identical, zero padding
is exact, and the unmodified original loader matches all human matrix rows and
columns. This is not an inferred extension of the partial350 crosswalk. Saved
dataset metadata have stale 100-epoch/1024-batch entries; actual checkpoint epoch
is 400. Retained independently validated 400/1024-episodes/128-batch protocol.

M2 executed short baseline smoke, four fresh original-semantic/human-context
400-epoch fits, and all original behavioral probes. **Fidelity gate passed:**
33 required statistic checks, zero failed; original graph/item checks passed;
four human seeds complete; historical deterministic item predictions agree.
The existing released-seed prediction envelope is a replication-consistency
check, not a formal equivalence test. No thresholds changed. Original PDF versus
notebook stochastic context discrepancy remains documented and non-gating.
Baseline command: `python ISC-CI_LLM_validation/run_isc_human_comparisons.py
--stage baseline --workers 4` (Python 3.11, single-thread BLAS).

### November 3: M3–M4, direct similarity and task RSA

RED: three missing-adapter imports (`restrict_common`, `attach_trials`,
`task_activations`, plus request selection) failed as expected; six tests passed.
GREEN: **9 passed (3.65 s)** after implementing retained missing predictions,
common-inventory CV refitting, original human trial joins, task-cue identity and
unplanned-cross rejection. Confirmed original human similarity input has
54,888 observations / 2,917 pair items across exactly nine domains.
Point RSA uses Pearson(feature-row correlation, model cosine), not the newer
Spearman/cosine feature-geometry statistic. Original36 and new32 remain separate.
32 classes reflect the investigator-approved omission of Associated object,
not an empty class and not a new classification correction. Labels remain
provisional/unreviewed. Original padded-index bootstrap estimates remain a
separately labeled historical reference, not interchangeable with point RSA.

### November 3: M5–M8 transfer/cohort gates, in progress

RED: `select_jobs` and `require_transfer_gate` imports failed as expected
(2 failed / 9 passed). Required implementation: paired semantic/downstream seeds
0–3; exactly 48 matched and 24 focused crossed models, no factorial expansion;
original fidelity plus short training/evaluation smoke before full training.
Complete runs may be reused only with matching signatures and exact frozen
embeddings. Interrupted downstream runs restart the original deterministic
learning loop; the frozen trainer has no mid-epoch state-resume contract.

M5–M8 GREEN: **11 passed (3.35 s)**. Four short downstream transfers executed
(human, V3.1-B, 2356-feature source-only, human→random). Exact frozen embedding,
zero padding, restored checkpoints, finite original human-task predictions and
unedited original graph/item probes all passed. Full regression at this gate:
**213 passed (35.55 s)**. Only then launched48 matched fits, eight single-thread
workers, unchanged400-epoch protocol. Crosses remain blocked until all48 restore.

M7–M9 RED: missing `human_evaluation`/`human_reporting` imports (3 failed /
11 passed). GREEN: **14 passed (4.08 s)**. Reused original human prediction,
CV, bootstrap, choice/preference, reliability and representational evaluation
functions. Every wrapper item carries semantic/context sources, both paired
seed identities and Stage1/Stage2 checkpoint hashes. Synthetic phenomena remain
separate from observed humans. Fixed raw matrices and shared original hub have
one realization; seed broadcasts only support conditional paired contrasts.

M9–M10 RED: missing summary-inventory helper (2 failed /14 passed). GREEN:
**16 passed (7.97 s)** after adding explicit incomplete inventory records,
duplicate-seed rejection and no-imputation source-cross grids. Report generation
was exercised before cohort completion and correctly returned `complete:false`;
it did not portray planned models as trained. New report directory contains audit
and baseline validation immediately; final figures wait for real evaluations.

Direct tables are saved for all72 available semantic checkpoints plus the shared
original293 table and12 fixed feature matrices, in full/common views as valid.
All2917 original pair items and54888 observations retained per evaluated view.
Preliminary descriptive nine-domain mean correlations (not pooled Pearson):
human hub .458, random hub .004, V2 .471, fixed-B calibrated .472, source-only
.480, original saved293 .539. These are not final ISC-CI results or selection
criteria; the domain-specific item/seed bootstrap remains the inferential output.

Task-dependent RSA runs use all registered checkpoints, report inactive/undefined
classes, retain taxonomy IDs and verify actual controlled-representation changes
between task cues. Added the prior literal Analysis2 ten-seed reference as an
explicit separate provenance-linked record: .376614/.524012 released,
.367799/.507822 historical10; prior historical4 discrepancy remains recorded.
Equal-task finite off-diagonal point RSA is a different estimator and is never
presented as exact reproduction of those bootstrap numbers.

Current execution: matched training and direct2000-draw uncertainty in separate
processes. New CLI supports dry-run, resume, evaluation-only, filtered approved
crosses, paired seed selection and full staged execution. `HUMAN_COMPARISONS.md`
documents exact commands, restart-versus-resume semantics and external-test rules.

Additional coverage audit: V3.1-A raw features define1665/2917 similarity pairs,
V3.1-B2700, V3.1-C2326; V3 A2011/B2205/C2235. Human, random, V2 and the three
active V4 matrices cover all2917. Hubs cover all2917. Therefore the available-pair
raw-versus-hub differences are not automatically coverage-matched effects.
Added a separately labeled common-defined-pair sensitivity comparison, refitting
both measurement mappings with original CV code on the shared valid items only;
item tables retain missing rows and are saved before paired bootstrap. RED:
missing common-defined helper (1failed/16passed); GREEN:17passed(6.52s).

Full regression after report helpers:218passed(73.24s under concurrent CPU load).
Added evidence-mutation checks (18passed), combined-baseline item-copy validation
(RED missing helper; GREEN19passed), and a fail-before-training context-matrix
mutation guard (RED missing helper). Baseline copy integration initially found
~2.34e-7 prediction differences: per-task float32 CSV text versus concatenated
float64 text, not changed model predictions. Kept the **existing1e-5 original
item tolerance**, with human observations/CV values checked separately at1e-12;
original fidelity gate and protected CSVs were not modified. Exact per-file
hashes and both checkpoint/protocol signatures are also verified. This is not
a tolerance change to rescue scientific replication.

Transfer context/source mutation guard GREEN:20tests passed(7.31s); verifies
current matrix file hashes against frozen registry before training, plus current
annotation/taxonomy provenance before restoring encoders. Full regression:
**222 passed(41.33s)**, all316 protected historical files still unchanged.
Baseline combined-item integration verified all**89,704** original item predictions
against hash-verified per-model item/trial outputs and source checkpoint signatures.
No baseline gate file or protected prediction was rewritten.

All**48 matched downstream fits completed**, each400epochs/3200updates, with
restored frozen embeddings and exact source/output identities. Launched only the
approved**24 focused crosses**, after restoring every matched checkpoint.
Pinned the twelve-source study inventory independently of the older global
factorial configuration so future changes cannot silently expand this study.
Direct uncertainty summaries cover53 predictor/view conditions; all paired
raw/hub common-defined sensitivity outputs are being computed without tuning.

M7 coverage RED: missing complete-item validation helper (1failed/20passed).
GREEN:21passed(6.28s), rejecting missing/duplicate items, changed human judgments
and incomplete task/dataset inventories. Additional RED caught a real reporting
denominator mistake: coverage repeated the total task observations per domain.
Fixed to use original Domain/Dataset/Phenomenon-specific counts; GREEN:
**22 passed(6.20s)**. No prediction, human judgment or scoring function changed.

Verified all**111 saved Stage1 fits** again against their original manifests and
exact saved representations. All**72 new downstream scientific fits completed**:
48matched +24focusedcrosses, each400epochs/3200updates. Four fresh original-semantic
baseline fits are additional; four released references are loaded, not retrained.
Five short diagnostic fits are excluded from scientific model counts.
Direct summaries53 predictor/view conditions and26 common-defined paired
contrasts completed, using2000draws; missing raw-feature coverage is not imputed.
Final all72 human-task evaluation is now running with original scorer/code and
fixed LCAseed. Completed per-model caches are hash-verified before reuse.

### Final Completion and Verification

Completed all**80 downstream evaluations**:72new matched/crossed models,
four fresh original-semantic reconstructions and four released references.
Each has all**11,213** original item predictions (including7000 explicitly
synthetic phenomena), with original trial-level observations also retained.
Coverage tests verify every item ID, unchanged human judgments, dataset-specific
observation denominators and finite full-model predictions. No missing items
were imputed. Combined item predictions total897,040 across80 models, not
897,040 independent human participants/observations.

Final uncertainty:2340 summary rows over20 conditions, **28** prespecified
paired contrasts /1512 metric rows,2000 draws each. Some small-dataset resamples
have undefined correlations; finite draws are reported (minimum1992/2000),
never replaced by zero. Direct raw/hub/original-reference analyses retain
53 predictor/view conditions and26 common-defined reference contrasts.
All80 representational evaluations use the same original frozen query set.
Geometry–behavior associations additionally report ten-LLM-only sensitivity,
with related-condition and uncorrected-permutation caveats.

Descriptive means of separate dataset correlations (not pooled Pearson):
new human similarity.511/induction.540; released.557/.522;
matched V2.454/.563; calibrated fixed-B V4.446/.543; V3.1-B.284/.328.
With human contexts, V2 semantics.526/.568 and V4 semantics.495/.581.
Random semantics/human contexts.131/.261 versus human semantics/random
contexts.477/.515. These means do not establish equivalence or additive causality.
Fixed-B V4 versus V3.1-B has positive similarity intervals in five domains,
and positive induction intervals for Bhatia1/Bhatia3/Han2; remaining intervals
include zero. All domain results, including lack of improvement, remain saved.

Important negative result: new human nonmonotonicity preference is about.30,
versus about.80 for the released original; matched calibrated V4 is about.41.
The original-semantic reconstruction preserves the original preference, while
new learned encoders do not. Calibrated V4 thematic preference is about.20,
also inconsistent with observed human preferences. Direction and magnitude of
context effects remain separate; high direction is not magnitude replication.
The final report explicitly concludes partial external validity, not full
paper-wide human equivalence. No result changed training/annotations/thresholds.

Completion-isolation caveat: active fixed-B matrices have175 features, whereas
the source-only control is ensemble2356. Their contrast also changes inventory;
it cannot isolate completion alone. The matched completed ensemble controls
remain deferred as required, not silently added to improve interpretation.

Final report generated successfully with `complete:true`:
`reports/semantic_retraining_human_behavior_20261103/RESULTS.md`, plus audit,
original-baseline validation, task RSA, one20-condition combined table and
**five figures** inSVG/PDF/300dpiPNG. All five PNGs visually reviewed; all PDFs
rendered successfully with nonblank pixel checks and searchable text. Final PDF
renders match the inspected figure versions. QA record:
`artifacts/semantic_retraining_human_behavior_20261103/qa/final_verification.json`.

Final regression: **224 passed(36.13s)**. `git diff --check` clean. All**111**
saved Stage1 fits verified unchanged, all**316** protected historical sources
unchanged, all**56** final report outputs and adapter code hashes verified.
Study includes76 new full400-epoch scientific fits (72cohort+4reconstructions),
four loaded released references, and five excluded short diagnostic fits.
Everything remains local/uncommitted; no cluster jobs, model-API calls, Stage1
retraining or GitHub push occurred in this implementation.

## Encoder Mechanism Diagnostics - November 2026

PRD: `PRD_ISC_encoder_diff.md`. New output/report namespace:
`semantic_retraining_encoder_diagnostics_20261103`. Earlier checkpoints, datasets,
protocols and figures remain read-only. Phases1-3 must finish before training.

Source audit: original `analysis.calc_argument_strength`, notebook Part1 cells12/15,
frozen `behavior.predict_task`, `simulations.score_arguments` and original graph.
Important PRD correction: **nonmonotonicity uses raw-logit ordering, not LCA**.
LCA applies to contextual similarity only. No fictitious nonmonotonicity LCA or
calibrated probability will be added. Native choice is `argument2 > argument1`;
ties remain False. A common positive scale/offset cannot reverse those rankings.

All80 original nonmonotonicity pairs share the same query; one compares a two-item
support with a single premise plus zero padding. Context swaps therefore reverse
the score difference algebraically; a constant shared context necessarily ties.
These identities test the causal path without assuming independently initialized
hidden dimensions align. Constant-context choice0 is not reverse preference.

M1 RED: missing encoder diagnostics module (collection error). GREEN: **5passed
(3.23s)** covering original score parity/padding, missing-object rejection,
context-swap sign, exact constant ties, additive per-unit readout decomposition,
scale-invariant deterministic choice and coordinate-permutation invariance.
Next RED: missing actual contextual-similarity LCA trace helper. Retain exact
original parameters and stable row/distractor RNG; do not tune to human choices.

Investigator approved **verified-metadata-only** auxiliary control. Only266/293
objects have valid original metadata crosswalks; remaining27 will not receive
invented size/category targets. A1 full33 class restoration remains blocked on
independent assignments, not replaced with guessed labels or new LLM judgments.
Training decisions and exposure controls will be frozen in a separate decision
log after the no-training diagnostics, before evaluating any new ablation.

Phase1-3 integration initially failed because original `item_fidelity` requires
both induction and phenomena data. Passed the complete original task dictionary;
did not alter fidelity code or tests. Rerun completed all24 existing-model traces,
all three context modes, exact native LCA replay on41 sets, and common-object
geometry. LCA-helper RED: missing function; GREEN6passed(2.52s). Endpoint-gate
anchor control RED: missing second-anchor field; GREEN10focused tests(2.53s).
Both anchors are exported because fixed-gate terms change sign with the anchor;
neither is a unique causal attribution.

Read-only results: released nonmonotonicity preference.796875, reconstructed.7875,
new human.296875; new human disagrees with released on55% of pairs (reconstructed
16.5625%). All disagreements already occur before deterministic choice; LCA is
not in this task. Context change norms: released11.35/newhuman11.59; dependent
changes9.06/8.73, so the new context pathway is active. Shared constant context
ties all80 queries; native tie=False is explicitly not reverse preference.
Released saved293 mean activation.3272/cosine.4318 versus new human.5074/.7103.
No cross-network neurons were aligned or compared as matching coordinates.

Phase4 RED: missing ablation dataset/settings module; GREEN4passed(2.48s),
verifying unchanged semantic targets, unknown-object exclusion, identity labels,
matched shuffled-control capacity/marginals/pattern pool, training-only epoch
controls and blocked33-class restoration. Decision log:
`ENCODER_DIAGNOSTIC_DECISIONS.md`; immutable machine record frozen only after
all three no-training manifests passed. Full regression before new fits:
234passed(35.90s), including original bias/no-bias graph/update parity.

Primary A3 restored biases converged at111-114epochs; verified-only A2 at83-92.
All16 semantic fits completed. A0 exposure and A2 shuffled-size/category controls
use each A2 seed's exact training-only epoch count. Naming supervision is retained
in the shuffled control, so it tests size/category alignment beyond identity,
not all auxiliary information. Only266 verified metadata objects get auxiliary
patterns; no targets invented for27 others. Other changes/capacity/gradient and
convergence differences remain explicit in the decision log and per-seed tables.

All16 fresh downstream models completed original400epochs/3200updates, unchanged
human385 contexts and frozen transferred hubs. New report/uncertainty helpers
RED missing imports(2failed/6passed), GREEN12focused(4.95s). Full regression:
**236passed(50.65s)** under training load. All original source/checkpoint namespaces
remain read-only; new external behavioral evaluation now running, no combinations
or outcome-dependent settings selected.

Primary external evaluation completed on every original task, with all item/trial
predictions retained. Descriptive means across the separate similarity/induction
datasets (not pooled correlations) are:

| Condition | Similarity | Induction | Nonmonotonicity | Thematic |
| --- | ---: | ---: | ---: | ---: |
| Released | .5573 | .5216 | .7969 | .9138 |
| A0 current human | .5107 | .5403 | .2969 | .7672 |
| A3 original biases | .5258 | .5551 | .2125 | .7629 |
| A2 verified auxiliary | .5041 | .5600 | .3000 | .7716 |
| A0 semantic-exposure control | .5109 | .5380 | .2781 | .7284 |
| A2 shuffled size/category | .5056 | .5650 | .3031 | .7457 |
| A4 existing fixed30, secondary | .5302 | .5523 | .3719 | .7198 |

Paired 2,000-draw item/seed nonmonotonicity differences: A3 minus A0 = -.0844
[-.1750, .0187]; A2 minus A0 = .0031 [-.0970, .1125]; A2 minus shuffled = -.0031
[-.0844, .0781]. Neither tested restoration recovers the original effect; zero
inside an interval is not equivalence. A3 minus released = -.5844 [-.7687, -.3875],
A2 minus released = -.4969 [-.6875, -.2969]. No behavioral outcomes altered training.

Coverage sensitivity: 75/80 original nonmonotonicity items have every object role
in the verified metadata mapping. On these items A2 preference is .290, versus
released .790. The auxiliary null restoration is not restricted to the five
items with missing mappings. All 80 remain in the primary test. Coverage test
checks both arguments' complete object roles, not only primary premises.

Secondary geometry-driven A4 decision was saved separately before its behavior
existed. Four historical fixed30 encoders have low/original-like activation and
cosine statistics; their inputs, taxonomy, task/pair assignments and architecture
were verified identical to converged A0. Reused all four, not a best seed, then
trained four fresh downstream models with the unchanged 400-epoch protocol.
No additional semantic fit or combinatorial sweep. Existing fixed30 encoders are
still nonconverged; learning rate and stopping/budget change together. Their .3719
nonmonotonicity preference shows that original-like global activation/cosine
statistics alone are insufficient for the original behavior. It does not isolate
learning rate from convergence or establish necessity of an original component.

Independent support-count diagnostic froze its rule before computation using
the prior 1,317 supports and 293 queries, excluding in-support queries. No human
ratings or nonmonotonicity outcomes fit the offset. Released singleton-minus-pair
bias is -.662, new human -1.376. Centering diagnostic preferences are .919 and
.581 respectively: generic count bias contributes to the functional description
but leaves a substantial difference in item-specific contextual scoring. These
are non-native sensitivity scores, not changed primary performance, calibrated
probabilities or a recovered benchmark. Model weights remain unchanged.

Mechanistic conclusion: context inference is responsive; the directional failure
already exists in same-query context-conditioned integration/readout. There is
no nonmonotonicity LCA to recalibrate. Both endpoint-gate decompositions are
retained because neither supplies unique causal attribution. Stage 1 task-context
and context-dependent weights never transfer into the fresh downstream network;
only hubs do. Stage 1 task RSA therefore cannot itself establish downstream
contextual fidelity. Bias, partial auxiliary and historical-schedule restorations
did not individually recover the original pattern. Full taxonomy assignments,
full inventory/features, remaining optimization factors and interactions remain
unresolved, not declared absent. A1 remains blocked; no invented labels.

Final QA: **241 passed (36.07s)** for the complete validation tests. New focused
tests include frozen-source mutation rejection, actual-LCA pre/post ranking
categories, full-role coverage, optimization-reference source equivalence, and
independent out-of-support count-baseline arithmetic. Earlier RED/GREEN milestones
remain recorded above; tests do not weaken source definitions to pass.
Final report contains four SVG/PDF/300-dpi PNG figures and 143 hashed outputs,
with item/seed uncertainty and all negative results. PDF renders were inspected
and checked for searchable text/nonblank pixels using PyMuPDF because Poppler
is unavailable. The A4 row is explicitly secondary, A1 is visibly unrun.
Prior-artifact verification covers 3,432 unchanged files, plus original human
source/protocol/checkpoint hashes. New fit inventory is 16 semantic models and
20 downstream models, all four seeds per condition; controls retain their actual
convergence status. QA records are in the new artifact `qa/` directory.

Commands and output inventory: `ENCODER_DIAGNOSTICS.md`. Scientific decision log:
`ENCODER_DIAGNOSTIC_DECISIONS.md`. Everything remains local/uncommitted; no GitHub
push, new LLM judgments, cluster submissions, prior-result overwrites or
behavior-driven feature/threshold edits occurred. Next substantive experiment
requires independent label review or a separately justified new protocol, not
automatic combinations selected for behavioral recovery.

## Original Pipeline Source Audit - November 3, 2026

Investigator requested a read-only audit, not further experiments. Deliverable:
`ORIGINAL_PIPELINE_AUDIT.md`. Only the audit document and this scratchpad are
edited. No scientific code/configuration edits, training, model forward passes,
behavioral predictions, simulations, new labels or regression-test execution.
Existing regression tests include scientific fits/simulations, so their prior
results were inspected rather than rerun under this restriction.

Inspected original ISC revision `4ecc76d4817fb927d2ad79dfbe1ff44ea72affc0`
and original ISC-CI revision `29e1c672215b8cbe3dc6bfbfd1d414fbf8915d14`.
Tracked upstream files are unchanged. The locally modified sibling false-memory
repository is not the authoritative original. GitHub retrieval was incomplete;
the audit pins the available local commits, not an unverified current remote HEAD.
Source/file/function/line references and code excerpts cover the complete
parser -> targets -> ISC -> hub transfer -> episode/loss -> context -> score path.

New finding from static checkpoint provenance, without constructing models:
all 293 released real embedding rows match `sigmoid(W_object.T+b_object)` rows
from original `csc_model_0.torch`, each with one match at tolerance 1e-6 and worst
coordinate error 1.1920928955078125e-7. All 266 approved crosswalk indices agree.
Other original seeds differ by about .987-.995 maximum coordinate error on those
verified rows. The four released downstream checkpoints share a bit-identical
294x64 table, tensor-byte SHA256
`7335d1b67174e0360a1498b7b9a4c269d96ad47e03c24e20dc3ca0d49eb2243d`,
with an exact zero padding row. This strengthens source provenance beyond the
previous common-266 RDM correspondence. It is not evidence for four independent
original semantic seeds or proof of the missing historical launcher invocation.

Those 293 real rows reference only 280 distinct original model-0 objects:
13 source rows are reused. The saved real table independently contains exactly
13 bit-identical pairs and 280 distinct vectors. The audit lists all shared pairs
and source indices.
Examples include stove/oven, suit/bathing suit, bowl/bow and knuckle dusters/dagger.
Some are possible intentional synonyms; others require semantic review. Tensor
identity does not independently verify category metadata or authorize changes to
the approved crosswalk/auxiliary labels. All existing mappings remain unchanged.
The existing 75-item all-roles-verified sensitivity still shows .790 versus .2933,
so only problematic stimulus-name mappings cannot explain the complete gap;
global effects of reused rows on downstream training remain unresolved.

Confirmed upstream errors are distinguished from intentional design changes:
last-ID parsing discards attached-semicolon positives and creates 1,532 historical
zero-target rows; current corrected targets are investigator-approved. The
released CI sampler references undefined `ft_names`; current uniform column
sampling repairs runnable code without changing the intended policy. An original
metric reverses BCE argument order but is not the backpropagated loss. No newly
introduced padding/normalization/scoring discrepancy was found in the active
human -> human path. Original CI launcher/embedding-freezing code is absent,
so tensor identity and original-table reconstruction do not prove every old
optimizer operation. Saved 400-epoch/3,200-update logs outweigh contradictory
100-epoch/1,024-batch metadata fields when interpreting the actual release.

Computational synthesis: original semantic pretraining is 350 objects / 2,541
semantic +355 auxiliary outputs /36 tasks, not the new 293/385-feature objective.
New human labels have 32 reconstructed IDs but only 29 active task classes and
3,372 positive object-task pairs, versus 7,057 original rows. Shared sigmoid/ReLU
graphs and BCE formulas do not make those semantic objectives identical. Only
object hubs transfer; Stage 1 context/dependent weights do not.

For every original nonmonotonicity pair, argument1=[a,b]->q and argument2=[a,0]->q.
Both pipelines average two slots, so the input difference is -h(b)/2, including
the hub mean -mu/2. Original and current fit losses separately average two support
slots and 293 query slots, then add them with .5 feature-loss weight. Singleton
support targets are [1,0], pair targets [1,1]; each support cell's coefficient is
146.5 times one query cell's coefficient, including the unmasked negative dummy.
This is a shared count-sensitive learning route, not a new implementation bug,
and does not force a particular score sign.

Already saved results support both stronger generic singleton disadvantage and
weaker task-specific departure in new human models. The released mean margin
+1.0209 versus generic offset -.6618 leaves +1.683 descriptive departure; new
human -1.0531 versus -1.3760 leaves +.323. These are differences of probe/item means,
not unique causal percentages. Biases, partial auxiliaries and historical schedule
did not individually restore the effect; full feature/task/target differences
and interactions remain unresolved. Do not claim one bug as the proven cause.

Smallest recommended, **unrun**, no-retraining test: replace only the singleton
context-path zero slot with each model's own mean real embedding. Keep pair/query
representations, weights and primary native outputs unchanged. This removes the
common-mean count increment before context/integration gates while retaining the
added object's residual content. All existing seeds/items; prespecified probe
control; no behavioral tuning. Treat it as an OOD mechanistic counterfactual,
not a benchmark fix. It can test the proximal mean/count contribution, but cannot
uniquely identify which historical pretraining change produced the hub structure.

Protected current code/config/test/entry-point and experiment/report manifests:
460 files, sorted path/content snapshot SHA256
`636d85f573631738b62b16ec7d46a74fdc5e0e111fbf870c5e5d037ca79bc493`.
No scientific artifact was regenerated. Next action is independent review of
the audit and approval of a bounded diagnostic, not automatic retraining.

## Mean-Neutral Padding Intervention - November 3, 2026

Investigator approved exactly the context-input intervention in audit section 8.
New artifact/report namespace: `semantic_retraining_mean_neutral_padding_20261103`.
No training, new feature judgments, thresholds, architecture changes or further
experiments. Preserve the stored zero row, pair contexts, query hubs and weights.
Use all six diagnostic conditions/four seeds, all 80 original nonmonotonicity
items, and the existing 293 singleton/1,024 pair support probes. Probe queries
are the fixed 293 real objects, with in-support queries excluded from summaries;
do not manufacture probe argument pairs or human preference rates.

TDD M1 RED: new tests failed collection because `mean_neutral_padding` did not
exist. GREEN: 6 passed (2.86s), covering each model's mean without padding, native
score equality, unchanged pair scores/query embeddings/parameter tensors/file
hash, exact conditional decomposition, invalid support/padding rejection and
paired seed/item gap arithmetic. M2 RED: missing `summarize_probes` (1 failed,
7 passed, 2.50s); added paired seed plus separate singleton/pair-support bootstrap.
M3 RED: missing report entry point (1 failed, 8 passed, 2.52s); GREEN after report
implementation: 9 passed (2.69s). Refactored/Black-formatted without scientific
definition changes.

Numerical regression RED: test with 67 supports and 64-dimensional embeddings
found pair logits differed by up to 4.47e-8 when all probe contexts were computed
at once instead of the original 32-support chunking (1 failed, 9 passed, 3.86s).
Kept exact parity requirements, not looser tolerances: compute both native and
intervened context traces in the original 32-support chunks. No pair intervention
is introduced. New output stores actual chunk-matched context paths.

Uncertainty reuses the existing 2,000-draw scalar crossed item/seed bootstrap.
Intervention contrasts and released-minus-new-human gap changes use paired
draws, not subtraction of separate confidence limits. Hidden coordinates remain
model-specific. Reports explicitly label the intervention OOD and the decomposition
conditional on its path, not unique causal percentages. Checkpoint/source hashes
and prior artifacts are snapshotted before the authorized run.

Chunk-matched GREEN: **10 passed (3.48s)**. Full regression after implementation:
**251 passed (37.97s)**. The complete authorized run finished all 24 existing
checkpoints, 1,920 original seed/item predictions and 31,608 probe support/seed
rows. Native scorer maximum error is exactly 0; old saved text margins differ
by at most 3.620758057820695e-7 with every native choice identical. Decomposition
error is 0. Pair contexts/logits, query hubs, stored padding, all weights and
checkpoint file hashes remained unchanged. Prior-artifact snapshot verified
4,334 unchanged files, including the earlier diagnostic outputs and figures.

Primary result: released preference .796875 -> .965625; new human .296875 ->
.943750. Released-minus-new gap .5000 [.3031,.6720] -> .021875 [-.028125,.071875].
Paired gap change -.478125 [-.64375,-.2875]. Raw-margin gap 2.0739 -> -.3228;
neutral margin gap interval [-.7190,.0779], not evidence of formal equivalence.
New human margin decomposes as 2.7058 +(-3.7589) = -1.0531, versus released
2.3830 +(-1.3621) = 1.0209. This input-level mean/count intervention explains
most of the observed reversal along this specified path, not a unique causal
percentage or proof of improved native human validity.

Other preferences native -> neutral: reconstructed original .7875 -> .971875;
V2/human .378125 -> .921875; calibrated fixed-B V4/human .359375 -> .878125;
random/human .475 -> .884375. All conditions/seeds and negative controls retained.
New human context/dependent change norms 9.9086/6.6981, released7.9096/5.3911;
context gate switches .0634/.0740 and dependent gate switches .0826/.0851.
All scalar measures have 2,000-draw item/seed intervals in the summary tables.

Separate probe: native singleton-minus-pair offset changes from -.6618 to +1.5901
for released, -1.3760 to +2.1467 for new human, and -.2858 to +1.4688 for random.
The intervention therefore creates a broad singleton advantage, not simply zero
count bias. Near-ceiling human-task preference and random-control preference
must not be interpreted as recovered semantic selectivity. Neutralization removes
the mean increment but not all count cues: singleton residual variance can differ
from pair variance, and nonlinear readout can respond to this. Remaining effects
combine residual content and distribution-sensitive integration, not pure content
alone. No extra experiment was launched to resolve this limitation.

Authored results-specific synthesis: `MEAN_NEUTRAL_PADDING_RESULTS.md` in this
documentation directory. Machine-generated detailed report with the same filename
is in the new versioned report directory, with two SVG/PDF/300-dpi PNG figures,
source tables, per-condition intervals, paired effects and released/new gaps.
Both PDFs rendered with searchable text and nonblank pixel checks, and were
visually inspected. No historical artifacts or scientific settings were modified.

Reproduction (completed fits are read and verified, never retrained):

```bash
python ISC-CI_LLM_validation/run_isc_mean_neutral_padding.py
python ISC-CI_LLM_validation/run_isc_mean_neutral_padding.py --report-only
python -m pytest -q ISC-CI_LLM_validation/tests/test_mean_neutral_padding.py
```

This completes the requested intervention. No architecture replacement, added
labels, new tuning or automatic follow-on experiments are authorized.

## Upstream-Faithful Reconstruction - November 22, 2026

Investigator explicitly requested rebuilding original ISC -> ISC-CI as faithfully
as possible, validating original results first, then aligning current-data/Qwen
training. New output/report namespace `semantic_retraining_upstream_faithful_20261122`.
This is a new authorized study, not a continuation of unrequested mean-padding
experiments. Original zero padding and native scoring remain unchanged.

Literal reference: ten fresh native ISC constructor/train-method fits, original
350 objects/2,896 outputs/36 tasks, biasesTrue, Adam.05, batch64, fixed30. Execute
unedited source definition bodies, retaining original metrics and historical
last-ID dropping for the reference only. Compare every original input/target row
to the existing adapter. Four fresh downstream models use these freshly trained
hubs, not released semantic initialization. Transfer uses the fixed numerical
source-row mapping, not a cross-network hidden-coordinate match.

Adaptation restores original biases/initialization, schedule and verified-only
size/category/naming while retaining frozen293 matrices, corrected full targets,
provisional Qwen32 assignments and266 metadata mappings. These differences remain
explicit; no missing33 labels or extra metadata invented. Default adapted pilot
is human, four seeds. Other existing conditions require explicit selection after
both original-reference gates pass. Do not widen gates or tune to human outcomes.

TDD RED: missing `upstream_faithful` module (collection error). GREEN6passed(4.76s)
for native source/metric/optimizer update parity, literal original row/empty-target
counts, numeric transfer mapping including duplicated source rows, fixed original
settings, verified-only auxiliary targets and failed-reference blocking. Added
exact native CICO-vs-current update parity and existing-entrypoint routing tests.
Routing RED: unrecognized --profile (1failed/7passed,3.12s). Implemented explicit
profile dispatch while retaining legacy behavior without it. GREEN8passed(2.96s).
Full regression:259passed(57.32s). Black refactoring retained all tests.

Original RSA dependency check found installed Numba0.62.1 with incompatible
llvmlite0.44. Network-restricted pip initially failed; approved download installed
llvmlite0.45.1 only under `/private/tmp/iscci-original-rsa-deps`. Selected via
PYTHONPATH, without changing global environment. Verified imports and preserved
the actual original bootstrap rather than replacing it with another statistic.

All ten native original ISC fits completed (approximately15-23s each). Original
released/fresh Analysis2 replication now runs with the unedited filtering and
10,000 draws. Subsequent stages remain gated. Pipeline/source decisions were
frozen before these new results. Documentation: `UPSTREAM_FAITHFUL_PIPELINE.md`.

Source-fidelity correction: released ISC-CI downstream seeds all share semantic
model0. A new RED test caught that the draft fresh reference instead paired each
downstream seed with a different fresh semantic seed. This must not be called a
literal original reference. Version2 fixes the binding at fresh semantic0 across
all four downstream seeds. It uses a NEW output namespace ending `_20261122_v2`.
The original model0 index is a source hierarchy convention, not a recovered
historical RNG seed and not a choice based on model behavior.

The draft's four downstream fits were already training by the time this correction
landed. They finished400epochs, but the original source-signature check then
blocked the draft BEFORE behavioral evaluation or adaptation. Retain those four
as excluded engineering diagnostics, not experimental evidence or a model search.
Original version1 source/config copies were archived before correction; the ten
valid native ISC fits and unchanged Analysis2 draws are hash-verified and adopted
into version2 without repeating fits or selecting seeds. Version1 RSA passed:
released .376618/.523999; fresh native ten .367443/.507949. Tolerance unchanged .05.

Binding GREEN:9passed(4.83s), including direct test that downstream seeds0-3 all
request fresh semantic0. Version2 reference/behavioral gates run separately;
adaptation remains blocked until those pass. No labels, mean-padding intervention,
historical artifact or behavioral threshold changed.

Strict shared-semantic0 reference completed400epochs for all four downstream
seeds. Core ISC gate passed (.367443/.507949 versus released .376618/.523999),
but the end-to-end gate failed3 of33 required statistics: Vehicles similarity,
Weapons similarity and asymmetry R-squared. Native nonmonotonicity preference
was .59375 versus released .796875; thematic .6336 versus .9138. All original
scorer checks passed. No adapted human/LLM models were trained, and gates/settings
were not relaxed. This is partial replication, not complete behavioral fidelity.

Next bounded check before any additional fit: inspect existing released ISC
checkpoint0's training-target consistency against the literal legacy targets
and approved full-ID targets using existing prediction_metrics/original_dataset.
This is training-data/source forensics, not another behavioral experiment or
selection based on human outcomes. Do not automatically switch the reference
targets or train a corrected branch from this check; report what it establishes.

Training-target forensic result, released ISC checkpoint0: literal-legacy BCE
.000076, positive recall .998747; corrected-full-ID BCE .003044, recall .844035.
This supports released-weight compatibility with the literal loader, not a
previously unrecognized corrected-target source. No further fit or behavioral
simulation was launched from the check. Results saved separately in the new
namespace's `qa/released_training_target_consistency.csv`; weights unchanged.

Software completion: canonical entrypoint now accepts `--profile upstream-faithful`.
Its default portable configuration has no draft-fit dependency; explicit local
cached-native config reproduces the reported results. Legacy invocations retain
their old dispatch. A RED test verified the previous default did not supply the
portable config (1failed/11passed,2.70s); the wrapper now supplies it only when
the caller has not explicitly selected a config. A separate test confirms a
failed reference gate starts zero adapted jobs. Full final regression:
**263 passed (29.17s)**. No historical core training/scoring implementation changed.

The new profile is implemented and source-tested, but its scientific reference
is NOT fully validated: three downstream failures remain, and all adapted human
and LLM training is deliberately blocked. No gate widening, semantic-seed search,
mean-padding substitution or human-outcome-based label changes occurred. The
released statistical envelope covers downstream variation with one semantic
solution, not the full variability of independently retrained ISC hubs; that is
a limitation to investigate in a separately specified study, not a reason to
silently change this gate after seeing failures.

Final integrity verification (2026-11-22): all 4,545 protected prior files match
their initial hashes; all ten adopted native manifests and source manifests
verify; all four strict downstream manifests verify and use semantic seed0.
Each saved 294x64 embedding table exactly equals the mapped fresh semantic0
sigmoid hubs plus a zero row. All eight per-model prediction manifests and the
report manifest verify. Original RSA arrays retain four 10,000x12 draw arrays.
Failed-reference guard still rejects adaptation. No adapted models exist in
the new namespace; excluded draft fits have no behavioral evaluation directory.
Saved machine-readable evidence:
`artifacts/semantic_retraining_upstream_faithful_20261122_v2/qa/final_verification.json`.
Software/artifact integrity passed; scientific end-to-end replication did not.
`git diff --check` is clean. Full final regression remains 263 passed (29.17s).

Completed local report reproduction (no fitting):

```bash
PYTHONPATH=/private/tmp/iscci-original-rsa-deps \
MPLCONFIGDIR=/private/tmp/iscci-semantic-mpl \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
/Users/mg9965/.pyenv/versions/3.11.8/bin/python3 \
  ISC-CI_LLM_validation/run_semantic_retraining.py \
  --profile upstream-faithful \
  --config ISC-CI_LLM_validation/configs/upstream_faithful.json \
  --stage report
```

Do not interpret the portable fresh configuration as an already completed second
run. Do not start adapted fits, relax gates, or search semantic seeds to repair
the three failures. Remaining scientific discrepancy is explicit in RESULTS.md.

## 2026-11-22: Pipeline Diff and ISC-Only Scope Correction

Investigator asked for a deeper source/pipeline diff and whether to replace the
accumulated infrastructure with the upstream pipeline. Subsequently clarified:
the correction is **ISC only, not ISC-CI**. The earlier focus on downstream
nonmonotonicity/gate failures was too broad. Native ISC core RSA already passed;
that does not verify every original ISC control/behavioral simulation.

No new fits, optimizer updates, labels or behavioral predictions were made in
this audit. Source comparison plus CPU forward/backward checks on the full
original inventory found exact input/target parity for7,057rows/2,896outputs,
exact initialized parameters, and exact gradients on the first64training rows.
Before the scope clarification,4,096 downstream episodes across four seeds
also matched native sampling/RNG state exactly; native/current downstream loss
gradients matched. Those downstream checks are not ISC success criteria.
Evidence: `artifacts/upstream_pipeline_diff_20261122/computational_parity.json`.
All79 inspected saved checkpoint hashes remained unchanged.

Static checkpoint inspection found MPS serialization for original ISCcheckpoint0
and the released downstream checkpoints. Our new native fits use CPU. Original
ISC's sequential global RNG stream and checkpoint index0 do not identify a
historical RNG seed. Backend/RNG provenance remains incomplete, not a confirmed
cause of a failed ISC result. No backend ablation was launched.

Saved-hub geometry (within-model cosine RDMs, no unit-coordinate alignment):
fresh0 vs released0 Spearman .750611 on the mapped293object subset, compared to
.670318-.733921 for released0 vs the other nine released encoders. This is
consistent with ordinary representational variability, not proof of every
task-specific result. All190 pairwise comparisons were saved without selecting
or fitting models. Other audit CSVs summarize saved training logs and per-model
scalar activation statistics; those files do not contain new fits.

ISC-specific operational findings: default `run_semantic_retraining.py` still
routes to legacy without an explicit profile; the native reference restores
original training but current-data adaptation still uses the custom trainer and
requires downstream gates. New-data defaults/old completed385feature fits differ
from original350/2,896output/36task training in inventories, auxiliary supervision,
task grouping, biases, learning rate, stopping and target correction. The original
reference has its own original numeric labels; Qwen32 labels belong to adaptation.

Recommendation recorded, NOT implemented during this audit: a small ISC-only
runner calling pinned native constructor/train for both original data and an
explicit new-data adapter; retain reporting/provenance outside it. Preserve the
legacy scientific artifacts and frozen gates, and define any new ISC-only gate
separately. No repository-wide rewrite or automatic ISC-CI follow-on.
Detailed file/line evidence: `ISC_TRAINING_PIPELINE_DIFF.md`. WORKFLOW now marks
this corrected scope and the remaining operational coupling explicitly.

## 2026-11-22: Native ISC-Only Implementation and Execution

Investigator authorized simplifying ISC, retaining original-human replication
first, then existing automated feature spaces/Qwen task assignments. Clarified
that "full dataset" means the complete original350-object human reference and
the intended automated inventories, not replacing that reference with385human
features. Explicit response: keep full V4 ensembles deferred. No downstream
experiment or new annotation run was requested or launched.

Implemented `semantic_retraining/native_isc.py` and an ISC-only saved-result
reporter. The shared scientific engine calls the unmodified original constructor
and `.train`; original biases/init, Adam.05, batch64, fixed30. The original
reference reads native data with36numeric task IDs, independently of Qwen or
current matrices. No downstream behavioral gate is used in the new profile.
Historical joint-study gates remain untouched. The root entry point now defaults
to native ISC; explicit legacy/upstream-faithful profiles retain older meanings.
Both historical Slurm launchers explicitly select legacy. Archive index and
compatibility launcher live in `ISC-CI_LLM_validation/archive/isc_legacy/`.
Old modules/data remain at original paths to preserve hashed provenance/loaders;
no large data was duplicated or moved into a misleading replacement location.

Adapter: complete matrix-native semantic targets under frozen Qwen32grouping,
plus original-style size/category/naming supervision (35task inputs). Size and
category use266verified metadata mappings only. Naming uses all293known object
identities, requiring no guessed metadata or translation mapping. This last point
differs explicitly from the older partial-metadata ablation, which restricted
all three auxiliary tasks to266objects. It was specified before the new fits,
not selected from behavior. No missing33rd semantic-class assignments invented.

Coverage audited all12enabled matrices against the hash-pinned R2 archive and
exact descriptions/taxonomy/prompt/model revision. All2,751unique descriptions
are available; every enabled feature has a task assignment. Three V4source-only
descriptions retain uncertainty. Full V4ensembles remain deferred. No Qwen calls
or coverage-driven cluster rerun needed. Completeness is not human verification;
prior targeted confident-label review concerns remain disclosed. Explicit
`--allow-unreviewed` is required for exploratory current-data fits. Missing labels
block training even with that flag. New small portable metadata bundle restores
the existing verified crosswalk without overwriting conflicts/regenerating data.

TDD evidence:
- RED: native module absent (collection error,1.11s). GREEN:8passed(1.51s).
- RED: original-reference independence/all-object naming tests (2failed,
  7passed,1.42s). GREEN:9passed(2.16s).
- RED: actual optimized-loss diagnostic absent (1failed,9passed,1.29s), then
  GREEN in24focused tests(3.20s).
- RED: finite-pair RDM helper absent (1failed,11passed,1.87s); implementation
  preserves/counts undefined cosine pairs without changing objects/training data.
- Final full suite: **275passed(25.55s)**. Black check and git diff whitespace
  checks pass. All three affected Slurm scripts pass bash syntax checks.

Executed prepare/reference/replicate/train/report in the new final namespace
`semantic_retraining_isc_native_20261122_v2`. Ten already completed native
original fits were hash-verified/adopted unchanged, without re-fitting/selecting
seeds. Their10,000-draw original RSA results were verified against saved arrays
and exact per-seed checkpoint hashes: released.376618/.523999; native
.367443/.507949; frozen absolute.05criterion passes. This is not full-paper
equivalence. The new report explicitly inventories additional original ISC
controls/task-learning simulations not newly verified and notebook human-data
preview cells lacking a supplied predictive scoring implementation.

Trained all48new current-data ISC models (12conditions x4seeds) using the same
native engine and fixed30schedule, with no downstream model or classifier calls.
Several smaller V3/V3.1spaces remain underfit (mean positive-target recall about
.66-.75); epochs were not extended to improve comparisons. Saved actual BCE,
positive recall and max errors are separate from the upstream reversed-argument
BCE logger. Four seeds do not mean four randomized feature matrices.

Report saves per-seed raw-matrix/hub cosine-RDM agreement with released/fresh
original ISC ensembles on266verified common objects, plus mean/SD/count across
seeds. Never align/average hidden-unit coordinates. Raw matrices repeat across
seeds; those repeats are not independent matrix replications. Undefined raw
cosine pairs are counted and omitted only in that metric's correlation. No
representation agreement is labeled human behavioral accuracy.

Final artifact verification:58complete model manifests/checkpoint/representation
hashes verify, ten original and48new. All4,545protected previous scientific files
unchanged. Report hashes valid, all48geometry rows have finite correlations,
deferred models absent. Machine-readable evidence:
`artifacts/semantic_retraining_isc_native_20261122_v2/final_verification.json`.
Initial unversioned native directory contains preparation-only engineering
evidence, no fitted models; final config uses the `_v2`namespace exclusively.

Reproduction (after frozen input installation; see NATIVE_ISC_WORKFLOW.md):

```bash
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage prepare
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage reference
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage replicate
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage train --allow-unreviewed
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage report
python -m pytest -q ISC-CI_LLM_validation/tests
```

Completed fits are hash-verified/skipped. Incomplete native fits restart from
epoch0; there is no mid-epoch resume claim. New CPU Slurm runner requests2CPUs,
16GB, no GPUs, defaults to plan, and runs one explicit stage. No jobs were
submitted and no commit/push was made in this turn.

The report also displays the actual cross-condition geometry table rather than
only its CSV path: some adapted hub RDM agreements are weak/negative, including
the adapted385-feature human condition. Good target fit does not imply recovery
of the original semantic solution. This limitation is separate from the original
full-human core-RSA pass; no thresholds, task labels or schedule were changed.
Final report-only regeneration and all58checkpoint/source/report hashes verified.

## 2026-11-22: Full Original ISC Experiment Check

Investigator requested every original ISC experiment before more alternative
feature-space work, and asked whether small differences were caused by seeds.
Further clarified to double-check GitHub and the original paper before declaring
anything absent; documented unavailability is acceptable, but not an unsupported
claim that the authors never had the files. No new LLM/alternative-feature or
ISC-CI training was performed during this phase. Previously trained48alternative
fits remain preserved. Default native train now fails closed at a separate
full-ISC replication gate, not a downstream gate.

Source verification: fetched complete live GitHub tree, branches, tags, history
and initial tree via API. Current remoteSHA exactly matches pinned4ecc76d;
one main branch, no tags, two commits; initialcommit contains README only.
Inspected every notebook code/output cell, Python functions, all dataset/model
families and compiled-cache symbol strings. Downloaded Princeton's125-page
revised ISC manuscript; inspected relevant methods/results/appendix links and
visually rendered its training-method page. Its data links point to this same
repository. Publisher text was inaccessible, so manuscript/final-journal version
identity is NOT assumed. Raw API responses and manuscriptPDF saved in the study.

Implemented source-replay runner `run_isc_paper_replication.py`, frozen protocol
and separate figures. Output namespace:
`artifacts/semantic_retraining_isc_paper_20261122`.
Original definitions execute without optional plotting imports. Pandas2
compatibility only explicitly requests numeric columns in original grouped means.
Original bias, parser, loss, sampling, transfer and metric behavior are not
silently corrected. Temporary pingouin0.5.5/pandas_flavor0.7.0 installed under
`/private/tmp/iscci-paper-deps`; compatible llvmlite uses existing temporary path.
No global environment changes.

TDD RED: missing isc_paper module (collection error,.95s). GREEN6passed(2.75s):
live original parameters remain trainable after original transfer, numeric-only
compatibility, exact-name coverage flags, classical MDS distance recovery,
full-paper fail-closed gate and default CLI blocks before launching adaptation.
Final full regression **281passed(26.06s)**. Black/whitespace checks clean.

Ran62primary jobs:10released comparison-checkpoint evaluations,10new30-epoch
comparison fits,40blocked/interleaved task-learning fits (released/fresh semantic0
sources x2conditions x10seeds), and2literal .18behavior fits. Reused the existing
ten primary native semantic fits for representation evaluation. Separately
replayed the supplied isc_model-0-bhvsim checkpoint with no fitting:1,140trials,
mean MAE .17846923 matches notebook output. Saved trial identity mapping and
per-item probabilities; did not manufacture71noisy trajectories.

Original ANOVA/data reanalysis: executed cells31-37and44 with original datasets,
exclusions/logRT/scoring. All72checked numeric fields agree with saved tables
within1e-5 (max4.9068e-7). Paired-test printed outputs for cells33and37 match
exactly. Includes response-set blocking control. This is reanalysis of provided
data, not regeneration of its noisy71-model table. The noise-capable forward
function exists, but the exact71-run call/noise calibration/RNG recipe was not
found. No noise parameter was fitted to human outcomes.

Core RSA remains .376618/.523999 released vs .367443/.507949 fresh; old gate
passes but is insufficient for full replication. Feature size covariance
.5583/.1087 matches .56/.11. Size geometry .274/.459 released, .303/.473 fresh.
Cross-task RSA .6003 released vs .6983 fresh: positive structure recovers but is
not numerical identity. Original hierarchy is near-perfect/recovered. MDS/PC1
reconstructions do not reproduce all manuscript numbers, even on released model
weights; no alternative geometry recipe was chosen after seeing outcomes.
Human Round Things axes give size r .690/.915 and AUC .968/.758; supplied axes
are nearly principal-axis rotated, so a trivial axis correction is not an answer.
Original raw kernel embedding fitting is not regenerated from absent trial data.

Substantive complement-control mismatch: released .594/.657 (tail .324), fresh
literal30 .182/.367 (tail .014). Before further fitting, recorded the notebook's
specific ambiguity: cell0 declares10comparisonepochs, cell15omits that argument,
loader defaults30. Ran exactly that one source-grounded10epoch alternative in
`comparison_declared10`, all10prespecified seeds; retained30as primary. Result
.952/.952, tail .481: qualitative null but not matching released geometry.
Training-only diagnostics across all10seeds find positive recall .800 released,
.997 fresh30, .550 declared10 on the supplied targets. Thus the10epoch null is
NOT a matched-learning replication, and neither exact original epochs nor the
unique source of control mismatch is established. No epoch/seed search followed.

Transfer/freezing discrepancy confirmed: original load_old_model_weights sets
requires_grad on state-dict tensors, not live parameters. All10non-task tensor
groups change during literal control fits, despite the manuscript's frozen-weight
description. The inspected released behavioral checkpoint also differs from base0
in non-task weights; that alone cannot identify historical initialization.
Manuscript bias/stopping/category descriptions also differ from default release.
Inspected both available -nobias checkpoints as a named, manuscript-motivated
diagnostic; output biases are not fixed -2, only two models exist, and results do
not resolve all discrepancies. Did not replace the default ten-model reference.

Triplets: paper methods recover scoring, but CSV has170/234correct, not stated178.
Initial strict normalization flagged42names. Ten resolve by explicit separator
formatting only;32remain unmapped. Saved164/234mechanically mapped predictions
with completeness flags, all234observation rows retained; no semantic guessing
or behavior-driven alias selection. Initial42-name audit is preserved; final
`triplet_mapping_audit.json` and final docs explain refined32-name status.
No complete Experiment1 regeneration or participant-resampling claim is made.

Seed explanation: original indices are not known RNG seeds. Our fresh seeds0-9
are recorded; historical global NumPy/Torch stream, versions and initial states
are not. Original MPS storage provenance differs from current CPU. Bootstrap
draws contribute separate variability; SizeOrthogonalityMetric also consumes the
NumPy stream during task learning. These are plausible causes of small differences,
not a blanket explanation for the larger control/provenance discrepancies.

Three source-reanalysis figures generated and visually inspected. No hidden-unit
coordinates aligned/averaged across networks. Per-model distances/angles/draws,
item scores, ANOVA tables, paired tests and mapping/source evidence saved.
Final integrity check:4,545protected older files and all58prior native checkpoint
hashes unchanged;62primary job manifests and10diagnostic manifests verified;
all72table fields and paired text parity pass. Full-paper gate remains false and
live default alternative-training command exits before fitting as intended.
Evidence: `final_verification.json` and `output_manifest.json` in the new study.

## 2026-11-22: Scoped ISC Discrepancy Remediation v2

Investigator requests fixing controllable discrepancies and permitting practical
replication with documented unrecoverable limits. ISC only; no ISC-CI updates,
new labels, behavioral parameter fitting or alteration of older scientific files.
Created `ISC_DISCREPANCY_LEDGER.md` and explicit versioned config/alias crosswalk.

Before new fitting: keep source-biased main reference and literal historical
targets. Comparison matched to main biases=True,30epochs,.05Adam,batch64,10seeds.
Task-only control copies whole16D size bias/column33, freezes all pretrained
weights, and optimizes16weights per cue only. A5 five epochs with independently
seeded metrics and RNG isolation. E3 retains source.975strength and.18training
MAE target, with200epoch safety cap/20epoch training-only plateau guard. No human
outcomes used to choose these settings. Ten independent task seeds per released/
fresh base0. Seventy reference-only fit jobs; no automatic alternative training.

Curated32lexical aliases independently of model predictions, checked against
source categories. Enumerate all four prybar/sweatshirt mappings; broad/narrow
qualifiers explicitly remain reconstruction assumptions. All234trials retained.

TDD evidence: initial new-test collection failed because `isc_remediation` did
not exist (RED); implemented isolated helper and aliases. GREEN:4tests passed
in4.22s, including one-step frozen-parameter integrity, original size-activation
parity, complete mapping/ambiguity checks, explicit bias/schedule and unchanged
NumPy training RNG. Refactored formatting with Black before protocol freezing.
The old full-paper failure is preserved; a practical decision will be separate.

Completed all70reference-only repair jobs:10matched-bias comparison fits,
40A5task-only fits,20E3task-only fits. Every initialization error<=1e-6; all
pretrained parameter tensors unchanged bitwise in task-only jobs. No additional
feature-space fits, Qwen labels or downstream ISC-CI experiments.

Results: core RSA unchanged (.376618/.523999released versus.367443/.507949fresh).
Full triplets across individual models:released.65214-.65256,fresh.63675-.63761;
ensemble.65812/.64530. Four mapping sensitivities retained, not pooled as seeds.
Final structural crosswalk audit:only variant3one-to-one (prybar=crowbar2,
sweat shirt=sweater2);other variants alias names across trials but no trial
collapses options. Structurally prefer3,not selected for agreement. Explicit
post-run identity check, not preregistration or recovered author provenance.
Released weights also miss saved.7265/paper.7607; not a uniquely fresh-training
failure and not near-human similarity validation.

Matched-bias complement geometry.38420/.61829(mean tail.00585),still unlike
released.59417/.65723. Frozen task-only A5 largely unchanged;E3plateaus at
.257323released-base/.257927fresh-base;0/20reach.18. Local sigmoid derivatives
in the two initialization bases average.000576/.003553. Saturation plus fixed
direct hub-output path plausibly constrain control, but freeze/transfer/RNG
repairs co-occur; no unique cause or necessity claim. No compensatory search.

Practical investigator-authorized decision:ready for native feature-space/core
representation comparisons with limitations,NOT all-paper behavioral/control
replication. Preserved old full-paper false gate. New explicit
`--accept-documented-isc-limitations` checks hashed scoped review and all70model
outputs before permitting training;default full-paper guard remains strict.
No new alternative fitting invoked. Native batch script does not silently opt in.

Additional TDD:report tests initially failed missing module;scoped-review tests
failed2times before implementation;identity-collision test failed missing helper.
GREEN after fixes:289tests passed30.77s before the final collision test; final
suite outcome recorded below. Black refactoring completed before report sealing.
Live stale-review verification correctly refused a changed report source during
regeneration;subsequent complete review verified successfully.

Reproduction (supply compatible original-analysis dependencies):

```bash
export PYTHONPATH=ISC-CI_LLM_validation:/private/tmp/iscci-paper-deps:/private/tmp/iscci-original-rsa-deps
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=/private/tmp/iscci-semantic-mpl
/Users/mg9965/.pyenv/versions/3.11.8/bin/python3 -m semantic_retraining.isc_remediation --stage all --workers 4
/Users/mg9965/.pyenv/versions/3.11.8/bin/python3 -m semantic_retraining.isc_remediation_report
/Users/mg9965/.pyenv/versions/3.11.8/bin/python3 -m pytest -q ISC-CI_LLM_validation/tests
```

Results/docs: `ISC_PRACTICAL_REPLICATION_RESULTS.md`,
`ISC_DISCREPANCY_LEDGER.md`, and
`artifacts/semantic_retraining_isc_remediation_v2_20261122/` under validation.
All4,545prior protected files,58native checkpoints and299prior paper-manifest
outputs verified unchanged. Historical paper final-verification records the old
dispatcher hash;current dispatcher intentionally adds explicit scoped opt-in,
recorded separately rather than rewriting historical verification. No commit/push.

Final GREEN:290tests passed in30.32s, including identity-collision reporting.
`git diff --check` passed. Final versioned report regeneration and integrity
record preserve prior sources/results;scoped acceptance remains opt-in only.

## 2026-11-22: Four-Part Isolated Original-ISC Audit

User explicitly requested all four remaining checks before moving forward:
original repository in isolation; direct numerical parity; independent scoring;
publication/artifact-version provenance. ISC only. New utilities and evidence
live under validation; no existing scientific module/config/label changed.

Important correction to our earlier audit: original notebook cell29DOES contain
the noise generator:71evaluations of one behavioral checkpoint, noise1.2for
error and1.175for choices. The notebook bytes match the previously pinned hash;
this was our inspection error, not a newly available author script. Original
claims that noise magnitudes/generator were missing and references to71trained
models are superseded. Only historical RNG, exporting checkpoint and.18/.20
linkage remain uncertain. Corrected repo reports/ledger with an explicit erratum;
old numerical artifacts and source-report code remain preserved for provenance.

Environment: genuinely isolated venv (system-site packages false), Python-I,
Torch2.8.0/NumPy2.2.6/pandas2.3.2/SciPy1.16.1/Numba0.62.1/llvmlite0.45.1,
Plotly5.24.1/pingouin0.5.5. Full freeze/sys.path saved. Network dependency install
required escalation; no working/global packages changed. V1holds environment,
publication evidence and initial independent scorer output. V2is scientific
execution namespace, adding forced CPUutilsbackend when MPSis available outside
sandbox. V1preparation was superseded before any notebook execution; no v1
notebook result overwritten. Actual MPSis available outside sandbox; notebook
kernels ran with local socket/GPU permission, not a mocked MPSbackend.

Literal source scientific cells ran unmodified through32;cell33fails modern
pandas grouped text averaging. Complete27-code-cell CPUreplay passes with
documented compatibility only:CPUstorage mapping/explicit MPSconstructor toCPU,
utilsCPUdevice choice and pandas1numeric-only means. Extra seed/thread prelude
and observer cells are disclosed. Original.py/data/model files all unchanged;
neither notebook silently fell back to training replacement checkpoints.

Direct-import parity:344exactchecks,zero maximum error, covering every
7057x2896main/14114x2896comparison target/input, initial tensors, three minibatch
logit/loss/gradient/Adam-update/state comparisons, and an identical full epoch.
This is a direct check of our actual original-target adapter and ASTdefinition
loading against ordinary module imports, not just a new math implementation.

Independent scoring (no old model/evaluation imports):all20592prior trace
choices match;maxmargin difference9.99e-16. Raw checkpoint hub arrays agree
exactly with saved native hubs. Recount savedCSV170/234;no transcription error.
Two nobias states and unused main indices10-19also inspected as named provenance
diagnostics,notselected by human accuracy;none exactly recovers archived
ircosPred. Nearest single among primary/nobias families differs on44choices.
All4mappingvariants retained;only3globallyone-to-one. Agent's new test file was
moved from root tests into validation/tests; formatting-only refactor followed
GREEN and final scorer runs use the formatted code in v2outputs. Earlier v1
scorer artifact hashes retained,not rewritten;source-hash formatting change is
not misrepresented as unchanged code.

Isolated checkpoint replay:RSA MPS.376607/.524046,CPU.376642/.524007;
sizegeometry.27400/.45838;complement.59592/.65770,tail.32767;taskRSA.600246;
behavior checkpoint MAE.178469227/.178469233. Source A5blocked within.21->.08,
across.40->1.20,interleaved.21->.16/.40->.33. Literal update-all-weights behavior
is retained;not evidence that the repaired frozen-only mechanism recovered.

Executed actual cell29new data and redirected only cell31's input path for
original31-33analysis. RTinteraction archive.03522(p.00334),MPS.05258(p.000239),
CPU.04879(p.000808);choice-error interaction.09479/.11775/.09113,allp<1e-12.
Each table80940rows=71noisyrepeats*1140trials. Existing8modelANOVA tables compare
exactly with prior numericCSVoutputs. Important:cell31normallyreloads archival
CSVand ignores newly generated cell29data;our audit explicitly analyses both.
No new noise magnitude fitted to behavior. Regression test asserts original
cell29recipe and absence of training calls,preventing repeated missing-code claim.

Fresh original-loader run:10main+10comparison models,30epochs,CPU,one sequential
globalTorch/NumPystreamseed20261122as original loader style. No adapter imports.
CoreRSA.365409/.507743,comparisonwithin.149843/across.229125,meantail.04226;
triplet individual means.64359-.64402,ensemble155/234=.66239. Thus mainRSAclose,
fresh complement null remains different even outside our infrastructure. No
parameter/epoch/seed search. Fresh Numbabootstrap RNGretains source default;
saved draws recorded,not a promise of exact MCdigits.40literalA5fits across
two notebook runs plus20freshmain/comparison fits;4short parity model updates
are diagnostic only. No alternative-feature/Qwen/ISC-CIrun followed.

Publication audit:all78liveGit-tree files match local (60checkpoint files).
OSFprimary file revisions1-3downloaded;PrincetonPDFexactrevision3;allthree
state178/234. Final journalDOI/issue verified but fullPDF/supplement403blocked;
cannot claim final-numerical verification. User asked asynchronously to attach
finalarticle if available;not blocking other checks. Authors not contacted.
Detailed family/figure crosswalk and exact URLs in ISC_PUBLICATION_PROVENANCE_CHECK.md.

TDD: new audit/noise tests initially REDmissingmodules;GREENafter implementation.
Independent scorer18tests plus2audit/2noiseregression tests. Entire validation
suite312passed in30.49s. Models and prior scientific artifacts preserved;new
evidence documents corrected interpretation rather than rewriting history.
Ledger correction intentionally makes previous scoped-review hash stale;live
guard must fail closed,no automatic reauthorization.

Reproduction and primary conclusions:ISC_CLEANROOM_AUDIT.md. Commands after
installing the pinned environment (completed runs refuse overwrite):

```bash
PY=ISC-CI_LLM_validation/artifacts/isc_cleanroom_20261122_v1/venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=/private/tmp/iscci-semantic-mpl
"$PY" -I ISC-CI_LLM_validation/isc_cleanroom_audit.py --stage prepare
"$PY" -I ISC-CI_LLM_validation/isc_cleanroom_audit.py --stage parity
"$PY" -I ISC-CI_LLM_validation/isc_cleanroom_audit.py --stage literal
"$PY" -I ISC-CI_LLM_validation/isc_cleanroom_audit.py --stage cpu_replay
"$PY" -I ISC-CI_LLM_validation/isc_cleanroom_audit.py --stage fresh
"$PY" -I ISC-CI_LLM_validation/isc_cleanroom_noise_reanalysis.py
/Users/mg9965/.pyenv/versions/3.11.8/bin/python3 ISC-CI_LLM_validation/isc_cleanroom_independent_scoring.py --extra-group 'isolated_cpu=ISC-CI_LLM_validation/artifacts/isc_cleanroom_20261122_v2/fresh/csc_model_*.torch' --expected-extra-count 10 --output ISC-CI_LLM_validation/artifacts/isc_cleanroom_20261122_v2/isolated_fresh_scoring
```

Run original notebook stages with MPS/local Jupyter socket access;isolated CPU
training/parity need no GPU. No git commit/push or cluster job in this audit.

Final verification passed:4,545protected previous files,58native checkpoints,
299prior paper outputs and248prior remediation outputs unchanged. Alloriginal
modules/data and both supplied-checkpoint copies unchanged;zero silentfallback
retraining. Newprotocol/source hashes,20freshcheckpoint output hashes,344zero-
error parity checks,27successful CPUcode cells and expected lone literalcell33
compatibility error verified. Older scoped guard was tested live and correctly
refused the now-stale ledger hash. No old practical-review artifact refreshed.
New`final_verification.json`,`summary.json`,`output_manifest.json` in v2record
these checks. `git diff --check` and Black --check for all six newutility/test
files passed. No remaining required execsession or notebook kernel work.

## 2026-11-22: Primary Original-Trainer Workflow and Archive

Investigator explicitly requests cleanup and one faithful original-ISC training
path. Implemented `isc_training.py`, `configs/isc_training.json`, pinned
`requirements-isc.txt`, current README and `ISC_TRAINING.md`. Default
`run_semantic_retraining.py` routes here; historical native is explicit via
`--profile archived-native`. Legacy/joint profiles remain opt-in. No ISC-CI
training or behavioral stages are imported/called by the primary path.

Direct imports of unmodified upstream models/data/analysis/utils, verified by
immutable-release hashes. Original constructor/initialization/Adam.05/BCE loss/
batch64/fixed30train method;64/16/128hidden sizes. No replacement network or
gradient code. Original-human350objects/36tasks/2896outputs/7057rows use original
numeric tasks and literal loader. No Qwen requirement for original reference.
Existing frozen full-feature data adapter serves293-object/Qwen32+3auxiliary
conditions with verified-only266-object size/category metadata and293known names.
The approved parser correction remains explicit for new data only.

User accepts released-code reference despite documented full-paper provenance
limits. Primary feature training therefore checks its own source/checkpoint-
bound core-RSA reference (existing.05tolerance), not stale practical/full-paper
gates or repaired controls. It still rejects missing/mismatched data and requires
`--allow-unreviewed` for Qwen annotations. Enabled12conditions/fourseeds;full
V4ensembles remain deferred. No new labels generated.

Actual archive cleanup: `archive_isc_history.py --apply` moved25historical
artifact/report directories,about5.5GiB, into `archive/isc_history_20261122/`. Relative
links at every old path preserve file lookup and recorded hashes. No tracked
input matrices, upstream source, label bundle, original ISC-CI figures or clean-
room evidence/environment moved. A319KBcompressed snapshot contains77pre-cleanup
source/config/doc files plusSHAinventory. Frozen modules stay in place for
historical root/hash compatibility and reused pure data helpers. New writes to
archived output paths remain blocked. Per-file relocation manifest records
every move/hash. New archive outputs/reports and localvenv remain gitignored;
the source snapshot/index/relocation metadata are ordinary repository files.

TDD RED: primary and archive test modules initially could not import missing
implementations. Added direct-class/update parity, independent reference prep,
resumability corruption checks, frozen cohorts and archive-link/conflict tests.
A further REDtest caught `all --seed0`skipping reference evaluation; fixed before
scientific preparation. GREEN:9newtests pass. Retained original historical
training tests in `test_isc_training.py`; new tests live separately in
`test_isc_primary_training.py`. Historical route tests now explicitly select
archived-native. Archive protection correctly rejected historical tests trying
to write at default archived directories; their fixtures now copy old settings
to temporary new outputs, without modifying any frozen implementation.

Fullsuite:321passed in35.66s. Original update parity and historical tests remain
covered. Black checks and shell syntax checks pass. New dedicated `.venv`
installed pinned dependencies; no global or frozen clean-room environment edits.

Executed new primary CLI end-to-end:ten original-human seeds0-9 actually trained
for30epochs,3330updates each. All ten match the corresponding previously
verified native checkpoints bit-for-bit (maxparameterdifference0). New original
Analysis2RSA10000draws:released.3766531449/.5240198419,fresh.3674819536/
.5079639542,coregatepasses. This is not full-paper behavioral equivalence.
No coordinate alignment/averaging; source similarity matrices are averaged.

Prepared all12enabled matrices and annotation inventories:allcomplete,zero
missinglabels. Trained adaptedhumanseed0:293objects,683outputs,35tasks,
4197rows,1980updates,30epochs. Weights also match prior nativehumanseed0exactly.
Truefinal BCE.000205186,positive recall.998874,maxerror.976370:fixedbudget,not
an asserted convergence criterion. Reportcontains11models. Reinvoking the same
humanseed command verified hashes and skipped fitting. Other47feature-space
fits were not automatically launched;allmodel source/target/protocol hashes are
recorded in the new `artifacts/isc_training_20261122_v1/` namespace.

Reproduction from projectroot:

```bash
PY=ISC-CI_LLM_validation/.venv/bin/python
"$PY" ISC-CI_LLM_validation/run_semantic_retraining.py --stage reference
"$PY" ISC-CI_LLM_validation/run_semantic_retraining.py --stage train --allow-unreviewed
"$PY" ISC-CI_LLM_validation/run_semantic_retraining.py --stage report
```

`run_native_isc.sh` still requests2CPUs/16GB/noGPU; now supportsSEED/OUTPUT_DIR
and the primary stages. Original4x80GB V4judgment scripts unchanged. Next-step
fullfeature training is explicit; no commit/push or cluster submission here.

Final integrity:6,051archived files (5,916,150,333bytes),all25compatibility links,
all77snapshot members and41frozen compatibility modules verified. All4,545older
protected scientific files and58old native checkpoint files retain hashes.
All11new model weight sets match verified native counterparts bit-for-bit;core
gate and current input hashes pass. Label coverage12/12complete. Saved
`environment_freeze.json`,`final_verification.json`,`output_manifest.json` in
the new primary output. Shell syntax, Black and git diff whitespace checks pass.

Readable final summary: `ISC_PAPER_REPLICATION.md` in this docs directory; it
supplements the initial generated source-replay report with refined mapping,
control-schedule and training-fit diagnostics. No claim that all experiments
replicated. No commits/push or cluster jobs in this phase.

## 2026-11-22: Completed Cohort Independent Recheck

User requested an honest correctness recheck and inspection of the now-completed
Qwen-labeled cohort. All 48 adapted fits (12 conditions, four seeds each) and ten
original-human references are complete. Earlier 11-model progress notes above
describe the prior snapshot, not the current cohort.

Added a standalone read-only verifier, `summarize_isc_training.py`. It independently
constructs every adapted object/task input and full masked target from frozen
matrices, archived Qwen classifications and verified source auxiliary metadata.
All 12 conditions agree exactly with the production adapter, including example
order. A separate tensor forward recomputes losses, errors and semantic recall;
all match saved metrics. All 58 checkpoint hashes, finite values, dimensions and
saved hubs pass; state tensors also match the prior native fits bit-for-bit.
This tests computational consistency, not independent human review of Qwen labels.

TDD RED: the new test module initially failed because the summary implementation
did not exist. GREEN: three tests cover independent target construction, exact
forward parity and finite-pair geometry without missing-value imputation. Full
updated suite: 324 passed in 34.43s. No training code/configuration, checkpoint,
label, threshold or previous scientific artifact was changed in this recheck.

New versioned report:
`ISC-CI_LLM_validation/reports/isc_training_completed_20261122_v1/RESULTS.md`.
Companions retain per-seed metrics, condition mean/SD/count, independent input
audit, zero-feature object names, provenance and output hashes.

Key findings: semantic positive training recall is 99.96% adapted human, 99.69%
V2, 67.69-81.35% V3.1, 73.41-78.06% V3, 95.00% V4 locked, 99.97% V4 calibrated,
99.54% V4 ensemble source-only and 99.94% random. These are in-sample measures,
not human behavioral accuracy. V3/V3.1 have 13-65 objects with no retained semantic
features; task-label completeness is not object-feature coverage. Their raw RDM
correlations omit undefined zero-vector pairs, with counts recorded explicitly.

Raw RDM recovery versus reduced Leuven is strongest for V2 (.821), then fixed-B
V4 (.750/.762). Hub RDM recovery versus released ISC on 266 verified identities
is weak throughout adapted conditions: V4 calibrated .151 +/- .056; V2 .048 +/-
.165; adapted human -.093 +/- .025. Original full-human references yield .795
+/- .029. The reduced-human discrepancy prevents attributing this gap simply to
LLM feature quality. Random's positive .096 hub correlation is not evidence of
better human prediction. No hidden coordinates were aligned or averaged.

Fixed 30 epochs give only 630-840 updates for V3/V3.1, versus 3,060 for V2 and
3,330 for the original reference. The 825 auxiliary examples also form a larger
share of small datasets. Along with task grouping, inventory, full-target parsing
correction and partial metadata, these are candidate mechanisms, not isolated
causal explanations. No new schedule or feature selection was fitted here.
Full completed V4 ensembles remain deferred; the 2356-feature source-only model
is not an inventory-matched comparison with the 175-feature fixed-B models.

Honesty correction retained: our earlier claim that original notebook cell29
omitted the 71-repeat noisy generator was false. It has been corrected in the
clean-room audit. Original core RSA is close (.36748/.50796 versus released
.37665/.52402), but this is not proof of complete paper behavioral replication.

Reproduce the read-only summary in a new directory (existing reports refuse
overwrite):

```bash
ISC-CI_LLM_validation/.venv/bin/python ISC-CI_LLM_validation/summarize_isc_training.py \
  --output-dir ISC-CI_LLM_validation/reports/isc_training_completed_<new_version>
```

No new ISC-CI or human behavioral experiments, retraining, cluster submission,
commit or push in this inspection.

## 2026-11-22: Stage 1 Dataset Confound and Correction Plan

User correctly identified that adapted human 293x385 is a Stage 2 inventory, not
the original Stage 1 dataset. Rechecked pinned original ISC and ISC-CI git trees
(4ecc76d / 29e1c67), both without tracked source changes. Live GitHub fetches via
web were attempted but unavailable; no assertion of current HEAD verification.
Original ISC loader uses 350objects,2541semantic+355auxiliary outputs,36tasks,
6007semantic+1050auxiliary examples. Actual original ISC-CI raw CSV is293x1995;
both original strict cutoffs3produce exactly the adapted human293x385 matrix,
including row/column order and values. Saved original ISC-CI checkpoint metadata
also confirms385contexts,294embedding rows includingpadding and bothcutoffs3.

The full-data `original_human` reference already exists and is correctly sourced.
It is distinct from `human` in the adapted registry. The mistake was continuing
to treat restricted-data human/LLM adaptation as an adequately controlled Stage1
feature-source replacement study. Prior audits noticed the dimensions but that
did not repair the design. Engine fidelity is not input-design fidelity. The
observed representation gap is consistent with this confound, not a unique
causal demonstration of its effect.

Wrote `STAGE1_DATASET_CORRECTION_PLAN.md` with exact source lines, proposed full
human baselines, matching rules, unresolved prerequisites and pretraining gates.
Added `stage1_scope_audit_20261122_v1/` with source hashes, all84uncovered original
rows,27unverified current identities and per-inventory extension workloads.
Independent crosswalk inspection:266verified one-to-one matches;58original
fruit/vegetable rows absent and26other original identities need review or new
data. Do not call it simply57missing rows or reuse tensor-identified aliases as
approved concept matches. Under current verified reuse,84x1995=167580candidate
cells need filling for the old V2 inventory, before added features/legacy gaps.

Raw V2 audit:584532unique cells versus584535expected,0duplicates and0invalid
0-4scores. Three missing: vulture/intelligent(380),piranha/looks tough(1440),
alligator/is many women's nightmare(1671). Valid fractional values are ordinal
scores, not failures. Old32class archive covers423of1995rawV2descriptions,not
the entire inventory. Full2541feature text/ID mapping is not established by
the1995downstream features; the released pickle containsnumeric arrays. Novel
discovery inventories also need full350coverage and a prespecified Stage1
retention policy, not inherited Stage2cutoffs.

Original human numeric33task assignments need noQwenclassification. Existing
32class annotations do not satisfy matched33task grouping. New taxonomy review
and possible reclassification remain prerequisites; do not guess the numeric
IDofAssociatedobject. Full V4completedensembles staydeferred.

Parser-policy audit reconfirmed:literal31676semanticpositives vsfull37683;
6007restoredIDs,1532literalemptysemanticrows vs0corrected,identical7057ordered
pairs and identical auxiliaries. Plan retainsliteralfullhumanforreplication,
and proposesfullhumanwithapprovedcomplete-targetfixasmatchedscientific
comparator forfull-targetLLMconditions. No asymmetricbuggyhuman/fixedLLM
comparison, and no arbitrarydiscardofLLMfeatures to mimicserialization.

New plan fixes350identity/metadata scope and33+3task system, keeps original
architecture/initialization/optimizer/loss/batch64/30epochs, and documents
inherent featureinventory/examplecount differences. Retained385human/random
andoldLLMfits remain immutable restricted-datadiagnostics. Added prominent
notices to READMEandISC_TRAINING.md thatv1commands are not the corrected design.

This turn: audit/documentation only. No code/config changes, training, new
labels, behavioral evaluation, checkpoint overwrites, archive moves or cluster
submission. Review the plan before implementing any new Stage1training path.

Audit verification passed:18source fingerprints and185previous cohort source,
checkpoint and activation hashes unchanged. Checked84unique unresolved original
rows,27current unverified identities and11fixed-inventory workload rows.
Saved `stage1_scope_audit_20261122_v1/verification.json`; this is an audit
consistency check, not a training-readiness gate. No full pytest rerun was needed
for documentation/static audit changes, and no new implementation tests are
claimed to pass.

## 2026-11-22: Implemented Separate Stage 1 V2/V3 Collection

User authorized implementation of the collection plan and explicitly selected
both original V3 and V3.1 A/B/C. Added `leuven_expansion/stage1_collection.py`,
`run_stage1_collection.sh`, frozen collection settings/templates under
`configs/stage1_collection*`, and `STAGE1_COLLECTION.md`. No new training path,
ISC/ISC-CI fits, label-generation calls, behavioral evaluation or cluster jobs
were run locally. Full V4 completed ensembles remain deferred.

Tracked templates derive from pinned original ISC: all 350 original object IDs,
indices, category and size metadata; all 2541 feature IDs and original numeric
task assignments. Independent comparison to actual original CSV/.ex confirmed
every row/assignment. 266 existing verified matches plus 58 unambiguous original
fruit/vegetable names have source identity evidence. 26 ambiguous names remain
explicitly unreviewed; user must review display names/evidence before production.
All original feature descriptions remain blank rather than invented. V2 requires
a verified full ID-to-text mapping; the old 1995 features are never substituted.
V3 can proceed without that dictionary once its identity manifest is reviewed.

The model-independent prepare/preflight stages produce a new default namespace:
`artifacts/isc_stage1_collection_20261122_v1/`. Actual local preflight: smoke ready;
generation blocked on26identityreviews; V2 blocked on26reviews and2541feature
descriptions. Preparation preserves existing reviewed input edits and makes no
model calls. Small tracked templates avoid reliance on ignored old cluster data.

Collection reuses original V3/V3.1 prompt loaders, job/paired-seed construction,
response parser, V2 judges and resolver. Isolated smoke uses three original
stimuli, six synthetic applicability cells and two synthetic task descriptions;
it cannot populate production. Production counts:42000participant responses;
889350V2cells, with2668050first-pass calls plus any adjudication/retries. No
Stage2rater/object filters, newcascade, positiveverification or semanticmerge.
Raw generation memberships retain all six prompt/version identities. Exact
phrase normalization only builds a candidate catalog for classification; final
semantic consolidation and scientific readiness remain separate.

New33classcollectionreconstruction restoresAssociatedobject ascollectionID32,
without claiming it isoriginalnumericID32. The original32classfile remains
unchanged. Candidateclassification retains uncertainty/out-of-inventory flags;
training_authorized=false remains explicit even after successful collection.
V2 keeps existingoriginalfeaturetasks and doesnot needQwentaskreclassification.

This implementation deliberately starts fresh full-domain data, not automatic
legacyresponse reuse:oldruns lack verified matching weightrevision provenance.
The earlier84-row workload was conditional on approved reuse, not the cost of
this protocol. This distinction and the full request counts are prominent in
the workflow. No hidden source-only-to-completion conversion was introduced.

Cluster launcher preserves working Conda/vLLM setup,4x80GB GPUs,8CPUs,32GB hostRAM,
TP4and24hwalltime. Preflight and invalid-index checks occur before serving Qwen.
Actual local weights are fingerprinted using the existing helper. Array count
is derived fromSlurm; partial retries must explicitly preserve SHARD_COUNT.
One SQLite database and advisory lock per shard, no shared GPFS WAL. Requests
are transactionally durable; failures stay pending; completed units are skipped.
Bounded submission prevents materializing all889350requestfutures. Every raw
response/failed/truncated attempt is journaled. Per-shard status/progress and
CPU status queries support inspection. A resubmitted complete shard still starts
its server but makes no new requests; docs recommend retrying only incomplete
indices. CPU finalizers verify protocols, database hashes and global coverage.
Checksummed export/verification includes partial-status disclosure and rejects
symlink/path traversal. No automatic training/dependency submission occurs.

TDD RED: new module initially missing; later status test failed on missing
collection_status. GREEN/REFACTOR:17newtests pass in8.09s. Coverage includes
350/2541scope, canonical metadata, no invented descriptions, original tasks,
identity collisions, protocol mutation, deterministic sharding, failed retries,
zero-repeat completed requests, exact original prompts/seeds, truncated response
rejection/raw preservation, isolated smoke, export roundtrip, missing/corrupt
shards, and full350-object fake-client generation across two shards followed by
candidate classification/finalization. The fake full-domain test uses a one-
response fixture only, not altered production settings. It caught a hardcoded
response-count call site; fixed to honor the frozen config before final tests.
No live Qwen/vLLM/GPU smoke has been run here.

Regression: root suite224passed,1pre-existingfailure in
`test_v4_atomic_resources_and_frozen_shards`:testexpectsarray0-31%4,whilethe
unchanged HEAD `run_leuven_v4_atomic.sh` usesarray0-31. Neither file was edited.
Separate ISC validation suite324passedin47.38s. Root tests initially stalled
reading old Box-hosted pytest .pyc files; interrupted those collection attempts
and used a temporary PYTHONPYCACHEPREFIX, after which the suite completed in
21.24s. No tests were represented as passed from interrupted attempts.
Black checks, bash syntax and git diff whitespace checks pass. All185previous
scientific source/checkpoint/activation hashes and eight prior report-output
hashes remain unchanged. No commit/push performed.

Reproduction from project root, using the existing cluster environment:

```bash
python -m leuven_expansion.stage1_collection --stage prepare
sbatch --export=ALL,COLLECTION_STAGE=smoke run_stage1_collection.sh
python -m leuven_expansion.stage1_collection --stage preflight --task generate
python -m leuven_expansion.stage1_collection --stage preflight --task judge
```

After input review and passing smoke, generation:
`sbatch --array=0-3%1 --export=ALL,COLLECTION_STAGE=generate run_stage1_collection.sh`.
V2 submission, candidate classification, shard retries, CPUfinalization and
download/archive verification commands are in `STAGE1_COLLECTION.md`.

## 2026-11-23: Ported Luna API Collection and Executed Paid Smoke

User requested porting API infrastructure from Desktop/abstract-task-feature-space
to this repository to collect the same V2/V3 feature tasks without a GPU queue.
Asked for a new project spending limit; user explicitly authorized **$25 total**,
including smoke and retries. No old project's $50/$100/$200 authorizations were
reused. Full Stage1 object/feature gates and V4 deferral remain unchanged.

Added `leuven_expansion/luna_collection.py`, `hosted_support/`, hosted config,
tests and `LUNA_COLLECTION.md`. Ported generic payload/response handling, literal
credential loading, provider token counts and the transactional Journal from the
source project, with source commit/file hashes in PORT_PROVENANCE.json. No source
project files were changed, no .env/key copied, no runtime import from its path.
Only the named credential was loaded in explicit live child processes, with no
shell evaluation, key logging or key persistence. Raw HTTP response bodies retain
scientific evidence; error bodies that might echo a credential are not logged.

Official model/pricing pages checked2026-11-23:gpt-6-luna,Responses,structured
outputs,lowreasoning;standardinput/output$.10/$.50permillion. Conservatively
account allinputat$.125maxbasiccachewriterate,ignorecachediscounts;reasoning
alreadyincludedinoutput. Dollarfigures are conservative accounted upper cost,
not provider-invoice reconciliation. Service tier default, no tools/store/region.
Actual requested/returned alias and provider IDs retained; no immutable weight
snapshot claimed. Temperature/seed are not sent. Old Qwen seeds are bookkeeping,
not a claim of paired RNG parity. Output envelope700forgeneration/judging,
2048forclassification is documented as a hosted condition change.

The new namespace is`artifacts/isc_stage1_luna_collection_20261123_v1/`; all
hosted versions in this checkout share`artifacts/isc_stage1_luna_budget/` and
the immutable25cap. Budget reservations are transactional before paid dispatch.
Transport has no hidden SDK retry/cache. Exact logical-call replay is free;
independent repetitions and identical adjudicator slots remain distinct calls.
Unknown outcomes/usage retain reservations and globally halt rather than retry.
Known invalid JSON/schema can retry once with a separate recorded attempt.
Saved receipt/settlement crashes can be reconciled locally without network calls.
Smoke/production IDs are explicitly separate. Stage1collection source unchanged.

Reused original prompts/validators/V2 resolver and preserved all350objects and
2541originalfeaturetasks. Production blocked on26identityreviews;V2additionally
needsall2541verifieddescriptions and fullbudget authorization. Its configured
first-pass maximum-output envelope alone is$933.8175,so fullV2cannotbe promised
under25; this is not an estimate of actual expenditure. Fullgeneration's output
envelope is14.70beforeinput/retries/classification; cap may stop incomplete runs.
Raw source-only zero means unmentioned, not an adjudicatednegative. Finalizers
requirefullcoverage, preserve singletonfeatures and emit six350-row raw count/
source-only matrices; semantic consolidation/review remains separate. No training
is authorized by collection/finalization or the reconstructed33tasktaxonomy.

TDD RED:missingmodule; later tests identified missing fullV2budget blocking,
smoke/production scope collision and unhandled postreceipt settlement crash.
Fixed before live execution. GREEN:15newtests passed in5.06s; combined old/new
collection32passed in7.45s. Tests cover budget/reservations, distinct paid sample
slots,unknown/no-usage/model mismatch holds, bounded invalid retries, literal
secrets handling, smoke isolation/replay, receipt recovery, and full350-object
rare-feature retention using42000synthetic finalized units, not paid generation.

Actual live operations, explicitly under25authorization:
- Read-only Models GET confirmed exactgpt-6-luna availability.
- Isolated smoke completed18responses(3objects x6promptconditions),6V2cells,
  and2tasklabels, across40paidcalls including a3-adjudicatorpanel.
- Conservatively accounted$0.004283;remaining$24.995717;0unknownreservations.
- A second invocation skipped all25units,kept40calls,andcostdidnotincrease.
- Tasklabels:wings->Outsidepart6; cookedinpot->Associatedobject32. Examples:
  bee/buzzes-wings-honey-sting,monkey/tail-climbing,apple/crunchy-sweet-fruit.
  This is transport/schema confirmation,not human annotation/behavioral validity.

Evidence:SMOKE_RESULTS.md,smoke_preview.csv,smoke_result.json,identity.json,
rawreceipts,per-stageSQLite and sharedbudgetledger. No production API run,
model training,behavioral experiment,cluster submission,commit or push occurred.

Regression:239root tests passed;1unchanged pre-existing V4launcher assertion
expectsarray%4whileHEADhasnocap. SeparateISCvalidation324passed in30.20s.
Black/gitdiffchecks pass.185previousscientific/source/checkpoint hashes and
8priorreportoutputs unchanged; all6ported source infrastructure files retain
their original hashes in the other repository. No credentials are in new files.

Reproduction (explicit live flag/key loading; offline stages do not call APIs):

```bash
python -m leuven_expansion.luna_collection --stage prepare
python -m leuven_expansion.luna_collection --stage plan --task generate
python -m leuven_expansion.luna_collection --stage smoke --live \
  --env-file /path/to/abstract-task-feature-space/.env
python -m leuven_expansion.luna_collection --stage status
```

Do not delete/copy-reset the shared budget ledger to resume on another host.
See LUNA_COLLECTION.md for finalizers, recovery/export and all limitations.

## 2026-11-23: Fully Automated Luna Collection and Total-$50 Amendment

New user authorization supersedes the v1 scientific review gates and raises the
project **total** cap from25to50, including every prior charge. No paid production,
new feature labels, model training or human behavioral experiments were executed
in this implementation turn. Existing Qwen conditions and previous results stay
unchanged; full V4 ensembles remain outside this collection.

First completed the source/identity audit in AUTOMATED_OBJECT_SCOPE_AUDIT.md.
The26reviewflags belong to the350-to-293crosswalk, not missing original objects.
V3/V3.1freegeneration requires no such mapping. New canonical records copy only
originalID/index/name/category/size for all350rows; no identity_reviewed field or
manual manifest is consulted. A metadata-only automated resolver retains original
IDs/names plus inferred meaning/confidence/evidence/alternatives/uncertainty.
Category/interpretation clarifications are separately recorded for ambiguous
trials. Literal names are never silently replaced, including weapon-category bowl.
Known-invalid resolver output falls back to uncertain source metadata. No human
feature values, applicability memberships or behavioral outcomes enter resolution.

Implemented leuven_expansion/luna_automated.py and luna_automated_training.py,
new automated prompts/config, and luna_dictionary_audit.py. Reuses original six
generation prompts,20responses/object, original validators/materializer, R2JSON
classification contract, source-grounded33-class collection taxonomy and existing
transactional/API infrastructure. Luna settings remain unchanged from hostedv1;
temperature/seedunsupported, storedseeds bookkeepingonly; no pairedQwenRNG or
immutableweights claim. Optional disambiguation context changes are disclosed.

One production command resolves350objects, generates42000responses, classifies
all unique exact-phrase candidates, automatically adjudicates uncertain/out-of-
inventory labels, runsQC and publishes six validated source-only matrices. No
cutoff, embeddingmerge or manualconsolidation is applied. Initial/adjudicated
labels, disagreements, both explanations, provisional/out-of-inventory status
and failed-adjudication provenance survive. They remain automated, never human-
validated. A failed adjudication retains the provisional initial label rather
than inventing a new one or requiring review.

QC independently checks saved raw responses against every binary/count matrix
cell, all350IDs/order, all2100object/conditiongroups x20unique responses, feature
IDs/catalog, classification records, stageprotocols, completedDBhashes and exported
filehashes. Missing responses do not become zeros. An unmentionedfeature in a
complete source-only matrix is not an adjudicatednegative. Uncertainty is reported,
not a manual gate. Structural incompleteness still prevents training. Semantic
contradictions are not verified or silently repaired by this lexical QC.

Explicit train command checks the complete handoff and directly calls hash-pinned
original ISCModel.train:350inputs,33semantic+3auxiliarytasks,355auxiliaryoutputs,
biasedsigmoid64/16/128,Adam.05,meanBCEWithLogits,batch64,30epochs,seeds0..3.
Uses the previously approved full-feature target adapter on positive object-task
pairs, not the original terminal-ID parsing bug; this distinction is explicit.
All1050original auxiliary patterns were compared directly against original
data.load_leuven and match, including insects->other. Originaltrainer/source
is unchanged; checkpoints/hubs are only created by an explicit later command.

Budget amendment20261123_user_total50 executed locally in-place, exclusive
transaction, append-only authorizationevent. Existing40jobs,rawresponses and
$0.004283 conservative settledspend preserved;zeroreserved;remaining49.995717.
Orderedbefore/afterjobhash identical:
30cb9249b9f547fb06548435e1f7aeb2324a0ac4d74d037bc4910b702f4d8c02.
Exactlyoneamendmentevent. Pre-amendmentSQLitebackupSHA:
54dc8b6b21c30630c4215e2383ee7ec631e1bc43a7a633a721fe35a1679fe1cf.
Old25policy/smokedata not overwritten. Archived v1source before sharedcode edits:
artifacts/isc_stage1_luna_collection_20261123_v1/source_snapshot_before_automation.tar.gz
SHA4df7eec56aeb41f55453c118453a70480f68ad05d78d713e3d3b601d28ef1f6f.

Forecastcostadditional6.5673125USD(expected),834.0192USD(strictworst);expected
cumulative6.5715955includingprior. Componentbreakdowns in cost_forecast.json and
LUNA_AUTOMATED.md. Expected assumes30000unique features,20%adjudication,2%retry
allowance, using only18generationobservations and1two-featureclassificationbatch.
Resolvercostassumed. Notaguarantee. Worst420000uniquefeatures,alladjudicated,
max16000input/maxoutput/twoattempts. Worstisnotfunded;preflightreports that
without reducing scientificsettings. Transactionalreserves stillhard-stop at50.
Inputaccounted.125/M,output.50/M, cacheignored, reasoningnotdoublecounted.

Resumption reuses completedlogicalunits and already-paidinvalidreceipts; atmost
twoknown-responseattempts. Unknownprovideroutcomes retainliabilityandhaltwithout
resending. SharedHALT is now a preflight blocker. Financial/provider evidence may
be needed after unknowncharges: not a scientificannotationgate, and not safely
bypassable merely to promise unattended progress. Oneledgerhost only.

V2offlineaudit inspected seven releasefiles, CSVheaders,6021numericEXrows and
36numericpicklearrays. Recovered2541numericIDs/tasks butzeroexplicitdescriptions.
Newscanner records explicitID/textCSVcandidates/conflicts if supplied; noordinal
join to1995downstreamdescriptions or guessedfeaturedictionary. FullV2disabled;
zeroV2judgmentsdispatched. MissingV2dictionarydoesnotblockV3/V3.1.

TDD RED evidence: missingamendment/automation/training/dictionarymodules; full
synthetic42000-response test initially accepted a wrong self-hashed matrix;
adjudicatedlabel initiallyretainedinitialexplanation; preflightinitiallyignored
sharedHALTfile. GREEN fixes independentraw-to-matrixvalidation, selectedexplanation
withbothprovenancefields, and financialhaltchecks. Budgettests protectpriorpaid
andunknownrecords, backup/idempotency and authoritativecapafterreopen. Automated
bounded-retry/resume test confirms completedunitsmake no additional worker calls.

Verification so far:51focusedtests passed in84.15s,324ISCtests passed in32.67s;
the subsequently added original-auxiliary parity test is included in a separate
four-training-test pass(5.50s). Fullrootregression258passed,1pre-existing V4launcher
failure(88.62s): expectsarray0-31%4whereHEADhas0-31. Unrelatedscriptleftunchanged.
Finalfocusedre-run and formatting evidence appended below after completion.
All185previous scientific/source/checkpoint hashes and8historicalreporthashes
unchanged; all6portedsource files in AbstractTaskFeatureSpace unchanged. Ledger
still40jobs,exactoriginaljobhash; no new paidcall. No credentials copied/logged.

Reproduction/offline checks (the actual revisedpreflight passes,ready=true,
no human-review blocker,full350objects/42000responses,cap50andpriorcharges):

```bash
python -m leuven_expansion.luna_automated --stage prepare
python -m leuven_expansion.luna_automated --stage amend-budget
python -m leuven_expansion.luna_automated --stage preflight
python -m leuven_expansion.luna_automated --stage audit-v2
```

Production command, provided but **not executed**:

```bash
python -m leuven_expansion.luna_automated --stage run --live \
  --env-file /path/to/abstract-task-feature-space/.env
python -m leuven_expansion.luna_automated --stage train
```

Collection/resume needs no review. Training stays explicit and refuses incomplete
data; it makes no APIcalls. SeeLUNA_AUTOMATED.md for scope,limitations,budgetproof
andallcommands. Newnamespace:artifacts/isc_stage1_luna_automated_20261123_v2.

Final GREEN: **53 focused tests passed in88.77s**, including the new shared-HALT
preflight test and all1050original-auxiliary pattern comparisons. Blackcheck:
9new/changedPythonfiles unchanged;gitdiff--check clean. Revisedpreflight also
passes using the default `python` interpreter directly, with no paidcalls.
Source/ledgerpreservation rechecked:185scientificfiles,8priorreportoutputs and
6portedupstreamfiles unchanged;40ledgerjobs and1authorizedamendment.

Exact focused offline test command used (PYTHONPATH supplies this checkout's
existing scientific dependency environment; no dependency installation or API):

```bash
env PYTHONPYCACHEPREFIX=/private/tmp/iscci-luna-auto-pycache \
  PYTHONPATH=ISC-CI_LLM_validation:ISC-CI_LLM_validation/.venv/lib/python3.11/site-packages:/private/tmp/iscci-paper-deps:/private/tmp/iscci-original-rsa-deps \
  MPLCONFIGDIR=/private/tmp/iscci-primary-mpl \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest -q tests/test_luna_automated.py \
    tests/test_luna_automated_training.py tests/test_luna_dictionary_audit.py \
    tests/test_luna_budget_amendment.py tests/test_luna_collection.py \
    tests/test_stage1_collection.py
```

The same environment with `python -m pytest -q ISC-CI_LLM_validation/tests`
produced324passes. Fullroot`python -m pytest -q tests` produced258passes plus
the alreadydocumented unrelated V4arrayassertion before the final two added
safety/parity tests; both additions pass in the final focused53-test run.

## 2026-11-23: Missing jsonschema in the Launch Environment

User reported `ModuleNotFoundError: No module named 'jsonschema'`. The validator
is imported by generate_features at module startup, before any API calls. The
reported startup failure therefore incurs no paid calls. The launch interpreter
may differ from the environment used for the prior offline checks.

Documented same-interpreter installation/verification in LUNA_AUTOMATED.md:
`python -m pip install jsonschema`, then print `sys.executable` and
`jsonschema.__file__`, then rerun preflight and the unchanged production command.
No scientific code, frozen protocol, results, budget or ledger changed. Avoided
adding a startup-code fix that would unnecessarily invalidate resumable protocols.

## 2026-11-23: Complete Root Virtual Environment and Requirements

User requested installation rather than repairing missing dependencies one at a
time. Audited the root `.venv`: Python 3.14, jsonschema and its dependencies only;
`import pandas` failed (RED). The separate historical validation environment uses
Python 3.11 and the existing ISC stack is pinned for that environment.

Preserved the old root environment at `.venv-python314-backup-20261123/` (ignored
by Git) and created a fresh root `.venv` with Python 3.11.8. Did not modify
`ISC-CI_LLM_validation/.venv` or change any scientific/source/protocol files.
Added `requirements.txt` -> `requirements-luna.txt`, which reuses all original
`ISC-CI_LLM_validation/requirements-isc.txt` pins and adds jsonschema==4.26.0.
The complete classifier import graph reaches torch through shared validation
helpers, so a pandas/jsonschema-only environment is insufficient.

Installed packages into the root environment using its own Python/pip; downloads
required network access but made no model API calls. Scientific versions remain
torch2.8.0,numpy2.2.6,pandas2.3.2,scipy1.16.1,scikit-learn1.7.1,numba0.62.1,
llvmlite0.45.1,plotly5.24.1,pytest8.4.1. JSONschema4.26.0 matches the old root
environment's validator version. Updated the runbook with full environment setup.

GREEN, from root `.venv` with PYTHONPATH/PYTHONHOME explicitly removed:
- All nine primary runtime packages import successfully from the new environment.
- `.venv/bin/python -m pip check`: no broken requirements.
- Luna preflight: ready=true, no blockers, cap50,40priorcalls,settled0.004283,
  remaining49.995717; no new paidcall and no model training.
- Focused collection/classification/budget/training-adapter suite: **53passed in
  83.92s**. No third-party packages were borrowed through PYTHONPATH or `/tmp`.
- `git diff --check`: clean.

Reproduction:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m leuven_expansion.luna_automated --stage preflight
env -u PYTHONPATH -u PYTHONHOME \
  PYTHONPYCACHEPREFIX=/private/tmp/iscci-luna-venv-pycache \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q tests/test_luna_automated.py \
    tests/test_luna_automated_training.py tests/test_luna_dictionary_audit.py \
    tests/test_luna_budget_amendment.py tests/test_luna_collection.py \
    tests/test_stage1_collection.py
```

Activate with `source .venv/bin/activate`, or use `.venv/bin/python` explicitly
for collection. Existing collection code/configs/settings/hashes remain unchanged,
so this dependency-only repair does not invalidate saved collection protocols.

## 2026-11-23: Runtime-Only Luna Throughput and Safe Resume

User authorized a throughput upgrade after read-only inspection of their running
production job. The agent did not stop/restart that job or issue paid model calls.
At the timing snapshot,4067/42000generationresponses were stored. Recent250paid
receipts covered150providercreationseconds(1.66responses/s),meanserverprocessing
1.865s,allfinish_reasonstop,noerrorsinthatsample. Those250requests represented
only14distinct token-count payloads. Fourworkers limit concurrent latency hiding;
the existing per-call HostedClient construction also discarded its count cache.
Estimated remaininggeneration6.35h atobservedrate vs2.63h at4/s; this excludes
classification/QC and is a target, not a measured speedup or completion promise.

Implemented **new** leuven_expansion/luna_throughput.py without changing any
frozen module, config, prompt, model/training code or saved scientific artifact.
This process-local adapter forwards16workers to the original stage runner and
shares provider token counts keyed by exactpayload+settings. Concurrent misses
are coalesced; returned counts are defensivecopies; failures are not retained;
completed entries are evicted at8192target. Generation/classification responses
are NEVER cached. Independent samples retain distinct originalscope/unit/slot
IDs, requestpayloads and modelcalls. Original4requests/sadmissionpacing, budgets,
retries, usagechecks, actualpaidreceiptaccounting, and scientificsettings stay intact.
The on-disk config deliberately still hasworkers4; actual override16 is recorded
separately in append-only runtime_sessions started/finished records with wrapper
SHA, originalprotocolhashes, rate/worker settings, cachecounts and exitstatus.
No silent scientific-protocol migration or new output/ledger is required.

Newlauncher verifies every saved stage protocol exactly, checks active stage
locks, and locks its own runtime controller. It forwards to originalmain rather
than duplicating generation/classification/financial logic. Original shared
objects are restored on context exit within this process. Existing unknown/sent
provider liabilities or financialholds are not cleared or automaticallyretried.
Budgetstays50total, not50additional. Source/condition changes still require a
new scientific version; scheduling-only runtime metadata do not alter unit IDs.

Read-only actual-run protocol verification succeeded for:
- generate:ddbb7087ffbc87b400d2b43789799d7277865508f76cef7d43eb7129c6b11575
- resolve:81fb21fe20f84afea0b3d3bf79cb853267b00b79adaf55ddbb5301a94b377f93

Stop audit: the current original ThreadPoolExecutor context calls shutdown with
wait=True. A **single Ctrl+C followed by waiting for shell exit** drains submitted
workers. Their paidreceiptssettle even if interruptedmain does not write every
unit row. Resume skips completeunits and replays paidcomplete orphanreceipts
without HTTP or extra charge. Do not forcekill/repeatedlyinterrupt/start a second
process during shutdown. If a real timeout/crash leaves an unknownoutcome, the
existing financialhold remains mandatory rather than risking duplicate charges.

The newlauncher catchesSIGINT/SIGTERM cooperatively, sets a stop flag, stops
admitting units, joins submitted work and returns130. Stopping admission raises
a dedicated BaseException rather than returning a truncated generator that could
be mistaken for a complete stage. Receipts can still be ahead of unit rows;
the original at-most-once replay logic handles that tail on resume. A stopped
partial stream never becomes an ostensibly complete training matrix.

TDD RED: new throughput tests failed import before the module existed. GREEN:
initial10tests passed in2.00s. Added active-stage-lock, CLI-stop/audit and cache-
eviction coverage. Finalcombined **66passed in81.71s**, comprising13newtests plus
53existingLuna/collection/trainingadapter tests. Includes20independent generation
dispatches sharing1providercount; paidnative-to-fast receiptparity; graceful
drain followed by10totalunits/10totalpaidcalls (no duplicatecharges); unchanged
protocol/config; distinct model/payload cachekeys; unknownholds; capenforcement;
signal restoration and append-only runtimeprovenance. All transports are fakes.
No paid speed benchmark, threshold change, retraining or label generation by
the agent. User's already-running process continued independently.

Runbook LUNA_AUTOMATED.md updated. Helpworks; Blackformatted newmodule/tests;
gitdiff--check clean. Never rerun preflight/resume concurrently with the livejob:
the newlauncher intentionally rejects an active stage lock.

Offline reproduction:

```bash
env -u PYTHONPATH PYTHONPYCACHEPREFIX=/private/tmp/iscci-luna-throughput-pycache \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q tests/test_luna_throughput.py \
    tests/test_luna_automated.py tests/test_luna_automated_training.py \
    tests/test_luna_dictionary_audit.py tests/test_luna_budget_amendment.py \
    tests/test_luna_collection.py tests/test_stage1_collection.py
```
After stopping the current process **once and waiting for its full exit**:

```bash
.venv/bin/python -m leuven_expansion.luna_throughput --stage preflight --workers 16
.venv/bin/python -m leuven_expansion.luna_throughput --stage run --workers 16 --live \
  --env-file /path/to/abstract-task-feature-space/.env
```

Use the same outputdirectory/ledger/credentials as the existing job. No setup,
budgetreset, artifactdeletion, scientificapproval, or newoutputversion is needed.

Final preservation verification: all185protectedscientific/source/checkpoint
hashes and8historicalreporthashes unchanged. Both live resolve/generate protocol
hashes still match. Blackcheck leaves both newPythonfiles unchanged; diffcheck
clean. No financial ledger edits or paid calls were performed by the agent.

## 2026-11-23: Diagnosed One Timeout and Authorized Conservative Replacement

User reported RunHalted after generateprogress15200. Read-only inspection found
exactly one unknown call, not quota exhaustion or a parsing failure:
requestd11418d92e727711489678f01e83226524ddb57fbb3cf739f7afdb72384d7190,
automated:generate:ISC0123:v3.1:A:10:attempt0 (bat), TimeoutError with no returned
responseID/body/usage. Inputbound574/outputbound700; originalmaximumpossible
charge0.00042175. The generic "no requests sent" message describes later work
blocked by the halt, not loss of the preceding paid responses.

ActualunitDBcontained15227done rows. Ledgercontained15242completedgeneration
receipts, including15valid successful responses not yet inserted as unit rows
during shutdown. These15replay locally at no charge. Stopped ledger15633jobs:
15632complete,1unknown;settled1.48082175,reserved0.00042175,remaining48.5187565,
cap50. Originalscript/drain did not lose paidresponseevidence. The fast run's
cache recorded10528hits/556misses, consistent with removing redundant counts.

Asked explicitly whether to retain the whole possible charge and allow one labeled
replacement, disclosing that both calls could be charged if the first completed
remotely. User answered **"Keep the reservation and allow a labeled replacement
(recommended)"**. This authorizes the specific timeout, not release of its charge,
an increase in budget, a silent original-ID retry, or unlimited further attempts.

Implemented leuven_expansion/luna_timeout_recovery.py and updated only the
operational luna_throughput.py adapter (runtimeversion2). Frozen scientific
modules/configs/prompts and savedunit/receipt data remain unchanged. Recovery
validates idlelocks, exactsourceprotocols, originalsavedreceipt/outputscope,
unknownTimeoutError with no usage, originalattempt0, and no other unresolved or
fatal calls. Creates a ledgerbackup, then an exclusivetransaction changes only
the originaljob's state to **abandoned_reserved**, with coststillNULL and full
bound retained. Appends timeout_recoveries authorization/event with hashes.
All otherjobrows, targetrequest/response/bound/cost, capandpriorcharges preserved.
Archives only the matching HALT after validation. Failedtransactions roll back.

The updated runtime routes the authorized unit into **attempt1**, its last
existing retry slot, using the identical completeAPIpayload. It never sends the
originalIDagain. Both bounded worker-loop attempts map to thatsamepaidreplacement
receipt, so a knowninvalid replacement cannot generate an attempt2. A replacement
timeout leaves its own liability held and stops again; no thirdattempt is allowed.
Replacementunitmetadata includes timeout_replacement_of_request_id,
replacement_request_id, original_charge_status, original_reserved_usd. Original
and replacement IDs are joined by the persisted authorization event. Neither
unknown content nor missingresponses are invented or converted into zero targets.

TDD RED: missingrecoverymodule; initially missing payload-parity enforcement;
initially missing route-record-to-originalpayload consistency guard. GREEN:
**77targetedtests passed in91.44s**, after76passed in96.91s before the final
consistencytest. Includes originalchargepreservation/cap, backup/idempotency,
onepaidreplacementthenfreereplay, scientificpayloadparity, unrelatedholdrefusal,
third-attemptprevention, transactionrollback, and preservedbudgetblocking. All
transports are fake; no paidreplacement or productionrestart was run by the agent.
Blackcheck3files unchanged; gitdiff--check clean.

Applied the **local, non-provider** recovery after tests passed:

```bash
.venv/bin/python -m leuven_expansion.luna_timeout_recovery \
  --request-id d11418d92e727711489678f01e83226524ddb57fbb3cf739f7afdb72384d7190 \
  --authorize-replacement
.venv/bin/python -m leuven_expansion.luna_throughput --stage preflight --workers 16
```

Actualpreflightnowpasses:readytrue,noblockers;cap50,njobs15633,settled1.48082175,
reserved0.00042175,remaining48.5187565;states15632complete+1abandoned_reserved.
Only matchingHALTarchived, not deletedwithout evidence. Newrequestnotdispatched.
Originalunknownproviderbilling remains **unknown**, not magically reconciled.

Recovery event/backup/HALTarchive live under
artifacts/isc_stage1_luna_budget/timeout_recoveries/d11418d92e727711489678f01e83226524ddb57fbb3cf739f7afdb72384d7190/.
LedgerbackupSHA:bada79ce5d2e7f6dbf8f2b8af2a7c793ffbe8c852ced1defe92f41a34a4c1e8b.
All-jobrowsbeforeSHA:d7cd8988db403ebdd40eb91b737c7825ef88ca19ea87dbb2b98979e2407bc306.
AfterSHA:6b7605a0368f862f4eb96b59efcc219983b6430aa51982f66e204c5c37f59dec.
Otherjobrows unchangedSHA:c064046506480586826ab24a193d0dbae446d7b2afeb95f8c0a0592e469b5a1f.
ReplacementlocalrequestID:3be9bfa10428f122101bc515090a81191abb87c1e11db88cc5dc194e0eee4628.

Resume the same throughputproductioncommand/output/ledger. It skips15227saved
unitrows, replays15valid paidtailreceipts, and collects the authorized replacement
plus remaining work. Do not use the legacy runner to dispatch this exception or
manually clear future HALT/unknown records. Runbook updated with full policy and
reproduction; no newscientificexperiment, featurejudgment or modeltraining here.

Offline regression command:

```bash
env -u PYTHONPATH PYTHONPYCACHEPREFIX=/private/tmp/iscci-luna-recovery-pycache \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q tests/test_luna_timeout_recovery.py \
    tests/test_luna_throughput.py tests/test_luna_automated.py \
    tests/test_luna_automated_training.py tests/test_luna_dictionary_audit.py \
    tests/test_luna_budget_amendment.py tests/test_luna_collection.py \
    tests/test_stage1_collection.py
```

## 2026-11-23: Automatic Bounded Timeout Recovery Across All Collection Stages

User reported another RunHalted after completed4900/skipped0. This counter was
**classify_initial batches**, not regeneratedobjectresponses. All42000generation
units were complete, with350resolvedobjects and finalizedsixsource-onlymatrices.
ActualclassificationDBhad4923donebatches;15additionalpaidcompletedbatches were
savedoutsideunitrows duringdrain and were validatedoffline for freereplay.

Rootcause: TimeoutError on initialclassificationbatch
automated:classify_initial:d93dca5f08292587bef06c6680afc4e5d3f3d38608eaa242ad0f1c18197c648c:attempt0.
Localrequest9a827094b75854c39ff1cf349f38f3c060d3f9f1b1c9ac64335bab2aa7bd18dc;
no returnedresponseID/body/usage; fullpossiblecharge0.00147775reserved. Not quota
exhaustion or a change to the data. Stoppedledger47331jobs,settled8.422746625,
reserved0.0018995 (including the priorgenerationhold),remaining41.575353875,cap50.

Asked whether to extend reserve-and-replace to allstages, explicitly disclosing
possiblepaymentforbothcalls and unchanged50cap. User answered **"Apply bounded
recovery automatically across stages (recommended)"**. This is operational
authorization, not scientificannotation or permission to change features/settings.

Added leuven_expansion/luna_automatic_recovery.py and immutable scope-specific
policy. Updated throughputadapter to runtimeversion3. The originalmanualrecovery
module and allfrozen scientificmodules/configs remain unchanged. Policy covers
resolve/generate/classify_initial/adjudicate, only unknown first-attemptTimeoutError
with noresponse/usage and matching savedreceipt. Retains every original bound with
costNULL, authorizes atmostone identical-payloadreplacement in existingattempt1,
neverattempt2, keepscap50. Non-timeoutfatalcalls, sent/overrun states, source/scope
mismatches and second-attempttimeouts stillblock. Limit32pipelineattempts per
invocation prevents endless controllercycling without changing per-unit settings.

Simultaneouseligibleunknowns are quarantined in **one exclusive transaction with
one sharedbackup**; allotherjobrows/request/response/costfields checkedunchanged.
Anyvalidationfailure rollsbackall targetstates and leavesHALTintact. Recovery
records reuse the persistedrouting schema, carrying stage/policy/sourcehashes and
original/replacementIDs. A postcommit/prearchive interruption can finish locally
only against the exactposttransactionjobhash and policy. No providercalls for
policyinstallation/accountingrepair; no uncertaincharge released.

The throughputlauncher reads the approved policy beforepaidrun, recovers eligible
pendingtimeouts, clears only its in-processroutecache, and calls the unchanged
pipeline/checkpointloader again. On a latereligiblehalt it drains submittedcalls
and repeats automatically, with savedunitrows and paidtailreceipts reused. Old
innerRunHalteddiagnostics can print before automatic_timeout_recoveries records;
the outercontroller now resumes only under this explicitpolicy. Known scientific
errors without an eligible timeout do not trigger another paidpipelineattempt.

TDD RED:10newtests initiallyfailedmissingpolicyAPIs; an addedtamperedapprovaltest
initiallyfailedbecause missingrecord was not rejected. GREEN: **91targetedtests
passed in86.77s**, includingall77priorcases plus14newcases. Coversallfourstages,
sharedbatchbackup, batchrollback, interruptedarchivecompletion, scopedimmutable
policy, requiredapproval, sent/non-timeoutrefusal, in-processautomaticrestart,
routecacherefresh, and replacementtimeoutrefusingathirdattempt. Alltransportsfake.
Blackcheck3files unchanged; gitdiff--check clean. No paidproductionrestart,
classificationreplacement, newlabels or modeltraining executed by the agent.

Aftertests, executedthelocal authorizedpolicyinstallation/currentrecovery:

```bash
.venv/bin/python -m leuven_expansion.luna_automatic_recovery \
  --enable-automatic --recover-pending
.venv/bin/python -m leuven_expansion.luna_throughput --stage preflight --workers 16
```

Actualpreflightpasses:readytrue,noblockers;47331jobsunchanged,47329complete+
2abandoned_reserved;settled8.422746625,reserved0.0018995,remaining41.575353875,cap50.
Onlythecurrentclassificationrowstatechanged; everyothercolumn/row preserved.
Replacementrequestnotdispatched. Originaltimeoutbilling remainsunknown,fullyheld.

Policy:artifacts/isc_stage1_luna_budget/timeout_recovery_policies/0231d9564032851a5aaa1af7221822baa63560de83083eb9cd01c83f1c98973a.json.
ClassificationreplacementID:e504aa5e466a5670131f91ed0db82562682eca2a52fb9e03d2b7e32ad60096c9.
SharedbackupSHA:2b503dd4c6b8bb5d509155a636bdf215061c3d7dcf96336bd6bab85ae2701c0a.
Beforejobhash:cbea3ff4e630f038b69aea5b9b016c0a13617c9b29e2dec942ad3ea4a22a718c.
Afterjobhash:8d4c0d8175e7c3314d47727a9f79c1042989ce03d361a279bd38ee199df724cb.
Otherjobhash:2838a3907c9188ca74e125b1a347708a7a8b75e696a8cfde4de0d5bf0519c92a.

Offline actualpayload reconstruction confirmed replacementclassificationprompt,
taxonomy/features/schema/model/outputlimit match the originaltimed-outAPIpayload
exactly. Validatedall15savedpaidtailbatches through the unchangedclassifierparser
using replay-onlyclients. Allthreeexistingresolve/generate/classify_initial
scientificprotocols stillmatch. No API calls were made for these checks.

Runbook LUNA_AUTOMATED.md updated. Resume **the same** throughputproductioncommand;
it skipsfinishedgeneration and resumesclassification. Futureeligibletimeouts no
longer need per-incidentapproval. Unqualifiedfailures and exhaustedbudget still
stop without inventingmissingvalues, changingthresholds or silentlyrebilling IDs.

Offline regression:

```bash
env -u PYTHONPATH PYTHONPYCACHEPREFIX=/private/tmp/iscci-luna-auto-recovery-pycache \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q tests/test_luna_auto_timeout_policy.py \
    tests/test_luna_timeout_recovery.py tests/test_luna_throughput.py \
    tests/test_luna_automated.py tests/test_luna_automated_training.py \
    tests/test_luna_dictionary_audit.py tests/test_luna_budget_amendment.py \
    tests/test_luna_collection.py tests/test_stage1_collection.py
```

## 2026-11-24: Exhausted Classification and Approved Singleton Fallback

User reported classificationprogress12899with1failedunit, followed by16timeouts
and refusal to exceedattempt1. Read-only diagnosis: all42000generationresponses
remaincomplete;12960classificationbatchesdone and1errorunit. The16unknowncalls
were15attempt0timeouts plus1attempt1timeout. The latter's attempt0 response
contained8labels but only5distinctIDs and was rejected correctly. Anotherbatch
returned8labels with4distinctIDs, then8labels with1distinctID. The raw outputs
could not be safely remapped to features by position/explanation. First-timeout
policy correctly refused to silently issue a thirdordinarybatchattempt.

Theblockedbatchkeywas
0d8e3bf7c13cb2a0f0c88b0c0318f2d73c62ee920cb467d12a3bb6920402f4a4,
withattempt1request3bcccd3286b1d5381071b4196bfc81426f7daa475e3b0226621f7957e7624c57.
Thetwice-invalidbatchkeywas
a9fd498b99b6eb1f699436d815828f9f96791b9c8af1151de6b6579d469890f4.
Beforeaction:55378ledgerjobs,55360complete,2priorabandonedreserved,16unknown;
settled15.5169595,reserved0.02553025,remaining34.45751025,cap50.

Asked explicitly to permit a bounded single-feature fallback for exhausted
classification batches, preserving text/taxonomy/model and allcharges under50,
rather than guessing how duplicatedIDs map to labels. User answered **"Allow
bounded single-feature fallback (recommended)"**. This authorizes16singletoncalls
for the two current8-featurebatches, plus the same bounded rule for future
exhausted classification batches, not unlimited retry or relabelingvalidresults.

Added luna_classification_fallback.py with immutable scopedpolicy; updated only
operational automaticrecovery/throughputmodules(runtimeversion4). Original
scientificconfig, prompts, parser, taxonomy and ISCtraining code unchanged.
Fallback verifies both ordinaryslots exist and no validbatchresponse is usable,
including matching savedreceipts/features. It invokes the original classifier
or adjudicator with one feature (and its own initiallabel foradjudication),
retaining featuretext/model/taxonomy/tokenenvelope. SingleIDschema avoids the
observed8-wayIDcopyingambiguity. Batchcontext **does change**, explicitly marked
singleton_fallback/batch_context_changed; this is not identical-batchparity or
humanannotation. Labels and uncertainty are from fresh validatedmodelresponses.

Each feature has one deterministic singleton:<stage>:<batch>:<feature>:once
namespace. Completedcalls replay for free across partialfailures/restarts.
Originalboundedwrapperretries cannot buy another singleton. A failedsingleton
stops rather than receiving another paidattempt. No priorlabels, validresponses
or failedrawreceipts are overwritten. Priorfailedunitrowevidence is snapshotted
before ordinarycheckpointlogic replaces an errorrow with successfulaggregate.
Only batch-levelprovenance is added, preserving the uniform per-labelCSVcontract.
Future newlyexhaustedbatches are handled within the currentstage without manual
restart. Knownvalid priorbatches replay instead of being reclassified.

For the exceptionalattempt1timeout, its fullcharge is retained asabandonedreserved
and an auditable singleton_timeout_holds event records the separateapproval.
It is **not** mapped to another batchcall. The15ordinaryfirsttimeouts still get
their existingone-replacementroute. Mixedgroups shareonebackup/transaction,
with allotherrows and all bound/cost/request/responsefields unchanged. No possible
charge released and no thirdordinarybatchcall authorized.

TDD RED: missingfallbackmodule; a newexhaustiontest initially showed stagefailure
instead of immediatefallback. GREEN: **98targetedtests passed in110.20s** plus
strengthened valid-prior-receipt testpassed in3.36s. Coverage: singleton1-to-1IDs,
originalclassifierreuse, uncertainty, no duplicatepaidcalls, requiredapproval,
attempt1holdexception, validpriorreplay, unknownsingletonstop, liveexhaustion
fallback and unchangedcapenforcement. Alltransportsfake. Blackcheck4files and
gitdiff--check clean.185protectedscientific/source/checkpoint hashes and8prior
reporthashes unchanged. All3originalstageprotocolhashes stillmatch.

Aftertests, enabledthepolicy and prepared thecurrentholds **locally**, no model
APIcalls, newfeaturelabels, productionrestart or ISCtraining:

```bash
.venv/bin/python -m leuven_expansion.luna_classification_fallback --enable
.venv/bin/python -m leuven_expansion.luna_automatic_recovery --recover-pending
.venv/bin/python -m leuven_expansion.luna_throughput --stage preflight --workers 16
```

Actualpreflightpasses. Ledgerstill55378jobs;55360complete+18abandonedreserved;
settled15.5169595,reserved0.02553025,remaining34.45751025,cap50. Backupcomparison
confirmed exactly16rowstatechanges, everyothercolumn unchanged. MatchingHALT
archived; replacement/singletoncalls are still pending. The knowninvalidbatch
was checkedeligible offline. No invoiceoutcome was invented or reset.

Policy:artifacts/isc_stage1_luna_budget/classification_fallback_policies/0231d9564032851a5aaa1af7221822baa63560de83083eb9cd01c83f1c98973a.json.
Runbookupdated. Resume thesame throughputcommand, sameoutput/ledger. Generation
and successfulclassification remain preserved; newlabels are collected only
when the userstarts the productioncommand. BadIDs are never silentlyrewritten
or used as trainingtargets; incomplete matrices still fail the ISChandoff.

Regression reproduction:

```bash
env -u PYTHONPATH PYTHONPYCACHEPREFIX=/private/tmp/iscci-luna-singleton-pycache \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q tests/test_luna_classification_fallback.py \
    tests/test_luna_auto_timeout_policy.py tests/test_luna_timeout_recovery.py \
    tests/test_luna_throughput.py tests/test_luna_automated.py \
    tests/test_luna_automated_training.py tests/test_luna_dictionary_audit.py \
    tests/test_luna_budget_amendment.py tests/test_luna_collection.py \
    tests/test_stage1_collection.py
```

## 2026-11-24: Read-Only Storage-Failure Diagnosis and Progress Check

User asked why collection keeps stopping and how close it is to finishing.
Latestfailure is a localcommit problem in addition to prior API/ID issues: a
complete providerreceipt exists but its ledgerwrite did not commit. Ledger has1sentrow,
18abandonedreserved,56747complete;56766jobstotal. OutstandinglocalID:
c72702f6175d3719cb24f0f0350fdf4a09324506e51f59f868b4c0660cf86497,
classify_initial:1c3695d8b38c63d762315bc640f1853cac3a2314d5046c93a119f21cd7d19108:attempt0.
Diskreceipt contains providerresponseID, actualusage, fatalfalse and accounted
cost0.0009385 vsreservedbound0.001482. Exactrequestidentitychecked. Replay-only
validation rejected the content with Unknown or duplicate feature ID, so the
receipt recovers **payment evidence**, not a usable classification answer. No
APIcall is needed to settle this already-paid receipt; validlabels still require
the remaining ordinaryattempt or approvedsingletonfallback. No ledgerrow,
spendingrecord or halt was changed here.

UnitDBalso has1errorrow carrying **disk I/O error**; that unit has no matching
paidattemptreceipt in the ledger. Both unitDB and budgetDB pass PRAGMAquick_check.
Localdiskfree856.06GB, so this is not evidence of lowlocaldiskspace. Livefiles
are inside Box CloudStorage: file-provider/sync interaction is a plausible
contributor, **not proven as the specific cause** from available logs. The saved
receipt/ledgercommit split and automatic-handler refusal are confirmed. Current
automatic recovery deliberately handlesunknownTimeoutError, not a sentcall with
knownusage; it correctly did not buy a replacement for this recoverableanswer.

Progress from actualfiles, not stale100-unitprogresslines:
- Generation42000/42000complete; resolution350/350complete.
- Catalog142222uniquefeatures; initialclassification17778batchesrequired.
- Initialclassification14148donebatches,113184validatedfeaturelabels (~79.6%).
  Remaining3630batches/29038features;1uniterror plus pending work remain.
- Adjudicationnotstarted;44678alreadyclassifiedfeatures flaggeduncertain/out-of-
  inventory => at least5585adjudicationbatches, plus flags from remainingfeatures.
- Recent250completedpaidcalls imply~1.586responses/sec. Remaininginitiallabeling
  ~38minutes atthatrate; adjudication and finalQC make overallremainingtimehours,
  not minutes. No guarantee for unmeasuredadjudicationlatency or futurefailures.
- Settled16.671927375,reserved0.02701225,remaining33.301060375,cap50unchanged.

Recommendation before anotherrestart: reconcile the saved providerreceipt locally,
then isolate activeSQLite/outputstate in persistentnon-syncedlocalstorage and
publishverifiedidle snapshots toBox. Preserveoneauthoritativespendingledger,
everylogicalrequestID, allsavedresults and frozenprotocolhashes; do not naively
fork the ledger into twowritablecopies. No relocation or codechanges performed
in this question/diagnosis turn. The prior retryfixes did not resolve the
underlying storagefragility, and this risk should have been flagged earlier.

## 2026-11-24: Repair Saved-Receipt Settlement and Isolate Active Storage

User authorized fixing the diagnosed interruption. No paid production calls,
label collection, model training, scientific config edits or historical result
overwrites were performed. The response with duplicate feature IDs remains an
invalid classifier response; recovering its charge does not create eight labels.

Operational implementation:
- Added `luna_receipt_recovery.py`: independently checks the saved response's
  exact logical request/ID, model, raw text/metadata, actual usage, token bounds,
  quoted reservation and recomputed upper cost. Only known, nonfatal `sent`
  responses settle. Backup precedes an exclusive transaction updating the job
  and appending `receipt_reconciliations`. No provider calls are possible here.
  Other unknown, sent-without-evidence, fatal or mismatched cases remain blocked.
- Throughput runtime v5 reconciles these receipts before timeout handling and
  preflight; an interrupted known settlement can resume within the same bounded
  invocation. Existing timeout and singleton authorization limits are unchanged.
- Added `luna_local_storage.py`: moved both active directories by same-volume
  rename into persistent non-synced Application Support storage. The old Box
  paths are symlinks to the same files, not independent ledger copies. The move
  holds controller/stage/SQLite locks and checks ledger integrity and unchanged
  bytes. An immutable prepared record supports interrupted-cutover recovery.
- Physical run root:
  `/Users/mg9965/Library/Application Support/ISC-CI_Luna/isc_stage1_luna_automated_20261123_v2/`.
  Its two children retain the original run and budget directory names. The Box
  migration record is `artifacts/luna_local_storage_migration.json`.
- Automatic and singleton policies retain their exact original bytes/hashes and
  original logical ledger identity, resolved via `local_storage_identity.json`.
  No frozen source module or scientific protocol was edited.
- On return from production, the wrapper snapshots the quiescent local run and
  budget to a new Box `.tar.gz` plus SHA-256 manifest. Snapshot failure warns but
  does not discard local state or resend requests. Snapshots are backups, never
  parallel live ledgers. The snapshot guard checks BOTH output and ledger
  identity, preventing a different temporary run from snapshotting shared state.

Actual repair evidence:
- Offline preflight `ready=true`, blockers `[]`, provider calls `0`.
- Reconciled only request
  `c72702f6175d3719cb24f0f0350fdf4a09324506e51f59f868b4c0660cf86497`,
  cost `$0.0009385`; its former `$0.001482` reservation is replaced by that known
  cost, not released as though the request were free.
- Before/after row-by-row comparison: exactly that job changed; all 56,766 jobs,
  other rows, requests/bounds and metadata preserved. Ledger `quick_check=ok`.
- After: cap `$50`, settled `$16.672865875`, reserved `$0.02553025`, available
  `$33.301603875`; 56,748 complete and 18 abandoned-but-still-reserved jobs.
  There are no unresolved `sent` rows. No uncertain timeout charge was released.
- Frozen protocol hashes unchanged: resolve
  `81fb21fe20f84afea0b3d3bf79cb853267b00b79adaf55ddbb5301a94b377f93`,
  generate `ddbb7087ffbc87b400d2b43789799d7277865508f76cef7d43eb7129c6b11575`,
  initial classification
  `c67c2a7ea1ff301d9d04597b78d66ad58150eb6850e9e7695f5c8d38314f14d7`.
- Generation DB still
  `a696b027352c1e5c75e5d214b33df5390183dee97a5216d366b976640b7ff682`.
  All 185 protected source/checkpoint files and eight prior report artifacts
  still match the existing completed-ISC verification manifests.
- Created Box backup
  `artifacts/luna_snapshots/20261124T162712_465d3535.tar.gz`, SHA-256
  `2192cae4ec0b64ea2665170cfddeffc54650eb1f5f0496e746403ce74e057ae8`.
  Independently streamed its actual generation DB and ledger payloads and matched
  both against the authoritative current file hashes (no missing target entries).
- Preflight forecast: expected remaining `$6.5673125`; worst-case envelope
  `$834.0192`, NOT fully funded. The forecast is not a completion guarantee; the
  unchanged transactional $50 cap will stop requests before overspending.

TDD evidence: initial new tests RED at import (missing recovery/storage modules).
GREEN: ten then fourteen new tests passed; original focused regression group
passed 55 tests; full Luna suite initially passed 112 in 111.20 seconds.
Added same-invocation recovery coverage. A separate snapshot-boundary test then
failed RED because an unrelated output could trigger a shared-ledger backup;
restricted the guard to the registered physical run. A temporary extra backup
created during that test was removed; authoritative data were never modified by
it. Final full-suite result recorded below after the final run.

Reproduction (offline; root Python 3.11 venv):

```bash
env -u PYTHONPATH PYTHONPYCACHEPREFIX=/private/tmp/iscci-storage-pycache \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q tests/test_luna_storage_recovery.py \
    tests/test_luna_classification_fallback.py tests/test_luna_auto_timeout_policy.py \
    tests/test_luna_timeout_recovery.py tests/test_luna_throughput.py \
    tests/test_luna_automated.py tests/test_luna_automated_training.py \
    tests/test_luna_dictionary_audit.py tests/test_luna_budget_amendment.py \
    tests/test_luna_collection.py tests/test_stage1_collection.py
.venv/bin/python -m leuven_expansion.luna_throughput --stage preflight --workers 16
.venv/bin/python -m leuven_expansion.luna_local_storage --stage snapshot
```

Resume uses the investigator's existing `luna_throughput --stage run --workers 16
--live --env-file <existing .env>` command. Do not initialize a new output or
ledger, delete the symlinks, or run a second extracted backup concurrently.
Generation remains 42,000/42,000; initial classification and adjudication still
need production work. Storage isolation addresses the confirmed local write
failure path; Box interference remains plausible rather than proven. Provider
identity/accounting problems and exhausted authorized retries still halt safely.

Final GREEN: **114 passed in 112.38 seconds** using the full command above.
Refactoring consolidated logical ledger identity and exact local-run snapshot
selection without touching frozen scientific modules. Repeated the real offline
preflight after the final code changes: `ready=true`, no blockers, no second
reconciliation event, unchanged 56,766 jobs and identical budget totals. Zero paid
API calls were initiated in this repair turn. Collection remains stopped until
the investigator resumes the existing production command.

## 2026-11-24: Separately Approved Bounded HTTP 520 Recovery

After the Wi-Fi interruption, the next launch correctly recovered all 16
first-attempt timeouts. It then made more progress and encountered a DIFFERENT
unknown outcome: HTTPError status 520. The original timeout-only approval did
not authorize this case, so repeated launches correctly refused recovery. This
was not evidence that completed features had been discarded or a new SQLite
storage failure. No assumption is made that HTTP 520 proves a free rejection
or identifies which remote system failed.

Blocked request:
`87b8423ee8e4a5761a280a637a1e32a41b5b2a0dc5adce22a3e1191ca0dd2326`,
`automated:classify_initial:663891c96c210e45e5709fcf8cca8418e48f7e046edf701249451c57ffe0253f:attempt0`.
Saved receipt: fatal HTTPError/520, unknown cost, no raw model response, text,
metadata or usage. Original maximum possible charge `$0.001480375`.
Before recovery: 59,539 jobs, 59,504 complete, 34 abandoned_reserved, one unknown.
Initial classification: 16,606 done batches, one error; 17,778 total required.
Adjudication had not started. The 42,000 generation responses remain preserved.

Explicit user approval, recorded through the question/reply tool:
**"Allow bounded HTTP 520 recovery (recommended)"**. The question specified that
the full original possible charge stays reserved, a replacement can also be
charged, and the shared $50 total cap remains. This is NOT authorization for all
HTTP/transport errors, unlimited attempts or new semantic review.

Implementation is restricted to operational modules:
- `luna_automatic_recovery.py`: separate immutable, scope/ledger-bound HTTP 520
  policy. Original timeout policy bytes are unchanged. Strict first-attempt,
  slot-zero, approved model/stage/request checks; no known response/text/usage or
  cost, no quota/rejection flags, and exact saved receipt matching. HTTP 520's
  dispatch-uncertainty HALT is accepted only with qualifying gateway evidence.
- Reuses the existing idle checks, exclusive transaction, full ledger backup,
  unrelated-row hash checks, authorization sidecars and interrupted-archive
  recovery. The original job becomes abandoned_reserved with cost NULL and its
  full bound intact; the exact original payload routes only to attempt1.
- Gateway records explicitly carry `recovery_kind=unknown_http520`, status 520
  and separate approval/hash. Existing timeout table/list/metadata names remain
  for backward compatibility. The gateway policy is verified on route replay
  and interrupted-HALT cleanup. No attempt2 batch call is introduced, and a
  second-attempt HTTP 520 is NOT newly eligible for singleton recovery.
- `luna_throughput.py`: runtime v6 records the gateway policy hash and tags
  replacement metadata with the origin error class/status. No frozen prompt,
  taxonomy, generation, model, training or scientific configuration changed.

TDD: ten new tests failed RED before implementation (`enable_http520_policy`
missing); the focused combined suite passed 60 tests after implementation.
A separate policy-removal/replay test then failed RED (missing approval was not
rechecked on route lookup); factored a shared authorization validator into the
runtime replay and archive-cleanup paths. Final GREEN: **125 passed in 118.16s**.
Coverage includes a bounded mocked replacement, replay without a third paid
call, immutable/scoped approval, other status refusal, known response/usage,
second attempt, sent state, request mismatch, quota and unrelated HALT refusal.
No test sent a real provider request.

Actual offline setup performed:

```bash
.venv/bin/python -m leuven_expansion.luna_automatic_recovery \
  --enable-http520 --recover-pending
.venv/bin/python -m leuven_expansion.luna_throughput --stage preflight --workers 16
```

Recovered exactly the request above, with **zero provider calls**. Policy file:
`artifacts/isc_stage1_luna_budget/http520_recovery_policies/0231d9564032851a5aaa1af7221822baa63560de83083eb9cd01c83f1c98973a.json`.
The old HALT is archived rather than deleted without evidence. Offline preflight
returned `ready=true`, blockers `[]`. After preparation: 59,539 jobs, 59,504
complete, 35 abandoned_reserved. Cap `$50`, settled `$18.9805855`, reserved
`$0.050640375`, available `$30.968774125`: accounting totals and job count are
unchanged by this recovery. The possible original HTTP 520 charge remains held.
The replacement has not been dispatched. Expected forecast `$6.5673125`; worst
case `$834.0192` is NOT fully funded; transactional spending protection remains.
Frozen stage protocols, completed generation hash, 185 protected ISC source/
checkpoint artifacts and eight previous reports remain unchanged.

Regression reproduction:

```bash
env -u PYTHONPATH PYTHONPYCACHEPREFIX=/private/tmp/iscci-http520-pycache \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q tests/test_luna_http520_recovery.py \
    tests/test_luna_storage_recovery.py tests/test_luna_classification_fallback.py \
    tests/test_luna_auto_timeout_policy.py tests/test_luna_timeout_recovery.py \
    tests/test_luna_throughput.py tests/test_luna_automated.py \
    tests/test_luna_automated_training.py tests/test_luna_dictionary_audit.py \
    tests/test_luna_budget_amendment.py tests/test_luna_collection.py \
    tests/test_stage1_collection.py
```

Resume the same investigator command (not automatically launched by the agent):

```bash
.venv/bin/python -m leuven_expansion.luna_throughput \
  --stage run --workers 16 --live \
  --env-file /Users/mg9965/Desktop/abstract-task-feature-space/.env
```

## 2026-11-24: Last Initial Batch and Serialized Ledger Runtime

Inspected the attached production log at
`/Users/mg9965/.codex/attachments/5fd2f24b-f347-41ce-8144-f25f9a0bd519/Pasted text.txt`.
The run finished its scan with **17,777 done / 17,778 required** initial
classification batches and one `error: disk I/O error`. Exactly **142,214**
preliminary labels are stored in successful unit results; eight are missing.
Adjudication has not begun. Both ledger and stage databases pass `quick_check`.

The incomplete batch is
`9d73af5d8c5e7db75a97487fd52d6ff08f1ff8be1b2f5c5d3491ce01ee75a1a8`.
Its attempt0 request is
`7d464b78d5a0f1b1d95b3104745fc5165201fa775421dc6a509a6670825b02ea`:
state `reserved`, cost NULL, bound `$0.001474875`, no response or disk receipt.
It did not reach the durable sent state. No reservation was released or new
request ID created. Resume reuses this existing reservation under the original
at-most-once dispatch check, rather than buying a replacement for an unknown call.

The earlier saved-receipt recovery worked twice during this run (requests
`3010bacb51aa842e7ef264a1f80cd3c010534afbd5d0b59e7b8f564f34f1e5a7` and
`7ff144b772d0dec36a9f18849c081c6f6d8b0dde48ab58a7e1230c8abf7a8bba`).
It settled known responses offline and resumed, without resending them. The
remaining ordinary unit error ended the classification scan before publication.

Interpretation of the alarming final QC output, checked against frozen code:
- `present:0` refers to missing `finalized/classify/task_labels.csv`, not the
  142,214 saved preliminary labels. No final labels are published while initial
  classification is incomplete and adjudication has not run.
- All twelve matrix errors have only `:feature inventory`. The check includes
  `fields <= present`, where present is the empty final-label set. There are no
  reported matrix value or object-order errors, and the generated catalog still
  exactly matches saved responses. These warnings do not demonstrate feature loss.
- `generation.complete` includes the shared finalized-stage provenance errors,
  including the absent classification manifest. Its false value is coupled to
  that missing later artifact despite 42,000 valid, zero invalid/missing responses.
  The existing training gate correctly remains false. No frozen QC field or
  scientific stage signature was edited to make this pass artificially.

Crucially, SQLite's actual `PRAGMA database_list` paths already point into local
Application Support for both databases. The earlier relocation did NOT eliminate
the repeated I/O errors. The precise OS/SQLite cause remains unproven; simply
blaming the symlink or Box would exceed the evidence.

Operational hardening implemented as `luna_sqlite_runtime.py`, runtime v7:
- A process-local serialized, persistent connection per canonical local ledger;
  WAL journaling, FULL synchronous durability, the existing exclusive cap and
  dispatch transactions, and no writer lock over network calls. Refuses to put
  an active WAL ledger directly in CloudStorage. Scientific stage DBs untouched.
- Up to three local attempts for IOERR/BUSY/LOCKED. After a reserve/finish error,
  read-back must exactly match request/bound or response/cost before accepting a
  possibly committed operation. Otherwise only the same local transaction can
  retry. No API call or new logical request is issued by this layer.
- A mark_sent failure can retry only if durable state remains `reserved`. A sent
  or unestablished dispatch state blocks instead of risking a second dispatch.
  Persistent failures keep holds; corrupt/read-only errors are not retried.
- Session completion records include the operation, SQLite error code/extended
  name, message and physical path for future root-cause diagnosis.
- Added portable standalone backups (DELETE mode, explicit close) to operational
  timeout/HTTP520 and receipt recovery. Integration tests initially caught that
  copying WAL headers into an unclosed backup made the read-only backup open
  fail; normalization fixes this without changing any job rows. Box snapshots
  checkpoint WAL first and refuse a busy checkpoint, preserving local state.

TDD evidence: new tests first RED at missing module. Eight initial transaction
tests GREEN. Integrated recovery tests then exposed the standalone WAL-backup
problem (3 failed / 77 passed); corrected that, then 80 focused tests passed.
Final full regression: **135 passed in 126.50s**. Two additional before/after
reserve-commit tests separately passed (2 in 2.11s), for 137 distinct verified
cases. Tests cover concurrent 100-job accounting, failed commits before/after
durability, exactly one paid mocked transport across settlement recovery/replay,
uncertain dispatch refusal, bounded failures, error-code retention, read-only/
corrupt refusal, and standalone/archived WAL backup restoration. No paid API
requests were made by the tests or this investigation.

Actual revised offline preflight: `ready=true`, blockers `[]`, zero API calls.
Ledger is now WAL and passes integrity checking. Before/after budget counts:
60,751 jobs; 60,715 complete, 35 abandoned_reserved, one reserved. Total cap $50,
settled `$20.024748`, retained reservations `$0.05211525`, available `$29.92313675`.
No job or spending hold was added, removed, or reset by preflight. The last eight
initial labels remain uncollected; production/adjudication were NOT restarted.
Frozen protocols and generation database hash remain unchanged; the 185
protected ISC source/checkpoint files and eight historical reports still match.

Reproduce all current regression cases:

```bash
env -u PYTHONPATH PYTHONPYCACHEPREFIX=/private/tmp/iscci-sqlite-pycache \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q tests/test_luna_sqlite_runtime.py \
    tests/test_luna_http520_recovery.py tests/test_luna_storage_recovery.py \
    tests/test_luna_classification_fallback.py tests/test_luna_auto_timeout_policy.py \
    tests/test_luna_timeout_recovery.py tests/test_luna_throughput.py \
    tests/test_luna_automated.py tests/test_luna_automated_training.py \
    tests/test_luna_dictionary_audit.py tests/test_luna_budget_amendment.py \
    tests/test_luna_collection.py tests/test_stage1_collection.py
.venv/bin/python -m leuven_expansion.luna_throughput --stage preflight --workers 16
```

The usual explicit production resume command is unchanged. This is durability
hardening and improved diagnostic evidence, not proof that the unidentified I/O
cause has been eliminated. The $50 transaction cap and previous bounds on model
calls still apply, and no model training starts until complete validated targets.

## 2026-11-24: Authorized Full-Domain ISC Training Launch

Collection completed: all 42,000 generation responses, all 142,222 initial
classifications and all 7,033 adjudication batches (56,261 flagged features).
Final QC is training_ready, with zero missing/invalid labels, matrix errors,
provenance errors or failed adjudications. Six source-only matrices are published.
Uncertainty and out-of-inventory provenance remain; no human review was invented.

User explicitly requested the next stage and then approved **"Include the matched
full-human baseline (recommended)"**. Scope is ISC Stage 1 ONLY, not ISC-CI.
Applicable sources: PRD-isc-creation.md (original ISC mechanism, full BCE and
TDD), STAGE1_DATASET_CORRECTION_PLAN.md (350 objects, original auxiliaries,
literal-versus-corrected reference separation), and LUNA_AUTOMATED.md (current
approved full-domain collection/training protocol). Later 350-object/33+3-task
directives supersede the old PRD's reduced-293/semantic-only proposal. No existing
literal original-human reference or previous reduced dataset is overwritten.

The ready handoff originally trained only the six Luna conditions. Added the
approved matched comparator, `human_stage1_350_original_tasks_fulltargets`, using
the existing `original_dataset(corrected=True)` helper: 350 objects, 2,541
semantic + 355 auxiliary outputs, 36 original numeric task IDs, 7,057 original
ordered patterns, 37,683 semantic positives, 1,050 auxiliary positives and zero
empty targets. All auxiliary targets and ordering match the Luna adapter. Human
uses original task annotations, not a Luna reclassification. The existing ten
literal-release fits remain separate for original-release replication.

New cohort: four seeds (0..3) for that baseline and each of six Luna conditions,
**28 models total**. Uses the hash-pinned original class, constructor and actual
ISCModel.train with unchanged sigmoid64/16/128 architecture, biases, Adam .05,
full-output BCEWithLogits, NumPy-shuffled batches64 and 30 epochs. All models
start independently; no pretrained human weights are injected into Luna fits.
Only the data and explicitly documented complete-target correction differ from
literal release targets. Positive pair/feature counts are disclosed, not balanced
by tuning learning rate, epochs or human behavioral criteria.

Training controller changes (`luna_automated_training.py`): matched-human branch,
native learning-curve export, start/completion logging and per-seed elapsed time.
The original logged BCE uses reversed arguments and is explicitly named that way;
final_bce remains the actual BCEWithLogits. Native positive recall includes all
semantic/auxiliary outputs. No native train/optimizer/metric body was rewritten.
Checkpoints, 350x64 hubs, curves, protocols and complete.json file hashes remain
in per-condition/per-seed folders. Fixed 30 completion is not called convergence.

TDD RED: two tests failed for missing matched-human dataset and condition-plan
helpers; separate learning-curve test failed at the missing export helper. GREEN:
seven training tests passed in 5.66s. Wider regression (including direct original
trainer update parity and original input adapters) **30 passed in 74.91s**:

```bash
env -u PYTHONPATH PYTHONPYCACHEPREFIX=/private/tmp/iscci-luna-training-pycache \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q tests/test_luna_automated_training.py \
    tests/test_luna_automated.py \
    ISC-CI_LLM_validation/tests/test_original_isc_replication.py \
    ISC-CI_LLM_validation/tests/test_isc_primary_training.py
```

Offline preflight revalidated every binary/count matrix cell and all frozen
handoff hashes before launch. The six condition feature/pattern counts:

| Condition | Semantic features | Positive object-task patterns | Updates/seed |
|---|---:|---:|---:|
| v3_A | 36,183 | 5,716 | 2,700 |
| v3_B | 34,376 | 6,007 | 2,820 |
| v3_C | 30,656 | 5,422 | 2,550 |
| v3_1_A | 35,177 | 5,933 | 2,790 |
| v3_1_B | 15,145 | 5,536 | 2,610 |
| v3_1_C | 31,168 | 5,858 | 2,760 |

Mac has 36 GiB RAM / 12 logical CPUs. Largest dense target is ~0.785 GiB; fits
run sequentially with Torch/BLAS one thread, preserving the frozen procedure
and avoiding concurrent dense-target memory pressure. Preflight confirmed all
185 protected old source/checkpoint files and eight historical reports unchanged.
Audits saved under `training_preflight/20261124_v1.json` (six Luna conditions)
and `training_preflight/20261124_matched_human_v1.json` (new human comparator).

Launched at **2026-11-24 16:07:12 America/New_York** (21:07:12 UTC), PID 16242,
as a detached, durable local CPU process so training does not depend on this chat
or an API connection. Authoritative run directory remains:
`~/Library/Application Support/ISC-CI_Luna/isc_stage1_luna_automated_20261123_v2/isc_stage1_luna_automated_20261123_v2/`.
Existing Box `artifacts/isc_stage1_luna_automated_20261123_v2` alias remains usable.

Launch record, log and immutable source/dependency snapshot:
`training_launches/20261124T210712/launch.json`, `training.log`,
`source_snapshot.tar.gz`, `source_snapshot.manifest.json` under that run directory.
Matrix manifest SHA-256:
`9949af24b5f18fb39389ec396eade5d3d39e59ae07f7bc2e11c59d09a5c50684`.
Training adapter SHA-256 at launch:
`0e16c5f89b5112e7f8b73511d0ac00aeb042ee06ea4c6824fe1e626d0aa7394e`.
No frozen collection config was edited to grant authorization; explicit user
request and train command authorize this stage. No API credentials are loaded,
no paid API calls are made, and no new feature judgments are generated.

Reproduction/resume command (do not start a second copy while training lock held):

```bash
env -u PYTHONPATH PYTHONPYCACHEPREFIX=/private/tmp/iscci-luna-training-pycache \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u -m leuven_expansion.luna_automated --stage train
```

The existing completed-seed checks verify hashes before skipping; an interrupted
fit with no export can restart deterministically, but a partial model/hub export
is retained and blocks overwrite. Do not claim all training is complete until
28 complete.json records and training/summary.json have been verified. External
human behavioral evaluation and all ISC-CI fits remain later, separate work.

Initial execution verification: all four corrected full-human fits completed,
with ordinary full-output final BCE `[6.80650337e-05, 8.89923031e-05,
7.11302418e-05, 7.59739196e-05]` for seeds 0..3. Per-fit elapsed times were
14.79, 12.96, 12.42 and 12.04 seconds. Independently checked every saved file
hash, all checkpoint tensors finite, all 31 native metric-history entries, and
recomputed each 350x64 sigmoid hub directly from that checkpoint's own object
weights/bias. Hubs match exactly; no coordinates were aligned between networks.
These are training-integrity checks, not published-behavior replication claims.
The first Luna fit (v3_A seed0, 36,538 outputs) then started normally. Process
inspection at 3m27 elapsed showed PID16242 active, ~86% CPU and ~4.5GiB RSS.
The remaining Luna fits continue sequentially in the durable background job.

## 2026-11-24: Recheck V2 Feature Dictionary Sources

User challenged the assertion that the mapping could not be found in the original
repository or dataset. Rechecked live original ISC HEAD through GitHub API; it
matches pinned commit4ecc76d. Inspected the complete relevant data inventory,
CSV headers and notebook source, the authors' actual 2008 XLS archive, and two
published/related ISC implementations. No production code, training inputs,
feature/task assignments, running models or old artifacts were modified.

Important clarification: raw bilingual feature descriptions DO exist. The old
offline dictionary audit was an explicit-column scan of the ISC repository,
not a reconstruction from all original worksheets. It supports "no mapping
recovered by that audit", not "the mapping is unavailable or impossible".
Thirteen source-category Type-I books contain3178rows,2465trimmed-English and
2485trimmed-Dutch strings. These do not directly supply2541namednumericcolumns.
No arbitrary ordering, text inference, semantic merging or IDs were invented.

Recovered a separate named36-task dictionary from the public ISC ablation repo
andrewnam/isc_ablation_cogsci, pinnedb8c34e6. Its boolean36x350x2896tensor matches
the literal original ISC data EXACTLY in all36,489,600cells, and differs from
the approved corrected targets by6007cells, as expected. Both public source
files are Git-blob andSHA-256 verified. This gives strong provenance for task-ID
interpretation but is NOT a2541feature-descriptiondictionary. Frozen Luna
taxonomy/training remain unchanged. An initial failed attempt to stack the old
pickle's differently-sized arrays was corrected by constructing the tensor from
explicit numeric feature tasks; no data were altered by that read-only error.

Confirmed why column matching cannot uniquely resolve every name:340original
featureIDs belong to129identical350-object/task-profilegroups (max14IDs/group).
Saved their groups and raw bilingual rows as non-authoritative evidence, not V2
production inputs. Exact original ID/text mapping remains unresolved; need the
source label vector, annotated matrix, or exporter/preprocessing evidence.

Detailed evidence and source links:
`docs/iscci_semantic_retraining/STAGE1_FEATURE_DICTIONARY_RECHECK.md`.
Separate audit directory:
`ISC-CI_LLM_validation/artifacts/stage1_dictionary_recheck_20261124_v1/`.
Only temporary parsing dependencies were installed outside either existing venv.
No paid API calls, budget-ledger changes or V2 collection occurred.

## 2026-11-24: Implement and Run the Requested Python Feature Matcher

Investigator requested testing automated identification rather than stopping at
the absence of an explicit label file. Added the exact profile-lookup function
`match_applicability_columns` in `luna_dictionary_audit.py` and a source-workbook
driver `ISC-CI_LLM_validation/audit_stage1_dictionary_matching.py`. No production
inputs or currently running ISC protocol were changed. The lookup aligns named
objects, preserves NaN as unknown, returns all candidates, detects reverse/forward
ambiguity, and never accepts all-zero evidence as identification. Historical ID
verification remains false even for a unique reconstruction candidate.

TDD RED:8new cases failed at missing function; GREEN10passed. Added all-zero and
source-parser tests. Fractional participant count test failed RED (1failed4passed)
and the parser was corrected to retain unsupported counts as unknown, not silently
binarize them. GREEN16matcher/workbooktests passed3.54s. Broader regression:
30passed86.07s, including all11dictionarytests, existing automatic collection and
seven original-trainer/full-human tests. No test called a model API.

Actual source run:13TypeIworkbooks,2519exact bilingual-pair candidate keys,
320unambiguous literal object matches. Missing or duplicate raw names for the
other30canonical objects are explicitly listed, not automatically guessed.
Default paper majority rule:85uniquepartial-profile candidates,812ambiguous,
1644unmatched. A separate forensic any-endorsement hypothesis gives1305unique
partial candidates,953ambiguous,283unmatched. Minimum2and4endorsements yield
175and67uniquepartial candidates. These are data-lineage hypotheses only, NOT
threshold changes to the human baseline, LLM judgments or current training.
They do not uniquely establish how the released .ex matrix was constructed.

Outputs are preserved separately under validation artifacts:
`stage1_dictionary_matching_20261124_v1/` and
`stage1_dictionary_matching_20261124_anyvote_v1/`, each with complete candidate
CSV and summary JSON. Exact source file hashes, per-candidate original task ID,
raw bilingual descriptions/source rows and object coverage are saved. No complete
2541-entry historical dictionary is claimed. These results are stronger evidence
than the earlier narrow explicit-column audit and should have been tested before
treating the absent label file as an unqualified blocker.

Reproduction commands and interpretation are appended to
`STAGE1_FEATURE_DICTIONARY_RECHECK.md`. New matcher code is not in the frozen
collection/training input hash set and is not called by the running trainer.
No existing data, task labels, model checkpoints or scientific thresholds were
overwritten, and no paid calls or ledger edits occurred.

Final consistency check: the corrected parser reproduces every saved candidate
ID list, status and coverage count in both real-data audit directories exactly.
No audit outputs were overwritten after the fractional-count guard was added.

While this read-only lookup work ran, the previously authorized ISC job completed
all28fits and published training/summary.json. Independently verified every saved
checkpoint/representation/curve file hash, all parameter tensors finite, each
350x64hub exactly equal to the sigmoid of its own saved object weights/bias,
finite finalBCE and all31native history entries. All28passed. No comparison
figures, behavioral evaluation, V2 collection or ISC-CI fits were launched.

### 2026-11-24: Full-Domain Luna Stage 1 Comparison Figures

User requested comparison figures using the existing code infrastructure. Scope:
completed 350-object ISC Stage 1 cohort only, with four corrected original-human
seeds and six Luna conditions x four seeds. Released ten-seed original ISC and
preserved ten-seed literal human retrains are separate reference groups. No old
293-object results may be relabeled as full-domain outcomes; no ISC-CI fitting,
API collection, V2 collection or V4 work is authorized by this reporting step.

Added a thin reporting adapter reusing checkpoint hub extraction/rank agreement
from `summarize_isc_training`, original triplet scoring from the independent
audit, existing frozen four-variant stimulus mappings, `encoder_report`'s
crossed item/seed bootstrap and `report_results.save_figure` for PNG/PDF/SVG.
All new outputs go into a new versioned report directory. Protected historical
sources/reports and every new cohort checkpoint/export are hash checked before
and after reporting. No hidden-unit coordinates are aligned or averaged; only
object-distance vectors are averaged across independently initialized networks.

TDD RED: new test module failed collection because the reporting module did
not exist. First GREEN pass: seven tests passed in 3.73s. The real-data coverage
guard then caught a mistaken header-inclusive count: the original triplet CSV
has 234 data rows, not 235. Added a separate RED test (missing original_trials
function); fixed the coverage helper and all labels. GREEN: eight tests passed
in 3.65s. Tests cover checkpoint/export exact parity, canonical object identities,
no hidden-coordinate averaging, leave-one-seed-out references, existing scorer
parity including ties, item/seed alignment, source hash preservation and exact
original triplet type coverage (six types x39items).

Plotting dependencies were installed only into
`/private/tmp/iscci-figure-deps-20261124`, preserving the pinned training venv.
The first network-restricted pip attempt failed without changing the venv;
authorized temporary installation succeeded. The repository now has a separate
`ISC-CI_LLM_validation/requirements-figures.txt` for ordinary reproducible installs.

Reproduction command used on this machine:

```bash
env PYTHONPATH=/private/tmp/iscci-figure-deps-20261124 \
  MPLCONFIGDIR=/private/tmp/iscci-mpl-20261124 \
  PYTHONPYCACHEPREFIX=/private/tmp/iscci-figures-pycache \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python ISC-CI_LLM_validation/plot_luna_stage1_comparisons.py
```

Initial destination: `ISC-CI_LLM_validation/reports/luna_stage1_comparison_20261124_v1`.
Reporting refuses to overwrite that directory. See `LUNA_AUTOMATED.md` for the
ordinary installation/production command. Verification and numerical results
are recorded below after rendering and visual QA.

Visual QA of v1 found legends covering two data regions. Added a failing
external-legend bounding-box test, moved both legends outside the axes and
retained v1 unchanged. Final report version/default is
`luna_stage1_comparison_20261124_v2`. This revision also exports a single combined
condition-summary CSV, explicit raw-triplet tie rates, and a numerical findings
section with mapping/convergence caveats. No model/data artifacts changed.

Final GREEN/regression: 30passed7.86s across the nine new reporting tests, the
existing cohort-summary tests and independent original-scoring tests. Four
additional targeted original-trainer/full-human/recipe/curve tests passed1.25s.
`git diff --check` clean. All12figure exports (four x PNG/PDF/SVG) were created.
Visual inspection confirmed the data regions are unobscured. Automated pixel
checks confirm all four PNGs are nonblank and both dimensions exceed1000px.

Final v2 verification:374preserved input/code hashes and26generated output
hashes match;28new training rows,48model geometry rows (28new+20reference),
55RDMvectors x61075pairs, and51480item predictions (234items x4mappingvariants
x[48models+7rawmatrices]). No duplicates, missing items or nonfinite margins.
`qa_verification.json` records the checks. Source hashes also cover the185
protected earlier sources/checkpoints and eight historical report outputs.

Actual-reference parity independently compared the generated released and
literal-human triplet traces against the saved cleanroom audit:9360rows/group,
18720total, no choice disagreements, maximum margin discrepancy
2.0122792321330962e-16 (CSV float roundoff). The old ensemble seed-1 was excluded
because it is not an independent training seed. This check is saved separately
as `reference_prediction_parity.json`; the figure manifest remains unchanged.

Selected results (descriptive, not a new replication gate): corrected-human
individual hubs vs released-reference mean RDM rho=.756,95%seedCI[.751,.761].
Luna V3.1-B has highest Luna agreement with the corrected-human reference:
rho=.334[.311,.356]; raw norm recovery rho=.361. Luna V3.1-C has highest Luna
human-triplet accuracy62.5%-62.6% across mapping variants, versus corrected
human64.3%-64.4% and released65.2%-65.3%. The stronger geometry condition is
not the best triplet predictor in this descriptive comparison. These accuracy
ranges are mapping sensitivity, not CIs; exact item/seed intervals are saved.

Substantial caveats remain explicit: raw Luna source-only feature matrices have
many exact triplet ties; labels are automated, taxonomy correspondence is not
historically verified, and several Luna models have limited positive recall at
the shared30-epoch endpoint despite low per-output BCE. Neither matched
convergence nor exact paper behavioral replication is established. Heatmap
correlations of mean RDMs and mean individual-seed correlations are different
estimators and must not be interchanged. No scientific settings/thresholds were
changed in response, no retraining or API requests were launched, no budget
state was written, and earlier reports/checkpoints remain unchanged.

### 2026-11-24: Distinguishing Numeric Features From Task Labels for V2

Investigator asked how original ISC acquired its numeric labels and whether a
file must exist to support V2. Re-read original `data.py`, the `.ex` records,
Model Environment paper pages, previous raw-data/matching audits and live public
GitHub histories. The trainer consumes preassigned feature IDs; it does not
generate them from property descriptions. Original numeric human task
assignments exist. The missing piece for original-inventory V2 is the complete
individual-property text vector, not Qwen classifications or the ability to
train a numeric matrix.

Direct GitHub connector GET checks confirm two original commits, initial README
only then upload of preprocessed data/code, with one returned branch (`main`).
Both full commit trees checked; local checkout is shallow, so `git log` alone
would not have been sufficient. Current ISC-CI and published ablation file
inventories also checked. Tags URL rejected; no tags audit claimed. Global
search returned zero even for a known filename and is not trustworthy negative
evidence. Source trees/history saved as a new independent artifact:
`stage1_dictionary_followup_20261124_v1/source_history.json` under validation.

Superseded by the schema correction in the next entry: the following all-sheet
counts included numeric frequency cells from a sheet missing its English column.
Additional raw workbook extraction across all participant+sum sheets found
226row-label differences relative to the sum sheets. Sum-only trimmed counts:
2465English/2487Dutch/2519bilingual; all-sheets unions2511/2487/2737. These are
source-version/translation discrepancies, not new scientific features or an
identified export rule. Prior2485Dutch count was participant-sheet based.

Documented the exact distinction and source-data request in
`STAGE1_FEATURE_DICTIONARY_RECHECK.md`: ask for the2541output-column descriptions
and task types or script+input that generated`leuven_rum_nozeroes.ex`.
Local IDs could be assigned if the correct inventory/types were known; the
arbitrary integers themselves are not scientifically required. Nevertheless,
do not relabel raw-row ordering/partial matches as verified historical IDs.
No code changes, paid calls, judgments, feature/task reassignment, training or
ledger writes. Existing comparison figures/scientific artifacts untouched.

### 2026-11-24: Expanded Public Repository, OSF, and Publisher Source Search

Investigator requested a deeper search through repositories and references for
the original2541feature text inventory. Followed author/lab repositories,
replications, feature-verification work and contributors, the original preprint's
public OSF relationships/files, public author project listings, Leuven resources,
and an independent preprocessing repository's publisher-supplement link.

Saved25recursive repository inventories with commit SHAs and relevant files,
public OSF API responses/pagination, search excerpts, pinned source links,
download hashes and actual candidate data in a new independent directory:
`ISC-CI_LLM_validation/artifacts/stage1_public_source_search_20261124_v1/`.
Complete source trail and conclusions:
`docs/iscci_semantic_retraining/STAGE1_PUBLIC_SOURCE_SEARCH.md`.

Original preprint `jq7ta_v1` has `data:null` for its attached-node relationship
and one manuscript PDF in its file listing. Checked Rogers's public review
supplements and ECoG project workflow; neither is a discovered ISC feature
export. Author/lab/source inventories are evidence of the inspected material,
not proof of absence from every public/private or historical source.

Retrieved the original publisher `DeDeyne-BRM-2008b.zip`. All58XLSworkbooks
match the already held archive byte-for-byte by filename. An initial43count
matched full paths and missed15identical pairwise-similarity files in renamed
directories. All15Type-I sum-sheet CSV label sequences also match after empty
trailing rows are excluded. Independent preprocessing creates local IDs, which
must not be confused with original ISC numeric identities.

Downloaded another candidate `leuven_full.csv` from Suresh's older repository:
295objects x2059feature columns,54duplicate English headers,269literal normalized
object overlaps. Existing exact-profile matching at the stated majority rule
found41unique partial candidates,376ambiguous IDs,2124unmatched. Other cutoffs
were forensic-only, with no threshold adoption. One count12remains unknown under
the four-rater interpretation. No source candidate was promoted to a verified
historical dictionary. Princeton teaching data is exactly293x385downstreamdata.

Important correction to our previous audit: musical-instrument participant4has
no English-description column. Its218numeric generation frequencies were cast
to strings and counted as feature descriptions in the all-sheet follow-up.
Correct text-only union counts are2465English/2487Dutch/2519bilingual, identical
to sum-sheet counts. Eight true Dutch spelling/capitalization differences remain,
not226new text variants. Updated `STAGE1_FEATURE_DICTIONARY_RECHECK.md` and
marked the older scratchpad passage superseded. Existing scientific matcher
reads valid sum-sheet labels and its results are unaffected; no training inputs
ever used the erroneous exploratory counts.

Final offline evidence is `download_checks_v3/audit.json`. The initial v1 audit
stopped at the overly narrow43-workbook assertion; v2 retains an intermediate
CSV comparison before ignoring empty rows and marking the unsupported count
unknown. No earlier audit output was overwritten. Final checks:14source hashes
preserved,58workbook comparisons,15CSV label checks,10164candidate records all
explicitly `historical_id_verified=false`.

Verification: existing dictionary/matcher regression tests16passed1.79s;
`git diff --check` clean. No scientific code/config changes, model calls,
labels, training, checkpoint changes or budget-ledger writes. The offline driver
is an audit artifact only. No authors were contacted.

Reproduction (fresh destination required; existing output is never overwritten):

```bash
.venv/bin/python \
  ISC-CI_LLM_validation/artifacts/stage1_public_source_search_20261124_v1/audit_downloaded_sources.py \
  --dependency-dir /private/tmp/iscci_mapping_deps_20261124 \
  --output-directory /private/tmp/stage1_public_source_recheck_NEW

.venv/bin/python -m pytest -q tests/test_luna_dictionary_audit.py \
  ISC-CI_LLM_validation/tests/test_stage1_dictionary_matching.py
```

Complete original description/type mapping remains unrecovered. The decisive
source request is the ordered column-label vector or input+export script for
`leuven_rum_nozeroes.ex`, not new human annotation. A new raw-Leuven inventory
could be separately labeled, but is not silently substituted for original2541V2.

### 2026-12-01: Offline Compact V4 Inventory Experiments

Investigator authorized exploring smaller V4 vocabularies while preserving
human object geometry, before revising prompts. Added isolated offline audit
scripts and `iscci_validation/compression.py`. These do not change saved labels,
cell thresholds, existing training/configuration, checkpoints, or production
prompts. No API calls, task classification, model training, or human behavioral
experiments were run. This is the completed293-object ISC-CI dataset, not a
substitute for the corrected350-object ISC Stage1pipeline.

Final version:
`ISC-CI_LLM_validation/reports/v4_compression_20261201_v3/RESULTS.md`.
There are555main evaluations (eight methods across six budgets and five object
splits, with three subset draws for stochastic methods, plus baselines) and
90additional discovery-first budget evaluations. Each split has215training and
78test objects, stratified by the original Category1metadata. Human norms never
enter the selection functions. Membership-derived selectors see only training
rows; source discovery/recurrence and frozen global retention remain transductive.
Thus this is conditional holdout sensitivity, not end-to-end unseen-object
generalization. No downstream human behavioral outcome was read by these scripts.

TDD evidence: initial new tests failed during import of missing compression
functions (RED); nine base tests passed after implementation. Added a
held-out-membership invariance test (RED missing `selection_plan`, then an
actual `packbits` float-input failure); casting the binary representation
correctly yielded ten GREEN tests. Original-distance-rank parity is also tested.
New concise/moderate-pool test failed on missing keys (RED), then passed after
implementation. The discovery-first rule has a separate test proving completed
judgment metadata cannot affect candidate ordering. Final13new tests pass.
Full targeted regression:47passed2.07s, including earlier dictionary/matcher
and independent original-scoring tests. `git diff --check` clean.

Numerical parity gate initially caught a2.7e-6rho discrepancy from optimized
cosine arithmetic/ties. Switched to the original SciPy `pdist` calculation;
full293-object V4-human rho=.821191894287597, matching the frozen prior result.
Attemptv1is retained as an incomplete parity-gate failure. Attemptv2completed
the initial six-method numerical sweep but failed plotting because an old
temporary matplotlib directory had lost its package files. Installed plotting
dependencies only in `/private/tmp/iscci-compression-deps-20261201`; the venv
and training requirements are unchanged. Attemptv3adds two explicitly exploratory
policies after initial inspection and completes all outputs. The375original
six-method/baseline rows are numerically identical betweenv2andv3.

Held-out split means: completeV4has80699features, human-normrho=.8155,
within-categoryrho=.5055. Random2500gives.8115/.4991andfull-V4fidelity.9904.
Moderate prevalence (2%-50%of training objects) sampled2500gives.8207/.5435,
density.1515versusfull.1712. The mean global gain is only.00519and only1/15
conditional paired intervals excludes zero positively: no superiority or
formal equivalence claim. Frequency-only2500gives.8100global but.4439within;
hard equal-quota balancing performs worse. Concise/repeated sampling shortens
descriptions to~5.36words but is not proof of atomicity/correctness.

The practically decisive supplemental audit samples from133081raw discovery
candidates BEFORE looking at completion/retention. Random2500candidates leaves
1524retained features on average and gives.8115global/.5030within-category;
random5000leaves3041andgives.8163/.5055. Full reference on those splits is
.8155/.5055. Candidate2500reduces the initial cross-product98.12%(53.2-fold),
not a measured wall-clock/token-cost speedup. On350objects this would be875000
cells before judge multiplicity/retries; that larger domain is not tested.
Incomplete original candidates remain excluded/disclosed, never filled negative.

Uncertainty: paired200draw object bootstraps for each selected-subset result and
its gap from fullV4, excluding duplicated source-object self-pairs. Overlapping
split SDs are descriptive, not independent-run CIs. Full-census refits and
78-object held-out neighbor scores are explicitly separated. Human norms are
now a development benchmark for future policy selection; behavioral tasks stay
external until vocabulary/rules are locked.

Outputs include selected IDs, object splits, all intervals,24readable compact
feature dictionaries (500/1000/2500permethod), the full retained-description
catalog, two readable discovery-first2500candidate lists, and four figures
inPNG/PDF/SVG. All four figures visually inspected; automated nonblank/pixel,
manifest/hash, finite-pair coverage, row uniqueness, selection accounting,
and report-table checks are recorded in `qa_verification.json`. All645results
have full finite-pair coverage and no empty object vectors. Source/checkpoint
data were not rewritten. No production inventory was silently installed.

Reproduction commands are in the versioned RESULTS.md. Core numerical runtime:
NumPy2.2.6,pandas2.3.2,SciPy1.16.1. Temporary matplotlib3.10.7/Pillow12.0.0
dependencies were added only for figures. The generic package-metadata dump can
see temporary NumPy distributions; it is not the already-loaded core version.

Recommended next decision, not implemented automatically: validate a bounded
2500-5000candidate discovery-first policy on the350-object domain, rather than
repeat unlimited completion. Keep a random policy as the transparent control;
consider moderate-prevalence selection only after empirical applicability is
available. Future prompts should encourage standalone atomic properties and
avoid vague disjunctions, source-name references and unanchored comparisons.
Do not impose frequency-only selection or assume LLMs can infer prevalence.
Do not claim that preserved feature geometry establishes preserved ISC behavior.

### 2026-12-01: Candidate-First Sampling Against Actual Human Ratings

Investigator authorized testing candidate sampling at the applicability-judging
bottleneck on the existing dataset. Evaluated three fixed generation-only
policies before completed-label lookup: random discovery, concise/repeated
discovery, and square-root recurrence-weighted sampling. Budgets1000/2500/5000,
three draws each. The first18selections exactly reuse the previous precompletion
audit; the9newweighted selections use no human ratings or completed labels.
No production sampler/prompts/thresholds were altered or selected using behavior.

Output: `ISC-CI_LLM_validation/reports/v4_candidate_behavior_20261201_v1/RESULTS.md`.
This is raw-feature cosine prediction of original human similarity ratings,
not trained ISC/ISC-CI or a new benchmark. Reused `load_tasks`, `item_table`,
plural mapping, stable pair clusters, five-fold CV scale mapping, original
Pearson/Spearman evaluation and human-reliability implementation. Evaluated29runs
(27candidate draws plus fullV4andrawhuman references),2917items/run,9domains,
261domain results. Every original participant observation has a matched saved
prediction. No model/API calls, task labels or scientific source edits.

TDD:3newtests initially failed on missing module (RED), then passed after the
implementation (GREEN). They check exact raw cosine/unknown handling, immutable
input arrays, discovery weighting independent of added human/completed fields,
and paired bootstrap reproducibility/zero identical-prediction gaps. Final
compression+sampling+independent original-scoring regression34passed2.29s.

Full V4's2917raw item predictions match the saved original raw-level results
with maximum absolute error1.11e-16. Human ratings are never inputs to selection.
Per-domain95%paired intervals resample objects200times, not independent pairs,
and exclude duplicate source-object self comparisons. Existing GroupKFold
mapping is fit only on training pairs, with unordered reverse pairs grouped.
Objects may recur across different CVpairs; CVmapping is not refit inside the
bootstrap. Bootstrap conditions on observed human means and each candidate draw.

Descriptive unweighted nine-domain mean Pearson r: fullV4=.5236; random2500=
.5116(SD.0181); concise/repeated2500=.5254(SD.0106); softrecurrence2500=.5164
(SD.0044). At5000: .5205/.5307/.5225,respectively. Rawhuman-norm reference=.5292,
not a human-trained model or noise ceiling. Concise2500has no positive and one
negative excluding-zero conditional interval among27domain/draw contrasts;
no superiority/noninferiority/equivalence claim. All domains are shown, not just
the average. Quality-pool sampling also retains more features at equal judging
budget(1751versus1524), so content and retained dimensionality are not isolated.

This is an informative reversal of the earlier metric ranking: random2500has
slightly better normgeometry than concise2500, while concise predicts actual
human ratings better descriptively. Geometry alone is not an adequate sampler
ranking. Behavioral outcomes remain external: no winning sampler or production
configuration was adopted, and any future outcome-based selection would require
explicit development/test separation and independent confirmation.

Judging2500rather than133081candidates implies98.12%fewer initial object-feature
cells;5000implies96.24%fewer. These are not measured APIcost/runtime reductions.
The experiment is the293-object existing collection, not a350-object validation.
All84593item predictions and CVpredictions are finite. New figure exported in
PNG/PDF/SVG and visually reviewed; provenance/parity/pixel/accounting checks are
in `qa_verification.json`. Prior scientific inputs/outputs remain unchanged.

Reproduce with a fresh directory:

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  MPLCONFIGDIR=/private/tmp/iscci-compression-mpl \
  .venv/bin/python ISC-CI_LLM_validation/audit_v4_candidate_behavior.py \
  --output ISC-CI_LLM_validation/reports/v4_candidate_behavior_NEW \
  --plot-dependency-dir /private/tmp/iscci-compression-deps-20261201
```

### 2026-12-01: Matched-Vocabulary Completion and Source-Semantics Correction

Investigator authorized compact source-only/completed comparisons. Reused the
exact27candidate-first selections from the preceding audit. Tested three rules:
all matched candidates, native>3retention separately, and intersection-retained
identical vocabularies. No new candidate selection, labels, prompts, training,
APIcalls or production setting changes. Output:
`ISC-CI_LLM_validation/reports/v4_matched_completion_20261201_v1/RESULTS.md`.
Main81paired comparisons yield729domain rows and236277item rows, including
undefined predictions. All comparisons use common finite human pairs and report
full-denominator coverage. Native source/completed item parity checked against
the original saved raw-feature traces. CVmappings and paired200draw object
bootstraps reuse the existing evaluation conventions.

CRITICAL ERRATUM to our previous source-only interpretation: reading
`build_v4_matrices.py:240-243` confirms saved source-only is calibrated-positive
ANDsource-generated. It is **V2-pruned source membership**, not untouched
generation and not evidence of zero judging cost by itself. This corrects our
explanation, not the existing scientific values. Main matched experiments use
that existing condition consistently. Existing historical artifacts remain
unchanged; the correction and extra controls are in the new report.

At2500candidates, all-candidate matched pruned-source/completed domain-average
r=.2347/.5131(random),.3888/.5262(concise/repeated),.3588/.5181(softrecurrence).
Native source retention leaves~49/112/160contexts versus~1524/1751/1530completed;
source prediction coverage is~45%/83%/96%,respectively. Higher conditional
correlation must not be confused with covering every original human judgment.
The1000random case has an undefined domain in one draw; means over available
domains are not treated as comparable full-task metrics.

An added full-source-vocabulary control holds the exact2356columns fixed in
both arms, all with100%coverage: V2-pruned source r=.59333, completed r=.46130,
delta=-.13203. Three of nine unadjusted paired domain intervals exclude zero
negatively; other domains do not establish a universal negative effect.

The first control attempt failed an assertion that metadata n_source_words>3
matched the saved source-only inventory. Metadata gives2388features, not2356.
This failure prompted checking the builder and discovering pruning semantics.
The authoritative corrected control is `source_supported_control_v2/`.
It reconstructs true unjudged membership from original source_words without
inventing any verification judgment. On the same2356columns raw generation
r=.59228. Selecting all2388features with>=4distinct source objects using only
generation metadata givesr=.59359and100%prediction coverage. A zero means not
generated, not verified absent. The cutoff counts objects, not response repeats.

These results identify a vocabulary-by-completion interaction. Completion helps
small broadly sampled spaces but hurts the full source-supported space on raw
human similarity prediction. The generation-only source-support approach merits
independent prospective testing; it was not silently selected/deployed from this
external benchmark. No trained-model/350-object generalization is established.

TDD:3new matching tests failed on missing module (RED), then passed (GREEN).
They enforce identical-column/shared-retention behavior, preserve input values,
reject unknown/misaligned arrays and handle empty shared inventories. Combined
regression:37passed2.57s. `git diff --check` clean. Two figures exported as
PNG/PDF/SVG, visually inspected and checked for nonblank pixels. Manifests protect
all source inputs/outputs; selected-vocabulary equality and item uniqueness are
verified in `qa_verification.json`.

Reproduction commands are in the new RESULTS.md. Previous results and source
matrices are untouched; no budget-ledger writes. Future reports must distinguish
unjudged generation from the historically named pruned source-only condition.

### 2026-12-01: ISC V3-B Compact Training Pilot

Investigator authorized the minimal ISC-only subsampling pilot. Used the existing
full350-object Luna V3-B generation matrix and automated33-class task labels,
not the older293-object Qwen data, V3.1 or ISC-CI. Reused V3-B seed0; trained
only two new seed0models: support>=4distinct source objects (199features) and
a uniformly selected199-feature control (selection RNG20261201). Original
feature order and binary applicability values are preserved. No new labels,
judging, API calls, budget writes or production configuration changes.

Output: `ISC-CI_LLM_validation/reports/isc_v3b_compact_pilot_20261201_v1/`.
Report: `RESULTS.md`; figure: `figures/pilot_comparison.png` (also PDF/SVG).
All350object inputs,36task cues,355original auxiliary outputs and1050auxiliary
patterns retained. Used the unedited original ISC trainer/initializer/optimizer:
hub64/task16/dependent128,biases,Adam.05,30epochs,batch64,CPU. Reused the same
approved corrected full-feature target adapter as the existing baseline.

Full/support/random feature counts34376/199/199. Empty semantic-object counts
0/57/185; compact models retain auxiliary supervision for those objects.
Support loses13semantic task classes; random loses9. Feature pruning changes
the semantic-to-auxiliary loss contribution and the number of updates at fixed
epochs, even though the trainer and its settings remain unchanged.

Human-trained hub-RDM Spearman agreement: full .1286, support -.0125, random
.0157, human seed0reference .7537. Human reference averages four RDMs, excluding
own seed for the human row; never aligns or averages hidden coordinates.
Released-original hub-RDM agreement: .1347/-.0005/.0267/.7478 respectively.

All234original human triplets evaluated with each of four existing frozen
stimulus-mapping variants. Majority agreement: full62.39%,support64.53-64.96%,
random56.41-56.84%,human seed0reference66.24%. Paired2000-draw item bootstrap
support-minus-full95%intervals are[-5.98,+10.68]percentage points (variants0/1)
and[-5.56,+11.11](variants2/3). These condition on one model seed and do not
fully account for shared-object dependence. No established improvement.
Random semantic positive recall is zero at0.5; its representation/behavior
must not be interpreted as evidence of learned random semantic targets.

Interpretation: mixed diagnostic. Behavioral point estimates improve modestly,
but learned representation recovery worsens and source-support pruning removes
99.42%of features. This rule is too aggressive to deploy unchanged. No threshold
or training setting was retuned against human outcomes, no extra seeds or
ablations launched, and no claim of faithful geometry recovery is supported.

TDD RED: two new feature-selection tests failed on missing compact_pilot module.
GREEN: both passed after implementation, enforcing distinct-object support,
immutable inputs, fixed size-matched sampling and original feature ordering.
Targeted regression initially17passed1skipped (matplotlib absent in base .venv).
Rerun with existing isolated plotting dependencies:18passed in3.49s. Test files:
`ISC-CI_LLM_validation/tests/test_isc_compact_pilot.py`,
`ISC-CI_LLM_validation/tests/test_luna_stage1_figures.py`,
`tests/test_luna_automated_training.py`.
Preloaded base numpy/pandas/scipy before adding temporary plotting path, avoiding
the incompatible temporary NumPy distribution. No environment files modified.

QA:43source/checkpoint hashes preserved; reused V3-B hub exactly matches saved
baseline export. All3744condition/mapping/item predictions retained with unique
keys. Figure visually inspected and nonblank-pixel checked. Results, uncertainty,
coverage, training fits, feature selections and model-specific exports saved.

Reproduce into a NEW directory (entry point rejects overwrites):

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  MPLCONFIGDIR=/private/tmp/iscci-compression-mpl \
  .venv/bin/python ISC-CI_LLM_validation/run_isc_compact_pilot.py \
  --output ISC-CI_LLM_validation/reports/isc_v3b_compact_pilot_NEW \
  --plot-dependency-dir /private/tmp/iscci-compression-deps-20261201
```

### 2026-12-01: Coverage-Aware V3-B Heuristics

Investigator requested testing the proposed filtering rules on current data.
Used full350-object Luna V3-B only. Four rules: unrestricted uniform, <=8word
uniform, concise coverage, concise coverage with soft recurrence. Conservative
case/whitespace duplicate removal requires identical task and membership; no
columns were actually duplicates. Concise pool28379,full34376. Coverage stage
greedily targets3source features/object and1feature/task; ties are seeded.
Residual soft weights are1+log(1+distinct source objects). These are transparent
exploratory operational choices, not human-optimized or paper-mandated rules.

Output: `ISC-CI_LLM_validation/reports/v3b_heuristics_20261201_v1/RESULTS.md`.
Frozen80samples before loading human reference/outcomes:4rules x budgets
199/500/1000/2000 x5draws,seeds20261201-20261205. Predeclared four new ISC
models at1000features,draw0,modelseed0; did not select the best human-performing
sample. Reused existing full V3-B and human reference models. Same original
trainer, corrected target adapter,33automated task labels,36cues,355auxoutputs,
1050auxpatterns,Adam.05,30epochs,batch64. No ISC-CI/newlabels/APIcalls/budgetwrites.

At500features both coverage rules meet all object/task quotas in every draw;
the coverage stage takes370-377features. At199they still leave24-31empty
objects and missing tasks, transparently reported. At1000mean raw human-norm
RDM rho: uniform.0794,concise.0951,coverage.2598,soft.2603,full.2986. Uniform
scores use only finite pairs; coverage and full cover every pair. Raw triplet
scores have many ties (full174/234); native tie-to-O2 rule preserved, undefined
cosines remain missing and are never encoded as zero. Full-denominator scores
and conditional scores saved separately. Selection ranges are not CIs.

Single-seed trained human-triplet agreement: full62.39%,uniform55.13%,concise
58.12%,coverage58.12-58.55%,soft57.26-57.69%,humanreference66.24%. All234trials
and4frozen mappings retained. Hub agreement with human RDM: .1286/-.1480/.2487/
-.0458/-.0630/.7537 respectively. Concise-only semantic recall at.5 is ZERO;
its apparently better hub correlation is not evidence of learned semantic
features. Coverage/soft semantic recall.2699/.2794,full.4855. Coverage rules
retain every task and object; other1000feature models lose3tasks and14/22objects.

Paired2000draw item bootstrap versusfull includeszero for every rule/variant;
variant0coverage difference-3.85points,95%CI[-12.39,+5.56]. Conditional on one
seed; no seed uncertainty or full shared-object dependence modeled. No rule
establishes better behavioral performance. Fewer patterns/update counts and
altered semantic/auxiliary output weighting remain inventory-change confounds.
No production settings or selections revised against outcomes, no more experiments.

TDD RED: initial4selection tests fail missingmodule. GREEN: pass afterimplementing;
added deduplication and external-selection safeguards. Combined targetedregression
24passed3.27s,with isolated plotting dependencies. Both figures PNG/PDF/SVG
visually checked and nonblank-pixel verified. Source/output hashes verified for
screen14inputs and training44inputs (not necessarily distinct acrossmanifests).
Old V3-B hub export exactparity. Raw75816andtrained5616uniqueitempredictions saved.
Existing code/outputs not deleted; compact_pilot gains optional frozen selection
manifest with inventory/order/reserved-name validation; default oldselector kept.

Reproduction commands in RESULTS.md. Postprocessing/QA command:

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python - <<'PY'
import numpy,pandas,scipy,sys
sys.path.insert(0,'/private/tmp/iscci-compression-deps-20261201')
sys.path.insert(0,'ISC-CI_LLM_validation')
import summarize_feature_heuristics
sys.argv=['summarize_feature_heuristics.py','--output',
 'ISC-CI_LLM_validation/reports/v3b_heuristics_20261201_v1']
summarize_feature_heuristics.main()
PY
```

### 2026-12-02: Authorized Luna V4 Source-Only V3.1 A/B/C Judging

User requested all three full V3.1 conditions, no subsampling, three-judge
procedure. Clarified authorization: **$60 ADDITIONAL for this run**. Implemented
`leuven_expansion/luna_source_judging.py`, reusing unchanged V2 A/B/C prompts,
`judge_pair`, `resolve_first_pass`, original schema and PaidBackend controls.
Same Luna model/default sampling/low reasoning as generation collection; three
prompt variants, not three different model families. No training/new task labels
or feature completion beyond generated source cells.

A35177features/37980sourcecells,B15145/20993,C31168/35019. Union84643unique
object-feature pairs;93992condition-specific memberships. Identical pairs share
one panel and its resolution, with explicit condition membership. Threefirstpass
calls/pair, conditional threeadjudicators via unchanged existing rules. Original
350IDs and metadata-disambiguated generation_target retained; no noun substitution.

One existing ledger retained. Before new spending: settled$27.764449375,
reserved$0.050640375. New totalceiling$87.81508975 = all prior accounted liabilities
plus$60. Amendment `20261202_user_additional60_v31_ABC` backed up1.5GBledger;
all68213old jobrows preserved with identical before/afterhash
`1a790d7adc053f41dd3f789e7835e3976201fc82829f981b473dd114e96927d7`.
No old reservation released. Budget helper now accepts matching explicit
monotonic cap authorizations, streams byte-compatible job hashes, and normalizes
WAL backups to standalone DELETE mode before read-only verification. First
amend attempt hit WAL-backup read-only error; no cap/rows changed until fixed.

TDD RED: source-only tests initially failed missingmodule. GREEN plus existing
budget/transport/SQLite regression:39passed4.13s. Tests cover sourcepairunion,
correct membership and integer/hash mapping, missingdata rejection, threefirst
pass/conditionalthreeadjudicator calls, fatalbudget propagation, cap preservation,
streamedhash parity, WALbackup and identity-schema enforcement.

Failedv1smoke retained in
`artifacts/luna_v4_source_only_v3_1_ABC_20261202_v1/`:21/23done,twoidentityecho
failures (category parentheses omitted),cost$0.015262625. Did not accept or modify
their scores. Freshv2response schema constrains already-required target_word and
feature_id to singleton enums; all prompts, scale and scoring rules unchanged.
V2 inherits the ORIGINAL cap and authorization; no budget reset or second$60.
V2smoke23/23complete,111calls,$0.015378125,60.87%adjudication,
mean624.41input/120.98outputtokens. Extrapolated fullrun$56.5935; tinyconditional
forecast, not guarantee. Combinedsmokecost$0.03064075 included in$60allowance.

Currentoutput `artifacts/luna_v4_source_only_v3_1_ABC_20261202_v2/` contains
frozenprotocol/sourcehashes/units/testevidence/preflight/smokeforecast. LiveSQLite
andreceipts remain outsideBox alongside the original authoritative localledger.
Fullcollection launched2026-12-02 as a detached localprocess; launchmanifest
recordsPID68468,command andtimestamp. THIS IS LAUNCHED, NOT COMPLETED.
Hardcap checked transactionally before every request; unknownliabilities held.
Missing sourcecells blockfinalization. Collection automatically finalizes only
when every sourcepair has a saved valid score; it never auto-trains models.

Finalexports include fullwidth ordinalwithNaNforungeneratedcells,locked>0 and
originalcalibratedsourcepruned matrices. Existing>=1calibration reused, notrefit.
Binarysourceimplicitzeros are NOT verifiednegatives. Provisionaladjudications
retain auditflags without manualannotation gate. Fullfeatureinventories/350objects
are not silently dropped based on positive support.

Commands and status locations: `docs/iscci_semantic_retraining/LUNA_SOURCE_ONLY_V4.md`.
Oldgeneration config remains historically$50; use only the new entrypoint for
this collection. No previous result, scientific prompt, originaltraining procedure
or taskclassification was altered. `git diff --check` clean.

Launch verification: detached process alive; production SQLite contained66done
sourcepairs, with active reserved/sent requests and no unknown/overrun states.
Accounted new spending/reservations at that instant$0.0771045,remaining$59.9228955.
This is a startup observation, not a final cost or completion statement. Keep
the local computer awake/online; inspect versioned production.log for progress.

### 2026-12-02: Resume Source Judging After Network Interruption

User requested checking that collection is running and restarting from saved
progress if stopped. Inspection: production stopped after3548donepairs;11unknown
networkcalls (6RemoteDisconnected,5TimeoutError),allwithoutresponse/usage.
Existingstate: settled$30.26549,reserved$0.0556945,remaining$57.49390525 under
unchanged$87.81508975total/$60additionalallowance. Unknownnewcalls account
$0.005054125heldupperliability,not released or assumeduncharged.

Implemented separate `leuven_expansion/luna_source_recovery.py`, leaving frozen
sourcecollectioncode/config/unitprotocols/prompts unchanged. Explicitcurrent
restartrequest records one labeled replacement per interrupted logicalcall;
slot-levelrouting preserves every other completed call and exactpayload parity.
Originalcharges remain fullyreserved; both original/replacement may be charged.
Backups and perrequest authorization records are retained; state-onlyexpectedhash
verification ensures no other jobrow changes. Ineligiblefailures and exhausted
replacementslots cannot clearHALT or triggeranotherattempt. No budgetincrease.

TDD RED: newrecoverytests initiallymissingmodule. GREEN:44passed2.67s combined
recovery/sourcejudging/budget/transport/SQLite suite. Tests verify retainedcharge,
payloadstable slotrouting,othercompletedslot replay,wrongclassblocked,capstable,
and no thirdattempt. Recovery operation performs no paidcalls; productionresume
uses the same3548completedunitrows and preserved paidreceipts.

Resume command and policy: `docs/iscci_semantic_retraining/LUNA_SOURCE_ONLY_V4.md`.
Financial recovery/audit is ongoing before the verified production restart;
do not infer completion from preparation or the saved old PID.

Recovery completed:11requests quarantined with$0.005054125 fullyheld; afterhash
`8677f0bc75e898f786b19f71d0adf2c97f3041b37025ca6ecfa63fd76172bb9d`
matches expected state-onlytransitionhash. No APIcalls made by reconciliation.
ResumedviawrapperPID97516,recorded in `production_resume_20261202.json`.
Verified productionadvancedfrom3548to3592donepairs; noHALT,14sentrequests,
remainingnewallowance$57.459108 atverification. OriginallaunchPIDis historical.
Notcomplete; resumedandactivelyprogressing. Existing44regressiontests rerun.

### 2026-12-03: Status Check and Second Bounded Network Recovery

Status inquiry found25507/84643donepairs(30.13%),59136remaining. Collectorhad
stoppedononeRemoteDisconnectedcallwithoutresponse/usage,request
`d556ddbfbf01af6b9cbe95c7508945fe6d8d5d6df7cc2a4a67c4da729d42fa5e`,
unitISC0120:F7547d80528305f4c2d48e621b4cc6c6f2594fa5e070708c3fce3ae46c7c65457,
slot5. It is a firstuncertaincall,notanexhaustedreplacement. Existingbounded
recoveryusedunderstandingrestartauthorization; noscientificcode/config/prompt
changes. All25507completedunitsretained. Atcheck,newaccounted$17.4210955,
remaining$42.5789045. Additional$60/projecttotal$87.81508975capsunchanged.
Reconciliation backsupledger,holdsfullunknowncharge,recordsoneexactpayload
replacement andarchivesmatchingHALT only afterstate-onlyhashverification.
No paidcall sent byreconciliation itself; verifiedrestartrecord follows.

Recovery succeeded:one$0.000460125unknownchargefullyheld; actualafterhash
`1c7e16e5f626765297b951e43f57649f334a498262f3f6724b584b368e4a2130`
equals expected state-onlytransitionhash. New localcollectorPID6384 launched
2026-12-03,manifest `production_resume_20261203.json`. No capchange, no additional
scientificcode or testsrequired for this repeatuse of the testedrecoverypolicy.

### 2026-12-03: Explicit Restart After Combined Counting/Network Halt

User explicitly requested restarting. Preserved33340donepairs;8unknowncalls,
allRemoteDisconnectedwithoutresponse/usage,noneexhaustedreplacement. SharedHALT
reasonwasProviderinputcountingfailedbeforepaiddispatch,not the usual accounting
reason. Existingrecovery correctly refused treating this as the old halt.
Newaccounted$22.577998,remaining$37.422002; capsunchanged.

TDD RED: counting-halt test fails unsupportedcount_probe. GREEN: require successful
exactproviderinputcount revalidation and frozeninputceiling before allowingthis
specific halt to be archived. Missing/badproof cannot alterstate or clearHALT.
All old response/receipt/slot/reservation guards unchanged. Combined regression
45passed8.79s. No frozen scientific code/config/prompt or model/label changes.
Recovery audit captures the original halt reason and counting proof; paidnetwork
liabilities remain fullyheld with one labeledreplacement only. Reconciliation
and verifiedrestart follow; no completion claim from the preparation step.

Reconciliation succeeded:8networkreservations totaling$0.00368975 fullyheld,
expected/actualafterhashboth
`4ae6845d102c8725211ed9b93674a3b4801b463a46076a413f11ed7143f69804`.
Exactprovidercount recheck589tokensplus256margin=845bound,below16000ceiling;
proof/backup/originalHALT archived inruntime recoveryrecord. Cap and$37.422002
remaining unchanged byreconciliation. Production restart launched with a fresh
timestampedproduction_resume manifest,usingthe testedwrapper and all33340saved
unitresults; finalprogress verification follows.

Restart verified:PID34418advanced33340to33345donepairs;4requestsactive,noHALT.
Remainingallowance$37.416572875 atverification. Resumed,notcomplete. Original
paidresponsesreused andalluncertainchargesremainheld;no capincrease.

### 2026-12-03: Continue After Nine URL-Transport Failures

Explicitusercontinuationrequest. Inspected33997donepairs,9unknownURLErrorcalls
withoutresponse/usage; alloriginalunitkeys,notexhaustedreplacements. Current
accountedadditional$23.012242375,remaining$36.987757625. Sharedcapunchanged.
Unknownnewliability$0.004157625 retainedinfull,not declareduncharged.

TDD RED: newURLErrorhealthchecktest rejectedthisclass evenwithvalidproof.
GREEN: boundedrecovery admitsURLError onlyafter exactprovidercount/connectivity
recheckwithininputceiling. Existingwrongerror,receipt,payload,scope,slot,no-third-
attemptandcapguardsunchanged. Combinedsuite46passed3.36s. No scientificprompt,
sourceunit signatures, modelconfig, thresholds, labels or training changed.
Reconciliationandstate-onlyauditprecede paidrestart. Restart willuseprocess-
scopedcaffeinate-i to preventidlesleepwhilecollectorruns; no persistentOSsetting
or promiseofuninterruptednetworkaccess. Verifiedprogressrecord follows.

Recovery completed:9requests quarantined,$0.004157625 originaluppercharges held.
Expected/actualstate-onlyafterhash
`f681cec07c0a2453e1c6f3b2fcae08341a005c5b41a11564d55600c952c72452`.
Providerproof731tokens+256margin=987bound; no paidcalls byreconciliation.
Allpreflightgatespassed. Restartlaunched2026-12-03T19:01:13Z underprocess-scoped
`caffeinate -i`,PID43403. Timestampedproduction_resumemanifestpreserved. No
capincrease or replayofcompletedpaidresponses. Notcompleted; verifyforwardprogress.

Verifiedrestart:33997to34008donepairs,33997cachedunitsskipped,requestsactive,
noHALT;remaining$36.97663125. Collectionrunning,notcomplete. Job-scopedidle-sleep
preventionactive; manualsleep/network/providerinterruptionsstillpossible.

### 2026-12-03: Bounded Automatic Source-Judging Supervision

User explicitly requested continuing and preventing repeated transient snags.
Stoppedstate36049/84643donepairs; oneHTTP503call,withoutresponse/usage,
request8ac2c8bc4e8364033f948155ffd804c55532e6d534a1ee445fb679a207566cc0,
ISC0168:F0b37627171c5b2ae00b1adc26b089b46265237237b7c126fc443fdabbfe3612b,
slot5. Newaccounted$24.4068295,remaining$35.5931705; allcapsunchanged.

Implemented `luna_source_supervisor.py` around the frozen scientificcollector.
Freecounter3attempts/2-4sdelays; automaticnetworkrecoverywith30/60/120/240/300s
backoff. Atmost20restarts,5consecutiveinterruptionswithoutprogress. Existing
one-labeledreplacementperuncertainpaidcall,preservedreservation/exactpayload/
receiptchecks remainmandatory. HTTP502/503/504/520only,withfreshhealthproof.
No401/auth,invalidresponse,identity/accountingerror,budget,unknownHALT or
exhaustedreplacementautoretry. Purecountinghaltswithoutunknownpaidcalls require
exactprovidercountproof,archiveHALT,modifyNOledgerrows. Freshhealthclientsavoid
cachedcountmasqueradingasconnectivity. No scientificsources/configs/prompts,
thresholds,labels or trainingsettingschanged. No newbudgetamendment.

TDD RED: supervisor missingmodule; addedtests first. GREEN plus relatedregression
57passed3.56s. Testscoverbackoff/resume,boundedstalls/restarts,freecountretries,
invalidscientificresponsesnotretried,authrefusal,transientHTTPwhitelist,
count-onlyledgerpreservation and existingaccounting/payload/capguards.

Supervisedprocesslaunched2026-12-03T21:04:15Z,PID65698underprocess-scoped
caffeinate-i; supervisor_launch timestampedmanifest and supervisor_policy.json
recordcommandandbounds. It initiallyreconcilescurrent503beforepaidcollection.
Notcomplete; verifiedprogress follows. Observe supervisor_status.json andevents:
underlyingHALTcanexist DURINGautomaticbackoff/audit withoutthe supervisorbeing
dead. Do notlaunchanoldermanualcollector while supervisoractive. Existing
supervisor_lockpreventstwo supervisedcollectors. Currentcommandinworkflowdoc.

Verifiedsupervisedrestart: initialHTTP503requestquarantinedwithitsfullreserved
chargeheld; supervisorstatesreconciledthenrunning. Completedpairsadvanced36049
to36211(42.78%),36049cachedunitsskipped,noHALT,7activepaidrequests. Remaining
newallowance$35.458514375. Lateststatusnotcompletion. Bothfuturebackoffandrecovery
are now automaticwithinrecordedlimits; seriousfailuresstillstop. No fakeprovider
failureoradditionalbehavioralexperimentlaunchedtotestliveness.

### 2026-12-03: Supervisor V2 Includes HTTP 500

User askedtocontinueifstopped. Status36439/84643done(43.05%),48204remaining,
$35.310441remainingallowance. SupervisorstoppedononeunknownHTTP500withno
response/usage,unitISC0169:Ffad8c16831495f4ebb8b691e6bdaaaeee456f3f99461bb2caaf3d91c04d207e2,
slot4,request1bd25ff224190901c08c2152a2dc5be65afd7c35df2892c27e2ff8dfff47368d.
Originalunitnotreplacement: genericno-third-attempterrorwaswhitelistrejection,
notanexhaustedslot. Added500torestrictedtransientstatuses,stillrequirefresh
providerproofandretainfullpossiblecharge/oneexactpayloadreplacement.

TDD RED: new500casefailed. GREEN:58passed4.48scombinedrecovery/supervisor/
sourcejudging/budget/transport/SQLite suite. Versionedoperationalpolicyv2in
supervisor_policy_v2.json; originalpolicyv1keptunchanged. No frozen scientific
sources/config/labels/thresholds changed, no capincrease or allowance reset.
SupervisedrestartPID84909launched2026-12-04T00:24:26Z(Dec3local),underjob-scoped
caffeinate. Initialautomaticreconciliationprecedescollection; verifiedprogress
follows. Budgetandseriousaccounting/datafailuresremainterminal.

Verifiedsupervisorv2restart: HTTP500reservationretainedandonecallquarantined;
supervisorreconciledthenrunning. Itemcountadvanced36439to36463(43.08%),
noHALT,activepaidrequests,remaining$35.29026075. Notcomplete; same$60allowance,
cachedpaidresponsesreused. HTTP500nowcoveredbyboundedautomaticrecovery.

### 2026-12-05: Source-Only V4 A/B/C Collection Completed

Verified84643/84643uniquesourcepairsdone,zeropending/errorunits,supervisorcomplete
2026-12-05T23:00:52Z(18:00local),andfinalizedmanifestcomplete. No activeHALT,
sent/unknown/overrunliabilities. Existingabandonedreservationsremainheld;none
releasedtoforcecompletion. Additionalaccountedcostincludingheldpossiblecharges
$56.3585275;remaining$3.6414725underuser's$60additionalallowance.

All10finalizedoutputhashesandallfrozeninputhashesverifiedread-only. Finaldirectory:
`artifacts/luna_v4_source_only_v3_1_ABC_20261202_v2/finalized/`.
Sourceordinalsandlocked/calibratedsourceprunedmatricesforA/B/Cexported;all350
objectsretained,zeroemptycalibratedobjectsineachcondition. Calibratedpositive
sourcecellsA36399/37980,B20494/20993,C34285/35019. Fullfeatureinventoriesremain
35177/15145/31168respectively. ThesearecollectionQCcounts,notbehavioralvalidation.
62resolutionsretainneeds_human_audit/provisionalflags;notclaimedverifiedground
truthandnomanualreviewrequiredtocompletetheautomatedcollection. Ungenerated
cellsremainunjudged,notverifiedabsent. No modeltrainingorbehavioralexperiment
automaticallylaunched. Collectionandfinalizationcomplete,nottrainingcomplete.

### 2026-12-05: Source-Only V4 ISC Training and Automatic Comparisons Started

User authorized ISCtraining aftercompletedjudging,thenhuman/othermodelcomparisons.
Implemented `semantic_retraining/source_v4.py` / `run_source_v4_isc.py`, reusing
original hash-pinned ISCModel.train, native.dataset, approved full-target adapter,
nativelearningcurves, checkpoint loaders, originalscorer and bootstrap utilities.
No scientificupstreamcode or existingreporthelpers changed; noAPI or ISC-CI.

Sixnewconditions A/B/C x locked/calibrated,4seeds0-3 =24models. Existing350object
human4seeds,sixLunaV3/V3.1conditions4each,releasedISC10 andliteralhuman10 are
reused(48oldcheckpoints),notretrained. Frozen30epochs,batch64,Adam.05,biases,
hub64/task16/dependent128,36tasks,355originalauxoutputs/1050patterns. Fullfeature
inventoriesretained35177/15145/31168; nofeaturefiltering or thresholdrefitting.
All350objects/all33semantictaskscoveredinall6matrices. All62provisionaljudgment
flagsandexistingautomatedtaskclassificationsretained,notclaimedhumanverified.

Newtrainingoutput:
`ISC-CI_LLM_validation/artifacts/luna_v4_source_isc_20261205_v1/`.
Automaticcomparisonoutput:
`ISC-CI_LLM_validation/reports/luna_v4_source_isc_20261205_v1/`.
Chainwillproduce4figuresPNG/PDF/SVG, per-seedraw/hubgeometry,234originalhuman
tripletswithall4frozenmappings,completeitempredictions,pairedsourceparent/human/
thresholdcontrasts andexploratorygeometry-behaviorrelationships. Nohiddencoordinate
averaging,nomappingsfit/evaluatedonsamehumanitems. Crosseditem/seedbootstrapand
fixed-censusseedRDMintervalsreuseexistingutilities. Oldpredictionparitygate1e-12
plus exactchoiceparity protectsreusedbaselines. Old293-objectV2/V4notmixedinto
matched350objectStage1analysis; originalpapercontrol/noisymappinggapsremain.
No automaticISC-CIoradditionalcontrol-learningexperiment.

TDD RED: missingnewmodule. GREEN:paired/index/source-only/label/binary/registry
tests. Firstactualpreparecaughtoldmanifestsymlink-resolvedexternalpaths; fixed
preservationlogicwithoutchanginginputs. Errorarchivedasprepare_path_error.
Combinedtargetedregression21passed3.00swithisolatedplotdependencies; initial
baseenvironmentrun19passed1skip beforeenablingplotdeps. Frozenupstream/auxiliary/
checkpoint-hub/scorer/plot tests included. `git diff --check` clean.

Joblaunched2026-12-06T03:56:58Z(Dec5local),PID29721underjob-scopedcaffeinate.
Verifiedstatus:trainingv4_source_v3_1_A_locked,seed0,5762patterns,35532outputs.
Actualnativelearninghasstarted; NOTalltrained/evaluatedyet. launch.json and
status.json recordprogress; comparestagewillrunautomaticallyafter24checkpoints.
No paidbudgetledgerwrites or newgeneration/classification/judging calls.
Workflowcommands: `docs/iscci_semantic_retraining/LUNA_SOURCE_V4_ISC.md`.

V1diagnosticfailurecaughtbeforefirstcheckpointexport: originalnativeinput is a
two-elementlist(objects,tasks),butpost-trainingdiagnostic mistakenly slicedthe
listasifitwereabatchtensor. Native30epochtraining itselfcompletedcorrectly;
newdiagnostics failedshape5762vs64. No prior scientific result overwritten.
Archivedexactimplementation in v1/source_v4_before_diagnostics_fix.py; v1logs/
error/protocol retained. Nativeupstreamcodeandtrainingsettingsunchanged.

TDD RED: addedinput-listbatchingtest reproducesrealshapeerror. GREEN: sliceeach
inputtensorseparately; additionalnativefull-batchBCElossparityat1e-7andweight
preservationtest. Combinedregression23passed3.17s. Freshversionedtraining/report
namespace `luna_v4_source_isc_20261205_v2` preservesv1 unchanged. Repreparedand
launched24-modeltrain/comparechain2026-12-06T04:01:24Z(Dec5local),PID30359.
Currentpaths inworkflowdoc. Completionnotyetclaimed; firstcheckpointexport
verificationfollows. No APIcalls,budgetchanges,newlabelsorISC-CItraining.

V2firstcheckpointverified: A_locked seed0completein125.18s; all3exporthashes
match,allweightsfinite,350x64hubexportexactlymatchesitscheckpoint. Semantic
recall.36633,auxrecall.71333,trueBCE.000448588(trainingfitnotbehavioralvalidity).
StatusadvancedtoA_lockedseed1,1of24modelscomplete. Confirmednative training,
correcteddiagnosticsandcheckpoint/exportpathendtoendbeforeleavingjobrunning.
Automaticcomparison/figuresqueuedafterall24; no resultclaimsforunruncomparisons.

### 2026-12-06: Source-Only V4 ISC Training and Comparisons Complete

Statuscomplete;all6conditions x4seeds0-3done (24newmodels),48baseline/reference
modelsreused,total72checkpointscompared. All4figuresexportedPNG/PDF/SVG;summary,
pairedintervals,perseedmetrics,RDMs,mappingsand79560itempredictionspresent in
`ISC-CI_LLM_validation/reports/luna_v4_source_isc_20261205_v2/`.
Oldpredictionspassedexactchoiceparity and1e-12marginparity. Verifiedall26report
outputhashes. Human-tripletfigurevisuallyinspected: legiblelabels,nonoverlapping
legendoutsideaxes,allfrozenmappingvariantsdisplayed. No oldresultsoverwritten.

Humantripletagreementmeans acrossseeds,rangeover4mappingvariants:
V4A_locked60.3-60.5%,A_calib59.8-60.0%; B_locked62.9-63.0%,B_calib63.2%;
C_locked63.9-64.0%,C_calib60.5-60.6%. Matchedhuman64.3-64.4%,released65.2-65.3%.
UnjudgedV3.1 A58.7-59.0%,B58.3-58.4%,C62.5-62.6%. B_calibpointgain+4.81-4.91
points;paired95%CIstillincludeszero (variant0[-1.28,+10.90]points). C_locked
closehumanpointestimate,notestablishedequivalence. LearnedhumanhubRDMagreement
doesnotimprove: Aparent.121->.102/.094,B.334->.269/.268,C.191->.179/.182.
Rawgeometrychangeslittle; geometry/behaviorremainseparate. Do notselectthreshold
ortrainingsettingsagainsttheseexternalhumanoutcomes.

Notruninthisjob:newISCcontrol-learningExperiments2/3,downstreamISC-CItraining/
simulations,full350-objectV2,or350-objectLunacross-productV4completion. Prior
293-objectmodelsnotmixedintothismatchedcohort. Historicalname/noisecorrespondence
gapsremain; thisdoesnotclaimexactpublisheditempredictionreplication. Nofurther
models,APIcallsorhuman-drivenfeatureeditsautomaticallylaunched.

### 2026-12-06: Original ISC Control-Learning Comparisons

User now authorized Experiments 2 and 3 on the new feature spaces. Added
`run_luna_control_learning.py` and `semantic_retraining/luna_control_learning.py`.
Scope: four existing semantic seeds each for human, six V3/V3.1, six V4, and
released reference conditions: 56 models, 168 control fits (behavior, blocked,
interleaved). No new semantic pretraining, judgments, paid calls, or ISC-CI.

Source review confirmed notebook cell29 contains the 71-repeat noisy simulation
recipe; the earlier missing-generator claim must not be repeated. Literal
released all-network control updates and partial task-bias transfer are retained
consistently, not confused with the separately corrected frozen-control ablation.
Original size-only targets remapped by semantic output width; full-output loss,
original task examples, .975 distractor, .18 stopping criterion, and five-epoch
adaptation preserved. The 200-epoch safety cap is not an alternate convergence
criterion. Reuse original eight-cell human comparisons, exclusions, correct-only
log RT, ANOVAs, effect contrasts, and separately documented RoundThings geometry.

TDD RED: missing module, pytest collection failed as expected. GREEN: five
tests passed, including exact native one-epoch weight-update parity and immutable
base state. Second RED: absent noisy_scores import; GREEN: six new tests plus
seven existing source-V4 tests, **13 passed in 3.81s**. Tests cover dynamic target
offsets, native prediction parity, literal transfer quirks, registry coverage,
original contrast sign, and independent unclipped noise draws.

V1 is preparation only; V2 adds original ANOVAs and human reliability before any
scientific fits. Preflight verified all 56 checkpoints/source hashes, and the
reused pingouin 0.5.5 installation imports successfully. V2 frozen protocol and
source_hashes recorded. Workflow and limitations:
`docs/iscci_semantic_retraining/LUNA_CONTROL_LEARNING.md`.
Results are not yet claimed; launch/progress verification follows.

Launched V2 at 2026-12-06T13:28:44Z (08:28 EST), PID72840, detached with
process-scoped caffeinate. Confirmed live at 100% CPU and observed advancing
training logs. Verified 14 completed fit records and all their output hashes:
all 12 human controls plus V3-A seed0 behavior and blocked fits. Human behavior
fits reached .18 in 19/25/18/18 epochs; V3-A seed0 reached it in 37. These are
training convergence checks, NOT human-agreement results. Status advanced to
V3-A seed0 interleaved. All 56 semantic checkpoint hashes and protected source
hashes remain unchanged. Final human comparisons are chained after all fits.

Additional end-to-end report test used an explicitly synthetic temporary fixture
and original human preprocessing, exercising ANOVAs, bootstrap, reliability,
cross-validated mapping error, report preservation and figure exports. Combined
suite **14 passed in 27.22s**, with 16 upstream pingouin/pandas deprecation
warnings only. Synthetic outputs are test fixtures, not scientific results.
`git diff --check` clean. No paid calls or budget-ledger modifications.

### Explicit Threshold Labels in Reader-Facing Reports

Replaced reader-facing V4 "locked"/"calibrated" labels with "Original threshold
(>0)" / "Stricter threshold (>=1)". Internal identifiers, checkpoints, thresholds,
statistics and historical report files remain unchanged. Presentation-only
exports for both latest control-learning and semantic comparisons are in their
respective `*_threshold_labels_v2` report directories. Reproduction:
`MPLCONFIGDIR=/private/tmp/iscci-compression-mpl .venv/bin/python ISC-CI_LLM_validation/relabel_threshold_figures.py`.
Existing exports are intentionally not overwritten on rerun.

TDD RED: missing display-label module; GREEN: explicit threshold labels tested.
Visual QA of first exports caught Matplotlib restoring formatter text at draw;
regression RED reproduced it, then GREEN after wrapping Text.set_text only
within presentation rendering. Two tests passed in 2.68s. V1 presentation copies
retain that superseded attempt; V2 is current. Used persistent cleanroom plotting
dependencies after discovering temporary Matplotlib sources had disappeared.
Visually checked V2 human-agreement and triplet figures: correct labels, no
overlap. All original report file hashes verified unchanged before and after
export. Presentation manifests record source and new output hashes. No numerical
reanalysis, retraining, new judgments or paid calls.

### GitHub Results Publication

User requested publication to main. Confirmed all 168 control fits complete and
all 56 behavior fits converged; verified all 243 control-report hashes and all
65 protected source/checkpoint hashes. Added current results index
`RESULTS_20261206.md`, reader-facing report copies, original numerical reports,
pending pipeline dependencies/tests/docs, and two LFS reproducibility archives.
Input archive: 26 files, 39,807,549 bytes; output archive: 892 files, 66,196,800
bytes. Inventory records every archived relative path, size and SHA256. Excluded
approximately 3.8 GB of newly trained checkpoint weights, environments, secrets,
live accounting records and superseded presentation attempts. Original released
reference weights remain in their separate existing reference-input archive.

Targeted source-pruning, native-training, control-learning and label-rendering
suite: **32 passed in 11.46s**, 16 upstream deprecation warnings. Verified remote
main was at the local base before staging; no force push or history rewrite.
Generated SVG whitespace and frozen-source terminal blank lines are preserved
rather than invalidating recorded scientific file hashes merely for formatting.
The pending working-tree source changes were inspected and included together
with their dependent modules, not left as untracked imports in a results-only
commit. No scientific outputs, thresholds or weights changed for publication.

### 70-Epoch Stage 1 Sensitivity Analysis

Investigator authorized training to 70 epochs after inspecting Figure 4. Actual
pooled recall at epochs25->30: human .9902->.9991, V3.1B .4099->.8970,
V4B stricter .3939->.8944, V4A original .0790->.4014. This supports a convergence
sensitivity analysis, not an assumption that human prediction will improve.
Preserve published 30-epoch runs; train all 13 full-domain human/LLM conditions,
four original seeds each (52 models), same native trainer and scientific inputs.
Only duration changes. Milestones30/40/50/60/70; 70 is prespecified, not selected
on human outcomes. Original triplet scoring/mappings at all milestones, paired
changes from30, and original control-learning comparisons at70 are chained.

Added `run_luna_epoch_extension.py`, `semantic_retraining/luna_epoch_extension.py`
and `LUNA_70_EPOCHS.md`. New versioned artifacts/report directories:
`luna_isc_70epochs_20261206_v1`. Existing checkpoints omit Adam state, so rerun
from original seeds with a mandatory bitwise epoch30 weight-parity gate. New
resume files contain model, Adam, Torch and NumPy states plus complete history.
Every-five-epoch restart points preserve the exact native trajectory. Diagnostics
track optimized BCE and separate semantic/auxiliary recall and precision, not
only pooled recall. Exported human predictions must also reproduce epoch30.

TDD RED: missing module; GREEN: six tests passed4.80s (native segmented-update
parity, no diagnostic RNG/weight changes, exact Adam/RNG continuation, strict
parity failure, scope and explicit threshold labels). Added real-source milestone
and synthetic/reused-checkpoint report tests: eight passed5.18s. Additional RED
for absent paired epoch helper, then GREEN. Combined regression18passed4.84s
before final export-hash guard. No new paid calls, labels or ISC-CI experiments.
Production launch and actual epoch30 parity verification follow.

Final targeted regression after adding export-hash verification: **18 passed
in 5.01s**. Report fixture uses explicitly reused old weights, not claimed new
scientific results; its learning-plot layout was visually checked. Production
prepared and launched at 2026-12-07T03:51:38Z (Dec6 22:51 EST), PID38728, with
process-scoped caffeinate and a detached train/report/control chain. No push is
automatically performed for this newly requested analysis.

Verified actual production human seed0 epoch30 weights match its old checkpoint
bitwise. All 936 original triplet/mapping rows also reproduce: exact choices,
margin tolerance1e-12. First 70-epoch human model completed and all exported
file hashes verified. Status then showed2/52 models complete, human seed2 at
epoch62; logs and per-epoch status were advancing. All protected sources and
previous checkpoints remain unchanged. These checks establish execution and
trajectory fidelity, not improved human agreement. Final 52-model figures and
epoch70 control comparisons remain pending while the chain runs.

Broader regression including the frozen control runner, automatic Stage1 trainer
and source-pruning code: **41 passed in 8.76s**, only16 known upstream
deprecation warnings. Production advanced to4/52 completed models (all human
seeds at70), V3-A seed0 epoch34. All five currently reached epoch30 gates passed
bitwise, including the first large LLM feature space, establishing exact data/
optimizer trajectory parity beyond the small test fixtures. No settings were
changed after launch. Human seed0 showed a temporary loss/recall excursion near
epoch50 and recovered afterward; retained the prespecified70 endpoint and fixed
learning rate rather than choosing a favorable checkpoint. Final comparisons
remain pending; no claim yet that extra epochs improve human prediction.

### 2026-12-07: ISC40 Production Default and Matched ISC-CI

70-epoch chain completed52 semantic models and168 control fits. Verified all52
epoch30 weight/prediction gates and report manifests (11 semantic files,243
control files). Training fit generally saturated near40-45 but human triplet
agreement did not consistently improve; all paired30->70 intervals included0.
One V4-B stricter-threshold seed had a late loss excursion. No checkpoint was
silently selected from its behavioral performance.

Investigator now selected40 as the production duration. This follows inspection
of training/human-triplet curves: record as post-hoc, not preregistered. New
`configs/full_domain40.json`, `semantic_retraining/full_domain40.py`, and default
entrypoint adopt verified epoch40 weights from the completed sensitivity run.
Missing sources have a native direct-original40-epoch training path. Historical
native30 and70 profiles/configurations stay untouched. Existing default-profile
test now exercises historical native behavior through explicit `--profile`.

Scope clarified by investigator: matched source->same-source only, no crosses.
52 new ISC-CI fits (13 conditions x4 paired seeds). Reuse all existing Luna
generation/judgment matrices; Stage2 needs feature-column context IDs, not a new
round of33-class semantic classification. No new paid calls. Original Stage2
400epochs/1024episodes/batch128/Adam.001/task-weight.5/support1-2/frozen raw hubs/
zero padding remain fixed. Original released and four reconstructed baselines
are restored read-only, and their prior fidelity gate is checked.

The original293-row projection was reverified uniquely against original ISC
model0 (maxerror1.192e-7):280 distinct source rows,13 reused rows,all266 verified
crosswalk mappings agree.27 aliases remain unverified as semantic identities;
projection is release provenance, not invented metadata. All conditions use the
same projection; verified-object behavioral sensitivity is exported separately.
An all350-object CI extension is not silently added to the main comparison.

Investigator explicitly asked to document and revisit original Stage2 context
prevalence. Added `ISC_CI_FEATURE_RETENTION_NOTE.md`; the report renderer copies
it into results. >3 means at least4 positive OBJECT ROWS, not judges or repeated
judgments; verified from original data.py:72 and checkpoint n_obj_cutoff=3, not
confirmed verbatim in paper prose. Human rater-count cutoff is separate and is
not applied to Luna. Stage1 full inventories stay intact. Coverage includes
Luna pre/post counts, retained fractions, empty objects, and contexts crossing
the threshold only because of original row reuse. Many rare source-only columns
are excluded; do not claim the inherited cutoff is optimal. Revisit in a separate
prespecified sensitivity, not by optimizing current human behavioral outcomes.

TDD RED missing module; GREEN initial14tests5.31s. Fresh CLI exposed project-path
import error; RED reproduced subprocess failure, fixed path,15tests7.36s. Real
transfer hit existing protected-output-directory guard; kept guard and adopted
semantic_retraining_ prefix. RED path test then GREEN17tests10.27s. V1 preparation
only; V2 short real smoke completed but no production fits. Saved V2 source/config
before adding investigator-requested methods note; V3 is production namespace.
Combined40/legacy/epoch-extension regression **26 passed11.24s**. Real smoke:
293x64 transferred values, padding/freeze preserved; original scorer errors0
(induction),5.96e-8(phenomena). All eight released/reconstructed references
restored and protected hashes verified. No scientific old artifacts overwritten.

Workflow: `FULL_DOMAIN40_MATCHED_ISCCI.md`. V3 artifacts/reports:
`semantic_retraining_full_domain40_matched_iscci_20261207_v3`.
Production launch and progress verification follow. No automatic GitHub push.

V3 prepared52 verified40-epoch sources. Restored all eight frozen reference
models successfully. The new current-default CLI's missing-project-path and
protected-directory regressions remain covered by tests. Production launched
2026-12-07T12:55:54Z (07:55 EST), PID89836, detached with job-scoped caffeinate:
`run_semantic_retraining.py --stage all --workers 2`. Verified actual native
human->human seed0 training progressed through epochs25/50/75 of400, loss
2.4697/1.9911/1.9204; these are execution checks, not behavioral results.
All52 matched fits and full original behavioral/representation evaluation are
chained. No crosses, newly generated labels, paid calls or automatic push.

Latest investigator question specifically requested an explicit writeup caveat
for the inherited >3-positive-object filter. The standalone methods note and
automatic result inclusion are implemented and tested, including pre/post
retention and empty-object tables. Future reconsideration must remain separate
from the present release-matched results; no threshold changed in response to
this question. Training already underway uses the documented original rule.

### Completed Matched Pipeline and All-Task Reporting

All52 matched ISC-CI fits and all60 model evaluations completed. Verified1247
original report hashes with no mismatches. Original-scorer checks:120/120 passed.
All six observed-human families covered across15 conditions/four seeds: five
induction datasets, nine similarity domains, plus asymmetry, context, thematic,
and nonmonotonicity (18 task/dataset combinations). Qualitative phenomena add
7000 simulated arguments/model but no observed item-level human judgments.
Behavior is an external evaluation, not a training objective; CV mappings are
measurement-only. Prior response highlighted only nonmonotonicity and was an
incomplete presentation, not a description of the full evaluation scope.

Added `summarize_full_domain40.py` and all-tasks_v1 supplement:15-condition
overview,18-dataset original-paper table, all metrics/intervals, and a six-panel
human-task figure. Correlation macros are explicitly equal-weight descriptive
means (five/nine datasets), not pooled correlations or new fitted objectives.
Directional agreement uses all items, distinct from model argument2 preference
and from original paper-selected subsets. Individual original statistics remain
available separately, with uncertainty. Performance recovery is mixed rather
than uniformly good; V4 does not consistently improve each parent feature space.

Found a reporting bug in the qualitative-only export: original helper was
called on all conditions/seeds together. This pooled t-tests and could produce
cross-model pairings for paired phenomena. Do NOT interpret the historical
pooled phenomena_statistics.csv by condition. Preserved it for provenance and
recomputed the unchanged helper separately for each condition/seed:420 rows
(15x4x7); descriptive across-seed effects are separate. Raw predictions and all
six observed-human task statistics were unaffected. No retraining or new labels.

TDD RED missing reporting module; GREEN2tests4.47s, covering macro definitions
and a pooling trap with opposite condition effects. Four expected scipy
precision warnings arise only from constant-effect synthetic test fixtures.
Verified frozen report inputs unchanged before/after export. Visually inspected
new all-task figure: all15 labels visible, panels readable, no overlaps. Full
table has18 rows/15 model columns. Reproduction command is in workflow doc.

### December 7: Remove Stage 2 Object-Prevalence Cutoff

Investigator requested a separate retry without the original >3-positive-object
feature filter, and publication of recent completed work. Stage1 remains the
same 52 epoch40 encoders; no new API calls, labels, crosses or encoder retraining.
Default release-matched outputs are untouched. New config/CLI/module are
`rare_feature_sensitivity`; output version is
`semantic_retraining_no_prevalence_20261207_v1` under artifacts and reports.

Retain all nonempty feature columns. Human rater cutoff >3 remains unchanged.
Zero-positive columns cannot define positive-support episodes and are excluded.
Native sampler cannot batch singleton requested-two episodes. New isolated
adapter caps actual shots at available distinct positives, pads with the original
zero row, and excludes real support objects from queries. Never duplicates an
object. Exact episode/RNG parity holds for tasks with >=2 positives. Original
training/modeling/dataio files remain unchanged. Original reference models keep
their original385-context matrices; raw geometry uses the same fixed original
human benchmark. Qualitative summaries now call the original statistic separately
per condition/seed rather than pooling unrelated models.

TDD RED: new tests initially failed because the sensitivity module was absent.
GREEN: 28 focused tests passed in11.03s, including seven sensitivity tests,
40-epoch default profile, epoch extension and all-task reporting tests. Four
expected scipy warnings arise from the constant-effect synthetic reporting trap.
Sensitivity plus legacy profile tests:14 passed in4.09s. Real human1149-context
diagnostic completed four optimizer updates with frozen embeddings and saved
sampling counters. No diagnostic is reported as a completed scientific fit.

Prepared13 matrices: human385->1149 contexts; Luna conditions139-501 ->
12432-29787 contexts. Human526 singleton contexts; Luna singleton proportions
imply effective one-shot rates90.49%-95.66%, versus72.89% human. This is a
material change to the task distribution: more classes dilute fixed409600
episodes and singleton queries contain no remaining positive object. Do not
attribute any improvement/degradation uniquely to rare-feature semantics.

Launched52 matched400-epoch fits, then original human-task/probe evaluations,
then paired item/seed comparisons against filtered counterparts (2000 resamples).
Run under caffeinate with one BLAS/Torch thread and two evaluation workers;
launch.json/run.log/status.json record progress. No results claimed yet.

Reproduction:
`.venv/bin/python ISC-CI_LLM_validation/run_rare_feature_sensitivity.py --stage all --workers 2`

Publishing completed70epoch and ISC40 reports, corrected all-task supplement,
code/tests/docs and reproducibility archive. Archive includes52 matchedCI weights,
projected embeddings/matrices, epoch70 diagnostics/semantic outputs and original
behavioral trial exports. Intentionally omits12.2GB of Stage1 weight/optimizer
history and regenerable derived probe caches. Inventory preserves file hashes;
historical manifests retain absolute paths and are not claimed portable installs.
Never include credentials, API ledgers or partial new scientific fits in commit.

Launch verified advancing: first human1149-context seed reached400/400 in109.1s;
next seed training. The extra whole-directory pytest attempt encountered missing
`nltk`/`matplotlib` during collection and was interrupted after126.98s; it is not
a full-suite pass. Focused tests above use the existing persistent plotting
environment when needed and passed. Staged paths/credential-pattern scan found
no environment files, API receipts, budget ledgers or recognizable API secrets.

### Completed No-Prevalence Sensitivity Publication

All52 new400-epoch fits and eight reference evaluations completed, including
paired comparisons against matched filtered conditions. Original scorer parity
120/120. Aggregate and verified-object statistics, per-item predictions, figures,
and qualitative per-condition/seed exports are complete. Generally worse Luna
prediction without the cutoff: V4-B original-threshold mean similarity r
.447->.230; induction r .447->.373. Nonmonotonicity argument2 preference
63.8%->20.9%; human49.4%->12.2%; released79.7% unchanged. These are descriptive
comparisons, not a unique causal attribution to feature rarity. Keep sampling
and finite-training-exposure confounds explicit. No default settings changed.

Publication adds the complete result tables/figures and LFS aggregate item
exports, plus `inputs/iscci_no_prevalence_20261207_outputs.tar.gz` containing
52 checkpoints, metrics/shot counts, expanded matrices and original behavioral
trial exports. Per-file SHA256 inventory accompanies it. Reuse original frozen
epoch40 embeddings and reference archives. Exclude diagnostic-only models,
live launch/log records, regenerable probe caches, credentials and API ledgers.
Verify original report, paired-comparison and52 completed-model manifests before
publication. No retraining or behavioral rerun performed for this push.

### December 7: V4-B Single-Seed Capacity x Exposure Pilot

Investigator requested four factorial cells, with existing128/400 reused and
new512/400,128/1600,512/1600. Seed0, original-threshold (>0) V4-B unfiltered
293x12434 matrix and epoch40 frozen embedding. Original source files, judgments,
padding, capped singleton sampler and training objective remain unchanged.
No new ISC training, feature collection or automatic wider sweep.

New isolated `capacity_exposure` module/config/CLI. Two1600-epoch trajectories
reuse400 prefixes. Original baseline has no Adam/RNG snapshot: replay128/400
must equal its weights bitwise and metrics within1e-12 before continuation.
Snapshots preserve Adam plus Python/NumPy/Torch RNG and are hash checked.
Same requested1/2 shot draws and uniform context sampling; no duplication of
singleton support, no normalization or hidden-coordinate alignment.

TDD RED: test module failed collection with missing capacity_exposure module
(2.35s). GREEN: five initial tests passed5.17s, covering native128 loop/metrics,
resumed/uninterrupted parity at BOTH128/512, identity/hash rejection, singleton
query denominators/local probe RNG, and fixed single-seed design. Combined
pilot/sampler tests12 passed4.46s. Pilot/sampler/current40 profile tests22 passed
9.33s. Tests are offline, no paid calls. Unchanged baseline source hashes gated.

Profile completed BEFORE launching longer fits: real8epochs, native-loop exact
weight/metric parity for both widths.128:4.727s,659505152B peakRSS,1656082 params.
512:13.063s,998883328B peakRSS,6727186 params. About59min extrapolated training,
89min with1.5x allowance; evaluation additional. Both passed4GiB/6h safety gate.

Save25/50/100/200/400/800/1200/1600 snapshots. Human tasks, original scoring,
item predictions, CV5 and frozen1317-support geometry evaluated at100/200/400/
800/1200/1600;400/1600 are primary. Single-seed item-bootstrap uncertainty only,
not seed-population intervals. Matrix-positive feature diagnostics freeze local
support orders, separate support/query and requested shots, exclude support and
padding from real queries. Per-feature counts and micro/macro precision/recall
for singleton,2-3,4-7,8+,shared>=2 and original-eligible>=4. Singleton query recall
undefined, never scored as zero. Existing unjudged zeros remain a limitation.

Long pilot launched under caffeinate, sequential fits, one CPU/BLAS thread and
two analysis workers; stage all chains resource gate, prefix gate, training and
all-task/feature/geometry reports. No results claimed at launch. Reproduction
and replication decision policy: CAPACITY_EXPOSURE_PILOT.md. Do not launch four
seeds or other spaces without a separate authorization.

Additional checks: report-only synthetic rendering test passed; pilot suite now
six tests passed7.16s. Generated both learning and all-six-human-family figures
without training or accessing human observations. Real512-dimensional original
scorer smoke passed induction1067queries (maxerror2.384e-7) and qualitative
phenomena7000queries (zeroerror), tolerance1e-5. Real prevalence-stratified feature
diagnostic smoke completed128 episodes including singleton and shared groups.
Protected sources, baseline weights, matrix and embedding hashes unchanged.
Launch verified alive and advancing beyond epoch250 in the128 replay; no main
pilot human results claimed yet.

Full400-epoch replay gate PASSED before extended training: all128-D model weights
bitwise equal to the existing seed0 baseline. Training metric max absolute error
1.7763568394002505e-15 (CSV floating-point serialization); interim200 prefix
serialized metric difference zero. Original checkpoint SHA remains
c7e22453e6ffa0ec4ff7cffb58ffbd716e4b5d1eaf985977396748f5db25770d.
Replayed checkpoint has different metadata/file bytes but identical tensors;
its SHA is separately recorded in training_prefix_parity.json. Continuation
now uses the preserved Adam and RNG state. Visually inspected synthetic all-task
figure: six panels/labels readable, no overlap. Real results are still pending.

### Completed Capacity x Exposure Pilot

All four cells/two1600-epoch trajectories and12 milestone evaluations completed.
Original-scorer checks24/24 passed. Human correlations (induction/similarity):
128/400 .394/.236;512/400 .463/.299;128/1600 .431/.290;512/1600 .457/.305.
Other directions mixed, nonmonotonicity reversal not repaired. Distinguish
human-direction agreement from model argument2 preference and single seed0
released values from historical four-seed averages.

Critical mechanistic result: one-shot shared>=2 held-out query recall11.85%,
11.85%,11.66%,11.66%; prevalence>=4 recall2.26%,2.23%,2.02%,2.02% in same order.
Support recall100% in every cell; low losses/support fit are not broad shared
feature learning. Precision rises97.34%->99.67% while recall does not recover.
Context RDM agreement mixed; dependent RDM improves. No single-cause claim.

Added CAPACITY_EXPOSURE_PILOT_RESULTS.md interpreting frozen outputs without
modifying their manifests. Propose four-paired-seed factorial replication on
V4-B, with512/400 as economical candidate, BEFORE any remaining-space extension.
No replication/sweep automatically launched. Single-seed item intervals cannot
establish seed-general effects. Preserve the negative shared-feature finding.

### Pilot Publication and Feature-Cutoff Interpretation

User requested push plus interpretation, not new training or cutoff selection.
Verified282 report file hashes, all16 checkpoint-snapshot manifests and original
protected sources; tests13 passed6.36s (pilot and capped sampler). Publish code,
tests, figures, original-statistic tables, feature diagnostic/item predictions,
docs and LFS archive containing all16 model exports/Adam/RNG states plus raw
behavioral exports. Exclude diagnostic profile weights, process logs/launch and
regenerable probe caches. Inventory documents dependencies and absolute-path
limitations. No feature matrices, training settings or historical results changed.

Read-only matrix census:12434 features,17691 positive cells;10070 singleton,
1874 with2-3 positive rows,490 with>=4. Singleton task proportion80.9876%; effective
one-shot90.4938%. Different singleton IDs for the same object have identical
context inputs, making perfect feature-ID classification impossible regardless
of width; this is an inference from the architecture, not a new measured causal
effect. Source-only zeros are unjudged elsewhere. Joined saved candidate IDs to
feature_text: `It has a roof` only carriage-positive, `It has tusks` only elephant
in this matrix. A singleton need not be a truly unique property. No labels edited.

Counts for possible minimum2/3/4 cutoffs:2364/910/490 features. Minimum3 is a
task-grounded compromise (two support positives leave one positive query), not
an optimized human-benchmark threshold. Proposed only, NOT launched. Capacity
pilot does not eliminate all exposure hypotheses:1600 unfiltered epochs still
provide6.35x fewer expected episodes/feature than400 filtered. Full retrained
human baseline also has original-model gaps; not all differences identify LLM
feature failure. Recorded these distinctions in the pilot interpretation doc.

### December 7: Prevalence Histograms and Feature Maps

User requested distributions, inspection of one-off features, clustering/PCA.
Added plot_feature_inventory.py and read-only report
semantic_retraining_feature_inventory_20261207_v3. Histograms compare raw350
generation, judged350,293 release rows,280 unique source identities and original
human293 before its feature-prevalence filter. Separate applicability PCA and
TF-IDF/LSA lexical maps; no training, new labels, API calls, threshold selection
or historical artifact changes. Existing offline sklearn/persistent plotting
dependencies only; no sentence-embedding package/model installed or downloaded.

TDD RED missing module0.77s; GREEN4 tests4.50s, repeated1.72s, covering histogram
accounting, singleton/pattern identity, PCA observations/reconstruction, joins,
lexical determinism and preserved negation. Plot source/output hashes recorded;
visually checked PNGs. Preserved v1/v2 display drafts, v3 fixes legend/inset and
lexical label overlap without changing scientific inputs or projection values.

Findings: raw350 V3.1-B84.34% singleton; judged35084.16%; current29380.99%;
human293 before prevalence filter45.78% (different elicitation and rater rule).
123 current singletons were shared at350;9947 already singleton. The10070
singleton descriptions occupy267 exact patterns; whole12434 inventory1713
patterns. This does not prove descriptions are synonymous. Existing row reuse
changes prevalence:280-source sensitivity10553 singleton/436 passing>=4, versus
10070/490 on293 rows. No mapping or prevalence convention altered.

Applicability first2 PCs explain2.36%; original-cutoff refit8.32%. Separate axes,
low-dimensional views not natural-cluster evidence. Lexical12 groups fitted in
50D, display2D about1.5%; clusters describe wording, NOT validated concepts.
Most groups72%-88% singleton. Saved every description/object/category/projection
and all examples; did not change or merge any. Examples: skateboard noisy/loud
pavement variants; dungarees bib-front variants. Further semantic redundancy
work must not equate identical object support with identical feature meaning.
Detailed interpretation/reproduction: FEATURE_INVENTORY_DIAGNOSTICS.md.

### Feature Inventory Publication

User requested push to main. Publishing final v3 figures/report, complete feature
catalog and projection parameters, code/tests and documentation; omit earlier
display drafts. Verified8 source hashes and19 report outputs. Combined inventory
and capacity-pilot tests10 passed6.44s. No API credentials, live ledgers, training
weights or unrelated outputs included. Historical scientific artifacts unchanged.

### December 7: Provisional V5 Offline Semantic Consolidation Feasibility

User requested full350-object V3.1-B/V4-B embeddings, exhaustive and kNN retrieval,
candidate examples, ledger-based adjudication forecast and singleton coverage
opportunities. No paid API calls, feature merges/edits or ISC training authorized.

Used cached all-MiniLM-L6-v2 revision c9745ed1d9f207416be6d2e6f8de32d1f16199bf,
384D,float32,L2,CPU1thread.15,145 unique descriptions,10.56s encoding, no truncation.
Exact model/file hashes and library versions saved. All optional dependencies
recovered from existing cached pip wheel bodies into isolated /private/tmp
directory; no network/model downloads or base .venv changes. Cached GPT2 supplies
ONLY a surrogate count of actual prompt payloads, not Luna tokenization.

TDD RED missing v5_semantic_feasibility0.64s; GREEN6 tests0.80s, later8 tests
plus4 inventory tests12 passed2.58s. Covers canonical unordered pairs, exact
blocked search, stable top-k ties, polarity/qualifier/opposition/number/part-term
caution, no transitive coverage, actual payload byte policy, three-prior costs,
read-only ledger with uncertain charges retained.256 direct serialized-payload
tokenization checks per scope zero additive GPT2-count error. Prompts/schema and
bounded prior-response costs saved. Never call these exact Luna tokens.

Full15,145 features share text across V3.1 and V4; do not double-count duplicate
judgments. V4 active14737 after408 zero-positive columns. Exact114,677,940 cosine
comparisons and kNN/token accounting about8s per nonidentical pool. Threshold
.60/.70/.75/.80/.85/.90/.95 pairs196181/64344/38167/22652/12786/6004/1631.
Active V4 k3/5/10/20 pairs30279/50014/100916/204852. All117 scope/config cost and
opportunity rows exported, including threshold x k intersections. No dense917MB
similarity matrix retained; cached canonical pairs plus embeddings reconstruct
requested results. v1 stopped for unavailable parquet engine; complete v2 uses
NPZ and verified prior embedding cache, without changing descriptions/weights.

Ledger read mode=ro/query_only before/after EXACT snapshot equality: cap
87.81508975, settled84.086091875,reserved0.087525375,remaining3.6414725;
468736 jobs (468621 complete,115 abandoned_reserved). No accounting mutations,
reservation releases or new authorization. Historical rates input upper.125/M,
output.5/M; no live verification. Scenario160/200 output tokens,20% escalation,
2% retry; bounds512/700 caps with all escalation/retries. None of all-worst
configs fits remaining balance. Tight one-pass .90 full6004pairs: scenario
$1.03,offline byte-bound$3.22; .95 scenario$.28,bound$.88. Not guaranteed billing
or permission to spend. Original provider-count transactional controls still
mandatory for any separately authorized production.

Cross-object .90 active V4 raw2152 singleton opportunities; caution-screen1729
of12403(13.9%);318 can conditionally reach>=4 with ONE partner. Not verified
equivalences, not total semantic recall bounds. Disjoint conditional illustration
14737->12142 features,12403->9729 singletons,584->612 >=4 features IF every
chosen edge confirmed. No transitive clustering, canonicalization or matrices.
Examples: venomous/not venomous cosine.913; warm/cold weather.964; fast/veryfast
.977. Likely paraphrases also occur below.80. Lexical guards have false positives
(cannot-fly/flightless), so high scores/guards cannot authorize automatic merges.

Base report semantic_retraining_v5_feasibility_20261207_v2, separate preserved
interpretation_v1 with13 illustrative assistant interpretations (NOT gold/Luna
labels), conditional scenario counts and source manifests. Verified13 sources/
31 base outputs and11 sources/3 interpretation outputs; figure visually checked.
Repro/dependencies/caveats: V5_OFFLINE_FEASIBILITY.md. No paid pilot, merger or
training follow-up launched. Current outcome: computationally feasible and cheap
for tight retrieval, but semantic yield and budget worst cases remain unresolved.

Final validation: cached-wheel recovery utility tested with synthetic compatible
wheel plus missing-package failure; combined13 tests passed2.14s, saved under
semantic_retraining_v5_feasibility_validation_20261207_v1/offline_tests.json.
Recovered18 pinned real wheels without network or installation; reproducible
offline requirements/bootstrap utility saved. Full-inventory k3/5/10/20 counts
31106/51409/103751/210567 (distinct from active-only V4 counts above). Real100-pair
cosine spot-check maxerror1.221e-15; canonical cache has no self/reciprocal
duplicates. Completed main replay verified original sources, embedding cache and
all31 outputs; separate interpretation manifests also verified. No cognitive
behavioral improvement inferred; no paid calls, matrix edits or model training.

## 2026-12-07/08: Full350 V3.1-B Offline Consolidation Comparison

User authorized one public NLI weight download for local-only inference. No
paid API calls, human annotation/review, or ISC retraining. Original source
matrices, results and iscci_validation/consolidation.py remain unchanged.
Scope:15,145 descriptions,350 objects,7000 responses,20 slots/object,62251 raw
mentions. Existing counts and binary matrix reconstructed exactly before use.

Reuse original profile/neighbor/UnionFind/all-cross-pair/assignment/counting
functions. Important audit: unconditional lexical-signature unions strip
can/usually/etc and bypass cosine/profile gates. Preserve literal proposals as
audit-only; numeric literal reference11466features,81.8%singletons,rho.3752.
Final-policy audit flags2532 unsafe internal pairs, not necessarily2532 proven
semantic errors. Safety-repaired original reference is explicitly not exact
literal behavior. Add strict .85/.50 all-pair control to isolate profile gate.

Cached MiniLM384D reused, revisionc9745ed1d9f207416be6d2e6f8de32d1f16199bf.
Independent tokenizer check: all15145 raw vs lowercase/whitespace-normalized
phrases exactly same token IDs. Original full350x2541 semantic reference uses
approved full-target parser;37683positive cells;355 auxiliary dimensions excluded.
No reduced293x385 reference or behavioral validity claim.

Public cross-encoder/nli-deberta-v3-small pinned revision
fa2804872c3b4bd748f38c0185cc85775361e735,softmax labels contradiction/entailment/
neutral,CPUfloat32,4threads,batch32,no truncation,no remote code. Embedding>=.80,
both-direction entailment>=.90. Initial8644pairs/17288directions;256directions
1.3145s,peakprocessRSS1.0915GB at that point,88.77s extrapolated not measured
fullruntime. All probabilities/model hashes saved; later stricter guards reuse
cache,zero new inference. No spending ledger mutation.

Exploratory safety iteration preserved every version: v1 exposed steel/metal,
big/long-tail and in/on-water mergers;v2 conservatively protects material,
degree/dimension,location,tense;v3 additionally protects and/or/if/etc after
NLI high-confidence logical-counterexample audit. No human RDM optimization.
Lexical guards and NLI remain fallible; do not treat provisional matrices as
verified norms. User asked no manual-review requirement; none introduced.

TDD RED missingcomparison0.66s ->11GREEN3.29s. Specificity RED0.10s ->24GREEN
3.45s; independentaudit RED0.20s ->36GREEN2.95s; logicalRED0.11s ->42GREEN3.60s.
Tests cover polarity/modality/qualifier/logic/specificity,profile gate,all-pair
nontransitivity,bidirectional NLI and participant dedup. Focused suite only.
No change to frozenbase wrappers during execution; newversion wrappers retain
earlier results. Independent full-data audit checks15238 internal memberpairs
across8conditions,all NLIcluster memberpairs independently accepted,baseline
counts/provenance and all source/output hashes.

Final v3 results featurecount / singletonfraction / human featureRDM Spearman:
unchanged15145/.8434/.3611;originalsafety13135/.8280/.3721;
strictprofile13591/.8350/.3618;embedding.80:12096/.7941/.3751;
.85:12873/.8129/.3717;.90:13719/.8251/.3698;.95:14512/.8347/.3623;
NLI12715/.8106/.3715. NLI removes16.0% dimensions but10307singletons remain.
Of2591NLIaccepted>=.85 pairs,967profile<.5 and680profile0. Excluding original
lexicalmatches:1326pairs,507(38.2%)profile<.5,399(30.1%)profile0. Supports
cross-object paraphrase suppression hypothesis,not a dramatic sparsity solution.
Strict.85profilevsno-profile difference718dimensions,rho.3618->.3717.
No claim of significance,semanticequivalence guarantee or behavioral improvement.

Every condition saves assignments,participantcounts,presence,responseprovenance,
original-cutoff sensitivity. Primarycount>0 matches current fullinventory;no
prevalencefilter. Secondarystrictparticipant>3/object>3 kept separate. Counts
dedup participant/object/cluster;all rawmentions retained with counted_once.
New combinedpresence is union of observedmentions,not new applicabilityjudgment.

Final report/artifacts: semantic_retraining_v5_consolidation_20261207_v3;
independent literalreference/safety audit: same reportname plus_audit_v1.
Comparison/prevalence PNG/PDF and all memberclusters/metrics saved;comparison
figure visually inspected. Reproduction/dependencies/caveats in
V5_CONSOLIDATION_COMPARISON.md. Authoritative command:
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
MPLCONFIGDIR=/private/tmp/iscci-compression-mpl .venv/bin/python
ISC-CI_LLM_validation/v5_consolidation_comparison_v3.py
Repeat with --audit for independent checks. Inherited autogenerated report
prints base-v1 command;use v3 command above for finalguard policy. All thresholds
fixed before comparison;guard extensions based on semantic counterexamples.
No automatic paid judging,condition selection,or ISC follow-up launched.

## 2026-12-08: Publish V5 Offline Results

User requested pushing the completed comparison to the repository. Include the
V5 feasibility/consolidation source dependencies, focused tests, documentation,
reports, figures, and audit tables. Package completed artifact revisions and
cached embeddings/NLI probabilities in the Git LFS archive
inputs/v5_offline_consolidation_20261208_outputs.tar.gz. Exclude downloadable
NLI model weights, Python environments, and incomplete feasibility runs.
Keep original scientific outputs and manifests unchanged; publication/extraction
commands documented in V5_CONSOLIDATION_COMPARISON.md. No new scientific runs,
paid API requests, or training authorized or launched for publication.

## 2026-12-08: V6 Completion Cost and Feasibility

User requested offline neighbor completion (A) vs feature-first applicability
(B) cost analysis. No paid/API/provider-count requests,matrix edits,merges,
training or budget changes. Reviewed existing counts,prompts,token utility,
source judgment records,original350-object identity metadata and frozen V5.
All7 completed V5 variants plus rawV3.1B included;primary raw andNLI V5.

Pricing official model page checkedread-only2026-12-08:
https://developers.openai.com/api/docs/models/gpt-6-luna
input.10/M,cachewrite.125/M,cached.01/M,output.50/M matches existingconfig.
Retain conservative.125/M input and.50/M output,no discounts. Future prices,
capabilities and exactprovider counts remain toverify before production.

Ledger readonly exactbefore/after: cap87.81508975,settled84.086091875,
reserved.087525375,remaining3.6414725,jobs468736,115abandoned_reserved.
No liability released,no new spending authorization. Existing496 explicit
score0/noaudit Bsourcecells all overlap sourcegeneratedpositives;reportconflict
instead of silently pruning/reclassifying. Unknownoutsidegeneration remains
unknown. Consolidatednegative requires allmembersverifiednegative. Allfuture
candidates exclude assignedpositive ORverifiednegative;no manufactured labels.

Objectembeddings cachedMiniLMrevisionc9745ed1d9f207416be6d2e6f8de32d1f16199bf,
350x384 CPUfloat32 L2,originalname+category and name-only sensitivity. Both
encoded.535s,no truncation/network/generatedfeatures/humanjudgments. Exact
350x350 cosine,directedk5/10/20/50 stableties excludeself. Mean neighboroverlap
name/categoryvsnameonly46.9/46.8/45.0/57.5%;retrievalaccuracy unverified.
Preserveall original IDs plus automated identity notes/uncertainty in prompts.

A candidates unionneighborfeatures,exclude known,dedup object-feature cells,
savepackedmasks. Rawk5/10/20/50:87692/169206/326662/805020newcells;
NLI:77097/147384/281077/690432. Raw5,279,757 eligiblemissingcells;
NLI4,431,460. These are opportunitycounts,NOTpositiveyield or semanticrecall.
B full350,25/50/100/categorypartitions;all/ge2/ge4/stratified100 scopes;
one/threeinitialjudges. Categories13groups19-32objects. Pilot5strata1/2/3/4-9/
>=10,roundrobinfixedseed20261208. A pilot100intersectsneighborpool;B covers
all350 forselectedfeatures. A1/10/25/50-featurebatches and bothviews plus pilots;
total1344configs. Repeatedjudges nevermultiply uniqueassociationcoverage.

Actualproposed Responsespayloads use frozennewA/B/adjudicationprompts and enum
statusespositive/negative/uncertain. ExplicitallrequestedIDs schemaandvalidator;
missing/duplicate/foreignIDs areerrors,nevernegative. A usesrequest-localshort
featureIDs mappingbacktooriginalIDs;BoriginalISCIDs. Preservealiasesandqualifiers;
conflictingprovisionalaliases orambiguousidentity shouldremainuncertain.
Complete synthetic alluncertain outputs aretokenfixtures,notjudgments.

Reusebuild_payload,count_payload,ledger_snapshot andcachedGPT2surrogate.
Exactbytebounds(UTF8 actualpayload+256framing);surrogateinputactualschema/user
andprompttext,NOTLunatokens.232directpayloadchecks zeroadditivebyte/GPT2error.
ExpectedoutputsyntheticJSONtokens+256reasoning;capJSONbytes+1024reasoning.
Outputcapscaleswithcells;old700insufficient. Expected20%percelluncertainty/
disputes ->wholebatchadjudicationprob1-.8^n(independencescenario),plus2%retry
bothphases. Dependence-sensitivealternativebounds exported. Upperallbatches
adjudicated,maxpriors,cappedoutput,andonepossiblechargedretryeachphase.
No doublecountreasoning or assumedcachehits. Same-modelthreecalls maybe
correlated,notprovenindependent. Futureliveprovider schema/countneeded.

Onejudge,A25 NLI k5/10/20/50 expected2.97/5.62/10.65/26.07;
upper20.42/38.49/72.85/178.09. Raw3.33/6.37/12.25/30.08 expected.
B50 all/ge2/ge4 NLI167.27/31.68/8.16 expected;
upper1086.97/205.89/53.01. Raw199.21/31.20/7.86 expected.
NLIthreejudge k10A25:11.49expected/77.89upper;B50all343.26/2215.29.
FullNLI B350/25/50/100/categoryexpected132.67/207.19/167.27/149.97/201.49.
Full350surrogateinput21548exceedslegacy16000ceiling;B100max6740 fitsby
surrogateonly. No change tocontroller/inputcaps. FullB100 conditionalcheaper
scaleifpilotlistvalidityholds,not assumedidentical toatomicjudgments.

MVP A100,k5,A25onejudge NLI1712cells,expected.1584/upper1.3882.
PRDB100features B50 onejudge35000distinctcells expected1.3157/upper8.5496;
three2.7000/17.4244,notremainingbudgetsafe. SeparateB10firststep3500cells:
one.1315/.8547;three.2699/1.7419. NLI A100one+B10three combinedupper3.1301
fitsremaining3.6415 forONEinventoryonly;notlaunched orauthorized byestimate.
Thiswouldbesmoketest/mechanisticpilot,notpoweredaccuracyvalidation.
ScaleconditionalA k10-20batch25,50ifvalidated;B50then100ifvalidated.
Scopege2cheapbutcannotrecover singleton-sharing;A missesnonneighborpositives.
Atmatchedcoveragecostsnotdramaticallydifferent;Acheapertotalasksless.

TDD REDmissingmodule0.63s;invalidresponseexceptionRED;GREEN7tests.57s.
Extendedpayloadquotes/aliases,knowncellunion,correlationbounds10passed.46s.
PlotfilterRED.51s->11GREEN.65s. AuditRED.47s->13GREEN.62s. ExistingV5/V6
regression53passed2.04s before twoadditionalaudit tests;finalcombinedbelow.
Fullanalysis230.84s,peakRSS954,761,216bytes. Runtime/throughputcolumns include
request-rate lowerbounds and10s/16worker scenarios,notmeasuredAPIperformance.

InitialV1startup interruptedbeforecompletedresults;V2optimizesrawBoolean reuse
and addsA pilot/dependence sensitivity. V2alloutputs preserved. Mainfigure mixed
pilot/fullApoints;separate_review_v1correctsfilter withoutoverwritingexisting
results. Independent_audit_v1 expandedtokensreproducecosts forall1344rows,
64packedmasks/counts/monotonickchecks,131source/outputhashes,unchangedledger.
Figurevisuallychecked. DocsV6_COMPLETION_FEASIBILITY.md includesrepro/pilots.
Authoritativereport/figure:semantic_retraining_v6_feasibility_20261208_v2_review_v1.
Baseartifact/report:semantic_retraining_v6_feasibility_20261208_v2.
No paidpilot,featurecompletion,thresholdchange,orautomatictrainingfollowup.

Final combined focused V5/V6 suite:55 passed2.46s. Completed-main replay
verified all frozen source/output hashes. git diff --check clean. No live
provider counting,collections,ledgerwrites,scientificmatrixchanges ortraining.

## 2026-12-08: Authorized Full-K10 Luna Collection

User changed the proposed100-feature pilot to fullK10,oneinitialjudge,first
cap10 thenincreasedto15 totalfornewrun(not15on topof10). UseNLI-consolidated
V5,350objects,12715features,147384frozeneligibleobject-featurepairs,
6063batches<=25features,nofeature subsampling. Scopeexplicitlydisclosedto user.
Same pretrainedname/categoryneighbors,prompts,modelgpt-6-luna,providerdefaults,
lowreasoning,standardservice. Anyuncertainprimarycell triggers onefullbatch
same-modeladjudication. No3judgepanel/nohumanreview/noISCtraining.

Implemented v6_completion_collection.py reusing HostedClient,providerinputcounts,
parse_api_response,Journal/amend_cap,ledger_runtime,credentialloader,atomicJSON.
ScopedJournal adds durable runlimit/jobmembership/network-quarantine tables to
the existing authoritative shared ledger. Reservechecks globalcapANDrun15
underoneexclusiveSQLtransaction;concurrentinstances cannotoverspend. Cost/bound
coveringindex avoids rescanningmultiGB requestbodies withoutchangingoldjobs.
Everypaidrequest durablyreserved beforemark_sent/dispatch,receipts savedbefore
settlement;knownreceipt replayfree. Exactprovider counts mandatory;framing256.
Rates.125/Minput/.50/Moutput reconfirmedofficialpage2026-12-08;reasoninginoutput.

Atmostoneadditionalphysicalrequest per primary/adjudicationphase. Invalid/
truncatedcallsretainreceipts;recognizednetworkuncertaintiesretainfulloriginal
reservationandexplicitboundedquarantineaudit. No thirdattempt. Missingprovider
usage/modelidentity/tier/envelope mismatchesstopadmission,includingcachedfatal
responsesonresume. Freeinputcountattempts<=3. Omitted/duplicateIDs invalid,
nevernegative. Pendingadjudication remains pending;failedprimarymissing.

Budgetamendment completedwithstandalone7.3GBSQLitebackup;old468736jobs' hashes
identicalbefore/after f9d517c6760ac6c2eca64972a607222757a8a09fc78cc0375bf28f7a363b6c4d.
Oldcap87.81508975,new99.17361725=oldsettled84.086091875+reserved.087525375+15.
No historicalreservation released,nooldrowreset,nosecondspendableledger.
Amendmentreference inpreparedv1/budget_amendment.json. A pre-live resume
regressionrequiredv2 sourcefreeze;v1hasNOpaidjudgments. V2uses sameamendment
andallowance,notanother15. Defaultoutputsemantic_retraining_v6_k10_collection_20261208_v2;
activeSQLite/receiptsoutsideBoxunderexistinglocalledgertree.

TDD:collectorREDmissingmodule.19s->5GREEN.57s;extendedreplay/fatalidentity/
timeoutliability/no-dispatchbudgettests9GREEN.56s. Smoke-resumeRED1fail9pass
.63s->retainimmutableoriginalsmoke-costsnapshot onfuture resumes. Final
collector+feasibilitypreflight20passed.55s beforelive. Separateofflineanalysis
v6_completion_results.py RED.63s->combined12GREEN1.83s;strictnewpositive-only
union,preservestatecodes(negative/uncertain/missing/unjudged),rejectduplicates/
unknownIDs/overwriteoforiginalpresence. Avoidoptional tabulate dependency.
BackgrounddriverRED.08s->combined14GREEN1.68s;samecollectorandscope,offline
summaryonlyaftercompletion,nopaid-experimentfollowup.

Smoke12completebatches,22paidrequests(includesadjudication),.00849125accounted
USD,0failedbatches. FullK10automaticallycontinued. Liveworkers8->16 via
drain/replay;atfirstcutover90batches176completedreceipts.06538USD,noheldcalls.
Sameprompts/settings/ratecap,budget/IDs,no duplicatecharges. Laterdetachedsame
runforlongoperation at374batches683completepaidreceipts,.25995825USD,
noactiveuncertaincharges. Nativebackgroundlauncher recordsPID/log andwill
generateofflinecoverage/prevalence/human-featureRDMfiguresifcollectioncomplete.
Notclaimedfinished. Capcoversallsmoke/production/adjudication/retries/liabilities.

Fullscopeparallelcollectionis exploratory;model labelsnotverifiedgroundtruth.
Do notclaimmissedpositiverecallwithoutoutside-shortlistaudit. Originalmatrices
untouched;onlynewpositive-presenceunionandexplicitstatecodematrixsavedfor
descriptives,nocompletegroundtruth/traininghandoff. Newreportplanned
reports/semantic_retraining_v6_k10_collection_20261208_v2. Workflow,repro,
budgetpolicy,andbackgroundcommandsinV6_K10_COLLECTION.md. Livecollectionnot
automatically retriedafterfatalaccounting/safetyhalt;partialreceiptsresumable.

Final combined focused regression69passed2.72s;gitdiffcheckclean. Detached
jobPID39935 verifiedprogressingafterlauncherreturned,notmerelyspawned:
474/6063batchescompleted,0failed,.320495375settled+.016793625reserved at
lastprogresscheckpoint. Notfinished;fullscope147384associations and15cap
unchanged. Backgroundworkerstatuscollecting;no training or matrixoverwrite.

## 2026-12-08: Full-K10 Collection Completed

Verified background_status stagecomplete,collection_complete true,summary_exit0.
All6063batches complete,0failed,147384candidateassociations explicitly evaluated.
10570paidrequests includinginitial/adjudication/retries,allsettledcomplete;
runaccounted4.009209375USD,reserved0,10.990790625remaining of15 allowance.
No further collection authorized or launched from the unused budget.

Finalstatuses:50495positive,85272negative,11617uncertain,0missing. Uncertain
assignmentsremainexplicit,notnegative. 110856cellsinbatcheswithadjudication.
Positivepresenceunion18790->69285cells;7988featuresgainobjects. Singletons
10307->4495 (81.06%->35.35%);5812originalsingletonsbecomeshared.
Features>=4objects620->5109. Same12715featureinventory,350originalobjects.
Human350x2541 rawfeature-RDM Spearman.37152294->.60606764,
Pearson.58933206->.91918033. Descriptiveinputgeometry only,nottrainedISC/ISC-CI
behavior or independentvalidationofLuna labels. Neighborretrieval itself imposes
semanticstructure;nooutside-shortlistrecall estimate or unique causalclaim.

Report/figures andexplicitstatecodes saved in
reports/semantic_retraining_v6_k10_collection_20261208_v2. Frozenreportmanifest
complete;originalmatrixhash96ae3ceeca9d2cc3614c62dd7a23ba4fbed2d1a5ca116b94ac1e905585b24420
preserved. Nooriginalmatrixoverwrite,noISC/ISC-CItraining,noextraAPIexperiment.

## 2026-12-08: Publish Completed V6

User requested pushing completed V6. Include feasibility and paid-collection
code/tests/prompts,documentation,all completed reports/figures/state tables,and
Git LFS archiveinputs/v6_completion_20261208_outputs.tar.gz. Archive includes
the stopped run's10570rawreceipts and localunitresults plus read-only per-run
accounting extract. Exclude liveauthoritativeledger,7.3GBhistoricalbackup,
credentials and Pythonenvironment. Do not resetcaps,releaseunusedauthorization,
restartcollection,orchange frozen scientific outputs for publication.

## 2026-12-08: Full V6 Modeling Pipeline and Publication Authorization

Implemented the attached full-pipeline PRD in a new versioned study:
`artifacts/semantic_retraining_v6_training_20261208_v2` (under validation).
Three conditions (V5 NLI, V6 K10, constrained random additions), four seeds;
12 original ISC 40-epoch runs and 24 matched ISC-CI 400-epoch runs, with
projected feature prevalence cutoffs >=4 and >=1. Historical models remain
unchanged. No paid API requests or additional labels.

All 12,715 canonical descriptions reuse existing exact automated 33-class
task labels. Preserve 544 member-label conflicts, 5,075 uncertain canonical
labels, and 180 out-of-inventory flags. Random additions preserve both domain
and projected margins, including retained-feature inventory row margins.
The constrained swap chain changes 31.7% of added edges; do not claim an
independent uniform random graph. Raw RDM correlations are .372 V5, .606 V6,
and .617 random; these are not behavioral validation.

TDD RED: missing data/evaluation/report/publication modules and a failing
retention-stratum margin test. GREEN: 12 focused new tests passed in 3.65s;
full new-plus-existing capacity/rare-feature preflight: 25 passed in 4.13s.
Tests include exact native ISC and ISC-CI training parity and null margins.
Stage1 profile: 2.124 seconds/epoch with diagnostics, 1.43 GB peak RSS;
profile weights discarded. Stage2 profiling occurs before longer training.

Launched existing local-only controller PID 54897, two concurrent workers:
`.venv/bin/python ISC-CI_LLM_validation/run_v6_full_study.py --background --workers 2`.
Confirmed two Stage1 jobs completed; remaining jobs/evaluation still pending.
See controller_status.json, controller.log, status.json and logs/ in output.

User subsequently explicitly authorized uploading the new checkpoints and raw
predictions ("Yeah, go ahead and upload those."). Queue publication only after
the existing controller completes training and both validated result reports.
Do not launch duplicate training or modify frozen scientific sources. Publish
via `python -m semantic_retraining.v6_training_publication` with validation
directory on PYTHONPATH; helper checks source/report hashes and all 36 final
checkpoint markers before committing/pushing main. Archive excludes credentials,
live ledgers, and intermediate ISC-CI optimizer checkpoints. Any controller,
validation, archive-size, or Git-history failure stops publication, not bypasses
the checks. This entry records authorization, not a claim of completed upload.

## 2026-12-08: CPU Control-Evaluation Recovery (No Retraining)

All 12 Stage1 and 24 Stage2 jobs completed. The controller then stopped in
`luna_control_learning._run_one` on its initial size prediction: the original
`data.make_behavioral_experiment_training_data` auto-allocated MPS tensors via
`set_torch_device()`, but `make_control` explicitly constructed a CPU model.
The same auto-selection affects `make_full_distractor_training_data`.

Added `semantic_retraining/v6_training_recovery.py`, leaving every frozen
scientific source and its original hash manifest unchanged. A scoped device
selector patch allocates original control stimuli on CPU, then restores the
selector. Native original data generation, transfer, optimizer, scoring,
settings, and completed checkpoint files are unchanged. The recovery driver
verifies all completion manifests/files and records checkpoint hashes before
running controls, human evaluation, base report, consolidated interpretation,
and the previously authorized publication. No API calls or new labels.

TDD RED: recovery test collection failed on missing recovery module (1.56s).
GREEN: three new tests passed in 5.23s, including exact native stimulus/RNG
parity for both control factories and restoration after exceptions. Combined
native parity, control, V6, rare-feature and capacity suite: 35 passed in11.70s
(16 existing pandas/pingouin deprecation warnings).

Resumed detached evaluation PID76363 with:
`PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python -m semantic_retraining.v6_training_recovery --background --publish-when-complete`.
Publication is explicitly user-authorized; it remains gated on completed
reports and source/checkpoint validation. Monitor evaluation_recovery_status.json
and evaluation_recovery.log. Preserve the stopped original controller and
publication-watcher records as evidence, not current status. No duplicate
training or evaluation launched. At this entry the active stage is controls;
this is not a claim of finished human results or upload.

## 2026-12-08: V6 Semantic Structure / Cognitive Recovery Follow-Up

New attached PRD preserved as PRD_V6_FOLLOWUP.md. Reference81dce78; historical
training, matrices, predictions, stimuli/scorers and source manifests unchanged.
New roots: artifacts/v6_followup_20261208_v1 and reports/v6_followup_20261208_v1.
Detailed commands/design: V6_FOLLOWUP.md. Experiments1/2 completed before any
new cognitive training. No new scientific conclusions from pending crosses.

Experiment1:58 thematic items x four seeds, native scoring parity1e-5 for
V5/V6/random, saved raw/hub/context/dependent similarities, item logits,
prediction transitions and connecting feature associations. Human majority
favors argument2 on57/58 items; thematic-accuracy change is confounded with
general argument preference. V5 .634 human agreement versusV6 .194 and null.263
are reproduced, not newly tuned. Physical/taxonomic/functional/thematic-relational
groups are explicit fixed unions of automated task IDs, not human annotations.

Experiment2:NOVA pinned f79c0936fbdff695bf7d33d018b050603466b324.787 unique rows,
8202 binary columns,no missing cells; cannot identify a justified extra concept
to reconcile786 title.297/350 exact normalized original-name matches;53 missing,
258/293 direct ISC-CI name matches. No inferred synonym replacements. Matched
structure,RDM,original human similarity and thematic-overlap diagnostics saved.
Raw thematic geometry is not ISC-CI behavior. Full-domain NOVA training blocked
on missing objects and task assignments; no fabricated zero rows/labels.

Offline design:24 cross fits (V5/V6 both cutoffs; human/V6 primary only),four
paired seeds. Intermediate25/50/75% sequence0/seed0 screens plus second nested
sequence raw diagnostics. Five null constructions per type; draw0/seed0 fixed
before observing geometry for cognitive screening. Total6 ISC40 and30 ISC-CI400
fits. No automatic four-seed intermediate extension or best-fraction selection.
Factorial effects report original paper statistic AND human directional
agreement separately with shared paired item/seed bootstraps.

Experiment6:4000 fixed proxy cells, double held-out object/feature partition;
development recall target95%, no test tuning. Local public pinned DeBERTa,
Flan-T5-small and Qwen2.5-0.5B-Instruct completed. Test recall .946/.922/.942;
forward fractions .915/.929/.895. These models save little at high recall.
Local NLI30s,Flan18s; instruction timing saved separately. Unknown/uncertain
labels never binary training/threshold targets. No paid inference for this
benchmark. Outside-K10 generalization remains untested.

Experiment7:freeze100 features by original prevalence x provisional task group,
known inclusion probabilities, all350 objects, K10/K20 masks and sample regions.
700 main requests+48 order/batch checks (35000 unique+1600 repeated cells), one
initial judge and bounded uncertain-batch adjudication. Forecast1.380318USD;
upper8.975651USD including retry of every primary/adjudication request. Pricing
and token assumptions explicitly inherited, not newly provider verified.

User then authorized "yeah i grant a10 dollar limit". Created separate scope
v6_feature_first100_20261208_v1 with10USD hard run cap. Shared existing ledger
cap99.17361725,settled88.09530125,reserved.087525375,remaining10.990790625 before
launch: no amendment/reset needed. All prior spending and abandoned liabilities
remain untouched. Reused ScopedJournal/Caller/durable local SQLite controls;
preserve uncertain charges and at most one replacement per phase. New explicit
authorization/config do not overwrite the frozen uncollected plan.

Paid pilot launched detached PID11194, eight bounded concurrent workers. Checks
completed before main. At last inspection26300/35000 main cells explicitly
labeled, .609105USD accounted including reservations. This is partial progress,
not a claim of full completion. No new matrices or training from pilot outputs.

TDD RED:missing core/diagnostics/classifier/structure/collection modules;
missing encoder identity guard; missing directional factorial metric. Additional
Fortran-order null-sampling test failed (zero additions) and then passed after
using ndarray.flat rather than assigning into a copied ravel. First failed
null preparation matrix/audit preserved in preparation_failures/attempt1;
NO model trained on it. Fixed duplicate density-key report assembly caught
during preparation, before any training. Partial matrices are validated and
resumable; failed preparation is not scientific success.

GREEN:43 combined tests passed in4.53s (native update parity, projection/
identity, nested endpoints/counts, null constraints/seeds, original budget/
receipt replay, exact response IDs, held-out thresholds, factorial pairing,
publication exclusions). Final Fortran null test7passed1.61s and directional
factorial test1passed4.35s. Reproduction commands in V6_FOLLOWUP.md. Training
controller/publication only proceed after target/source preparation and all
offline gates; no paid collection or architecture sweep automatically follows.

### Follow-Up Launch / Paid Pilot End State

Final preflight43passed4.08s. Prepared both nested sequences and all15 null
matrices; exact endpoints/constraints verified, no models used failed prep.
Local training controller launched PID19535 WITHOUT publication after safety
review rejected the combined new-results upload scope. Asked user explicitly
whether this follow-up's checkpoints/predictions/pilot labels may be uploaded;
no reply yet. First two ISC pilot encoders completed. All frozen scientific
sources now remain unchanged; supplementary identity sensitivity is separately
versioned/manifested. No automatic paid collection occurs in the model driver.

Paid feature-first run finished attempts on748 planned units:741 complete,
1adjudication_failed (initial explicit labels preserved),6failed primary batches
after both network attempts.34700 main cells labeled,300 missing (notnegative).
Accounted.764302USD =settled.73537 +uncertain reserved.028932;1175requests,
1159settled complete,16abandoned_reserved possible charges. No third attempts
and no extra paid run. Six missing batches include five forB_4b3273582e26 and
one forB_a4ffd56cca89. Receipt audit confirms TimeoutError/RemoteDisconnected,
not scientific rejection. Offline summary runs separately; partial-data status
must remain explicit. No matrix changes or training from these pilot labels.

Added separate NOVA identity-sensitivity audit: identical words do not certify
identical senses. Original plane=tool; NOVA plane includes AIRSHIP/airport
features. Exclude declared polysemies and unverified original identities from
the strict intersection; initial297-name report remains intact. RED missing
identity module -> GREEN1passed3.16s. Root tabulate dependency was absent in
the no-Matplotlib path; installed tabulate0.9.0 (formatting only), recorded in
requirements-v6-followup.txt. Include that new requirement file when publication
is eventually authorized; no scientific environment pins changed.

### Offline Supplements and Continuing Fits

Strict NOVA audit completed:277 conservative low-ambiguity matches after flagging
9potential-polysemy and12unverified-identity exact matches (one overlap). No old
report or training matrix changed. Initial297-name results remain a sensitivity
analysis only. All public source artifacts are pinned and cached locally.

Feature-first partial-data summary complete, including prompt-direction overlap,
batch/order checks, region/category yields, sampling-weighted conditional recall,
and stratified feature bootstrap. Among2429overlap cells, exact three-status
agreement is.8024; batch/order agreement.9000-.9475. These are not independent
human validity estimates. Weighted recall of observed feature-first positives
byK10+source=.1355, K20+source=.2184; unverified positive yield outsideK20 cannot
be treated as ground truth. Separate unresolved-outcome bounds include ALL
uncertain/missing values rather than treating them as negatives:
K10 .0970-.1676, K20 .1613-.2778. Bounds are not sampling CIs. New missingness
test REDmissingmodule -> GREEN1passed2.13s. Pilot figures saved separately and
visually checked after generation; no paid requests beyond1175.

All6new ISC40 encoders completed.30new ISC-CI400 jobs continue under PID19535.
Only completed checkpoints will be reused; no additional semantic labels,
feature matrices,episodes,epochs or architectures are introduced. A local-only
final synthesis watcher PID29305 waits for the existing controller, then
produces reports/v6_followup_20261208_v1/final_synthesis/RESULTS.md. It corrects
the earlier frozen integrated report's now-outdated uncollected/no-authorization
administrative wording, incorporates277-object identity sensitivity and explicit
partial-pilot missingness, and does NOT upload or dispatch API calls.
Monitor finalization_status.json in addition to status.json. Publication of this
new payload remains pending explicit user approval after safety-review rejection.

## 2026-12-08: Explicitly Authorized One-Time Pilot Retry

User replied "yes go aahead and rety" to the request for ONE additional attempt
on only the six failed feature-first batches. Implemented additive recovery in
semantic_retraining/v6_followup_retry.py; all original partial exports, reports,
receipts, reservations and frozen scientific sources remain unchanged.

Same run scope v6_feature_first100_20261208_v1 and same10USD cap (not10more).
New unique phase authorized_third_primary_20261208 allows at most six new paid
requests, one per exact frozen failed batch. No automatic extra retry or
adjudication; explicit uncertain outputs are preserved. Increase HTTP timeout
90->300seconds for this transport-only retry; prompts, IDs, model, temperature,
output limits and feature sampling are identical. Earlier possible charges
remain fully reserved; no allowance reset, new ledger or shared cap amendment.

TDD RED:retry module missing (0.96s). GREEN:15tests passed2.48s across new retry,
feature-first parser and original transactional budget/receipt tests. Cover
one-call-only dispatch, exact IDs, uncertainty and replacing only missing cells
without mutating the source. Frozen authorization/units/source hashes and test
evidence saved before live dispatch. Reproduction:
`PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python -m semantic_retraining.v6_followup_retry --live`.

New additive artifacts:artifacts/v6_followup_20261208_v1/feature_first_retry_20261208_v2.
Regenerated pilot analyses:reports/v6_followup_feature_first_retry_20261208_v2.
Old partial-data report/figure remains historical, not silently revised. This
approval authorizes retry only, NOT the still-pending upload of follow-up data.
At this entry live requests have started; completion is not yet claimed.

### One-Time Retry Completed

All six authorized calls returned valid exact-ID responses;300/300 missing cells
recovered. Now35000/35000 explicit labels:28575negative,4710positive,1715uncertain,
0missing. Uncertain remains explicit,not adjudicated by additional paid calls.
Exactly6additional requests (1181total this run),accounted.7683235USD under SAME
10USD cap =settled.7393915 +unchanged possible-charge reservations.028932.
No prior liability was released,no spending cap/reset/extra collection.

New recovery status/complete manifest and regenerated2000-draw stratified
feature-bootstrap report completed in feature_first_retry_20261208_v2 and
reports/v6_followup_feature_first_retry_20261208_v2/experiment7_collected.
Old partial exports/reports verified unchanged by their source hashes.
No scientific feature matrices or cognitive weights changed during recovery.

Final report selection updated to prefer a complete recovered pilot only after
its new analysis manifest exists. REDmissingselector ->GREEN4tests passed3.83s,
followed by a warning-as-error import check after correcting a report-string
concatenation. Restarted only the waiting,non-scientific final synthesis watcher
so it uses the new selection; archived original watcher launch record under
finalization_history/initial_partial_pilot. Scientific training PID19535 was
not stopped or altered. Retry approval does NOT authorize GitHub upload.

## 2026-12-08: Completed Follow-Up Publication

After all training,evaluation and final synthesis completed,the user explicitly
requested "please push". This now authorizes publication of this follow-up's
code/tests/configuration,reproduction requirements,36 new final model checkpoints,
item-level predictions,semantic/null/completion provenance,pilot labels and all
completed reports/figures,including the recovered complete pilot analysis.
Previous publication rejection and pending approval are superseded by this new
request,not by the earlier retry authorization.

Validate all report/source manifests and rerun focused/native-parity/budget tests
before committing. Include requirements-v6-followup.txt and the separate
v6_followup_feature_first_retry_20261208_v2 report directory (the original helper
predates these additions,so use an explicit publication file list). No frozen
scientific source/configuration is changed for publication. Archive excludes
downloaded public models/NOVA source files,live ledger,credentials,provider
receipts and redundant epoch optimizer states. Keep initial partial reports and
their recovered successor clearly versioned. No new calls or model training.
Record the final publication outcome only after the remote push succeeds.

## 2026-12-08: NOVA Matched-Domain PRD, Preparation and Cost Gate

New user PRD saved verbatim as `PRD_NOVA_MATCHED.md`; reference commit50d0dc0.
No paid classification authorization is conveyed by this PRD. Previous paid
collection allowances are not automatically reusable. No ledger mutation,
reservation, paid request, new feature generation or applicability judgment.
No new primary ISC/ISC-CI model has trained. Synthetic parity tests only.

Implemented versioned matched-data preparation, exact-label reuse audit,
classification payload/cost forecast, native variable-domain ISC40 and matched
ISC-CI400 training entry points, optimizer/RNG snapshots, all-source seed0
engineering gate, source-bound offline preflight, offline ablation primitives
and frozen grouping/pilot rules. Added `run_nova_matched.py` and
`NOVA_MATCHED_WORKFLOW.md`. Training/evaluation work remains staged, not complete.

Independently reconstructed the conservative mapping from original metadata and
the public NOVA names; recovered277 original ISC objects and228 independently
verified original ISC-CI objects. Checked original size/category targets and
compact277-object name identities against the full original corrected dataset.
Pinned NOVA commitf79c0936fbdff695bf7d33d018b050603466b324; source787x8202,
binary/no missing/no duplicate headers or objects. Paper786 discrepancy remains
unresolved; no arbitrary deletion. Paper provenance: retained human positives,
Flan candidate screening, GPT verification of proposed additions; not every cell
is an independent human/GPT judgment. Paper DOI10.1111/tops.70037.

Stage1 source statistics (277 shared rows, zero-positive columns excluded):
human2460features/29947positives; V5 10239/14634; V6 11252/55128;
V6-Random11252/55128; NOVA6993/202267. Raw human-RDM Spearman:
V5 .38385,V6 .60899,random .62511,NOVA .57679. These are descriptive geometry,
not learned-model or behavioral results; random correlation does not establish
semantic/cognitive validity. Raw prevalence and overlap figure saved.

Frozen behavioral eligibility before consulting historical predictions. Every
support/conclusion/distractor must be in verified228-domain. Retains52/80
nonmonotonicity,41/58thematic,34/50asymmetry,14/41context items. Similarity tools
and weapons exclude70.1% and73.7% respectively. Coverage, retained/excluded human
distributions, missing names and historical models on identical retained items
saved; historical rating mappings refit by CV on retained data. These are NOT
full-domain replications. Frozen subset and source matrices hashed.

Human context cell eligibility remains original human response count>3.
Filtered human325features; NOVA4872. Unfiltered human1036; NOVA6628.
400*1024 episodes gives1260.3 versus84.1 per filtered feature. Human-equivalent
NOVA exposure would be5996.3epochs; only a proposed800/1600 checkpoint sensitivity
is recorded, no extension launched. Original zero padding preserved.

Inherited V6-Random null was matched on the full350 domain, not regenerated here.
Restriction preserves row counts;2626 feature counts change, L1 difference3122,
maximum6. Explicitly label this limitation, rather than claiming exact matched
feature margins or silently substituting a new scientific null. Later NOVA
degree-preserving ablation nulls operate on the matched domain.

Classification:246 byte-exact cached task labels reused;6747 unresolved of6993,
no conflicting reused labels. Saved844 initial request payloads (batch8) using
the existing classifier schema,33-class taxonomy and instructions. No API call.
Actual cached response lengths plus surrogate tokenizer for expected cost;
conservative live-admission bounds plus one replacement/phase for upper bound.
Expected$1.2473324; conservative$9.53159175. Preserve uncertainty, out-of-taxonomy
flags and disagreements. Automated named33 categories do not establish their
numeric correspondence to original human task IDs. A separate proposed$10 cap
must be authorized before implementing/launching paid transport.

TDD RED -> GREEN evidence:
- nova_matched: missing-module RED(.57s) ->4passed(1.55s).
- nova_classification: missing-module RED(.53s) ->2passed(1.51s).
- nova_training: missing-module RED(1.52s) ->2passed(3.84s), exact native synthetic
  updates and bitwise uninterrupted-vs-resumed optimizer/RNG continuation.
- nova_ablations: missing-module RED(.24s) ->4passed(2.13s), nested thinning,
  global/category degree constraints, prevalence and cross-category controls.
- nova_setup: missing-module RED(.66s) ->3passed(2.37s); added missing smoke-gate
  function RED(2.25s) ->combined setup/training6passed(3.54s). Failed/stale
  preflights and changed smoke checkpoint hashes cannot authorize training.
- Combined source-bound preflight:33passed in4.59s, returncode0. Includes existing
  native training parity, evaluation-comparison, capacity and rare-feature tests.

Reproduction commands:
```
.venv/bin/python ISC-CI_LLM_validation/run_nova_matched.py --stage prepare
.venv/bin/python ISC-CI_LLM_validation/run_nova_matched.py --stage classification-forecast
.venv/bin/python ISC-CI_LLM_validation/run_nova_matched.py --stage report
.venv/bin/python ISC-CI_LLM_validation/run_nova_matched.py --stage preflight
.venv/bin/python ISC-CI_LLM_validation/run_nova_matched.py --stage status
```

Manually verified `--stage stage1 --condition human --seed0` (actual CLI uses
`--seed 0`) exits before model construction with incomplete NOVA classification
gate. Status:0/20ISC,0/40ISC-CI. No historical scientific artifacts overwritten.
New artifacts/reports: `nova_matched_20261208_v1`, preparation/RESULTS.md,
classification_feasibility/forecast.json, ablation_plan.json. Original ISC
triplet/control adapters, primary model evaluation/uncertainty/figures, paid
classification adapter, ablation training and final synthesis remain pending;
do not report the entire PRD as completed. No auto-publish or extra experiments.

## 2026-12-08: NOVA $10 Classification Collector, Execution Blocked

After the explicit question about a separate$10 additional NOVA classification
cap, the user replied: "yes go ahead and run with the $10 cap". Prepared a new
classification-only scoped run, nova_matched277_classification_20261208_v1;
844initial batches, uncertain/out-of-taxonomy features alone adjudicated, at
most2attempts per phase. Reuse original schema/validation/combine_labels and
existing Caller/ScopedJournal/durable local ledger runtime. Cached receipts
replay without new dispatch. Uncertain charges stay reserved. Invalid primary
batches remain missing; failed adjudications preserve initial uncertainty.
No generation, applicability judging, model training, or shared cap increase.

Read-only ledger audit: existing shared cap$99.17361725;
accounted$88.951150125 (including all uncertain reservations);
remaining$10.222467125.480487prior jobs,131abandoned_reserved,
480356complete; no sent/unknown/overrun and no shared HALT. Forecast$9.53159175
fits remaining balance. This run imposes its own transactional$10 limit,
without resetting/replacing the ledger or releasing any prior liability.

TDD: test_nova_collection.py REDmissingmodule(.10s), then initial collector plus
legacy budget/replay suite13passed(1.56s). Added scoped$10 preservation and
two-attempt validation tests. Full source-bound preflight38passed(4.47s).
Prepared local classification authorization/config/unit/source snapshots;
verified every initial payload exactly equals its frozen costed counterpart.
No credential material copied into output files.

Two escalated launches of the same command were rejected before process
creation. First rejection attributed authorization to older V6; a read-only
scope audit and second request cited the immediate NOVA-specific question and
user reply. Second rejection still required explicitly NOVA-named trusted user
approval. Did NOT bypass the rejection or run the command another way.
No paid collector process was launched, no new ledger jobs/reservations/charges,
and no NOVA labels were generated. Await explicit user confirmation naming the
new paid NOVA classification run before another execution attempt.

Prepared launch command (NOT successfully executed):
```
env PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python -m semantic_retraining.nova_collection --live --background
```

## 2026-12-08: NOVA Paid Classification Successfully Launched

User explicitly confirmed the NOVA-named authorization request: "yes i confirm".
Escalated execution approved; same prepared collector command launched PID85415.
No workaround to the earlier rejection. Existing$99.17361725 shared cap and all
prior jobs/liabilities preserved; independent run cap$10 remains enforced.
Read-only live ledger monitoring verified16 completed API calls and8 sent,
total scoped accounted$0.0244685 including in-flight reservations. These are API
calls, not16 completed initial batches (some calls are conditional adjudication).
This is an initial-launch snapshot, not final completion or settled expenditure.
No new code/config changes, feature elicitation/applicability calls or training.

Persistent launch record and append-only log:
`artifacts/nova_matched_20261208_v1/classification/launch.json` and `run.log`.
Live scoped reservations/receipts stay in the existing durable local ledger and
the separate NOVA runtime directory. Completed unit results persist in SQLite;
regular exports/status are written every20 completed units and on safe exit.
Do not launch another collector while the recorded process is active.

## 2026-12-08: Completed NOVA Handoff Bug Fix, No Paid Rerun

User requested fixing the downstream failure after collection finished. Root
cause: historical V5/V6 canonical-task CSVs export matrix IDs under `index`, while
the new loader unconditionally accessed `feature_id`. This was not missing
classification data and not a model/scientific failure. Normalize that known
header in memory only for V5/V6/V6-Random; retain exact matrix-column coverage,
uniqueness, integer task IDs0..32, and all provenance/uncertainty columns.
Do not use canonical_original_feature_id as the matrix feature ID.

TDD RED: new complete-handoff fixture reproduced the exact AttributeError,
1failed/2passed in4.78s. GREEN after fix:3passed in4.47s. Test verifies original
label/matrix CSV bytes stay unchanged, cached uncertainty is preserved, and a
wrong legacy ID is rejected. Added offline recovery/status regression tests:
REDmissingnova_handoff(.13s), then5combined tests passed4.53s. Source-bound
preflight rerun after code changes:41passed in6.04s, returncode0.

Real-data require_labels now passes all5 sources: NOVA6993, human2460,
V5 10239,V6 11252,V6-Random11252. Frozen inputs verified. Introduced offline
`--stage finalize-labels` to inspect saved unit results and settled ledger rows
read-only, without importing a paid transport or constructing a journal. Wrote
a separate versioned recovery report/status/manifest rather than replacing the
old840/844 status or failure log. Public CLI status now reports labels_pending0
and label_handoff_ready=true instead of obsolete pre-collection estimates.

Final collection:844/844 batches complete,6993 labels,0missing/failed batches,
3466uncertain,226out_of_inventory.1694settled API requests, total$1.339062,
zero outstanding reservations, within authorized$10. No paid requests made
during recovery, no labels/matrices altered, no primary training launched.
Uncertain assignments remain explicitly automated and uncertain, not verified
human ground truth. Stage1/Stage2 model counts remain0/20 and0/40.

Reproduction:
```
.venv/bin/python ISC-CI_LLM_validation/run_nova_matched.py --stage preflight
.venv/bin/python ISC-CI_LLM_validation/run_nova_matched.py --stage finalize-labels
.venv/bin/python ISC-CI_LLM_validation/run_nova_matched.py --stage status
```
Recovered results:
`reports/nova_matched_20261208_v1/classification_handoff_recovery_v2/RESULTS.md`.

## 2026-12-08: Primary Matched NOVA Training Started

User requested continuing with next steps and training. Added nova_pipeline.py
and CLI train/background/profile-stage1/profile-stage2 commands; reuse existing
fresh-subprocess job runner and lock/resume infrastructure, no paid transport.
Plan:5sources x4pairedseeds=20ISC40fits; each transfers only to its own source,
2prevalencevariants x4seeds=40ISC-CI400fits. No cross-source combinations.

Order: largest-output ISC runtime profile; all5seed0ISC fits; largest-output
ISC-CI runtime profile; all10seed0ISC-CI fits; original scorer parity via smoke;
only then remaining15ISC and30ISC-CI fits. Gate tests execution/parity, not
favorable human agreement. Final marker requires60 complete model manifests
and verifies their checkpoint hashes. It explicitly leaves evaluation pending.
No ablation sweep, exposure extension, new labels or feature judging.

TDD REDmissingnova_pipeline(.13s); GREEN2planning/order tests(2.20s).
Combined source-bound preflight43passed6.37s. Expanded training_sources.json
before any primary fit to freeze native ISC models/data/utils/analysis and
adapter/resume/embedding helpers alongside all matrices and labels. Architecture,
optimizer, targets, seeds and epoch schedules unchanged. Prior recovery report
remains a historical pre-training-code snapshot, not rewritten to mask evolution.

Profile largest Stage1 head V6:277objects,11252semanticfeatures,
4.05693s/epoch with diagnostics (one measured native epoch, weights discarded),
peakRSS1028489216bytes. Worst-head linear serial20fit projection3245.55s;
source-specific convergence/startup/I/O/concurrency can differ. No Stage2 timing
estimate until matched semantic snapshots exist. Source-bound protocol frozen.

Background coordinator successfully launched PID3430,2concurrent fit processes.
Observed real progress: humanseed0epoch8,trueBCE.00447870;V5seed0epoch2,
trueBCE.00287938. These are initial training updates, not completed models or
human-behavior results. Native checkpoint milestones5/10/20/30/40; downstream
resume checkpoints every25epochs. First all-source scorer gate still pending.

Launch/status:
```
.venv/bin/python ISC-CI_LLM_validation/run_nova_matched.py --stage background --workers 2
.venv/bin/python ISC-CI_LLM_validation/run_nova_matched.py --stage status
```
Artifact root nova_matched_20261208_v1: training_launch.json,training.log,
logs/,profiles/,stage1/,stage2/. Do not launch duplicate coordinators. Matched
human behavioral/representation evaluation and original control/triplet adapters
remain separate pending work; training completion must not be called full PRD
completion. No further paid calls or ledger changes this turn.

## 2026-12-08: User Superseded All-Source Retraining, NOVA-Only Started

User explicitly instructed: "let's just train the Nova ones" and reuse existing
non-NOVA models. This supersedes the PRD's20ISC/40ISC-CI matched-domain sweep.
Explained and retained the training-domain limitation: NOVA277/228 versus the
reused historical350/293 models. Common human evaluation items remain frozen;
they do not remove this confound. No request to change scientific training
settings, object identities, labels, prevalence thresholds or architectures.

Inspected exact PID/PPID/process-group/command identities before stopping
coordinator3430 and its same-group children4961(V6-Randomseed0) and6819(NOVAseed0)
with SIGTERM. Native saved checkpoints/curves/manifests and completed Human/V5/V6
outputs remain intact. NOVA had not yet produced a saved milestone. No unrelated
processes stopped. Added primary_scope_superseded.json and blocked old automatic
all-source train/background launch. No scientific artifacts removed or replaced.

Implemented separate NOVA-only execution module/entry point using the unchanged
native fit_semantic, capped-support fit, checkpoint loaders and original scorer.
New artifact/report roots nova_only_20261208_v2.4ISC40 and8ISC-CI400 fits, paired
seeds0..3; filtered>=4objects and unfiltered>=1; same-source only. Seed0NOVA
encoder+two context models and scorer checks gate seeds1..3 independently of
human performance. New gate explicitly verifies1semantic/2context models, never
claims old all-source5/10 gate passed. Completed models reused; valid NOVA native
milestones may copy/resume after source integrity verification. No paid calls.

TDD: missingnova_only_training RED(.11s); GREEN2scope/gate tests(3.16s).
Full offline source-bound preflight45passed6.14s. All original training/label
source hashes verified, new execution protocol separately frozen. Background
NOVA-only coordinator successfully launched PID7675,2-worker maximum. Observed
actual NOVAseed0epoch2,trueBCE.01279021, with no errors in worker log. This is
early training progress, not completed behavioral evaluation. No non-NOVA jobs
exist in the replacement queue. Old multi-condition coordinator is stopped.

Reproduction/status:
```
.venv/bin/python ISC-CI_LLM_validation/run_nova_only.py --stage status
.venv/bin/python ISC-CI_LLM_validation/run_nova_only.py --stage background --workers 2
```
Do not rerun background while current coordinator is active. New logs/weights
stay in artifacts/nova_only_20261208_v2. Historical comparisons and cognitive
evaluation remain pending, not automatically claimed complete with training.

## 2026-12-08: NOVA-Only Human Comparisons and Figures Completed

User requested the comparisons/figures after all4ISC40/8ISC-CI400 NOVA fits
completed. Reused existing34historical condition/variant predictions and trained
models, not the cancelled277-domain Human/V5/V6/Random fits. New analyses use
exactly the previously frozen228-object human trial subset, unchanged original
queries/scoring, simulation seed, five-fold CV measurement mapping and2000-draw
crossed cluster-item/seed bootstrap.13paired primary contrasts. All36behavioral
conditions have4seeds (144condition-seed predictions);12primary condition/variants
receive common named support/query representation probes. Original human
reliability estimated only where original participant data exists. No new
behavioral benchmark, thresholds, paid calls or training.

TDD: nova_comparisons REDmissingmodule(.68s), initial3tests GREEN3.19s.
Added protocol replay regression REDmissingfreeze_protocol3.20s ->4GREEN2.88s.
Original protocol JSON replay rejected tuple/list representation, not scientific
settings. Preserved initial V1 scoring outputs; V2 canonicalizes protocol JSON
and reuses individual prediction caches only after existing exact signature and
output-hash validation. Does not overwrite V1 or change experimental design.
nova_stage1_comparisons REDmissingmodule(.13s) ->1GREEN3.85s. Figure/statistic
helpers REDmissingmodule(.74s), then float-precision assertion corrected with
pytest.approx (no scientific code change);7combined comparison tests GREEN3.18s.
Final full source-bound offline preflight52passed5.97s, returncode0.

Results saved in artifacts/reports/nova_only_comparisons_20261208_v2. All8NOVA
checkpoints passed original item-scorer parity1e-5 on frozen874induction and
4006qualitative queries. Item/trial native predictions persisted before summary.
Historical/new item IDs, human values and paper-selection flags explicitly
validated identical. No full-domain replication claim: NOVA277/228 training,
historical350/293; context retains14/41items (paper-selected13), nonmonotonicity
52/80,thematic41/58,asymmetry34/50. Tools/weapons coverage especially limited.

Point estimates, mean across4seeds (similarity/induction unweighted dataset
means, NOT pooled correlations; full dataset intervals saved separately):
NOVAfiltered:similarity.494,induction.423,asymmetrypaper.565,contextpaper.962,
thematicpreference.921,nonmonotonicitypreference.447.
NOVAunfiltered:.493,.395,.630,.923,.902,.341 respectively.
Humanfiltered:.580,.463,.761,1.000,.671,.510.
V6filtered:.515,.516,.533,.981,.177,.486.
Released:.592,.530,.804,.827,.890,.774.
Do not treat all paper statistics as accuracies or assume higher preference
necessarily means better human prediction.

Important thematic qualification: filtered NOVA directional agreement.896
versus V6 .165 and released.890, but constant argument2 agrees with.97561 of
the retained human item majorities. Nonmonotonicity constant argument2=.96154.
Filtered NOVA thematic continuous Pearson point estimate-.246,
95%crossedbootstrap[-.461,.042];Spearman-.199[-.458,.124]. Released mean Pearson
.312. Negative NOVA point estimate is not a significant demonstrated
anticorrelation; the interval includes0. High directional accuracy cannot be
called recovery of item-level judgment structure. All metrics/figures retained.

Original ISC triplets evaluated without new mappings: all three original mapped
objects required in277domain for each documented mapping variant.133-135/234
items retained depending on variant; historical predictions restricted to same
items before comparison. NOVAagreement.697-.698,Human.660-.665,
releasedISC.647-.652,V6.669. CIs overlap and are broad: no equivalence/superiority
claim. All4variants plotted, no favorable mapping selected. No original ISC
control-learning Experiment2/3 retraining was performed here.

Representation evaluation:1252 identical named contexts (228singletons plus
1024pairs),512context-RDM contexts and128dependent-RDM contexts. Padding and
query indices remapped by identity per model, not assumed to match index228.
Within-model6cross-seed pairs provide descriptive representational ceilings.
Never aligned/averaged hidden coordinates; comparisons use RDMs and scalar
logits. Separately saved raw/semantic direct similarity predictions, NOVA
checkpoints5/10/20/30/40 geometry, native learning curves, held-out query
membership precision/recall by prevalence (singleton recall undefined).
Consolidated table uses common228 raw/semantic geometry; standalone ISC
trajectory/triplet analysis retains277domain.4/5-source geometry-behavior
associations descriptive only, with/without human self-reference leverage.

Produced11 PNG/PDF figures plus summary_table.csv, all36condition uncertainty
tables, paired directional agreement, participant reliability, original ISC
triplet coverage/predictions and full RESULTS.md. Visually inspected overview
and thematic-scatter figures; no label overlap/clipping. Model/source manifests
and unchanged NOVA checkpoint hashes verified after evaluation. No GitHub push
requested this turn. No V7 collection, exposure extension or ablation training.

Reproduction:
```
.venv/bin/python ISC-CI_LLM_validation/run_nova_comparisons.py --stage behavior
.venv/bin/python ISC-CI_LLM_validation/run_nova_comparisons.py --stage statistics --workers 4
.venv/bin/python ISC-CI_LLM_validation/run_nova_comparisons.py --stage geometry
env PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python -m semantic_retraining.nova_stage1_comparisons
.venv/bin/python ISC-CI_LLM_validation/run_nova_comparisons.py --stage figures
```

## 2026-12-08: NOVA Publication Authorized

After completed comparisons/figures, user explicitly requested "please push these
results". Authorizes GitHub publication of this NOVA work: code/config/tests,
documentation, completed predictions and reports, labels/matrices, four NOVA
encoders and eight NOVA context models. Does not authorize further paid calls,
new training, ablations or any cancelled non-NOVA sweep.

Confirmed main with empty initial staging area and HEAD equal origin/main after
fetch. Curated archive excludes credentials/.env, live accounting/SQLite,
provider receipts, public downloaded weights, cancelled non-NOVA weights and
redundant context epoch25..375 snapshots. Includes all requested native semantic
milestones and final context epoch400 optimizer/RNG states. Original scientific
artifacts remain untouched locally. Final reports committed directly for access.

Publication selector TDD REDmissingmodule(.13s) ->3GREEN4.54s. Full offline
preflight55passed7.01s. Completed comparison source/file manifests and12NOVA
checkpoint manifests validated before bundling. Archive builder verifies every
actual tar member's bytes/hash, rejects symlinks, unexpected members and likely
credential strings. LFS patterns added for the archive and compressed reports.
Instructions and member inventory in inputs/nova_20261208_README.md and
nova_20261208_publication_manifest.json. Record remote commit/push outcome only
after GitHub confirms success.

## 2026-12-08: Unified / Expanded PRD, Supplemental Labels and Training

User approved unattended execution of PRD_UNIFIED_EXPANDED.md, category-aware
size/category extension, numeric labels for every object, and $20 ADDITIONAL for
this scope. No human review, null primary labels, new feature generation or new
applicability calls. Original verified assignments stay unchanged. See
UNIFIED_EXPANDED_WORKFLOW.md for full decisions, paths and reproduction commands.

Copied supplied PRD byte-for-byte. Prepared immutable core and label plans under
artifacts/unified_expanded_20261208_v1. Verified original human full-target
values/task IDs/example order fingerprint exactly equals
ed14c0f27d00114198c3506111c269e074894749defe84a364b1155ec6ff00fc.
Original size field is size_for_animal_instrument_dataset, not a universal size
threshold. All277 verified source auxiliary targets retained. Novel labels use
source category/size anchors plus object-specific feature profiles; final numeric
assignments retain confidence, disagreement and inferred meaning/evidence.

NOVA audit787rows/8202columns,331globally empty,7871nonempty. Preserve6993prior
feature labels plus4exact cached labels; collect874new feature labels and510new
object auxiliary records. All complete. New labels are AUTOMATED, not human
validated. Final uncertainty:4037semantic,278out-of-inventory,173size,54category.
No uncertainty-based exclusions from primary training. Separately prescribed
verified-only auxiliary sensitivity masks supervision, not objects or label records.

Budget:expected$.3979890825, conservative upper$11.78176, scoped hard cap$20.
Final accounted$.3401455 across347completed requests; no unresolved reservations.
Shared ledger amended in place99.17361725->110.290212125, preserving prior job
hashes and all uncertain liabilities. Backup and amendment receipt retained;
never reset or discarded ledger. Original API rejects uniqueItems during FREE
counting; no auxiliary paid request preceded failure. Added transport-only recovery
wrapper removing unsupported keyword, keeping original local uniqueness validation,
original prompt/plan/cache and cap. Resumed existing paid receipts, not duplicate
charges. Free repaired-schema count returned8084 bound,7828actual input tokens.

TDD evidence: each new module first failed import/function tests (RED) before
implementation. Core3GREEN;labels3GREEN;collector3GREEN;registry3GREEN plus new
missing-alias-name test RED->GREEN;training2GREEN;evaluation2GREEN;controls1GREEN;
reporting1GREEN;transport recovery1GREEN. Collection preflight19passed1.26s;
transport recovery17passed1.00s. Final training preflight32passed4.33s, including
existing exact native ISC prefix/Adam/RNG resume and ISC-CI prefix tests. Original
source files/scientific configs/results unchanged; only new versioned outputs.

Frozen registry counts BEFORE new primary training:ISC40total40,reuse15,new25;
ISC-CI400total240,reuse16,new224. Original-task control adaptations120total,
24reused,96new. Source/order/target signatures verify seed0matched human/V5/V6
reuse; all4NOVA277 encoders reused. Historical V6/NOVA restricted context reuse
also passes settings,matrix hash,object/feature order and exact embedding checks.
New matched random keeps exact277row/column margins and228feature margins,
K10 structural zeros,V5source positives;202470accepted swaps/388190proposals,
32.39%edge change. No uniform-mixing claim. Completed all3matched-human seed0
native control adaptations as an engineering check before main queue.

Largest-shape profile ISC8.057s/epoch,CI.580s/epoch;2.666GB peak RSS;
18.05GB estimated checkpoint disk,507.9GB free. Primary two-worker forecast8.3h,
conservative16.7h, PLUS control/evaluation/bootstrap costs. Profile weights
discarded, constant-embedding CI timing proxy explicitly identified.

Detached coordinator launched PID70097 (caffeinate parent) with2workers,
one thread/fit. First human277seed1/seed2 epoch005 snapshots observed, confirming
actual progress. Native schedules remain40/400; frozen sigmoid hubs, original
zero padding, capped support sampler and losses unchanged. Native ISC snapshots
5/10/20/30/40; new CI snapshots100/200/300/400; optimizer/RNG retained. Source
manifests/preflight frozen before dispatch. No further paid calls in training.

Behavior/common and per-condition maximum-coverage trials frozen BEFORE new
predictions, including exclusion identities and retained/excluded human
distributions. Existing original scorer, CV mapping and2000crossed item/seed
bootstrap reused. No hidden-unit alignment/averaging. Report continuous and paper
preference statistics separately, with constant argument baselines. Native control
tasks use represented original stimuli and explicit exclusions. NOVA1424selected
human triplets absent from public matrix repository; never manufacture responses.

Training, final evaluations and figures are RUNNING/PENDING, not completed.
Do not treat this implementation or a progressing queue as evidence of recovery.
No results pushed yet for this new PRD; publish only verified completed artifacts.

Reproduction:
```
env PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python -m semantic_retraining.unified_collection --stage preflight
env PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python -m semantic_retraining.unified_collection_recovery --live
env PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python ISC-CI_LLM_validation/run_unified_expansion.py --stage preflight
env PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python ISC-CI_LLM_validation/run_unified_expansion.py --stage run --workers 2
```
Do not start a duplicate live collector/coordinator; locks prevent double dispatch.

Post-launch combined regression run:43passed5.59s across all unified modules,
transport recovery, native ISC training/resume, capacity-exposure, NOVA common-item
comparison and shared transactional V6 collection tests. `git diff --check` clean.
Eight of25new semantic fits had completed at the last observed status update;
the coordinator remained in the semantic phase. No new behavioral results yet.

## 2026-12-09: Completed Training and Evaluation-Only Recovery

User requested fixing the report failure and continuing evaluation. Confirmed
25/25newISC40 and224/224newCI400 completion markers. All40 semantic checkpoint
control jobs completed all3procedures; all40behavioral control fits reached.18
criterion,0capped. Native reporter had generated all control numerical tables,
ANOVAs and figures; it failed only at its final manifest hash because the unified
wrapper omitted controls/protocol.json. Main training_complete.json is present;
evaluation was not complete. No need to retrain any model.

TDD: test_unified_evaluation_recovery REDmissingmodule(.97s); implementation
GREEN3tests in the recovery preflight (11total regression tests passed1.83s).
Recovery rejects summary-only partial output, duplicate/missing seed/measure rows,
and missing original ANOVAs. Validated hashes for all120adaptation records and
source encoder checkpoints, then reconstructed protocol metadata explicitly
POSTHOC from frozen code/registry/completions. Added correct actual-registry scope
note to controls report; original generic V4-only text and numerical files remain
untouched. Finalized controls manifest/status with120actualadaptations, not the
reused routine's unrelated hardcoded168fit count.

New recovery module leaves frozen training, evaluation and reporting modules
unchanged. Calls existing scorer/CV/bootstrap/geometry functions; no training,
new labels or paid calls. Captures all280registered model checkpoint hashes
before evaluation and checks again afterward. Freezes separate recovery
preflight sources; original scientific source manifests remain valid.

Detached evaluation-only coordinator launched through caffeinate, PID1087(parent),
2workers. Log artifacts/unified_expanded_20261208_v1/evaluation_recovery_v2.log.
pipeline_status now says training_complete=true,evaluation_complete=false,
stage=evaluation,recovery=true. End-to-end behavioral conclusions remain pending.

Reproduction:
```
env PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python -m semantic_retraining.unified_evaluation_recovery --stage preflight
env PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python -m semantic_retraining.unified_evaluation_recovery --stage run --workers 2
```

## 2026-12-09: Unified Evaluation Complete and Publication Authorized

Confirmed pipeline_status complete for training and evaluation. All240registered
context checkpoint evaluations,240representation caches and240membership outputs
completed. All64common-item condition summaries,103paired contrasts and60maximum-
coverage summaries completed. Consolidated report and14figures generated. Recovery
verified all280registered encoder/context checkpoint hashes after evaluation.
NOVA expansion did not consistently improve similarity/induction descriptively;
condition-level conclusions require the saved paired intervals, not just means.

User explicitly requested pushing all this work to the repository. Starting main
matched origin/main at1626415; initial staging area empty. Publication includes new
unified code/configs/tests, PRD/workflow/scratchpad, completed direct reports,
label/matrix/registry/probe provenance, new model weights, semantic milestones,
finalCI optimizer/RNG states and controls. Also include3reused matched seed0
encoders omitted by the prior cancelled-sweep publication selector. Reused older
human/V6/NOVA models remain dependencies of their existing published bundles.

Exclude live ledgers/backups/credentials/.env/raw provider receipts, runtime locks,
redundant raw prediction/representation caches and intermediateCI100/200/300
states. These remain untouched locally. Keep final per-item outputs and frozen
probes; caches can be regenerated without training or paid calls. Archive symlinks
are recorded as dependency pointers, never followed. Split regular-file archives
at1GBuncompressed groups to stay below1.9GBGitLFS per-object safety ceiling.
Each archived member's actual bytes are SHA256-verified after compression.

Publication selector TDD REDmissingmodule(.13s)->3GREEN1.83s. Combined regression
49passed6.38s, including native prefix/resume, evaluation recovery, transactional
collection and publication selection. Full checkpoint/scientific source/report/
figure manifests checked before bundling. No new labels, training or paid calls.
Record commit and remote push confirmation only after GitHub reports success.

## 2026-12-09: Phase 0 and Experiment 1.1 Semantic Characterization

Scope is ONLY Phase0/1.1 of mega_prd.md, per the attached execution instructions.
Reviewed the user-added theory DOCX and literature MD, original ISC/CI manuscripts,
verified primary literature and existing results at6563207. Wrote the scientific
specification before implementation. No new cognitive training, behavioral model
evaluations, feature collection, provider calls or later experiments. Small
cross-validated feature-reconstruction regressions are statistical diagnostics.

New version: artifacts/semantic_characterization_20261209_v1 and corresponding
reports. Seven named sources,20domain views,16distinct active analyses. Use
common228 and matched277; full domains separate. Original human context277view
unavailable rather than imputed. Original human numeric task-name mapping unknown;
only exact existing automated description labels reused where possible. NOVA787
detailed category metadata known for277rows only. Preserve uncertainty/provenance.

TDD evidence (all commands used PYTHONPATH=ISC-CI_LLM_validation:.):
- Metrics REDmissingmodule ->8pass/1fail NaN-in-integer-array issue ->9GREEN.
  Exact independent/parity/pairwise-Ising controls distinguish connected information
  from CMI/conjunctions; also category confounding, weighting, duplicates, empties.
- Data projection/content REDmissingmodule ->3GREEN.
- Analysis REDmissingmodule ->3GREEN; random calibrated-triple sampling REDmissing
  selector ->4GREEN. Includes independent/parity held-out reconstruction and
  finite-sample pairwise-null bias.
- Synthesis REDmissingmodule ->1pass/1bad expansion fixture ->2GREEN after fixing
  the fixture (a new unique feature leaves orthogonal cosine at zero).
- Held-out prevalence baseline + completion/publication gates RED2collection
  errors ->5GREEN across synthesis/pipeline tests (2.17s).
- Visual inspection caught an empty comparison figure: saved paired results use
  paper_statistic, not pearson_r. New reversal/nonempty test RED1failed/3passed
  ->4GREEN1.92s after fixing ONLY the new report selector. Original behavior.py
  confirms paper_statistic equals Pearson for similarity/induction.
- Offline preflight initially34GREEN2.94s; rerun after final selector changes.

Measurements: stratified weighted feature pairs, exact object geometry, sampled
feature/object triples, maxent connected information + finite-sample calibration,
spectra, duplicates/correlation clusters, content flags, context compatibility and
query ambiguity, feature-readout additive/interaction/prevalence baselines.
Each figure has its own CSV source. Existing paired item/seed intervals retained;
no network seed treated as an independent semantic environment. No behavioral
regression across the small set of feature sources and no outcome-based selection.

Pre-publication corrections preserved as audit records: misleading initial
independent-environment registry key corrected; lexicographic calibrated-triple
selection replaced by fixed-seed random selection within strata and measurements
recomputed. Initial view diagnostics retained locally but excluded from primary
publication; source snapshots, initial hashes and correction records retained.
Initial empty comparison plot/manifest archived in source_review. No historical
input, checkpoint, report or scientific configuration was overwritten.

Main conclusions are explanatory candidates, not causal findings. V6/random have
exact row/column margins but different local pairwise/category-conditioned entries;
the constrained null moves~24%of all positives and retains all V5 source positives.
Common228 behavior macro Pearson similarity~.528vs.322, induction~.465vs.237.
Balanced calibrated triple residuals do not show V6 reliably exceeding random;
do not claim irreducible higher-order dependence explains that behavioral gap.
Original/unified human actual contexts385vs1528imply~3.97xnominal exposure/context;
content, prevalence and competition remain confounded. NOVA expansion adds no raw
positives among matched objects and leaves restricted raw cosine exactly unchanged.
Thematic arg2 agreement has a strong constant-response baseline, not demonstrated
thematic sensitivity. Proposed at most3diagnostic follow-ups; none executed.

Reproduction (each stage is offline):
```
export PYTHONPATH=ISC-CI_LLM_validation:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/iscci-exp11-mpl
.venv/bin/python -m semantic_retraining.characterization_pipeline --stage preflight
.venv/bin/python -m semantic_retraining.characterization_pipeline --stage all
.venv/bin/python -m semantic_retraining.characterization_pipeline --stage publish
```

Final gate verifies all280previous registered checkpoint hashes, frozen inputs,
all primary view completions, scientific sources and figures/source tables.
Publication includes only new analysis code/tests/config, supplied research
documents, specification/scratchpad, primary reports and a verified artifact
bundle. No paid calls or new models. Record remote success only after push.

Completion evidence:35offline new/regression tests passed2.45s. Final synthesis
execution caught and fixed a newly introduced local variable shadowing in the
prevalence-baseline report paragraph; rerun completed successfully. Final gate
passed with11figures and280preserved checkpoint files. Visually inspected the
framework, higher-order validation and corrected paired-comparison figure; no
empty panels or overlapping labels remain in those inspected figures. No claim
of a higher-order V6/random advantage or unique causal percentage is made.

All11PNGfiles additionally passed nonblank pixel checks. Publication selected
401files,0superseded per-view diagnostic copies and0potential credential matches.
Three CSV trailing-space warnings are original human feature identifiers, not
formatting damage; retain those exact IDs and narrowly configure the new cluster
CSV whitespace attribute rather than strip scientifically meaningful identity.

## 2026-12-09: Experiments 1.2 and 2.3 Experience/Bayesian Analysis

Implemented ONLY the newly attached1.2/2.3instructions, building on76e2e6f.
Reviewed the full PRD,1.1specification/results, original manuscript pp20-26and90-94,
native dataio/model/loss, rare-capping, capacity/unified training, original scoring
and static baselines. Wrote the frozen specification BEFORE new implementation.
No ISC/CI training, new feature judgments, randomized real environments, provider
calls or later experiments. All human evaluation uses existing common228items.

Version: artifacts/experience_bayes_20261209_v1 and corresponding reports. Registry
has54distinct ordered context inventories (actual and projected),256existing
checkpoints across64conditions, and14common-domain source/minimum projections.
Actual full-domain posteriors never masquerade as projected posteriors. Save
complete context/query probabilities for each checkpoint,128actual-sampler and
128uniform-common probes per inventory, exact moments and sampled512triple entries.
Pair matrices are exact; no cubic object tensor is materialized.

Mathematics: merge requested shots into effective a_t(c), including a_1=1for
singletons. Ordered support mass pi*a_t*productX/(n)_t; unordered factor t! cancels
in the posterior. Actual exhaustive real-query BCE optimum equals posterior
membership outside supports; real supports target1,padding0. Queries have Nslots,
including tpadding copies; supports have2slots and2-tpadding. Every real object
appears once per episode across roles: unlabeled full-episode co-presence is
trivial, unlike positive-support co-occurrence and role/loss-weighted exposure.
Manuscript balanced query selection produces a DIFFERENT query optimum; the
membership and loss-optimal variants are named separately. Unsupported support
sizes, duplicates and zero shared hypotheses remain explicit, not negative scores.

TDD evidence:
- Core REDmissingmodule ->5GREEN/1fixture TypeError in permutations(np.int64).
  Cast the fixture's arity to int ->6GREEN. Exhaustive nonuniform enumeration,
  padding, duplicate labels, independent/pairwise/parity, no-compatible contexts,
  manuscript query selection and native argument scorer tested.
- Inventory/MC/bootstrap REDmissingmodules ->9combinedGREEN3.40s.
- Vectorized bootstrap repeats-item parity GREEN; deterministic mechanisms are
  never copied into4pseudo-seeds.
- Missing analytic item-only wrapper REDImportError ->11GREEN3.11s. Native trial
  wrapper rejects legitimate NA; new wrapper preserves item IDs/native score
  parity while exposing exact coverage. No historical scorer changed.
- Original static import REDdependency collision ->5GREEN2.84s after isolated
  original data/models/utils loading/restoration. SCM integration REDinteger
  divide then REDmissing Name index ->6GREEN2.36s after numerically identical
  float inputs and native category schema. No upstream scientific code edited.
- Report/paired-interval selectors REDmissingmodule ->2GREEN2.42s; crossed
  constant-effect interval REDmissingfunction ->3GREEN3.14s.
- Unordered mass/noisy iid duplicates REDmissingmethod ->8coreGREEN1.86s.
  Fixed overly broad rejection of repeated supports in the PRESPECIFIED noisy
  with-replacement sensitivity; all noisy caches recomputed, old versions kept.
- Probability roundoff REDmembership>1 ->9coreGREEN2.27s after bounding mathematical
  probabilities to[0,1]. Recomputed54experience profiles with identical support
  plans. Derived corrected neural losses from saved arrays, not new forward passes.
  Initial diagnostics retained under initial_numerical_diagnostics, not primary.
- Unknown query-ID test REDmissingraise ->18combinedGREEN2.05s.
- Final gate18GREEN2.12s; combined new/1.1targeted regression40GREEN2.50s.

Validation:30,000actual RareFeatureDataset synthetic episodes and5,000each for
full human350and full NOVA787passed six-standard-error+2/M bounds, including query
length/padding targets. Exact enumeration also verifies expected information gain
equals prior entropy minus expected posterior entropy, and manuscript query
selection against explicit context/support/query-class enumeration.

Completed:65,536neural probe rows;290raw deterministic prediction sets (6,930items
each) and290separate CV-mapped prediction sets;2,304primary paired statistic rows;
540sensitivity rows;7gap comparisons;21novel model-disagreement trials;7figures with
source CSVs. All original9similarity/5induction datasets and asymmetry/context/
thematic/nonmonotonicity retained with coverage; qualitative simulations separate.
Strict manuscript singleton and actual three-shot predictions remain unsupported.
Original leaky accumulator and evaluation seed20260804are reused when compatible;
undefined drifts never become accidental argmax choices. Static context drift
extensions are explicitly incompatible. No priors fitted to human judgments.

Main descriptive shared-item macro Pearson differences (exact versus neural):
V6-random similarity+.1938vs+.2065,induction+.2497vs+.2282; unified-original human
similarity+.1096vs-.0514,induction-.0874vs-.0159; NOVA-V6similarity-.0730vs-.0344,
induction-.1965vs-.0427. Full787-versus277NOVA environments give+.0094vs-.0180
similarity,+.0705vs-.0288induction. Restricted-context encoder-only expansion has
zero exact effect but-.0633neural induction; matched-vocabulary encoder expansion
has zero exact effect but+.0649neural induction. Keep those distinct from full
environment expansion. Per-dataset paired intervals, not these macro point means,
govern uncertainty. No unique causal percentages or equivalence claims.

NOVA remains more ambiguous than V6 after sampler correction. The V6/random gap is
already substantially reproduced by exact environmental inference; human-context
and NOVA expansion sign differences point to environment/mechanism interactions,
not a universal environmental sufficiency account. Frozen identity-Bayes risk and
human predictive validity are distinct. Proposed interventions remain unexecuted.

Reproduction:
```
export PYTHONPATH=ISC-CI_LLM_validation:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/iscci-experience-mpl
.venv/bin/python -m semantic_retraining.experience_pipeline --stage all
.venv/bin/python -m semantic_retraining.experience_pipeline --stage publish
```

Final gate passed256checkpoint diagnostics,54inventory completions, all behavior
cache hashes,7figure/source pairs, frozen source/input hashes and the previous
280registered checkpoint hashes. No historical results changed. Publication uses
bounded, byte-verified LFS archives for large arrays/traces; direct reports retain
summary tables, derivations, audit, validation, synthesis, limitations, proposed
trials, figures and manifests. Record remote success only after GitHub confirms.

Publication verification: all7PNGfiles passed nonblank pixel checks; inspected
ambiguity, context-KL, paired gap and diagnostic-trial figures visually. Recomputed
all21proposed-trial neural scores directly with the unchanged original argument
scorer: maximum probability difference1.1920928955078125e-7,tolerance1e-6. Thus
the deliberately extreme seed0diagnostic examples are genuine selected model
disagreements, not query-index errors or representative average performance.
Three bounded archives were byte-verified, total1,986,411,066compressed bytes.

## 2026-12-10: Causal Semantic Environments A/B

Request: implement the next causal stage from attachment
`c6998a38-872c-4a13-86be-4ba9628ccca5`, based on main9809e63. New ISC40 and
ISC-CI400 fits are authorized here; no providers, labels, B5, architecture or
duration extensions. Existing studies and checkpoints remain untouched.

Scientific specification frozen before implementation/outcome screening:
`causal_environments/SCIENTIFIC_SPECIFICATION.md`. New study roots:
`artifacts/causal_environments_20261210_v1` and corresponding `reports/` under
`ISC-CI_LLM_validation`. Source identities, matrix hashes and all planned fits
are in `run_manifest.json`; computational purposes/fit rows are also readable in
`COMPUTATIONAL_MANIFEST.md`.

### RED / GREEN Evidence

- New selection, hard-null constraints and exact information: missing module RED,
  six tests GREEN initially. New sampler validator separately failed its import
  before implementation, then passed its independent8192-draw test.
- Preparation, frozen-matrix integrity and schedule guards: RED import, then GREEN.
- Native ISC and CI prefix/resume tests compare every state tensor with an
  uninterrupted synthetic run, exactly; frozen embeddings also compare exactly.
- Execution manifest: missing module RED, then GREEN; invalid environments cannot
  enter training. Changed checkpoint/source hashes are rejected.
- Hierarchical paired statistics: missing module RED, then GREEN; deterministic
  predictions have no pseudo-seeds and fixed references no pseudo-matrices.
- Swap kernel produces identical matrices to existing v6_training.random_completion
  under identical row/column strata and seeds.
- Expanded final preflight: **55 passed in6.94s**. Output saved in preflight.json.
  One pretraining hash refresh for expanded tests is fully audited in
  `causal_environments/ENGINEERING_REVISIONS.md`; predecessor manifest preserved.

### Validity and Feasibility

Verified common228 original contexts325 and unified contexts1406. Exact prevalence
matching is impossible (maximum171 versus134). Approximate matching uses frozen
exact bin quotas and normalized Wasserstein tolerance. All five A4/A5 independent
candidate pairs pass cross-category, prevalence, degree-distribution and duplicate
controls; earliest three are primary. A2/A3 likewise have three primary draws.

All ten B1/B2 independent candidate matrices pass source-positive, K10 structural
zero, full/nested feature/object margin and row-task/CI-retention constraints,
movement and final-quarter plateau checks. B1 completion movement24.42–24.60%;
B2 23.49–23.75%. These chains are not claimed to be independent uniform equilibrium
draws; independence refers to their RNG initializations. New nulls add row-task
controls beyond the historical random reference, which stays separately labeled.

Conditional information search:16 candidates per draw,5draws. Only one draw yields
a valid high/low information pair, insufficient for three-matrix replication.
Advanced B3-F/B3-O/B4-R: all nine attempted optimizations fail their frozen matching
gates. Failed candidates/diagnostics are retained. These are finite-search
feasibility findings, not evidence of no possible manipulation or cognitive effect.
No invalid conditional manipulation enters neural training.

### Resource Gate and Current State

Primary manifest:24new ISC40 fits,128new ISC-CI400 fits,8exact checkpoint reuses
(four actual V6 and four historical random references). Each new null encoder is
shared between its ISC-only and BOTH branches, not retrained twice. A0/A1 use the
same full-human350 encoder per paired seed, not a mismatching human277 encoder.

Native prefix profiling: A0CI5epochs4.13s; B1CI5epochs1.24s;
B1ISC1epoch3.80s. Peak process RSS1.40GB; estimated retained checkpoints7.21GB;
free disk450.56GB. Forecast6.38h at two workers, conservative12.76h (not a runtime
guarantee). Prefix weights/optimizer/RNG are retained for parity-verified resume.
No scientific completion claim yet: offline screening and the production queue
must finish, scorer parity and final report gates must pass before publication.
Conditional source-inventory replication remains a subsequent validity/resource
gate after the primary human-context comparisons, not an automatically claimed
completed result.

### Reproduction

From project root, using the existing .venv:

```bash
export PYTHONPATH=ISC-CI_LLM_validation:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m semantic_retraining.causal_study --stage preflight
.venv/bin/python -m semantic_retraining.causal_study --stage prepare
.venv/bin/python -m semantic_retraining.causal_study --stage offline
.venv/bin/python -m semantic_retraining.causal_study --stage plan
.venv/bin/python -m semantic_retraining.causal_study --stage profile
.venv/bin/python -m semantic_retraining.causal_study --stage launch
.venv/bin/python -m semantic_retraining.causal_study --stage status
```

Coordinator runs A0/A1 first, writes common-domain reversal interpretation gate,
then trains the fixed B semantic jobs and remaining CI jobs. Every completed model
gets original human item/trial predictions, original scorer parity, posterior/query
diagnostics, and unchanged frozen encoder checks. Post-training analyses reuse
original scoring and clustered bootstrap utilities, cross matrix draws/items/seeds,
report direct mechanism/stage contrasts with Holm adjustments and equivalence
only for intervals contained in ±.05r. Qualitative simulations remain separate.
Automatic final evaluation/reporting is implemented; empirical synthesis and
additional replication recommendations require inspection after completion.

Launch verification: detached caffeinate coordinator PID6974started successfully.
First A0seed0fit progressed through epochs25and50after restoring its safe
5epochprefix. No foreground production process is required for continued work.
One complete reused B0seed0evaluation passed all original scorer-parity checks
and generated all original human item/trial predictions plus256sampler probes.
See `causal_environments/INTERIM_FEASIBILITY.md` for completed offline findings,
conditional-search failures and explicit limits. The complete request is preserved
as `causal_environments/IMPLEMENTATION_REQUEST.md`.

Postlaunch smoke: A0seed0andseed1completed400epochs; A0seed0also completed original
item/trial prediction, scorer parity and probe diagnostics. Remaining paired
reference fits are active. Implementation/interim documentation may be committed
separately as in-progress work; no completed empirical synthesis is claimed.

## Causal Study: Completed Primary Queue And Publication

The primary queue completed all24new ISC40 fits and128new ISC-CI400 fits.
All136context models, including8verified reuses, completed original item/trial
behavioral evaluation, original scorer-parity checks and posterior/query probes.
`complete.json`, `pipeline_status.json` and report `evaluation_complete.json`
confirm computational completion. The final descriptive reports, hierarchical
contrast tables, representation results and comparison figure were generated.
Conditional source-inventory replication and reviewed empirical synthesis are
not thereby asserted complete.

User requested publication. Added a read-only causal_publication module reusing
the existing bounded archive partitioner, exclusion rules and byte-verification
workflow. Publication tests: RED missing module, then2GREEN. Combined current
preflight dependencies and causal tests:57passed in5.48s. Before packaging, verified
frozen training/input/code hashes, all new model completion hashes, all136neural
evaluation file sets, checkpoint-to-evaluation identity, deterministic prediction
cache hashes and final tabular hashes. Visually inspected the generated comparison
figure; no scientific outputs, settings or checkpoints were changed.

Publication includes final ISC/CI weights and final optimizer/RNG states, matrices,
learning curves, item/trial predictions and saved probability arrays. Earlier
intermediate snapshots remain local, explicitly documented, rather than duplicating
all10GBof training artifacts in Git LFS. Four size-bounded archive parts are being
byte-verified; only record remote success after GitHub confirms the push.
See `causal_environments/PUBLICATION.md` for paths and restore instructions.

Archive verification completed:4parts,2,762,666,678compressed bytes,2,842members.
Each archived member was read back and matched to its original SHA256. The
publication manifest retains the complete member/hash inventory and explicit
exclusion/interpretation scope. Remote publication is pending the git push below.

## 2026-12-10: Computational Foundations, Initial Implementation

New request attachmentee26d549-fb3e-4660-9252-61803bc6d558, based on published
73f45d2. Reviewed mega_prd, the supplied literature synthesis, existing native
training/scoring adapters and common-domain causal tables. Primary Saxe source
verified as PNAS2019, DOI10.1073/pnas.1820226116:
https://pmc.ncbi.nlm.nih.gov/articles/PMC6561300/ . Its deep-linear account is
an approximation/motivation, not a result assumed to hold for nonlinear ISC.

Specification and scope/status are under computational_foundations/. New versioned
artifact/report root: computational_foundations_20261210_v1. Native references
and historical matrices/checkpoints/reports remain unchanged. No paid calls,
new labels or new semantic-feature randomizations.

Source registry covers14environments and56exact checkpoints, plus available
semantic milestones. Kept full-training domains distinct from common228. Task
SVD derives actual full semantic+aux targets and equal positive object-task pair
sampling. Because each feature has exactly one task, the specified target
unfolding Gram reduces to V V'/M; do not describe a fictitious task-reweighting
effect. Original human numeric task IDs are not assigned invented names.

Corrected framing: common228 neural similarity macro.5412versus.5396, versus
exact.5141versus.6536. These are descriptive macro averages; the neural failure
to gain from richer information, not a large replicated deficit, motivates this
stage. Osherson undefined estimates are retained and audited, not zero-filled.

TDD: missing component imports RED, then passing math/probe/training tests. A
specific near-constant test exposed severe cancellation in uncentered covariance
(estimatedr.00143for a known near-perfect association); centering fixes it without
changing historical artifacts. Truly constant four-cell statistics remain undefined.
Another test caught sklearn squeezing one-target ridge outputs; explicit reshaping
corrected it. Signed alternative-input exact resume parity passes every weight
tensor against uninterrupted native CI updates. Combined current suite:
**67passed in8.17s**. No real cognitive model was retrained by these tests.

Offline coordinator launched detached under caffeinate, PID50429, exclusive lock.
Four-cell analysis completed108task/dataset/metric rows with paired matrix/seed/item
uncertainty and a genuinely shared AA reference. Human350representations and all
15initial accessibility readouts passed their data smoke. Run is progressing through
the remaining environments, then hybrid localization. Logs:
artifacts/computational_foundations_20261210_v1/offline.log.

Implemented a contingent52-fit native CI400 alternative-input plan and trainer:
PCA/SVD replicated primary comparisons; RP/identity pilots; targeted PCA+B1
compensation. No alternative production training has started: offline completion,
actual-input runtime/memory profiling and final review remain gates. Raw-input
training is supplementary and not silently included in a wide sweep.

This is partial implementation/in-progress work, NOT the full PRD completed.
WORKFLOW.md enumerates missing triplet/subspace analyses, oracle/prototype
validation, information-matched behavioral extensions, final figures, empirical
synthesis and publication. Initial offline completion has an explicit scope
label and must not be mistaken for completion of the whole study.

Real-checkpoint localization smoke also passed on B0_context_seed0: all original
common human item/trial hybrid predictions and512training/uniform-support query
decompositions were saved with verified checkpoint/context hashes. Analytic
generating-context membership is saved as a diagnostic oracle, not a native
prototype intervention. The detached offline run remains active; no alternative
production fit has been launched and the full scientific stage remains incomplete.

## Computational Foundations: Completing The Smaller Implementation Command

User explicitly asked to finish the remaining work, not just the initial offline
pass. Native references and all historical artifacts remain untouched. The52-fit
contingent plan passed its actual signed-input profile: peak process RSS500,940,800
bytes; conservative serial5.83hours. Started the native CI400queue detached under
caffeinate (PID56472), using the existing retained prefixes and fixed paired seeds.
At this checkpoint41/52new fits had completed. No ISC encoder has been retrained.

Added completion_v1supplements, not edits to earlier results: original triplets in
common228and each verified full training domain; object-space subspaces and mode
energies; feature-specific geometry; reconstructed LLM-domain annotations without
inventing original human task names; exact-only/near-duplicate raw sensitivities;
identical NOVA-target readouts; verified metadata/category and original size tasks;
and intermediate-checkpoint accessibility. Original name mappings and exclusions
are reused rather than guessed.

Completed a real B0hybrid-scoring smoke against the unedited original helper.
The remaining diagnostic implementation includes independently sampled prototype
construction/validation, query comparisons on the SAME held-out episodes only
when validation passes, explicit exact-posterior/generating-context analytic
readouts, float64clipping diagnostics, context KL/calibration and shared-defined
semantic-informed/native interaction differences. Existing smoke artifacts are
retained; corrected prototype and precision outputs use child version2folders.

Required preprocessing sensitivity: grand mean/RMSmatching alone does not match
coordinate means. Added only human-unified ISC/PCA/SVD common228standardization,
four seeds each (12fits), with retained two-epoch profiling. This changes spectrum
as well as mean and is NOT an isolated padding-mean intervention. Original native
references and the52primary conditions are unchanged. Raw human-unified input is
one separately resource-gated supplementary fit, not a raw-input factorial.

Statistical safeguards: centered near-constant correlation computation, undefined
seed statistics cannot produce a false tiny bootstrap p-value, no zero imputation,
strict paired seed intersections for pilots, no pilot equivalence claims, shared
AA references, direct environment-by-mechanism interaction intervals and Holm
families. Novel predictions are degradation DELTAS against the same AAcheckpoint,
not raw disagreement in a single corrupted network. Every candidate remains saved
and plausibility flagged; no new human/LLM responses are collected.

New tests include original-score/readout invariants, numerical clipping at1e-9,
prototype validation, object-space rotation invariance, shared-reference draws,
report/figure generation and idempotent integrity verification. Current full
suite:78passed in10.50s. The publisher is tested to refuse partial studies before
any Git/network action. Source/request/addendum and model/data hashes are frozen
before the completion coordinator runs. Code changes thereafter stop the gate.

The remaining run is orchestrated end-to-end by foundations_finish: supplements,
training wait/resume, raw/preprocessing controls, original-parity verification,
numerical reports, ten PNG/PDFfigures with CSVsources, final reproducibility gates,
byte-verified LFS bundles, then guarded main-branch commit/push. No broad architecture
search, training extension, new feature collection or paid API call is authorized.
Do not claim completion or publication until the separate final markers confirm it.

Permission audit: the reviewer rejected the bundled unattended GitHub-publication
launch. Did not bypass that rejection. Changed the coordinator to compute/package
only by default; repository publication requires a separately authorized --publish
option or a later explicit push. The unaffected scientific work continues under
normal workspace permissions. No automatic Git write/push is enabled in this run.

## Hybrid ISC-CI Improvements: New Versioned Study

Implemented the attached hybrid-modeling PRD at03cf649in separate
hybrid_improvements_20261210_v1artifact/report roots. Reviewed the completed
foundation reports, theoretical mega PRD, and local original ISC/ISC-CImanuscripts
(including CIpp23-24support supervision/pooling). Frozen hypotheses, readout inputs,
uncertainty/adoption rules and resource limits precede new behavioral evaluations.

Reused32frozen context checkpoints. New native-fit manifest contains12ISC40and
60CI400fits: three independent intermediate B1matrices/four seeds and only the
three targeted reliability cells, plus cardinality/product pooling for original
human, unified human and V6. No reference retraining or new labels/APIcalls.
Each intermediate preserves every prior B1hard invariant; observed displacement
~.1224-.1229versus~.2448-.2458at the reused endpoints. These are completion-movement
fractions relative to V6, not independently known semantic accuracy.

TDDRED/GREEN evidence is in hybrid_improvements/TDD_EVIDENCE.md. Initial94-test
combined preflight passed in20.31seconds; later regression additions are included
in the authoritative saved preflight.json. Real A0/seed0application smoke finished
all six matched readouts and unedited original-scorer parity. Source/checkpoint
hashes are unchanged. Vectorized nested ridge matches the previous decoder.

Important controls: object-disjoint versus known-object reconstruction separate;
same posterior/memberships for analytic versus learned recalibration; covariance-
aware estimated gates rather than independent-evidence weighting; exact grid versus
native-label-head inference named separately; deterministic predictions not fake
network seeds; shared AA not repeated per matrix. Products and dispersion retain
equivalent pair information, so only product is trained. Products do NOT solve all
mean collisions, as an explicit synthetic counterexample demonstrates. Three-
premise original probes remain OOD evaluation, never additional training supports.

Profiled retained native prefixes:~2.07serial training hours excluding analyses,
peak process RSS1.28GB; one worker,6GBRSS,25GBdisk,48CPU-hour ceilings. Original
CI400sampler/loss/optimizer, frozen semantic hubs and128wide layers are preserved.
Appended pooling capacity is reported, not attributed uniquely to information.
The coordinator carries remaining stages through original human scoring, paired
intervals, independent combination gates, ten reports and eight figures. No
completed-science/publication claim is made before their separate final markers.
Reproduction/resumption commands are in hybrid_improvements/WORKFLOW.md.

Final expanded preflight:99passed in8.20seconds. Additional guards cover initially
swappable completion positives versus all completion positives, an input-only
masking diagnostic with exact pair parity, unknown/undefined entropy preservation,
unchanged padding/query weights, and report/tamper-safe resumption. These add no
fits or new feature judgments. The long scientific run remains incomplete until
its final gate; publication is separate from launch.

Production coordinator launched successfully, recorded PID43158, with caffeinate
and one-thread BLAS/torch settings. Final launch preflight:100passed in10.16seconds.
At the first live check6/32application comparisons were complete; the72new native
fits remained queued. All19frozen code/test/entry/dependency/notes hashes matched.
The CLI now follows the existing project-root import pattern and is tested without
PYTHONPATH from an unrelated directory. No paid calls, old artifact edits, or
publication occurred. Final reports/figures and publication remain completion-gated.

## December 11: Hybrid Analytic Missingness Repair And Resume

Conditional publication check found an interrupted run, NOT a completed study.
All32application evaluations had completed; the first raw analytic reliability
cell failed the strict neural completeness guard on intentionally undefined exact
predictions. No full new training fit had completed. Did not publish partial work.

TDD RED: missing analytic_task_predictions, then four empty-premise-group AxisError
regressions from the unedited original scorer. GREEN:108tests passed in13.27seconds
(the resumed coordinator also reruns preflight). The repair reuses analytic_items,
retains every trial and explicit missingness reasons, rejects unexpected nonfinite
predictions for defined supports, and leaves the original neural guard unchanged.
All four mechanisms passed the first real raw-grid cell's original-scorer parity:
6930item rows each,6877finite predictions; no missing response was filled as zero.

Preserved all19original source snapshots, original code_registry.json, failure
status/log and preflight, and1344hashes covering the completed32evaluations. The
five changed implementation files plus new tests/documentation have a separate
versioned registry selected through active_code_revision.json. Parent snapshots,
frozen scientific inputs, live sources and completed outputs are all verified.
This is not a scientific-condition change or a resource-budget reset. See
hybrid_improvements/ANALYTIC_MISSINGNESS_REPAIR.md and the engineering_revisions/
analytic_missingness_v1artifact directory for the complete audit trail.

Resumed coordinator recorded PID93914. Completed application work is skipped;
raw reliability evaluation and the planned training/evaluation stages continue.
No GitHub push occurred because the full completion gate has not passed.

## December 11: Hybrid Study Completed And Publication Requested

The user's conditional publication request was honored only after scientific
completion. All 32 application comparisons, 27 raw reliability cells, 108 hub
cells, 88 native integration cases and 12 pooling analyses are now complete.
All 72 new fits completed: 12 ISC40, 36 intermediate CI400 and 24 pooling CI400.
References were reused, not retrained. Ten reports and eight PNG/PDF figures with
CSV sources passed the final reproducibility, coverage and original-scoring gates.
No component passed the joint adoption criteria; no unsupported combination was
trained. This is a scientific result, not an incomplete conditional stage.

Two further audited engineering repairs preserved all completed work. The initial
wide-table aggregation reached 9.95 GB and triggered the 6 GB memory safeguard.
Chunked selected-column categorical reading retained all 7,823,970 rows while
using approximately 1.70 GB standalone peak RSS. Cumulative CPU use and the prior
violation remain recorded; no cap was raised. TDD RED/GREEN culminated in 113
passing tests, including original-versus-bounded statistical parity. A final
novel-stimulus metadata error passed an existing candidate key twice to dict;
the tested repair preserves the existing ID and refuses a mismatch. Final GREEN:
115 tests passed in 9.42 seconds, with two unchanged upstream pandas warnings.

The original registry and all successive source snapshots remain intact. Active
novel_records_v1 is a separate verified successor to bounded_statistics_v1 and
analytic_missingness_v1; completed outputs and prior report/prediction hashes are
retained. No scientific condition, scoring threshold or model weight changed in
these repairs. Reproduction commands and detailed RED/GREEN evidence are in
hybrid_improvements/WORKFLOW.md and TDD_EVIDENCE.md. Scientific completion is
recorded in artifacts/hybrid_improvements_20261210_v1/complete.json; remote push
success is recorded separately in publication_complete.json only after verifying
the remote main commit. The user's current request authorizes that publication.

## December 11: Environmental And Computational Interactions V1

Implementing the new attached batch against b53b407, under separate
environment_computation_interactions_v1 artifact/report roots. Read mega_prd and
the preceding causal, computational and hybrid specifications/results. Historical
scientific code, matrices, predictions, checkpoints and reports are unchanged.
The four scientific workstreams are sampling experience, target-excluded semantic
learning, environment-by-mechanism interactions, and cross-category structure;
the supplemental workstream repairs inference and adds a truly independent query
readout. No paid calls, new labels, human responses or reference retraining.

Completed early inexpensive work: 100 exact sampling-policy/environment cases
(original/unified human, V6, NOVA) with Monte Carlo native-sampler exposure checks
and original-scorer parity. Uniform sampling reproduces native episode arrays,
RNG and training prefixes exactly; nonuniform Adam/RNG resume also matches. Two
actual native two-epoch profiles are retained, not retimed zero-update resumes.
The first prespecified V6 specificity/seed0 CI400 fit starts after its separate
25-test scientific gate, while final report integration is prepared. This does
not wait for unrelated workstream preparation or select a condition by outcomes.

The undefined-statistic defect was reproduced: 114 of 284 frozen computational
contrasts had undefined observed values with numerical p-values. Exact targets
slightly above one caused invalid Bernoulli target entropy. Rebuilding losses
from saved predictions with float64 validation and <=1e-12 roundoff correction
removes the numerical missingness without any model forwards or retraining.
Guard-only and rebuilt tables are separately saved. Nonfinite observed values
now suppress inference, finite bootstrap denominators are explicit, and Holm
retains all family members while correcting defined tests only. The complete
original outcome inventory yields 432 adoption checks and no eligible components;
frozen decisions are unchanged. See reports/E for numerical audit and sources.

Reused 33 environment/analytic leaves and 136 historical neural evaluations in C.
The deduplicated plan adds 148 CI400 fits (64 sampling, 84 targeted PCA/SVD null
crossings) and 64 target-excluded ISC40 fits, plus 24 small independent query
readouts and separate decoder/trajectory jobs. Uniform and all matching controls
are reused. The initial native-only forecast is 7.21 serial hours / 21.63 with
3x contingency, excluding analyses and small readouts; measured input-specific
profiles and the shared 48 CPU-hour, 25 GB, 6 GB RSS safeguards still gate work.
One neural-fit lock prevents concurrent training; independent analyses may run
alongside it. Partial checkpoints retain Adam/RNG and immutable input identities.

D has zero valid primary draws under the registered feasibility gates. V6 source
constraints limit removal; relaxed candidates are separately named. NOVA fails
registered bridge-change/separation thresholds. This is a feasibility result for
this construction, not proof that manipulation is impossible or bridges are
behaviorally irrelevant. Invalid candidates are not trained; task-specific causal
effects remain untested. Do not relax gates retrospectively or manufacture zeros.

Each module has RED-before-implementation and GREEN evidence in the corresponding
study docs and validation logs. Final combined preflight, source/code registries,
missing_fit_manifest.json, resource_forecast.json and per-workstream completion
records are authoritative. The batch is not complete merely because preparation
or early analyses finished. Final ten reports, HTML, ten source-backed figures,
paired uncertainty and publication remain gated on completed workstreams or
documented scientific feasibility stops. No completed-study push is claimed here.

Sampling resumption audit found that the inherited native state signature does
not contain the new context prior. Added external per-milestone journals binding
prior-file SHA, condition, seed, epoch, native signature and untouched state SHA.
RED caught missing binding checks, RNG corruption accepted by weights-only checks,
and milestone/exposure mismatch; GREEN now rejects all three. Original training
code and updates remain unchanged. The human two-epoch prefix and first complete
V6 specificity/seed0 state were attested by deterministic content-level replay,
including Adam/RNG/sampling counts. The400-epoch validation replay took117.888087
CPU seconds, is charged separately, and did not change the original checkpoint
or state hashes. It is not an additional experimental condition. Subsequent
resumes must verify the prior journal; no silent policy substitution is allowed.

Publication regression tests additionally require every artifact referenced by
completion records to be archived, even an intermediate state. This avoids
restoration failures caused by omitting bound files. RED/GREEN validation logs
are retained and packaged; compressed report tables are Git LFS tracked. The
optional --publish-on-complete path remains strictly scientific/hash gated.

The final stable source-bound preflight passed 305 tests in 40.56 seconds,
with two unchanged upstream pandas warnings and no source changes during tests.
The 29-file code registry was frozen before the detached coordinator launch.
The coordinator is running with --publish-on-complete, under the existing
resource bounds and one-neural-fit lock. At the latest observed status, six
of 64 A native models were complete; B had completed five scheduled diagnostic
jobs and was still running. C, D and the E independent readouts remained queued.
These are progress observations, not scientific completion or publication.
Use the workflow's status command for current counts. Final outputs and remote
publication remain conditional on all completion, statistics and integrity gates.

## December 12: Resume Environmental Interaction Evaluations

The first coordinator completed all 212 unconditional main fits and A/B/C but
stopped before finalization: D passed an anonymous dict where the frozen context
simulation needs row.name for deterministic seeding; E's fourteenth readout
finished 80 optimization passes but exceeded scorer parity by a float32 batching
effect (approximately 0.000012 versus tolerance 0.00001). Thirteen E readouts
were already complete. No main model needs retraining.

Applied a separately recorded evaluation_resume_v1 engineering successor,
preserving original source snapshots, code registry and 11,149 completion/output/
checkpoint hashes. D retains the named Series. Unfinished E behavioral inference
is rowwise through the same frozen weights, making upstream and reusable scorer
batch partitions numerically identical without relaxing tolerance. Actual failed
checkpoint parity is now exactly zero for induction (874 arguments) and phenomena
(4,006). Original thirteen completed readouts remain unchanged; the fourteenth
reuses its saved 80-pass optimizer state. A/B/C are verified and skipped.

RED covered the original context failure, completed-workstream reexecution and
missing archived successor validation. Targeted GREEN: 72 passed in 4.26 seconds.
Stable full source-bound GREEN: 311 passed, two unchanged upstream warnings,
30.32 seconds. Evidence and commands: environment_computation_interactions/
RECOVERY_TDD.md and the new study's validation/recovery logs. Resource counters,
scientific settings and conditional C6 scope are unchanged. Resume/publication
are still completion-gated; this note does not claim final scientific completion.

The first resume stopped before job dispatch because the original D preparation
manifest retained its original source SHA. The evaluation_resume_v2 successor
now verifies that original code SHA against archived bytes and the current code
against the tested successor, rejecting data changes or unregistered hashes.
Both prior registries and the D manifest remain unchanged; the pointer change
names and hashes its predecessor. Mandatory publication members now include all
source snapshots required by the registry, including preserved failure logs.
Added RED tests cover these cases. Final targeted GREEN: 75 passed in 3.70 seconds;
stable full GREEN: 314 passed, two upstream warnings, 30.46 seconds. AST parity
confirms unchanged readout architecture/optimizer/schedule and D manipulation,
policy, preparation and training functions. All evidence is in validation/recovery.

The repaired detached coordinator was launched with --publish-on-complete and
observed alive after preparation and the inexpensive E audit completed. A separate
read-only check confirms that D's original manifest verifies through its archived
source binding and still schedules zero new D fits. The current launch is a
resume, not a rerun of the 212 completed main models. Scientific completion,
remaining readouts/evaluations, conditional C6 decision and final publication
are still pending; historical failed attempts remain visible in coordinator.log.

## December 12: Environmental Interaction Batch Complete

All 212 unconditional native models, all 24 independent readouts, and A--E
workstreams are complete. The registered conditional C6 gate did not trigger;
no extra fits were launched. D remains a documented manipulation-feasibility
stop, not an estimated zero behavioral effect. All 24 readouts passed their
registered validation-convergence diagnostic. No component passed the joint
adoption criteria. Ten root reports, ten PNG/PDF figures with source tables,
the consolidated HTML report, and the scientific reproducibility manifest are
written and verified. Source, checkpoint and report integrity checks pass.
Resource accounting ended at 31,603.62 checked CPU seconds, 4.653 GB maximum
observed RSS, and 18.061 GB local study artifacts, within the unchanged caps.

Automatic publication staged the completed study and 23 verified Git LFS
archives, then stopped because INDEPENDENT_QUERY_APPLICATION.md contains one
extra blank line at EOF. Preserve its verified bytes and all scientific hashes:
the manual publication continuation uses git -c core.whitespace=-blank-at-eof
diff --cached --check, disabling only that cosmetic check for this invocation,
not changing repository configuration or evaluation gates. All 291 staged paths
were confirmed to belong to this study. Completion and remote-publication
records remain distinct; publication_complete.json is written only after the
remote main commit is verified. No science or figures are regenerated.

The 48 Git LFS objects (approximately 16 GB) uploaded, but the idle SSH transport
closed before the branch update. The retry uses command-local SSH keepalives.
GitHub then rejected B/query_diagnostics.csv (746,841,462 bytes), the only
remaining ordinary Git blob above 100 MB. Added an exact-path Git LFS attribute
without changing the CSV, report manifest, archive, scientific code or outputs.
The rejected unpublished commit is preserved on local branch
archive/environment-interactions-pre-lfs-20261212; only that unpublished commit
is amended to replace the large blob with its LFS pointer. No published history
is rewritten and no force push is used. Uploaded objects are reused on retry.

## 2026-12-12: Mechanistic Foundations Implementation

New study: artifacts/reports `mechanistic_foundations_v1`; prior verified main
e78936b9ebdeb40e7b516bded0a145f97faa3029 remains immutable. Read the attached PRD,
mega PRD, original implementations/manuscripts and prior reports. The scientific
specification was written before new expensive training. No paid calls, labels,
new responses, reference retraining or automatic architectural adoption.

Completed initial offline audits: 832 frozen nonmonotonicity traces (16 models x
52 common original items), per-context algebraic contributions and exact original
scorer parity; original full-object training target fingerprints, objective/task
allocation, within-model gradients and previous decoder records. The centered
context-label heads are full column rank 128/128 for all 16 models. This is a
theoretical injectivity result, not a claim of float32 losslessness or easy
accessibility. Actual-probability round trips and matched readouts are separate.

Named objective interventions retain ISC40; R3w is the necessary native expected
target-weighting control for joint reconstruction. Probes use train-only nested
selection, float64 optimization, explicit gradient diagnostics and two fixed
nonlinear starts. Primary A plan is 120 new/24 reused ISC fits, not reference
retraining. B manipulates Z while X, supports and context inference stay frozen;
M4 estimates reliability only from sampler-observed training cells and M5 is
explicitly privileged. B has independent crossed train/test corruption axes;
zero-noise transfer must retain both independent trained readouts. The 160-pass
sensitivity forks exact 80-pass optimizer/RNG states without rewriting its
completed baseline. C hidden/label controls share the identical semantic query
embedding, never align coordinates and report parameter counts.

TDD raw RED/GREEN logs are `/tmp/mechanistic_*.log` during implementation and are
archived under the new study's validation directory before launch. Every new
component began with an executed expected failing test, followed by implementation
and a passing targeted suite. The first complete new-component regression was
66 passed in 22.25 s; additional transfer and crossed-pairing tests followed.
The full old/new regression, actual-prefix forecast and production launch are
separate gates; this entry does not claim those gates or new training completed.

Reproduction and scope: `mechanistic_foundations/WORKFLOW.md`. Final reports are
completion-gated. The old 32 missing C contrast/metric combinations remain 20
deferred computational and 12 unavailable context-behavioral combinations, not
repaired effects or zero estimates. D selection and predicted response transfer
are frozen before its human evaluation. E produces prospective designs only.

The first full old/new preflight passed 382 tests in 36.37 s; after native-anchor
reuse and waited-subprocess CPU accounting, 384 passed in 36.62 s. A final
pre-production audit found that the newly written nonlinear probe had initially
rescaled the old MLP regularizer relative to its multi-output squared loss.
Before any production decoder or intervention fit, matched the original scalar
MLP objective and added an executed RED/GREEN finite-difference gradient test.
Earlier synthetic fits and audit snapshots remain preserved as implementation
evidence, not final scientific outcomes. The current-source gate must be rerun
before freezing and launching. Native human anchors reuse exact condition/seed
prediction files; they are not retrained or regenerated for each corruption.

Launch verification: current source-bound preflight passed 386 tests in 36.73 s
(two unchanged upstream pandas warnings). Code and executed-source snapshots are
frozen. Actual retained profiles measured ISC epochs ~1.16--1.24 CPU-s, readout
passes ~0.051--0.102 CPU-s, nested nonlinear probes ~16.68--17.13 CPU-s. The full
forecast, including registered conditional maxima plus analysis reserve, is
9.39 expected / 18.78 conservative CPU-hours; estimated additional output 16.99 GB.
Measured RSS ~1.1 GB. All unchanged resource gates passed.

All 16 frozen episode banks passed original episode/posterior/native prediction
parity. Actual float32 label-head round trips had no zero probability cells;
maximum native query-probability discrepancy ~7e-6, consistent with nearly
recoverable within-model states under a privileged known-head inverse. Do not
interpret independent compact-readout differences as erased information.

Launched the resumable coordinator with --publish-on-complete. A optimized
accessibility and B corruption/readout workflows were observed running, with the
first B readout complete and behavioral evaluation producing original-helper
parity records. C learned controls remain queued; D/E depend on validated primary
results. This is a launch/status record, not a completed-study claim. Final
reports, figures and publication remain completion-gated. See
mechanistic_foundations/IMPLEMENTATION_STATUS.md and WORKFLOW.md.

## 2026-12-12: Mechanistic Summary Repair And Resume

A stopped after its cached baseline probes, before its new ISC fits. Its summary
passed `model_seeds` explicitly and also unpacked the same key returned by the
paired-bootstrap utility, raising a Python TypeError. This is summary metadata,
not a change to the underlying bootstrap or training results.

Stopped the observed original coordinator and B worker, verified their exit, and
archived the original registered code, logs, gates and resource record before
editing. Recovery snapshot `engineering_revisions/summary_resume_v2/snapshot.json`
records 11,598 completed bound files and six resumable-prefix hashes. The original
code/scientific source registries remain intact. Added a validated active-registry
successor using the existing environmental-study recovery pattern; finalization
and publication now resolve that successor. Resource accounting is cumulative,
including a 66.63-s conservative stopped-worker accounting bound, never reset.

TDD RED: the cached-probe regression reproduced the exact duplicate-keyword
TypeError; two successor-registry tests also failed before implementation
(3 failed / 2 passed). GREEN: all five recovery tests passed in 1.94 s, including
unchanged cached-probe bytes, original registry preservation, unchanged completed
checkpoint hashes, permitted advancement of partial prefixes, refusal of
post-validation source edits and traversal-safe registry pointers. Raw logs:
`/tmp/mechanistic_summary_resume_red.log` and `_green.log`, archived under the
versioned recovery directory. Full regression, activation and resumed production
are subsequent checks; this entry does not claim those already completed.

Recovery validation completed: 391 tests passed in 37.82 s, with only the two
unchanged upstream pandas warnings. Activated the source-bound successor after
verifying all 11,598 retained completed files and all six partial-prefix hashes.
The actual cached-probe summary then completed: 216 rows, four paired model seeds
and two feature draws throughout. Its preregistered nonlinear-capacity sensitivity
gate triggered; no thresholds or model settings were changed to obtain that result.

Restarted the coordinator with --publish-on-complete. At the preservation check,
340 B fits, 16 C readouts and 240 cached A probes were already complete; these are
reused, not trained again. After restarting, A passed the failed summary stage and
two new ISC40 models reached verified completion markers. A and B both report
running; C remains complete. D/E and final reports/publication are still pending.
Worker/coordinator logs are append-only, so the original A traceback remains in
the log; current status records and new completion markers distinguish recovery
progress from that historical error.

## 2026-12-14: Mechanistic Study Completed; Publication Retry

All A--E completion gates are now satisfied. Completed 120 primary ISC40 fits,
52 triggered conditional ISC40 fits, 376 B readouts, 16 C readouts, and eight
selected native CI400 fits in D. All 960 primary decoder jobs and 288 conditional
decoder jobs completed. D/E, original human-task statistics and reporting also
completed; E contains 610 prospective prediction records, not collected responses.

Final outputs include ten reports, twelve source-backed PNG/PDF figures, the
consolidated HTML report and reproducibility manifests. Scientific completion
manifest SHA256: 43bb1597ed6f5505a88575e805dc36f229fd493330681b919e56f17dcf7fd039.
The final recorded resources were 123,139.35 checked CPU-s (34.21 hours),
21,620,676,675 study-output bytes and 1,131,905,024 maximum RSS bytes, within the
unchanged limits. Historical missing-contrast classifications remain explicit.

Automatic publication built and verified 25 Git LFS archives (20,038,145,800
compressed bytes, 27,523 members) but stopped on git add with exit 128. This is a
publication failure, not a model/analysis failure: complete.json is true and every
workstream is complete. Retrying staging/publication with the required local Git
write permissions, without changing scientific code, reports or archived outputs.

## 2026-12-14: Functional And Predictive Foundations V1 Started

New PRD archived in the successor namespace; reference commit is
`1cf236d8f3b02710b29d891a09b840e0de352468`. The mechanistic study is already
complete and published. No historical scientific code, checkpoints or matrices
are changed by this successor. The starting worktree was clean.

Registered design: 192 common-control fits (six frozen representations, two
environments, four paired seeds, two object/task draws, two fixed heads), 96 new
application readouts and 328 reused readouts. No semantic encoder or CI400 fits.
An outcome-blind R0/R3 NOVA control replication is capped at32 conditional fits.
Source identities, the original ISC capability inventory and exact potential fit
inventory precede new neural fitting. Human350/full2541semantic+355auxiliary
pretraining is preserved; the common228 downstream domain does not replace it.

Implemented exact error/cross-term and sampler-cardinality identities, bounded
rank8 conditional error moments, E1--E5 fixed-matrix corruptions, prospective
prediction freezes, grouped predictive responses, paired item/seed uncertainty,
source-backed reporting and a scoped completion-only local publisher. Reuse the
existing subprocess coordinator, one-fit lock and cumulative resource safeguards.

Observed RED/GREEN evidence: initial math6 failures then6passes; controller4
failures then4passes; prediction3failures then3passes; initial external3failures
then3passes; native/packing/freeze validation4failures then4passes; statistics3
failures then3passes; conditional/forecast/report gates3failures then3passes.
Later targeted RED/GREEN checks cover unused-item independence, original workbook
sentinels, weighted covariance and paired episode/query bootstraps. Native replay
caught the upstream eval()->overridden train(False) incompatibility: explicit
nn.Module mode switching preserves the original forward computation. Exact native
prediction/checkpoint parity and resumed-prefix parity pass on fixtures. Two
end-to-end fixture workflows also pass; these are not new scientific models.

The public Han repository was pinned at
`0888856bbce044dbc3e4d80d644864781952ab24`; GitHub and Zenodo are the same study.
Outcome-blind coverage: Experiment1 201/796 compatible, with51unused compatible
records; Experiment2 658/1228 compatible but652were already evaluated, leaving6.
Neither passes both frozen independence and coverage gates. Bhatia's original
OSF repository is available (not missing code). Archived its file metadata,
original scoring source and checksummed workbooks without executing external
code. Bhatia1/3 common-domain coverage is100/300 and72/300, all previously used;
Experiments2/4 require unrepresented category conclusions. No independent source
passes the gates. Norm/model-generated example sheets are not silently treated
as new induction responses. Twenty-four source tables/experiments are audited.

Initial RED math raw log is retained. Other RED outputs were observed in tool
results and are summarized as such, not fabricated as raw logs. A broad test
collection attempt also encountered seven unrelated legacy import errors because
nltk/pyarrow are absent. Required preflight uses all new tests and the unchanged
previous mechanistic regression suite; this is not a claim that every historical
test ran. Added openpyxl3.1.5 for read-only original workbook parsing and a
supplemental requirements file. Full preflight, real-prefix resource profiling,
production execution and final publication are subsequent gates, not yet claimed
complete by this entry. See the new WORKFLOW.md for reproduction commands.

Final preflight and retained-prefix profiling passed. All43 new tests passed
in4.73s; the source-bound regression suite passed434 tests in50.57s, with only
the two unchanged upstream pandas warnings. Evidence is archived under the new
study's validation/preflight directory. Additional RED/GREEN checks bind the
registry files themselves, preserve historical family-specific corrections, keep
shared corruption draws shared across seeds, balance prospective response and
contrast directions, exclude the live resource ledger from publication archives,
and make the completion scratchpad note append-only and idempotent.

The code and four source/input registries are now frozen. Six real retained
prefixes completed: one epoch for each of the two controller heads in each
primary environment, plus one application pass per environment. The profile gate
passed with23058.96 expectedCPU-s (6.41h),46117.93 conservativeCPU-s (12.81h),
and17,657,286,960 estimated additional output bytes. These are computational
forecasts, not elapsed-time promises or completed full schedules. Prefix state,
optimizer and RNG are retained for exact resumption; parity tests passed.

Production command (no paid calls, no encoder/CI400 fits, no automatic push):
`.venv/bin/python ISC-CI_LLM_validation/run_functional_predictive_foundations.py --stage launch --commit-on-complete`
The coordinator appends to artifacts/functional_predictive_foundations_v1/
coordinator.log and gates final reports and the scoped local commit on verified
scientific completion. Actual launch/process evidence follows below; this note
alone does not claim that execution or publication completed.

Launch verified: coordinatorPID81919, macOS caffeinate active, repeated frozen
preflight passed, C's original-source/independence audit completed, and both A/B
workers are running. First progress check found2 completed40epoch controller
fits and39 frozen B forecast sets, with0 test cases scored yet and empty worker
error logs. This is early execution evidence, not scientific completion. Current
progress and any later failures are recorded in workstreams/*/status.json and
append-only logs; final publication remains completion-gated.

## Functional Predictive Foundations V1: Scientific Completion

Completed 192 common-controller fits and 96 new application readouts; no ISC or CI400 retraining. All registered workstreams and report/source gates passed. Scientific resource snapshot: 9947.62 checked CPU-seconds. Independent human validation remains unestablished under the frozen coverage/independence gates. Complete results: ISC-CI_LLM_validation/reports/functional_predictive_foundations_v1/index.html. Publication verifies bounded archives before a scoped local commit. No automatic push; see publication_complete.json for the actual commit outcome.

## 2026-12-14: Functional Study Publication Recovery

The user requested collating and pushing the completed study. All A--D gates,
192 controller fits, 96 application readouts, 424 inference evaluations, ten
figures and final reports are complete. Reentrant finalize verified the original
source/checkpoint/report hashes without retraining or regenerating reports.
Neither conditional NOVA nor native-query reverse-engineering gates triggered.

Publication stopped before the local commit because raw results plus fifteen
gzip copies reached25,444,993,087bytes, above the unchanged25GB cap. The scientific
completion manifest remains valid. A separate publication-only XZ repackager
preserves all required regular-file members, verifies every decompressed SHA256,
audits removal of only regenerable unpublished gzip copies, and records resources
without resetting the old ledger. Original scientific code and manifests remain
frozen. Unlicensed third-party originals remain local with retrieval metadata.

TDD: three expected missing-module failures, then three `_lzma` environment
failures; implementation switched to the installed XZ CLI without weakening
roundtrip, tamper, membership, traversal or scoped-cleanup assertions. All46
new-study/recovery tests passed in5.80s. Original434-test preflight is preserved.
See PUBLICATION_RECOVERY.md for commands. Archive verification, commit and remote
push verification are subsequent outcomes, not asserted complete by this entry.

Publication recovery verified all8,212 selected members in15 Zstandard bundles,
7,906,178,509 archive bytes. Raw results plus archives are21,007,852,438bytes,
below the unchanged25GB ceiling; old failed-run accounting is preserved. XZ was
replaced after a deliberately stopped slow partial attempt, with180CPU-s
conservatively reserved and the original measurements retained. No scientific
code, matrices, checkpoints, predictions or reports changed. All437 relevant
regression tests passed in50.88s (the same two upstream pandas warnings); raw
GREEN evidence is in publication_recovery_v1/regression.log. The original434-test
scientific preflight remains unchanged. Git LFS staging and remote verification
follow this completed packaging gate.
