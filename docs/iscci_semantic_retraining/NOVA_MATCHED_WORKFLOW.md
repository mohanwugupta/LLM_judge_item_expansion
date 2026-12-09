# NOVA Matched-Domain Workflow

## Current Status

**Comparisons and figures are complete.** Authoritative results:
`ISC-CI_LLM_validation/reports/nova_only_comparisons_20261208_v2/RESULTS.md`.
Includes36 behavioral condition/variants (34 historical plus2 NOVA), four seeds
each, all six original human task families on the frozen subset,2000-draw
item/seed intervals,13 paired primary contrasts, original ISC triplets on all
documented mapping variants, semantic trajectories, membership and RDM analyses,
and11 PNG/PDF figures. Raw features, semantic activations and fully trained
ISC-CI predictions remain separate. No further training or paid calls occurred.

Primary figure: `figures/01_behavior_overview.png`. Dataset intervals:
`02_similarity_datasets.png` and `02_induction_datasets.png`. Read
`03_human_directional_agreement.png` and `04_thematic_continuous_predictions.png`
together: restored thematic preference is not item-level human rating recovery.
Main summary: `figures/summary_table.csv`; full uncertainty:
`statistics/summary.csv` and `paired_contrasts.csv`. All report/source manifests
and original NOVA checkpoint hashes verified after evaluation;52tests passed.

Reproduction:
```
.venv/bin/python ISC-CI_LLM_validation/run_nova_comparisons.py --stage behavior
.venv/bin/python ISC-CI_LLM_validation/run_nova_comparisons.py --stage statistics --workers 4
.venv/bin/python ISC-CI_LLM_validation/run_nova_comparisons.py --stage geometry
env PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python -m semantic_retraining.nova_stage1_comparisons
.venv/bin/python ISC-CI_LLM_validation/run_nova_comparisons.py --stage figures
```

Earlier progress records below describe historical stages. Matched-domain V1
retraining stays cancelled; no missing historical models were retrained. The
initial comparison V1 outputs are preserved; V2 fixes protocol JSON tuple/list
replay without changing scientific parameters, using hash-validated prediction
caches. No original ISC Experiment2/3 training or NOVA ablations were launched.

**Current execution scope: NOVA ONLY.** The user superseded the matched five-source
retraining plan. Stopped coordinator/process group3430 and its children; retained
all completed and partial outputs. The replacement queue is running under
`artifacts/nova_only_20261208_v2` (PID7675), scheduling4NOVA ISC40 encoders and
8same-source ISC-CI400 models (four seeds, >=4-object and >=1-object cutoffs).
There are no non-NOVA jobs in this queue. Existing historical models will be
reused, not retrained. The prior launch/plan snapshots below are superseded.

NOVA seed0 execution/original-scorer parity gates precede seeds1..3; this is a
separate1-encoder/2-context-model gate, not a fabricated pass of the old
all-source gate. Native training functions, labels, matrices and settings remain
unchanged. Partial NOVA milestone reuse is allowed only after hash verification;
none was available when switching. Old automatic all-source launch is blocked by
`primary_scope_superseded.json`. Offline preflight45tests passed.

```
.venv/bin/python ISC-CI_LLM_validation/run_nova_only.py --stage status
# Resume only when no coordinator is active:
.venv/bin/python ISC-CI_LLM_validation/run_nova_only.py --stage background --workers 2
```

New logs/checkpoints: `nova_only_20261208_v2/training.log`, `logs/`, `stage1/`,
`stage2/`. No new paid calls. Comparisons must retain the documented limitation:
NOVA trains on277/228objects; the reused historical models trained on350/293.
Identical retained human evaluation items do not erase that training-domain
confound. Do not describe this revised design as fully matched-domain training.

Latest training update: user requested continuing with training. The primary
training queue is running with two concurrent fits (launch PID3430). It schedules
20 ISC40 and40 ISC-CI400 fits across Human/V5/V6/V6-Random/NOVA, four paired seeds,
and filtered/unfiltered same-source contexts only. All-source seed0 completion
and original scorer parity are required before seeds1..3. No outcome-based
selection, cross-source grid, ablation training, exposure extension or new API
calls. Original matched277/228-object scope remains unchanged.

Preflight43tests passed; largest Stage1 profile approximately4.06s/epoch,
1.03GB peak process RSS. Context runtime will be profiled after the seed0 semantic
encoders exist. All source labels/matrices and native training dependencies are
hashed in training_sources.json. Training runs in fresh subprocesses with one
Torch/BLAS thread per fit, preserving seeds and native updates. Saved optimizer
and RNG snapshots support resumption; duplicate coordinators are blocked.

```
.venv/bin/python ISC-CI_LLM_validation/run_nova_matched.py --stage background --workers 2
.venv/bin/python ISC-CI_LLM_validation/run_nova_matched.py --stage status
```

Do not launch another coordinator while this one is active. Logs and learning
curves are under the versioned artifact root: training.log, logs/, stage1/,
stage2/, profiles/. Completion of training does not mean that behavioral
evaluation or ablations are complete; those remain separate stages. The queue
ends with primary_training_complete.json and explicitly marks evaluation pending.

Latest recovery update: classification is complete (844/844 batches,6993 labels,
zero missing; settled$1.339062 with no outstanding reservations). Fixed the
downstream loader's historical `index` versus `feature_id` header mismatch in
memory only. All five source inventories now pass the label handoff;41 offline
tests pass. Labels, uncertainty flags, matrices and old progress/error records
remain unchanged. No training has started. The authoritative recovered record
is `reports/nova_matched_20261208_v1/classification_handoff_recovery_v2/`.

Recovery and current status commands (no API calls):
```
.venv/bin/python ISC-CI_LLM_validation/run_nova_matched.py --stage preflight
.venv/bin/python ISC-CI_LLM_validation/run_nova_matched.py --stage finalize-labels
.venv/bin/python ISC-CI_LLM_validation/run_nova_matched.py --stage status
```

The earlier launch/preparation snapshots below remain historical context.

Latest execution update: the user explicitly confirmed the NOVA-specific$10
authorization. The approved launch succeeded (PID85415); initial monitoring
verified16 completed API calls and8 in-flight calls, with$0.0244685 accounted
including outstanding reservations. Collection is running, not complete.
The earlier execution block described below has been resolved. No training has
started. Current progress belongs in classification/status.json and run.log,
not this initial-launch snapshot.

Update after preparation: the user approved the proposed$10 scope in context.
The classification collector is now implemented and the extended preflight
passes38tests. Its execution was nevertheless blocked by the safety approval
system, which requires user confirmation explicitly naming the new NOVA paid
run. No API calls, ledger reservations or collector launch occurred. The new
collector is `semantic_retraining/nova_collection.py`; the preparation snapshot
below documents the earlier offline phase and should not be read as a running
collection. See the latest scratchpad entry for the execution block.

Prepared on 2026-12-08 against reference commit
`50d0dc0fc54ad5e6a846f3a9a07585ad82879ade`.

The dataset-preparation and offline classification-feasibility stages are complete.
No NOVA paid classification, new primary model training, new behavioral model
predictions, or ablation training has occurred. This is a staged implementation,
not a completed experiment. Existing scientific outputs remain unchanged.

Configuration: `ISC-CI_LLM_validation/configs/nova_matched.json`.
New artifact/report roots: `nova_matched_20261208_v1` under the validation
`artifacts/` and `reports/` directories.

Read `reports/nova_matched_20261208_v1/preparation/RESULTS.md` for the preparation
results, limitations, raw-feature comparisons, and coverage table.

## Offline Reproduction

Use Python3.11 and the existing pinned requirements:

```sh
.venv/bin/python -m pip install -r ISC-CI_LLM_validation/requirements-v6-followup.txt
.venv/bin/python ISC-CI_LLM_validation/run_nova_matched.py --stage prepare
.venv/bin/python ISC-CI_LLM_validation/run_nova_matched.py --stage classification-forecast
.venv/bin/python ISC-CI_LLM_validation/run_nova_matched.py --stage report
.venv/bin/python ISC-CI_LLM_validation/run_nova_matched.py --stage preflight
.venv/bin/python ISC-CI_LLM_validation/run_nova_matched.py --stage status
```

Cached public NOVA source and the pinned surrogate tokenizer must be present.
The forecast uses `local_files_only=True`. No remote model inference or paid
transport is implemented in this runner. Existing local fallback package paths
remain usable, but installing the pinned requirements is preferred for another
machine. All original upstream source/data and previous-study inputs must also
be available; Git LFS pointer files are not usable scientific data.

## Frozen Decisions

- Same277 conservatively identified Stage1 objects for all five sources;
  independently verified228-object Stage2 projection.
- Eligibility requires every original support, conclusion and distractor.
  No synonym imputation. The subset was frozen before consulting historical
  predictions and before any new training.
- Historical full-domain predictions are rescored on the retained item subset,
  including refitting measurement mappings through cross-validation. They remain
  different-training-domain references, not matched-domain baselines.
- Restrict original size/category auxiliary targets and compact name identities
  consistently. Use the approved full-target parsing correction, not the released
  last-feature truncation bug. Original human numeric task assignments are kept.
- Automated33-class task names do not establish numeric correspondence with
  original human task IDs. Preserve uncertainty and automated-label provenance.
- Human Stage2 cells still require original human response count>3; afterward,
  filtered features require >=4 positive objects, unfiltered features >=1.
- Original zero padding, frozen epoch40 embeddings, 40 ISC epochs and400 ISC-CI
  epochs; no changed architecture or human-outcome-based training selection.
- V6-Random is the inherited350-domain margin-matched completion null restricted
  to277 objects. Its row totals remain matched, but2626 feature totals differ
  (L1 difference3122; maximum6). Do not describe it as an exact277-domain
  feature-margin match. No replacement null was silently generated.
- NOVA public data contains787 rows although the paper reports786. Keep the
  unresolved discrepancy visible; do not invent a row exclusion. NOVA combines
  retained human positives with automatically proposed/verified additions, not
  independent human verification of all matrix cells.

## Classification Authorization Gate

Of6993 nonempty matched NOVA features,246 descriptions have exact reusable labels;
6747 need classification. Forecast:844 initial batches of8, uncertainty-triggered
adjudication, bounded replacement allowance; expected$1.2473 and conservative
upper$9.5316. Exact payloads/token assumptions are frozen in
`classification_feasibility/`. The conservative bound assumes live admission at
the existing16000-input/2048-output-token caps and no more than one replacement
per initial/adjudication request. Larger exception-recovery budgets require a
new forecast and authorization, not an implicit third attempt.

The previous project's spending ledger has not been reset, extended or reused
as permission. Paid classification requires separate authorization. A proposed
$10 additional cap would cover the current conservative forecast, but is NOT
authorized by this document. The live collection adapter must reuse the existing
transactional reservation/receipt controls and preserve every uncertain charge.
Do not send the saved request payloads outside those controls.

Once authorized, collect/adjudicate unresolved features, preserve reused labels
and flags, and create exactly one final label per feature. The paid collection
adapter is pending; do not interpret these offline request files as a running
collection. Import the complete resulting label file:

```sh
.venv/bin/python ISC-CI_LLM_validation/run_nova_matched.py --stage import-labels --labels /absolute/path/to/nova_final_labels.csv
.venv/bin/python ISC-CI_LLM_validation/run_nova_matched.py --stage preflight
```

Import requires exact feature IDs/descriptions, integer task IDs0..32,
explicit uncertainty/out-of-inventory flags, automated=true and
human_validated=false. Training additionally verifies imported file hashes and
that reuse has not silently removed cached uncertainty.

## Training Handoff

After complete labels and preflight, the implemented native training entry points
are `--stage stage1 --condition SOURCE --seed SEED` and
`--stage stage2 --condition SOURCE --seed SEED --minimum 4` (or1).

`--stage smoke` completes seed0 for all five sources and ten context variants,
checking the original argument scorer. This is an engineering/execution gate,
not a behavioral-fit criterion. Seeds1..3 are blocked without a passed,
hash-verified all-source smoke gate. After passing, complete all remaining seeds
regardless of preliminary behavioral agreement. No automatic full-sweep command
has been exposed yet.

Native Stage1 saves epochs5/10/20/30/40 with optimizer, Torch/NumPy/Python RNG
state and semantic embeddings. Resume parity has been tested on a synthetic
fixture; no large-domain training has yet validated runtime or convergence.
Stage2 reuses capped-support sampling,400epochs,1024episodes/epoch,batch128,
128D layers,.001 learning rate and.5 task-loss weight.

Primary human evaluation, matched original ISC triplets/control-learning adapters,
full representation diagnostics, bootstrap summaries and final figures remain
to be implemented/run after classification. Do not call the preparation figure
a learned-model result. Never compare individual independently initialized
hidden-unit coordinates; compare RDMs and predictions.

## Later Stages

`--stage ablation-plan` freezes the offline rules and single-seed pilot list.
`--stage offline-ablations` is blocked until primary evaluation is complete.
Only ablation primitives and their constraints have been tested so far; no
ablation matrices have been generated. Full neural ablation orchestration and
exposure sensitivity are pending. The required filtered NOVA human-equivalent
exposure is approximately5996epochs; do not launch it automatically. No V7
generation or applicability collection is authorized.

## Test Evidence

All new modules were introduced after failing import tests. Detailed RED/GREEN
evidence is in `SCRATCHPAD.md`. The final offline preflight passed33 tests in4.59s
using the active `.venv/bin/python`, including native update/continuation parity,
source-bound gates, coverage, label integrity, and randomization constraints.
