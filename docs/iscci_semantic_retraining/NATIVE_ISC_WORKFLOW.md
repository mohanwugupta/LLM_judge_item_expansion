# Native ISC Workflow

**Historical native workflow.** For the active direct-import original trainer,
use [ISC_TRAINING.md](ISC_TRAINING.md). The dispatcher now defaults to that
workflow; this older runner is explicit via `--profile archived-native` and a
copied config with a new output directory. Its old gates/results are preserved,
not the prerequisites for the current original-human reference check.

Current audit: `ISC_CLEANROOM_AUDIT.md`. The older scoped opt-in review is stale
after correcting its missing-noise-generator rationale. Do not use it as current
training authorization; no new alternative-feature training is launched by the
isolated audit. Native scientific training code itself remains unchanged.

Implemented 2026-11-22. This is the default ISC workflow, not ISC-CI.

**Subsequent full-replication hold:** the investigator requested every original
ISC experiment before further comparisons. Default `train` now additionally
requires the separate full-ISC replication gate; it is currently blocked. The
commands below document the completed initial native run and future workflow,
not authorization to bypass that hold. See `ISC_PAPER_REPLICATION.md` for the
full source check, reproduced results and unresolved gaps. No ISC-CI gate is used.

## Scientific Boundary

Both original-human replication and current-data fits call the unmodified
upstream ISC constructor and `.train()` method. The training engine is
`semantic_retraining/native_isc.py:fit_native`: enabled biases, uniform original
initialization, Adam.05, batch64, fixed30epochs. There is no separate custom loss,
convergence schedule, context-inference model, or downstream behavioral gate in
this path. Native fixed-budget completion is not a convergence claim.

Original reference:350objects,2,541semantic features,355auxiliary outputs,
original33semantic+3auxiliary numeric task IDs. Literal original parsing is
retained for historical replication only. It needs no Qwen classifications or
current matrices. Ten independently seeded native fits are used. Previously
completed native fits may be hash-verified and reused; they are not relabeled
as newly trained. Without that optional local cache, the same stage fits them
from scratch. Historical RNG/backend/library provenance is not fully recovered.

Adaptation: each frozen293-object feature matrix plus its existing Qwen32
feature-to-task assignments; complete semantic targets; original-style size,
category and naming supervision; same native ISC engine. Size/category use only
266verified metadata mappings. Naming/identity uses all293object IDs already
known from the matrix, without inventing metadata. There are35task inputs.
Task memberships, inventory dimensions, per-object exposure, parser correction,
and incomplete auxiliary metadata remain explicit differences from the reference.

## Label Audit

All12enabled conditions have complete technical Qwen coverage:2,751distinct
descriptions; no missing feature assignments. Three descriptions in V4 ensemble
source-only retain uncertainty. Full V4 ensemble locked/calibrated conditions
remain deferred at the investigator's request. No classifier calls were made.

Coverage is not independent human verification. The archived R2 labels and
uncertainty remain unchanged. Exploratory current-data fitting requires explicit
`--allow-unreviewed`. Missing/invalid labels block training, even with this flag.
If a future inventory introduces missing descriptions, run the existing
source-grounded R2 classifier in a new namespace; do not invent IDs or silently
reclassify existing descriptions. No coverage-driven cluster rerun is needed now.
The earlier targeted R2 audit also recorded43 confident-label concerns, not an
estimated error rate. Those review concerns are not resolved by complete coverage
and were not silently repaired during this implementation.

Feature descriptions, object rows and all source file hashes are checked before
fitting. Changes require a new output namespace. Four prespecified seeds are
used for each adapted condition; native mid-epoch restart is not supported.
Completed fits are verified and skipped; interrupted fits restart from epoch0.

## Commands

From the project root:

```bash
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage plan
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage prepare
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage reference
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage replicate
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage train --conditions human --allow-unreviewed
# All12enabled conditions, four seeds each:
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage train --allow-unreviewed
python ISC-CI_LLM_validation/run_semantic_retraining.py --stage report
```

Each command runs one stage. There is no automatic downstream training. `reference`
can run independently of `prepare`/classification/current-data inputs. `replicate`
checks original ISC core RSA before adapted training. It is separate from all
historical downstream gates, which are preserved unchanged. The fresh RSA branch
uses the existing original-analysis wrapper and requires compatible Numba and
llvmlite; locally the compatible runtime is selected with
`PYTHONPATH=/private/tmp/iscci-original-rsa-deps`. That macOS runtime is not a
portable cluster environment.

## Cluster

Retrieve tracked LFS inputs, then restore verified bundles:

```bash
git lfs pull
python ISC-CI_LLM_validation/run_semantic_inputs.py --install
python ISC-CI_LLM_validation/run_semantic_inputs.py --install \
  --manifest ISC-CI_LLM_validation/configs/isc_native_metadata.json \
  --bundle ISC-CI_LLM_validation/inputs/isc_native_metadata.tar.gz
```

The additional small bundle supplies the already verified crosswalk. It does not
regenerate matrices, annotations, or source metadata. Conflicting files stop
installation instead of being overwritten. The original full-human data comes
from the existing frozen input bundles. The saved R2 classification archive is
already tracked. No Qwen GPU job is needed for the enabled cohort.

`run_native_isc.sh` requests2CPUs/16GB, no GPUs, and runs one explicit stage:

```bash
sbatch --export=ALL,PIPELINE_STAGE=reference ISC-CI_LLM_validation/run_native_isc.sh
# After it finishes:
sbatch --export=ALL,PIPELINE_STAGE=replicate ISC-CI_LLM_validation/run_native_isc.sh
# After a passing replication and prepare:
sbatch --export=ALL,PIPELINE_STAGE=train,CONDITIONS=all,ALLOW_UNREVIEWED=1 ISC-CI_LLM_validation/run_native_isc.sh
```

Run `prepare` on the login node after installing inputs. These commands do not
submit dependencies automatically. Default Slurm stage is `plan`, not training.

Update2026-11-22: core replication alone no longer opens default training; the
full-paper guard remains strict. See `ISC_PRACTICAL_REPLICATION_RESULTS.md` and
`ISC_DISCREPANCY_LEDGER.md` for completed repairs and unresolved controls. The
explicit CLI flag `--accept-documented-isc-limitations` checks a separate scoped
review before permitting native feature-space comparisons. The batch script
above does not silently accept those limits; do not submit its train stage
expecting the old core-only gate. No new alternative fits were automatically run.

## Results and Limits

Current output/report namespace: `semantic_retraining_isc_native_20261122_v2`.
The preceding unversioned directory contains only an initial preparation audit,
not trained models; it is not used by the final configuration.

Completed local execution: ten existing native original-human fits adopted
unchanged, original core-RSA gate passed, and48new current-data native ISC fits
completed (12enabled conditions x4seeds). Several smaller V3/V3.1 conditions
recover only about66-75% of positive training targets at fixed30epochs. This
underfitting is reported, not hidden or repaired by extending the schedule.
All4,545protected previous scientific files remain unchanged;275tests passed.

The independent ISC gate reproduces original core RSA (.367443/.507949 versus
.376618/.523999; frozen absolute tolerance .05). This is not a formal equivalence
test or evidence that every original paper simulation has been replicated.
The report lists original ISC evaluation coverage, including missing original
predictive scoring code for the notebook's human-data preview cells and
additional controls/task-learning simulations that were not automatically run.

Reporting separates raw feature-matrix and semantic-hub RDM agreement on common
verified objects. Ensemble references average RDMs, never hidden coordinates.
Across-seed mean/SD is not human-item/participant uncertainty. No representational
correlation is described as human behavioral accuracy.

## Archive Compatibility

Historical code/data remain at their original paths to preserve manifests and
loaders. `ISC-CI_LLM_validation/archive/isc_legacy/README.md` indexes these older
workflows and provides a compatibility launcher. The old joint original-first
study remains explicit via `--profile upstream-faithful`; old staged commands
use `--profile legacy`. Their frozen gates, configs, checkpoints and scientific
results are untouched. The old classification/CPU Slurm scripts now explicitly
select legacy behavior so the new default cannot change their meaning.
