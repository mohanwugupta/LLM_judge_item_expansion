# V4-B ISC-CI Capacity x Training Exposure Pilot

Exploratory, paired seed0 only. No four-seed or other-feature-space sweep is
authorized automatically. The existing no-prevalence results remain untouched.

## Frozen Inputs and Factorial

Use Luna V4-B, original adjudication threshold (>0), with all12,434 nonempty
feature columns over the original293 released object rows. Reuse its exact
frozen epoch40 ISC embedding, including unchanged zero padding. Do not change
object projection, applicability judgments, semantic weights or task sampling.

| Context/dependent dimensions | Epochs | Provenance |
|---|---:|---|
| 128/128 | 400 | Existing seed0 checkpoint; replay must match exactly |
| 512/512 | 400 | Intermediate checkpoint from longer512 trajectory |
| 128/128 | 1600 | Replay400 with Adam/RNG captured, then continue |
| 512/512 | 1600 | Same512 trajectory as its400-epoch prefix |

The original baseline lacks Adam/RNG state, so simply loading its weights and
starting a new optimizer is not an exposure-only continuation. Replay the
native128 loop and require bitwise equality of all weights at400 and training
metrics within1e-12 before proceeding. Diagnostic tests verify uninterrupted
versus resumed weight/metric parity for both dimensions. Both real-data8-epoch
profile runs also exactly match the unchanged native update loop (with only
the512 initialization substituted for that capacity condition).

Unchanged: Adam .001,1024 episodes/epoch,batch128, original .5 task-loss weight,
support sizes requested1/2, uniform feature sampling, capped singleton support,
and original support/query padding. More epochs means four times the episodes,
not a different task distribution. Capacity changes both hidden layers and the
size of the context-to-feature-classification head. There is no meaningful
hidden-unit coordinate alignment between independently initialized widths.

## Resource Gate

Real8-epoch profiles, sequential single-thread CPU fits, measured peak RSS:

| Width | Parameters | Profile elapsed | Peak RSS | Estimated1600 epochs |
|---|---:|---:|---:|---:|
| 128 | 1,656,082 | 4.73s | 0.61GiB | 15.8min |
| 512 | 6,727,186 | 13.06s | 0.93GiB | 43.5min |

Peak includes two models used for parity, not merely parameter memory. Applying
a1.5x runtime allowance gives approximately89min total training; evaluation and
diagnostics are additional. Resource safety limits are4GiB measured process RSS
and6h extrapolated training time, not scientific selection criteria. Both passed.
Actual long-run timings may differ due to startup, checkpoint IO and CPU load.

## Saved Learning and Evaluation

Save epochs25,50,100,200,400,800,1200,1600 for each width, including weights,
Adam, Python/NumPy/Torch RNG, full learning curves and sampling counters.
Resume only from matching, hash-verified snapshots. Evaluate epochs100,200,400,
800,1200,1600 on all original human tasks and the frozen1317-support probes.
The400/1600 cells are the primary pilot; earlier points describe the trajectory.
All epochs retain the same stimuli, scoring, original-scorer checks, original
dependent measures and fivefold measurement-only CV. Human item predictions
are saved before aggregation. Existing released and new-human seed0 predictions
provide descriptive references. Replayed128/400 predictions must match the
existing V4-B baseline. Item-bootstrap intervals have no between-seed uncertainty.

For every feature, freeze one positive support order with a separate local RNG;
evaluate requested one- and two-shot contexts, capping singletons identically
to training. Evaluate all remaining real objects, excluding support and padding.
Save per-feature/shot TP,FP,FN,TN and task identification; summarize micro and
macro precision/recall for prevalence1,2-3,4-7,8+, pooled>=2 and pooled>=4.
Singleton query recall is undefined because support consumes its only positive.
Separate support recall (fitting an observed positive) from shared-feature query
recall (recovering other matrix-positive objects). These are matrix-consistency
diagnostics: source-only zeros are not verified human applicability negatives.
Do not claim generalization to unseen objects or human ground-truth features.

Geometry comparisons use unchanged input/semantic RDM evidence plus context RDM,
dependent RDM and membership-logit comparisons against the exact baseline and
released seed0. Never average or align individual hidden coordinates. Existing
released object aliases and source-only membership limitations still apply.

## Interpretation

Evidence of useful recovery should involve shared-feature query prediction and
the external human tasks, not merely singleton support fitting or overall
accuracy dominated by negative cells. Inspect precision alongside recall, all
human datasets rather than a favorable task alone, and original statistics
separately from descriptive correlation averages. Argument2 preference is not
human-direction agreement. No human result changes judgments or pilot settings.

If capacity, exposure or their combination improves shared-feature prediction
and human validity, propose a four-paired-seed factorial replication, followed
by the same contrasts across remaining feature spaces. Such a proposal is not
authorization to run it. A single seed cannot establish a stable effect or
uniquely attribute the previous deficit to capacity versus optimization.

## Reproduction

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q \
  ISC-CI_LLM_validation/tests/test_capacity_exposure.py
.venv/bin/python ISC-CI_LLM_validation/run_capacity_exposure.py --stage profile
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python \
  ISC-CI_LLM_validation/run_capacity_exposure.py --stage all --workers 2
```

Do not start a second process while the recorded launch is alive. Use the same
version to resume matching snapshots; use a new version for any changed protocol.
Artifacts and reports are in `semantic_retraining_capacity_exposure_20261207_v1`
under `ISC-CI_LLM_validation/artifacts/` and `reports/`. Profile/prefix gates,
source hashes, launch, run log and status document execution. No paid calls,
new labels, ISC retraining or default-pipeline changes are involved.
