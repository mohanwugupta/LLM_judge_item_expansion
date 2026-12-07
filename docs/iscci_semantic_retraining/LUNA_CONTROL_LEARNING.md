# Luna ISC Control Learning: Experiments 2 and 3

## Scope

User authorized these experiments on 2026-12-06. Reuse 56 existing full-domain
semantic checkpoints: four seeds for matched human, six V3/V3.1 conditions, six
source-pruned V4 conditions, and four released reference checkpoints. This does
not retrain the semantic feature spaces or run ISC-CI.

Primary control fits deliberately reproduce the **actual released code**:
`ISCModel.load_old_model_weights` and `ISCModel.train`, including the ineffective
freeze and partial task-bias assignment. They are not a corrected frozen-control
experiment. These discrepancies are already documented in the pipeline audit;
changing them here would confound the new comparison with that earlier ablation.

## Frozen Protocol

- Original 350 objects, original auxiliary size labels and trial generators.
- Adaptation: blocked and interleaved full-distractor inputs, two control cues,
  five epochs, native 1,000-draw orthogonality metric at each original log point.
- Experiment 2: original 10,000-draw size-vector split-half cosine analysis of
  pretrained size-context representations; RoundThings human geometry separately.
  Different object inventories prohibit a manufactured item-level correlation.
- Experiment 3: five cues, target strength 1, distractor strength .975, native
  Adam .05 / full-output BCE / batch 64, stop at mean size-output MAE <= .18.
  A 200-epoch safety limit marks failures as capped, not successful replications.
- Output indexing is structural: the size outputs follow all semantic outputs.
  The other control-training targets remain zero, exactly as in the release.
  Feature-count-dependent full-output loss weighting is **not** silently changed.
- Reproduce cell29's 71 independent noisy evaluations per trained model: output
  Gaussian SD 1.2 for MAE/RT and a separate SD 1.175 draw for choices; no clipping.
  Only the two scored output-noise coordinates are sampled, preserving their
  exact marginal distribution but not a full-width historical RNG trajectory.
- Four independent semantic seeds, each with a deterministic control seed;
  71 noisy repetitions are not treated as 71 independently trained models.

Human preprocessing is the unedited `load_behavioral_data` exclusion routine.
Use correct-trial log RT and all-trial error in non-random participants and
blocked/interleaved conditions. Report original eight-cell condition profiles,
original repeated-measures ANOVAs, category-interference contrasts, Pearson and
Spearman correlations, leave-one-cell-out rating-scale mapping error, and crossed
human-participant/semantic-seed bootstrap intervals. Report human split-half
profile reliability separately from an item-level noise ceiling.

No human observations select judgments, thresholds, feature sets, or settings.
No paid API calls. Original semantic checkpoints and historical results are
hash protected. No hidden-unit coordinate alignment across models.

## Locations

Training and item predictions:
`ISC-CI_LLM_validation/artifacts/luna_control_learning_20261206_v2/`

Human comparisons and figures (created after the fits finish):
`ISC-CI_LLM_validation/reports/luna_control_learning_20261206_v2/`

Progress: `status.json`, `run.log`, and each fit's `training_progress.csv`.
Completed fits resume only after output hash verification. An interrupted fit
restarts from its original semantic checkpoint, not a partially saved optimizer.
V1 contains preparation only; no scientific fits were run there.

## Commands

```bash
.venv/bin/python -m pytest -q \
  ISC-CI_LLM_validation/tests/test_luna_control_learning.py \
  ISC-CI_LLM_validation/tests/test_source_v4_training.py

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
MPLCONFIGDIR=/private/tmp/iscci-compression-mpl \
.venv/bin/python ISC-CI_LLM_validation/run_luna_control_learning.py --stage all
```

Stages `prepare`, `run`, and `compare` can also be invoked individually.
Statistics reuse the existing cleanroom pingouin 0.5.5 installation; plotting
reuses the isolated comparison dependencies. This leaves the semantic-training
environment and previous replication outputs untouched.
