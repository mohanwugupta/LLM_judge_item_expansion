# ISC 70-Epoch Sensitivity Analysis

## Authorized Comparison

The investigator requested 70 epochs after observing steep positive-recall gains
at epoch 30. Preserve all previous runs. Train 52 models from original seeds:
matched full-human baseline, six Luna V3/V3.1 conditions, and six source-pruned
V4 conditions, each with seeds 0-3. Only Stage 1 training duration changes.

Use the same original 350 objects, matrices, existing automated task labels,
approved complete-target adapter, auxiliary supervision, architecture, native
Adam .05, full-output BCE and batch size 64. Human stimuli and scoring remain
external tests; they never select epochs, labels, thresholds or features.

Epoch 70 is the prespecified extended endpoint. Save diagnostic checkpoints at
30, 40, 50, 60 and 70, with exact weight parity to every existing epoch-30 model
as a mandatory gate. Any mismatch halts the run, rather than silently comparing
different trajectories. The native trainer is called one epoch at a time;
batched diagnostic-only forwards have no random draws or weight updates.

## Outputs

Training: `ISC-CI_LLM_validation/artifacts/luna_isc_70epochs_20261206_v1/`

Reports: `ISC-CI_LLM_validation/reports/luna_isc_70epochs_20261206_v1/`

- `learning_to_70.png` / `.pdf`: actual optimized BCE; pooled, semantic and
  auxiliary positive recall; pooled and semantic precision. Shading spans seeds.
- `human_agreement_to_70.png` / `.pdf`: all four frozen mappings of the original
  234 human triplets, with item/seed intervals and fixed released-ISC reference.
- `human_triplet_predictions.csv.gz`: item-level predictions at every milestone.
- `paired_agreement_change_from_epoch30.csv`: paired item/seed changes; exploratory
  multiple comparisons, not corrected hypothesis tests or equivalence claims.
- `geometry_per_seed.csv`: comparisons to both matched-epoch human geometry and
  a fixed epoch-30 human reference, excluding own seed for human self-reference.
- `epoch30_prediction_parity.csv`: exact choices and margins within 1e-12 versus
  previous exported predictions, in addition to the strict weight-parity gate.
- `controls_70/`: original Experiment 2 size-vector geometry, blocked/interleaved
  adaptation, and Experiment 3 human comparisons from the epoch-70 models.
  `CONTROL_RESULTS_READABLE.md` uses explicit threshold names.

Control learning reuses the released all-network update routine and its original
trial data, .975 distractor strength, .18 MAE stopping criterion, independent
output-noise recipe and scoring. The existing 200-epoch safety cap remains;
capped fits must be reported as nonconverged, not successful replications.
Experiment 2 human/model inventory limitations remain unchanged.

## Resume and Reproduction

Existing 30-epoch files contain weights but not Adam state. Therefore these runs
start from the original seeds; loading old weights and restarting Adam is not
treated as continuous training. New `resume.pt` files save model, optimizer,
Torch RNG, NumPy RNG, completed epoch and diagnostic history every five epochs.
An interrupted run resumes from that exact safe point, recomputing at most four
unsaved epochs. Completed models and report files are hash checked before reuse.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
MPLCONFIGDIR=/private/tmp/iscci-compression-mpl \
.venv/bin/python ISC-CI_LLM_validation/run_luna_epoch_extension.py --stage all
```

Stages `prepare`, `train`, `summarize`, and `controls` are available separately.
Keep only one production process active. Progress is in `status.json`, `run.log`
and per-seed `learning_curves.csv`. Once semantic training finishes, the report
and epoch-70 controls run automatically. No paid model calls or new ISC-CI
training are part of this run. No automatic GitHub push is requested here.
