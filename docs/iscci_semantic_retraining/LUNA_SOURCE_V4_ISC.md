# Source-Only V4: Original ISC Training

## Authorized Run

User authorized ISC training and comparisons on 2026-12-05. This run uses the
completed Luna V3.1 A/B/C source-only judged matrices, not a full cross-product
V4 completion and not ISC-CI. It makes no paid API calls or new task labels.

Six conditions: A/B/C x locked (>0) / previously calibrated (>=1), four seeds
each (0-3): **24 new models**. Both thresholds are frozen, not selected from
human outcomes. Feature inventories remain 35,177 / 15,145 / 31,168 respectively,
including all-zero columns. No feature subsampling or >3-object retention filter.
All 350 original objects and all 33 existing automated semantic task classes
are represented in every condition. Original auxiliary supervision is unchanged:
355 outputs, 1,050 positive object-task patterns, three auxiliary tasks.

The unedited hash-pinned original ISCModel.train is called directly with the
existing approved full-target adapter: hub64/task16/dependent128, biases,
Adam .05, 30 epochs, batch64, CPU, one Torch thread. Dataset construction and
initialization/optimizer/sampler/schedule are the existing native-pipeline ones.
The historical terminal-feature-ID parsing bug remains corrected, as previously
approved for the matched human/Luna baseline. No scientific training setting
was changed for V4.

## Locations

Training and status:
`ISC-CI_LLM_validation/artifacts/luna_v4_source_isc_20261205_v2/`

Comparisons, when complete:
`ISC-CI_LLM_validation/reports/luna_v4_source_isc_20261205_v2/`

`status.json` records current condition/seed and completed model count;
`run.log` records starts/completions. Each completed checkpoint has a protected
protocol, hub export, learning curves, exposure/fit diagnostics and completion
hashes. Completed seeds are reused on resume; partial exports are never
silently overwritten. The v1 directory preserves both the initial preflight
path error and the later diagnostic failure; it is not the active run.

## Comparisons

Reuse 48 checkpoints: four full-human corrected models; 24 existing Luna V3/V3.1
models; ten released ISC and ten literal-human retrains. Do not retrain or
overwrite those baselines. This is the matched **full 350-object Stage 1** cohort.
Older 293-object V2/V4 conditions are not mixed in as if they shared this domain;
the documented full-domain V2 feature-description bottleneck remains.

The automatic comparison stage reuses existing checkpoint/hub loaders, original
234 human triplets, frozen four stimulus mappings, cosine/choice scorer and
bootstrap utilities. It checks exact old choice parity and margin parity within
1e-12. Raw matrices, learned hub RDMs and human behavior are reported separately.
RDMs, never independently initialized hidden coordinates, are averaged.
Paired source-parent, human-baseline and locked/calibrated comparisons resample
the same seeds and items. Geometry/behavior relationships are descriptive across
dependent conditions, with and without the human reference; not causal tests.

Four figures (PNG/PDF/SVG): geometry, human triplets, between-condition geometry,
and training/inventory diagnostics. Item-level predictions, raw/hub RDMs,
intervals, per-seed metrics, curves, mappings and provenance accompany the report.
The job does not proceed to ISC-CI or new control-learning experiments. Original
ISC paper name-mapping/noise-recipe gaps remain explicitly documented; this
semantic-pretraining comparison does not claim those experiments were rerun.

All automated task labels and 62 provisional applicability flags are retained;
neither is claimed human-verified. Ungenerated source cells are unjudged, not
verified negatives. No thresholds, features, labels or settings are revised
using the human evaluation results. Lower BCE across different inventories is
not evidence of better cognitive prediction or equal convergence.

## Reproduction

The current job was launched with caffeinate to prevent idle sleep for its
lifetime. Do not launch a duplicate job. For a deliberate stopped-job resume:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MPLCONFIGDIR=/private/tmp/iscci-compression-mpl-v4
/usr/bin/caffeinate -i .venv/bin/python -u \
  ISC-CI_LLM_validation/run_source_v4_isc.py --stage all \
  --plot-dependency-dir /private/tmp/iscci-compression-deps-20261201
```

Use a NEW report path if a previous comparison directory exists; reports are
immutable. The isolated plotting dependencies must exist for the final stage.
Base NumPy/Pandas/SciPy are imported before that directory is added, avoiding
its incompatible temporary NumPy distribution. No environment packages were
changed during this implementation.

## Tests

TDD RED: new module absent. GREEN: new registry/label/order/binary/source-only
guards and paired item/seed validation pass. Initial real preflight also caught
historical paths resolved outside Box; path preservation now correctly supports
absolute protected input paths, without copying or changing original data.
Related regression suite, including original-trainer, auxiliary parity,
checkpoint/hub parity, scorer and plotting tests: **23 passed in 3.17s**.

The first v1 model completed native training but the new post-training diagnostic
incorrectly sliced the two-element input list instead of slicing both tensors.
No checkpoint was exported and no human comparison was run from that failure.
V1 data/logs and its implementation copy are preserved. V2 corrects only that
diagnostic slice; original training and scientific settings remain unchanged.
The new test first reproduced the shape error (RED), then passed (GREEN).
A second test verifies batched diagnostic loss matches the original full-batch
loss within 1e-7 and that diagnostic evaluation leaves all model weights intact.
