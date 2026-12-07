# Archived ISC Workflows

Current training: `isc_training.py` and `configs/isc_training.json`, described in
`docs/iscci_semantic_retraining/ISC_TRAINING.md` at the project root. Generated
historical runs were physically archived under `archive/isc_history_20261122/`,
with compatibility links. That archive also contains the pre-cleanup source/docs
snapshot. The old native runner now requires `--profile archived-native`.

The default semantic retraining entry point now runs ISC only, using the original
ISC constructor and training method. Historical scientific modules and data stay
at their original paths because existing source manifests, checkpoint loaders
and reports hash/reference them. Moving those files would break reproducibility.
This is an archival index, not deletion or a claim that old results are invalid.

Historical paths:

- `semantic_retraining/cli.py`: old staged32-class training/crossed downstream workflow.
- `semantic_retraining/provisional.py`: old fixed-budget/convergence experiments.
- `semantic_retraining/upstream_faithful.py`: original-first joint ISC/downstream experiment.
- `configs/semantic_retraining*.json`, `configs/provisional_isc*.json` and
  `configs/upstream_faithful*.json`: preserved historical protocols.
- Their `artifacts/semantic_retraining_*` and `reports/semantic_retraining_*`
  directories remain unchanged. No large data is duplicated or moved.

Use the explicit compatibility launcher in this directory for old staged commands:

```bash
python ISC-CI_LLM_validation/archive/isc_legacy/run_semantic_retraining.py --stage plan
```

Equivalently use the current entry point with `--profile legacy`. The historical
classification/CPU Slurm scripts explicitly select that profile now, retaining
their previous meaning. The original-first joint study remains available with
`--profile upstream-faithful`; it is not the new ISC-only default.
