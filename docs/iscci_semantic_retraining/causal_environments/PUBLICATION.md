# Primary Results Publication

The primary causal-environment training and evaluation queue completed:

- 24 new ISC40 models.
- 128 new ISC-CI400 models.
- 8 exactly verified checkpoint reuses.
- 136 complete original-task model evaluations.

## Results

Directly browsable reports, figures and source tables are under
`ISC-CI_LLM_validation/reports/causal_environments_20261210_v1/`.

Start with `COMMON_DOMAIN_REFERENCE_GATE.md`, `EXPERIMENT_A_RESULTS.md`,
`EXPERIMENT_B_RESULTS.md`, `paired_hierarchical_contrasts.csv`,
`per_environment_seed_statistics.csv`, and
`figures/environment_mechanism.png`. Coverage, constant-response baselines,
human reliability, representational agreement and novel-probe tables are also
included. Reports are generated descriptive outputs; this publication does not
claim that a separately reviewed empirical synthesis or conditional V6/NOVA
source-inventory replication has been completed.

## Large Outputs

The Git LFS archives are named
`ISC-CI_LLM_validation/inputs/causal_environments_20261210_outputs.part*.tar.gz`.
The adjacent `causal_environments_20261210_outputs_publication_manifest.json`
records every archive SHA256 and every included member SHA256. Archive contents
are verified byte-for-byte before publication.

They contain generated matrices, selection/feasibility diagnostics, fit and
source manifests, final checkpoints, final optimizer/RNG resume states, learning
curves, original item/trial predictions and saved probability/probe arrays.
Earlier intermediate checkpoints remain local rather than being duplicated in
Git LFS. Logs, live process IDs, locks and credentials are excluded.

After fetching the LFS files, extract all parts from inside
`ISC-CI_LLM_validation`; member paths start with `artifacts/` or `reports/`.
Earlier published input/model bundles are still dependencies for reused models
and original datasets. No earlier scientific outputs have been changed.

## Verification And Reproduction

The publisher verifies frozen source hashes, all new checkpoint completion
hashes, every neural evaluation and deterministic prediction-cache completion
record, and the final evaluation tables. The original comparison figure was
visually inspected. Combined offline tests: **57 passed in 5.48 seconds**.
Publication-specific tests followed RED (missing module), then GREEN.

```bash
export PYTHONPATH=ISC-CI_LLM_validation:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m semantic_retraining.causal_publication
```

This command does not train, call providers, change labels or modify scientific
results. It verifies and reuses existing matching archives on subsequent runs.
The conditional information/advanced-null branches retain their failed or
insufficient-replication feasibility status; they were not silently trained.
