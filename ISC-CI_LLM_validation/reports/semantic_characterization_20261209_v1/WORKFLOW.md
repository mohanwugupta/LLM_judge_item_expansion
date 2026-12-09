# Phase 0 and Experiment 1.1 Reproduction

## Scope

No cognitive training, provider calls, new behavioral forward passes, feature
judgments or later experiments. The feature-reconstruction logistic regressions
are small cross-validated statistical measurements, not new ISC models. All human
behavior and raw/hub/context-representation evaluations are reused from the
completed unified/expanded study at commit `6563207`.

## Commands

From the repository root, with the existing published dependency bundles restored:

```sh
export PYTHONPATH=ISC-CI_LLM_validation:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/iscci-exp11-mpl
.venv/bin/python -m semantic_retraining.characterization_pipeline --stage phase0
.venv/bin/python -m semantic_retraining.characterization_pipeline --stage preflight
.venv/bin/python -m semantic_retraining.characterization_pipeline --stage measure
.venv/bin/python -m semantic_retraining.characterization_pipeline --stage synthesize
.venv/bin/python -m semantic_retraining.characterization_pipeline --stage finalize
.venv/bin/python -m semantic_retraining.characterization_pipeline --stage publish
```

Use a new versioned output directory to change a frozen input or scientific
configuration. Existing completed view markers validate their files and skip
recalculation. `--stage all` stops after finalizing Experiment 1.1; it never starts
the next experiment or automatically publishes to GitHub.

`inputs/semantic_characterization_20261209_outputs.tar.gz` contains projected
matrices, identities, task-label provenance, phase-0 source hashes, corrections
and offline preflight evidence. Extract into `ISC-CI_LLM_validation` without
overwriting files that differ. Detailed primary measurements are published
directly in this report directory, including per-view sample IDs and predictions.

## Inputs and Missingness

Twenty source/domain views map to 16 unique active-matrix analyses. Exact active
matrix aliases share the same category metadata and substantive content labels;
NOVA aliases differ only in the recorded label reuse provenance. Each original
per-view provenance table remains available in the artifact bundle. Source columns
that are empty on a restricted domain are retained in projected matrices but
excluded from covariance/information calculations. Summary density denominators
are explicit.

Human Stage 1 numeric tasks remain unnamed because their dictionary is not
verified. Existing exact-description automated labels are reused for human context
features where available; these are not original human semantic-type judgments.
All confidence/conflict flags are preserved. Original context norms have no full
matched-277 projection, and expanded NOVA has detailed verified category labels
for only 277/787 objects. Unknowns are never imputed as a substantive category.
Bridge counts on incomplete metadata are observed bridges, not proof that the
remaining features do not bridge categories.

## Estimands and Uncertainty

- Pair summaries use inverse-inclusion weights over prevalence strata. Undefined
  correlations are NA. Exact object-pair tables are retained.
- Triple summary means in `feature_space_summary.csv` balance retrieval strata.
  `triple_design_weighted_estimates.csv` separately estimates population-weighted
  means. Only 24 sampled triples per unique view have pairwise-null calibration.
- Sampling intervals describe Monte Carlo sample uncertainty conditional on a
  fixed feature matrix. They are not uncertainty over semantic environments.
- Feature-readout folds are object-disjoint; the prevalence-only baseline uses
  training-fold labels only. Interaction gains are not proof of irreducibility.
- Support compatibility/entropy use uniform compatible-feature weights under a
  descriptive protocol. They are not an analytic episode distribution or posterior.
- Existing behavioral uncertainty uses the historical paired item/seed procedure.
  `paper_statistic` equals Pearson correlation for similarity and induction;
  the source table's metric name is not changed or confused with choice rates.
- Behavioral macro-correlations are descriptive unweighted dataset averages;
  inference must use per-dataset contrasts and their saved intervals. No large
  cross-environment behavioral regression was fit.

## Integrity and Development Corrections

Initial exploratory artifacts remain untouched locally. Three pre-publication
corrections are recorded rather than hidden:

1. Rename the registry's misleading independent-environment count to seven named
   sources without claiming independent environmental draws.
2. Randomly select calibrated triples within prevalence strata rather than using
   the lexicographically first feature IDs. Primary measurements were recomputed;
   initial calibration diagnostics are not primary results.
3. Correct the new figure selector to read the historical `paper_statistic` field.
   The initial empty figure and its manifest are retained as development evidence;
   no historical behavioral statistics were modified.

The original human and LLM matrices, training configurations, old reports and all
280 registered checkpoint files are hash-verified by the completion gate. The
publication bundle excludes locks, credentials, accounting files and redundant
initial per-view diagnostic copies. Primary tables, all new code/tests and the
correction records are retained. No individual hidden-unit coordinates are aligned
or averaged across networks.

## Figure Index

`figure_manifest.json` pairs every PNG with its exact source CSV and SHA256.

1. Environment, experience and mechanism framework.
2. Common-domain inventory, density and rarity.
3. Feature-prevalence distributions.
4. Population-weighted pairwise correlations.
5. Exact synthetic information controls and calibrated natural triples.
6. Spectra and effective dimension.
7. Preliminary context compatibility and query ambiguity.
8. Actual historical inventory/exposure competitor.
9. Semantic composition and missing labels.
10. Existing paired behavioral contrasts.
11. Expansion and original ISC triplet judgments, all four mapping variants.
