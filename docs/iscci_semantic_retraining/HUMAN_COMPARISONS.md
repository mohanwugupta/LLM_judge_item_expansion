# Frozen ISC-to-Human Comparisons

Implements `PRD_ISC_Human_comps.md`. This is a new experiment, not a rerun of
Stage 1 training or the earlier shared-encoder context-only comparisons.

## Inputs and Fixed Decisions

- 48 converged Stage 1 encoders, `semantic_retraining_20261103_provisional_convergence`.
- 24 original350 references: released10, historical10, corrected4. The latter
  controls did not satisfy the new strict convergence criterion.
- Authoritative full293 embedding table, independently verified in all four
  original ISC-CI checkpoints and against the original human data loader.
- Original350 comparisons use only the existing266 verified category-consistent
  crosswalk; 24 unmatched names and three conflicts remain missing.
- Frozen human protocol1.1.0, original stimuli, source observations, scoring,
  LCA seed20260804, grouped five-fold CV and 2000-draw item/seed bootstrap.
- New32 taxonomy intentionally omits Associated object by investigator decision.
  Provisional labels remain unreviewed; no outcome can revise them.
- No Stage1 retraining, no196 factorial, no two deferred completed V4 ensembles.

## Execution

Use an environment with the repository's scientific dependencies and pandas2.x.
Each worker is single-threaded; limit process count to available memory/CPUs.

```bash
export MPLCONFIGDIR=/tmp/iscci-semantic-mpl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python ISC-CI_LLM_validation/run_isc_human_comparisons.py --stage all --dry-run
python ISC-CI_LLM_validation/run_isc_human_comparisons.py --stage all --resume --workers 4
```

Default artifacts and reports:

```text
ISC-CI_LLM_validation/artifacts/semantic_retraining_human_behavior_20261103/
ISC-CI_LLM_validation/reports/semantic_retraining_human_behavior_20261103/
```

These names satisfy the existing preservation guard. `--output-dir` and
`--report-dir` allow a new versioned namespace. Do not reuse a namespace after
changing inputs or training settings.

`all` executes audit, baseline, direct similarity, task RSA, diagnostic transfers,
48 matched fits, then24 focused crossed fits, original human evaluation,
representational comparisons, uncertainty, and reports. It fails closed at the
baseline or transfer gates; a poor LLM behavioral correlation is not a gate failure.

Individual stages:

```bash
python ISC-CI_LLM_validation/run_isc_human_comparisons.py --stage audit
python ISC-CI_LLM_validation/run_isc_human_comparisons.py --stage baseline --resume
python ISC-CI_LLM_validation/run_isc_human_comparisons.py --stage direct
python ISC-CI_LLM_validation/run_isc_human_comparisons.py --stage rsa
python ISC-CI_LLM_validation/run_isc_human_comparisons.py --stage smoke
python ISC-CI_LLM_validation/run_isc_human_comparisons.py --stage matched --resume --workers 4
python ISC-CI_LLM_validation/run_isc_human_comparisons.py --stage crossed --resume --workers 4
python ISC-CI_LLM_validation/run_isc_human_comparisons.py --stage evaluate --workers 4
python ISC-CI_LLM_validation/run_isc_human_comparisons.py --stage representations
python ISC-CI_LLM_validation/run_isc_human_comparisons.py --stage statistics --workers 4
python ISC-CI_LLM_validation/run_isc_human_comparisons.py --stage report
```

Direct similarity and RSA evaluate the entire audited registry. Explicit source
and seed filters apply to downstream `matched`, `crossed`, and `evaluate`:

```bash
python ISC-CI_LLM_validation/run_isc_human_comparisons.py --stage matched --condition human --all-seeds --resume
python ISC-CI_LLM_validation/run_isc_human_comparisons.py --stage crossed --semantic-source v2 --context-source human --seed 2 --resume
python ISC-CI_LLM_validation/run_isc_human_comparisons.py --stage evaluate --semantic-source v2 --context-source human --all-seeds
python ISC-CI_LLM_validation/run_isc_human_comparisons.py --stage all --evaluate-only --workers 4
```

Omitting `--seed` means all four paired semantic/downstream seeds0–3.
Unscheduled source pairs are rejected, never automatically added.
Crossed training requires all48 matched checkpoints to restore correctly.
`--evaluate-only` never launches training; required completed models/gates must
already exist. `--dry-run` writes nothing and performs no fitting or scoring.

## Resume and Preservation

Complete fits are reused only after signature, matrix, checkpoint, exact frozen
embedding and padding checks. Interrupted downstream fits restart the original
deterministic training loop; the original trainer does not save optimizer/RNG
progress. No claim of mid-epoch resume is made. Stage1 fits are never touched.

Already-passed baseline evidence is hash-verified and reused, not rewritten.
Behavior predictions reuse original per-model caches only when checkpoint,
scorer, data, protocol and output hashes agree. Summaries and contrasts cache
the fixed seed/repetition count and exact item-table content. Concurrent runs
must not target the same stage/output namespace.

## Reading Results

Reports contain `AUDIT.md`, `ORIGINAL_BASELINE_VALIDATION.md`, `RESULTS.md`,
one combined `source_data/condition_summary.csv`, per-seed tables, coverage,
paired contrasts, reliability, task RSA and five figure families (SVG/PDF/PNG).
Each model's human item/trial predictions are retained in the artifact namespace.

Do not pool domains, average hidden vectors across independently trained seeds,
interpret preference as accuracy, interpret reliability as an unconditional
ceiling, treat condition families as independent experiments, or regard a
replication-consistency envelope as a formal equivalence test. Full/common266
coverage and CV mappings are separate. Missing predictions are NaN, never zero.
Raw matrices and the shared original293 table have one realization; their
broadcast copies exist only for paired conditional contrasts.

Task RSA reports per-task Pearson(feature-row correlation, representation cosine)
with valid pair counts. New32 and original36 remain separate. These point estimates
are not the original padded-index bootstrap reference (.377/.524), whose source
behavior and previous results remain archived unchanged.

Human behavior remains an external test. Annotation review must be conducted
without using these outcomes; corrected labels require new versioned training
and validation rather than replacing this experiment.
