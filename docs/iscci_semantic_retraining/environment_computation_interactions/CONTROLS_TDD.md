# Workstream E TDD Evidence

## RED

Tests were written before environment_interactions_controls.py existed.
Command (repository root):

```sh
env PYTHONPATH=ISC-CI_LLM_validation OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest ISC-CI_LLM_validation/tests/test_environment_interactions_controls.py -q
```

Actual exit2: ImportError during collection for the not-yet-implemented controls
module. Preserved log: OUTPUT/E/tdd/red.log. SHA256:
0a11bb699d293cbc11ef3959f501a2f5afc6002858fc63976f453a7bc0be2788.
Initial test source SHA256:
89215d09199f79622ceb319254e7d2341a272252ad6758d6ea58d61b4bfc439f.
The first regression explicitly reproduces the old NaN-observed/2000-NaN-draw
formula returning 1/2001, then requires undefined inference from the repair.

## GREEN

Initial implementation: actual 24 passed in3.33s (pytest exit0). Cases cover
undefined observed statistics, all-invalid and partial bootstrap draws, valid
denominators, finite-only Holm with intact families, probability boundaries,
support masking, gross invalid/unsupported contexts, episode identity pairing,
complete original inventory, four-seed shared coverage, missing datasets/seeds,
strict noninferiority classifications, readout input/parameter isolation,
frozen context adapter, convergence warnings, bit-exact optimizer/RNG resumption,
changed-input rejection, separate24-readout manifest and no accidental fitting.

Additional integration tests exercise the drop-in stable_diagnostic contract,
earlier historical statistical boundary probes, and mandatory parent preflight.
Final GREEN, regression and production evidence is appended after execution.

No scientific test has been weakened to pass. Historical implementations and
outputs remain unchanged; no expensive readout/native fits are part of TDD.

## Final Regression And Production

An additional RED cycle, red_aggregate_exposure.log, actually failed2 tests
(26 passed): missing training_query_label_presentations and missing four-seed
primary_readout_comparison. Implementation added exact query-label exposure
counts and primary four-seed/convergence gates; tests were not relaxed.
Final E-only suite: 28 passed in2.41s. Final combined regression: 63 passed,
2 warnings in19.30s, exit0. Warnings originate from unchanged upstream analysis.py
SettingWithCopyWarning during original-scorer parity tests.

Combined regression command used the E test plus these frozen hybrid suites:
test_hybrid_improvements_bounded_statistics.py, test_hybrid_improvements_math.py,
test_hybrid_improvements_analytic_behavior.py, test_hybrid_improvements_pipeline.py,
test_hybrid_improvements_reporting.py. Logs are retained under OUTPUT/E/tdd.

Actual production command (exit0, production.log):

```sh
env PYTHONPATH=ISC-CI_LLM_validation OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u -c "from semantic_retraining import environment_interactions_controls as e; e.run(allow_training=False)"
```

Results, not projections:

- 284 frozen computational contrasts: 142 Brier and142 log-loss.
- Exactly114 undefined observed contrasts had numeric historical p-values.
  Guard-only repair leaves114 undefined and suppresses their inference.
  Numerically rebuilt diagnostics leave0 undefined contrasts; all284 defined.
- 255 saved probability batches; 3352 old undefined mechanism-episode log-loss
  values become0. Breakdown: application1472, raw grid132, hub grid528,
  native integration1220. There were0 gross invalid targets and0 unsupported
  sampler episodes. Targets rounded above one, invalidating their entropy term;
  prediction clipping alone had not fixed them. Per-mechanism audit reports
  196612 target-roundoff entries (repeated across mechanisms). Deduplicating
  by root/reference gives38810 target-roundoff entries across saved batches,
  including support queries and repeated environments/seeds, not unique trials.
- Adoption audit: 2924 original items,18 task/dataset outcomes,432 checks.
  0 eligible components;0 frozen eligibility changes. All12 component/environment
  coverage gates pass. Behavioral checks:209 noninferior,211 inconclusive,
  12 reliable deterioration,0 undefined. Every dataset is explicitly retained.
- Resumption command reran run(allow_training=False), exit0 (resume.log),
  verifying completion/input hashes without recomputation or fits.
- No native or independent-readout training was launched.24 planned readout
  jobs remain pending. No E root complete.json exists; only E1/E2 phases are
  complete. The36 four-seed computational comparisons are explicitly undefined
  with missing_paired_seed status, never claimed as completed negative results.

Final additional reporting contract: REPORT/E/independent_query_comparisons.csv
has environment,membership,a,b,metric,difference,ci_low,ci_high,
p_centered_bootstrap,holm_p,model_seeds,status,convergence_pass,
analytical_superiority_interpretable and bootstrap/family counts. Four completed
paired seeds are mandatory. Training metadata additionally records
training_defined_query_labels,validation_defined_query_labels and
training_query_label_presentations. See CONTROLS_SPECIFICATION.md for other
CSV/MD contracts. The historical audit label
foundations_finish_analysis.matched_information_interactions refers to the
matched-information interaction code in that file's information_interactions()
function, not a separately importable function.

SHA256 evidence:

| Artifact | SHA256 |
| --- | --- |
| Final implementation | ecfbf9576b9dfc609b3bf797f07ee4d551621078923a95ba83b2786fb8fadf33 |
| Final E tests | 71b1fc64b2b340c44cbbb3273fa7e043a36b858580ecb82dbef19f1587f6e8a4 |
| Additional RED log | 6cc09877fae2ae8531cd2d5d7e1d3dadf0f51fda024f7e602982e7982c75f228 |
| Final GREEN regression log | 4e79d42506622d9807d7b95a53a11dabb6e34f6fdf72a0bc8ca9e7100a7d671f |
| Actual production log | 7a766ff079ea8d2856ddf0b114135fde9372f64b05b6560ab2300f1970784050 |
| Resumption log | 3e95089d5e322190b8131039f96c6e8e35f1e15a350d9cd1adbc59afc629e36f |

Source snapshots and a machine-readable evidence registry accompany these logs.
Historical sources/reports/parent-snapshot registries were verified before
production, and the E1/E2 input registries verify reused files on resumption.
The parent owns final study-wide source freezing, profiling, scheduling and
publication. No inference of analytical superiority is authorized by this
implementation-only readout state.
