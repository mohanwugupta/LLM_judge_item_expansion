# Workstream C RED/GREEN Evidence

Scope is restricted to the new C module, its test file and these two documents.
Generated logs and outputs belong only to the new study's C directories.

## RED

Tests were written before the module. The first run failed collection with
ImportError for environment_interactions_mechanisms. Retained log:
OUTPUT/C/validation/workstream_c_red.log.

Subsequent RED cycles cover missing analytic/query helpers and the parent's
reduced minimal design (96 cells rather than144). Logs:
workstream_c_red_helpers.log and workstream_c_red_minimal_design.log. The first
helper execution exposed an invalid synthetic fixture column; it was corrected
from Argument Strength to the original scorer's required Human column. The
scientific assertion and original scorer were unchanged.

## GREEN and Regression

Execute from repository root:

```sh
PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python -m pytest ISC-CI_LLM_validation/tests/test_environment_interactions_mechanisms.py -q
```

Tests cover direct difference-in-differences; input-order invariance; explicit
seed/draw identity matching; missing draw-seed cells; paired shared seed effects;
duplicate items; task/dataset isolation; human and item metadata equality;
shared-defined versus maximum coverage; fixed analytic references; undefined
observed/replicate statistics; minimal PCA/SVD design; stage input alignment;
no-training default; immutable source verification; resumed manifests; fail-closed
training/resource gates; original static-scorer parity; support-excluded query
metrics; finite endpoint log loss; undefined query propagation; compact retained
milestones. Extended checks and exact run counts are recorded with validation
logs and source hashes, not inferred from code presence.

No expensive training is run by validation. The parent's global preflight and
code registry must pass before fit(), independently of C's local test evidence.
Offline preparation/scoring is not permission to launch training.

## Validated Execution

Initial GREEN:20 C tests passed. The numerical RESULTS.md contract was then
requested and tested RED (missing write_results) before implementation. Final C
GREEN:21 tests passed. A real-data reporting run then exposed duplicate metric
keywords in report assembly. A report-roundtrip RED regression reproduced that
TypeError; dictionary assembly was repaired without changing any statistic.
Final C GREEN:23 tests passed, including a final RED/GREEN coverage-label repair
distinguishing authorized missing cells from unauthorized cells. The relevant
C/causal/foundations/hybrid-analytic/experience/native-resumption regression
command passed56 tests; logs are retained under
OUTPUT/C/validation. No long fit was launched. Retain the pre-repair manifest as
validation/manifest_before_report_roundtrip.json as well as the earlier snapshot.
The coverage-label revision is retained as manifest_before_coverage_status.json.

Real preparation verified136 historical model records and froze96 targeted CI
cells:12 reuses,84 new fits. Forecast at the frozen3758-feature reference width:
9.705807 CPU-hours including2x timing contingency,4,481,365,728 bytes including
compact milestone and evaluation storage allowances. The broad analytic pass
completed all11 environment/draw records. Numerical results and any remaining
undefined/absent contrasts are reported from actual generated CSVs in REPORT/C.

The outcome-blind design manifest was created before adding the subsequently
requested numerical report helper. Retain its original implementation hash and
manifest under validation/manifest_before_results_helper.json; the active
manifest's implementation/document hashes are refreshed only for this reporting
addition, with scientific selections, matrices, job identities, embeddings and
forecasts unchanged. The parent's final code_registry remains the training gate.
