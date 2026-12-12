# Environmental And Computational Interactions

This is the attached A--E implementation batch, not the entire mega PRD. The
reference commit is b53b407. Historical scientific code and results are read-only.

## Locations

- Artifacts: `ISC-CI_LLM_validation/artifacts/environment_computation_interactions_v1/`
- Reports: `ISC-CI_LLM_validation/reports/environment_computation_interactions_v1/`
- Design and RED/GREEN evidence: this directory's specifications and TDD files.
- Exact jobs, including reused and non-training jobs: `missing_fit_manifest.json`.
- Limits and forecasts: `resource_forecast.json`, `profile_gate.json`,
  per-fit profiles and cumulative `resource_progress.json`.
- Original inputs and implementations: `source_registry.json`,
  `dependency_registry.json`, `code_registry.json` and the preserved early A
  execution snapshots. A source change is not licensed by deleting these records.

## Commands

From the repository root, using the existing validated virtual environment:

```sh
.venv/bin/python ISC-CI_LLM_validation/run_environment_interactions.py --stage preflight
.venv/bin/python ISC-CI_LLM_validation/run_environment_interactions.py --stage prepare
.venv/bin/python ISC-CI_LLM_validation/run_environment_interactions.py --stage launch --publish-on-complete
.venv/bin/python ISC-CI_LLM_validation/run_environment_interactions.py --stage status
tail -f ISC-CI_LLM_validation/artifacts/environment_computation_interactions_v1/coordinator.log
```

`launch` starts one caffeinate-protected detached coordinator. Do not launch a
second coordinator or independent training workers while it is active. Existing
subprocess batches run at most two workstreams; the shared training lock permits
only one neural fit. Workstreams have separate tables and completion records.
An engineering failure is recorded and does not cancel unrelated workstreams.
Resume with the same launch command after the recorded problem is fixed and
sources are verified, never by resetting the resource counter or editing inputs.

The native schedule remains ISC40, CI400 x 1,024 episodes, paired seeds 0--3.
No feature collection, labels, paid calls, new human outcomes or reference fits
are authorized by this pipeline. Neural and optimizer/RNG prefixes are retained.
Sampling resumes additionally bind the saved-state SHA to its prior and seed;
an unattested state cannot silently become a different sampling intervention.
The two initial measured prefixes may be attested by exact two-epoch replay,
not by assuming that a matching matrix shape proves the sampling prior.

The first A specificity/V6/seed0 model was run after its corresponding 25-test
gate while unrelated report integration remained RED. Its initial source bytes,
config, validation and checkpoint provenance are preserved. This early run did
not change the other prespecified conditions or use outcomes for selection.

## Completion And Publication

Scientific completion requires all A--E records, actual fit and scorer gates,
paired statistics, ten reports, HTML and ten source-backed nonblank figures.
Invalid D candidates are a registered feasibility stop, not a zero task effect.
An unfinished or failed B/C/A/E job is not a scientific stopping reason.

`--publish-on-complete` requests the publication already authorized in the PRD,
but cannot bypass completion or hashes. Without that flag, the coordinator stops
at scientific completion and leaves publication pending. Publication verifies
all source/report hashes, preserves every completion-bound artifact (including
required intermediate states), packages Git LFS archives, commits only owned
files on main, pushes without force and verifies the remote commit. Validation
RED/GREEN logs are included; ordinary runtime logs, locks and credentials are not.
Unbound intermediate states can remain local. Prior dependency bundles at the
reference commit remain necessary for restoration.

```sh
.venv/bin/python ISC-CI_LLM_validation/run_environment_interactions.py --stage publish
```

`complete.json` means scientific completion. `publication_complete.json` means
the remote commit was actually verified. They are not interchangeable. A resumed
completed run verifies results instead of regenerating gzip files or figures.

## Evidence

The initial science-only integration reached 243 passing tests. Later regressions
cover source-bound resume, completed-run no-op behavior, publication ordering,
validation-log preservation, bound-artifact restoration and reporting edge cases.
The current `preflight.json` is authoritative; a failed or in-progress RED run is
not a launch gate. No tests are weakened to make a scientific manipulation valid.

The final stable launch gate passed 305 tests in 40.56 seconds, with no source
changes and two unchanged upstream pandas warnings. It binds all 29 registered
source, test, entry-point, configuration and scientific-specification files.
The detached production launch includes --publish-on-complete. Do not infer
completion from that flag: the two separate completion records above remain
authoritative, and a failed gate prevents publication.

## December 12 Resume

The first coordinator finished all 212 unconditional native fits and A/B/C, then
stopped on D's lost context-row index and E's float32 batch-dependent parity
failure. The audited evaluation_resume_v1 successor preserves the original code
registry, source snapshots, completed results and optimizer/checkpoint hashes.
It fixes named-row propagation and uses batch-invariant rowwise inference only
for unfinished E behavioral scoring, with the original tolerance unchanged.
Completed workstreams are now verified and skipped without rewriting reports.
See RECOVERY_TDD.md for RED/GREEN evidence, exact-checkpoint parity, source-bound
311-test preflight, and resume commands. Do not delete the original registry or
the engineering revision pointer to bypass verification.

The active evaluation_resume_v2 successor additionally resolves D's immutable
original implementation hash to its verified source archive. It preserves the
v1 registry and original preparation manifest rather than editing either.
Final gate: 314 tests passed in 30.46 seconds; targeted recovery suite: 75 passed.
RECOVERY_TDD.md records the intervening fail-closed startup and added safeguards.

## Completion

The scientific batch is complete: 212 unconditional native fits, 24 readouts,
all A--E completion records, ten reports, HTML and ten source-backed PNG/PDF
figures. The conditional C6 gate was not triggered. The immutable completion
and reproducibility manifests verify; no previous scientific results changed.

Automatic publication stopped after staging on a single cosmetic blank-line-at-EOF
warning in the completed independent-query report. Publication continues with
only blank-at-eof disabled in the git diff check for that command, retaining the
original report bytes, hashes and archived artifacts. No persistent Git setting,
scientific code, report, checkpoint or threshold is changed. Verify remote
publication through publication_complete.json rather than scientific complete.json.

The publication additionally tracks B/query_diagnostics.csv with an exact-path
Git LFS rule: its unchanged 746,841,462-byte data exceed ordinary GitHub blob
limits. The rejected unpublished commit is retained on a local archive branch,
then amended only for LFS storage metadata and this audit. Git pushes use
command-local SSH keepalives for the large transfer. No remote history is forced,
and the existing uploaded LFS objects and scientific hashes remain unchanged.
