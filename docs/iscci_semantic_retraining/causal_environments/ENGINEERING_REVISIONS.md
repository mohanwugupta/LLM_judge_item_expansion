# Pretraining Engineering Revisions

2026-12-10: The first manifest captured the causal_study.py hash immediately
before its preflight suite was expanded from the new tests plus two dependencies
to include the existing experience-report, characterization-metrics, native
training and capacity-exposure tests. The source-integrity guard correctly
rejected profiling. No production prefix or full fit had started.

Preserved the complete first manifest as
`run_manifest_before_preflight_expansion.json`, SHA256
`6819f87cc16a0b5aef07290317f3276f1997e8c2868a1bdba89cc0d07c874be0`.
Updated only the preflight-entrypoint code hash in the active manifest. Scientific
settings, matrices, model selections, contrasts and all other source hashes are
unchanged. The expanded suite passed 55 tests. This is not a revised scientific
selection based on the human Bayesian screen.

Second pretraining revision: a new manifest-uniqueness test exposed a naming
collision between a B semantic fit and its encoder-only CI fit. RED showed16
unique IDs for20toy jobs. Renamed only the CI jobs from `_ISC_seed` to
`_ISC_context_seed`; semantic job IDs, dependencies and existing profile snapshots
are unchanged. Preserved the predecessor manifest as
`run_manifest_before_unique_ci_ids.json`, SHA256
`6d988cefa40a836811e88059d3c25121ec63df7a32001e6203323377d48184f8`.
Updated those CI output paths and the execution-code hash, without changing
matrices, seeds, training schedules, contrasts or fit counts. No full fit had
started; only the explicitly retained profile prefixes existed. The uniqueness
test and expanded preflight subsequently passed.
