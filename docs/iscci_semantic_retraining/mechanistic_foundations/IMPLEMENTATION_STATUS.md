# Implementation Status

## Verified At Launch, 2026-12-12

- Implemented separate A--E workflows and the completion-gated report/publisher.
- Current-source full preflight: 386 passed, two unchanged upstream pandas warnings.
- Native objective and decoder-history audit complete, without reference updates.
- Frozen nonmonotonicity traces: 16 models x 52 common original items = 832 rows.
- All 16 original episode/posterior/native-prediction banks passed parity checks.
- All 16 centered label heads have rank 128. Actual float32 probability recovery
  had no zero-probability cells in the tested episode banks; maximum native query
  probability discrepancy was approximately 7e-6. This is a known-head diagnostic,
  not an independently learned decoder or a claim of mathematical losslessness.
- Real retained prefixes: two one-epoch ISC fits, two one-pass readouts and six
  completed nested baseline probes. Prefixes are resumed, not discarded.
- Resource forecast passed: 9.39 expected / 18.78 conservative aggregate CPU
  hours including registered conditional maxima and an analysis reserve. Estimated
  additional output size 16.99 GB; measured peak RSS approximately 1.1 GB/process.

## Running And Pending

The background coordinator has launched A and B with one active fit lock. C's
offline audits are complete; its learned controls follow through the bounded
worker queue. D follows nonhuman A--C selection gates, and E freezes prospective
predictions. No new responses or paid calls are made.

This is NOT a completed study. Final effect estimates, human comparisons, ten
reports, twelve figures, synthesis, hypothesis ledger and publication are pending
the scientific completion checks. Do not infer completion from the initial audit,
profiling prefixes or process-launch record. Use the status command in WORKFLOW.md
for current progress. Reports/results live only in the new versioned directories;
historical models and artifacts have not been replaced.

The resource forecast is measured extrapolation, not a wall-clock guarantee.
The cumulative 48-hour CPU, 6-GB RSS/process and 25-GB study-output safeguards
remain binding throughout execution and can halt the study with resumable output.

## Summary Repair And Restart

A subsequently stopped on a duplicate `model_seeds` summary keyword, before its
new semantic training. Engineering revision `summary_resume_v2` fixes metadata
assembly only, preserves the initial registry and completed outputs, and has
passed the full 391-test regression. The real cached summary now produces all
216 expected contrast rows. Recovery verification preserved 340 completed B fits,
16 C readouts, 240 A probes and the partial optimizer/RNG checkpoints.

The coordinator has restarted; two new A ISC40 fits were observed complete after
the repair, with A/B running and C complete. This is still not a completed study.
Use the live status command for subsequent progress. Old tracebacks remain in the
append-only logs and do not by themselves indicate a new failure.

## Completed, 2026-12-14

All five workstreams and final validation/reporting gates have completed. This
supersedes the running/pending observations above. The study produced ten reports,
twelve PNG/PDF figures with source tables, the HTML report, original human-task
comparisons, eight integrated CI400 fits and 610 prospective prediction records.
All 120 primary and 52 conditional ISC fits, 960 primary and 288 conditional
decoder jobs, and 376 B / 16 C readouts are complete. No new responses were collected.

Scientific completion is verified in artifacts/mechanistic_foundations_v1/complete.json
and reports/mechanistic_foundations_v1/reproducibility_manifest.json. The automatic
upload encountered a Git staging error after packaging the verified outputs;
repository publication is being retried separately. The live status command's
scientific completion flag is authoritative, not the failed publication attempt's
older operational status.json flag.
