# Reporting RED/GREEN Evidence and Integration Contract

## Scope

Only environment_interactions_reporting.py, its tests and this evidence document
are owned here. Existing finite_plot_values(), html_section() and the original
novel_predictions() behavior are preserved. save_figure() retains its original
positional API and adds explicit facet/scatter/diagnostic modes and immutable
source/output verification. The parent's publication-log preservation test
assertions for C/validation/*.log and E/tdd/*.log were retained unchanged.

No real-study final reports, novel predictions, model fits or paid calls were
launched by this implementation. Rendering and end-to-end checks use synthetic
temporary test fixtures, never scientific result files. Parent finalization must
wait for completed workstreams and all24 independent E readouts.

## RED/GREEN Sequence

Commands used the repository .venv/bin/python with MPLCONFIGDIR under /tmp,
OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1.

| Step | Observed Test Result | Evidence |
| --- | --- | --- |
| Initial RED | 3 failed, 3 passed, 3 errors in 22.09s | Missing reports/statistics/pairing APIs; existing save_figure overwrote a completed PNG on repeat |
| Initial GREEN | 9 passed in 6.37s | Ten MD reports, ten PNG/PDF/CSV figures, HTML, D scientific stop, source hashes and immutable resume |
| Four safety tests RED | 4 failed, 9 deselected in 11.67s | Single-seed E estimates accepted; failed convergence could permit superiority; scatter allowed missing x; pending B was not checked |
| Safety GREEN | 13 passed in 8.33s | Explicit completion, paired-seed and convergence guards |
| Figure 2 aggregation RED | 1 failed, 13 deselected in 2.59s | Missing manifest-based sampling_computational_points |
| Aggregation GREEN | 14 passed in 6.75s | Opaque model-ID join, balanced four-seed/three-shuffle inventory and descriptive policy-family aggregation |
| Undefined-CI RED | 1 failed, 1 passed, 14 deselected in 4.63s | Undefined observed C estimate retained a finite CI; availability fallback also exposed stale facet metadata |
| Availability fallback RED | 1 failed, 16 deselected in 2.61s | Diagnostic fallback retained a panel name absent from its count table |
| Integration regression | 6 failed, 33 passed in 12.78s | Strict inference guard encountered empty D object-dtype columns; fixed by preserving valid empty scientific-stop tables |
| Safety/availability GREEN | 39 passed in 13.94s | Reporting and saved-output statistics/legacy report/novel regressions |
| Scatter visual-regression RED | 1 failed, 17 deselected in 4.25s | Per-point annotations overlapped coincident decoder coordinates |
| Final targeted GREEN | 40 passed in 15.02s | Representation colors/decoder-marker legends replace per-point annotation; full source identities remain in CSV |

The figure2 full-design regression checks exactly four environment/distribution
panels with20 bars each from64 models x5 mechanisms x2 evaluation distributions.
It uses OUTPUT/A/manifest.json identities, not model-name string guesses. Three
shuffle draws collapse only for descriptive equally weighted job means; paired
intervals remain separately reported in A/paired_computational_intervals.csv.

No valid test was weakened. Tests reject nonfinite estimates with finite p,
Holm p or CI fields, missing paired B identities, invalid E seed counts and
unsupported convergence claims. Empty/undefined scientific tables stay empty or
explicitly undefined; figures use labeled availability counts only when needed.

## Finalization Contract

reports() first verifies all A--E completion statuses and B/progress.json's empty
pending list. It then runs environment_interactions_sampling_statistics.run()
and independent_query_summary(), requiring both status=complete. These functions
only consume saved results. The original native A2/A5 novel_predictions() helper
runs only after those gates and source-table/schema validation.

B schemas are taken from its actual collate() outputs: reconstruction.csv,
calibration.csv, query_diagnostics.csv, paired_contrasts.csv and RESULTS.md.
scope=heldout and scope=frozen are distinct, and native supervised CI diagnostics
never become held-out recovery. Figure5 joins by scope/environment/partition/
draw/seed/representation/decoder/mode; no cross-partition or cross-seed guesswork.

D Figure8 is explicitly titled "Cross-category task consequences: UNTESTED"
when no primary candidate is valid. Its source CSV contains only measured
feasibility diagnostics: attempted/valid draws and registered/achieved removal
counts/shortfalls, with data_kind=feasibility_diagnostic_not_behavior. It has no
difference/task-effect/behavioral-effect column. Registered feasibility failure
does not establish fundamental impossibility, cross-category absence, necessity,
sufficiency or behavioral irrelevance. Relaxed V6 draws remain separately named.

The ten PRD-named root Markdown reports embed actual numerical source summaries
and B/C/D/E result fragments, organized around semantic knowledge, learning,
experience, context inference/application and interactions. The escaped portable
index.html includes all ten images and local Markdown/PDF/CSV links. Source HTML
text never executes; original Markdown fragments remain available in escaped
details blocks.

REPORT/figure_manifest.json contains exactly ten entries. Each entry has figure,
title, scientific_status, nonblank, note, files (PNG/PDF/CSV hashes), source_tables,
source_hashes, signature and undefined_rows_not_zero_filled. Each figure has its
own immutable JSON completion record, so interrupted finalization can resume
without replacing completed figures. reporting_sources.json freezes every read
table/fragment/status/code/novel source. OUTPUT/reporting/complete.json hashes
all root reports, HTML, figure bundles, figure records and scientific inputs.
Repeat finalization verifies completed sources/outputs and does not rerun
statistics, native forwards, rendering or file writes. Changed inputs require a
new output version; completed results are never silently overwritten.

## Rendering Review

All ten temporary test PNGs were inspected in a contact sheet. All ten PDF files
reopened successfully with pypdf, contained one page and nonempty text, and their
PNG pixel checks were nonblank. Poppler was unavailable; macOS sips rendered the
Figure8 PDF to PNG for visual inspection. Its full diagnostic table and UNTESTED
title were legible with no clipping. The updated Figure5 PNG was inspected after
the legend repair; coincident points have no overlapping per-point text.

## Source Hashes

SHA-256 after the final targeted GREEN run:

```text
8b49089e3239c41ef5d2f329671e82f41a7440b84c1994759f3f7b39ace61203  ISC-CI_LLM_validation/semantic_retraining/environment_interactions_reporting.py
fcabb7c1ed81e15c37abbf19db1a539ed15144bb943c1bcbb6e3bd6e43ae44c3  ISC-CI_LLM_validation/tests/test_environment_interactions_reporting.py
```

No shared pipeline, workstream, publication module, historical artifact or
existing scientific specification was edited for this task.

## Final Broad Regression

```sh
env MPLCONFIGDIR=/tmp/iscci-reporting-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q \
  ISC-CI_LLM_validation/tests/test_environment_interactions_*.py
```

```text
........................................................................ [ 46%]
........................................................................ [ 92%]
...........                                                              [100%]
155 passed in 23.62s
```

The targeted40-test run also includes test_environment_interactions_reporting.py,
test_environment_interactions_sampling_statistics.py,
test_hybrid_improvements_reporting.py and test_hybrid_improvements_novel_records.py.
git diff --check and whitespace checks on the three owned files passed. Code and
test hashes above remain unchanged; no training was started by these checks.

## Optional PRD C6 Reporting Addendum

The user subsequently authorized a small optional consumer for the separately
registered environment-by-sampling cross. No gate evaluation, fit scheduling,
primary fit-count change, extra plot or workstream implementation belongs here.

RED: the new triggered/not-triggered fragment/provenance tests and late-source
inventory test failed before implementation:

```text
3 failed, 18 deselected in 10.35s
```

GREEN, including all older fixtures with no optional cross outputs:

```text
.....................                                                    [100%]
21 passed in 14.45s
```

If present, all files under REPORT/C_sampling_cross/ and
OUTPUT/C_sampling_cross/manifest.json are source-hashed. RESULTS.md and verbatim
manifest records are included in the root C, coverage and synthesis reports.
A producer's top-level boolean manifest.triggered yields "Triggered: yes/no".
A missing/unknown trigger field is explicitly unspecified, not inferred from
fit counts, absence, human outcomes or numerical significance. Producer tables
remain direct four-cell uncertainty tables; no new figure is requested or made.

Absent optional files remain compatible with earlier fixtures. If the optional
source inventory changes after completed reporting, resume refuses to leave a
stale completed report or overwrite it. Source/table tampering is also rejected.

Updated source hashes, superseding the earlier implementation-stage hashes:

```text
a7f3b204e1fc2b76db31cdc6e9b541f60499f6a1fa6ba52c7274343fffbb4cec  ISC-CI_LLM_validation/semantic_retraining/environment_interactions_reporting.py
82a760d95f9f66bf0587fd82383e9d7bc5cd58d61beb0e640735d8af767fd3ee  ISC-CI_LLM_validation/tests/test_environment_interactions_reporting.py
```

The original novel/helper behavior, publication-log assertions, ten-figure
contract and completed-output immutability remain unchanged. No production
finalization, training or provider calls were launched for this addendum.

Final targeted regression, including reporting, sampling statistics and the
legacy reporting/novel-record suites: **43 passed in 20.54s**. The addendum code
and test hashes above are unchanged after this GREEN run.
