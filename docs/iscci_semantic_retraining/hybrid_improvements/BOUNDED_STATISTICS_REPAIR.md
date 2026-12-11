# Bounded Statistics Engineering Repair

Date: December 11, 2026. Revision: bounded_statistics_v1.

All72unconditional neural fits, all primary grids, and the original-task model
evaluations completed. The paired-statistics stage also completed and saved its
outputs. The next resource check stopped the coordinator because its cumulative
process high-water RSS had reached9,953,181,696bytes, exceeding the frozen6GB
safeguard. Disk usage was12.39GBand cumulative accounted CPU time4.09hours; those
limits were not the cause. This is an actual memory-budget violation, not evidence
that the full run stayed below its forecast.

The large cached table contains7,823,970rows with many unused original stimulus
columns. Its remaining analyses need only ten identifier/numeric columns. A
column-restricted whole-file parser still transiently peaked at9.26GB, despite a
322MBfinal dataframe, so selection alone was insufficient. Bounded100,000row
parsing chunks plus unioned categorical dictionaries reduced observed peak RSS
to about1.70GBwhile preserving every selected value and row order. No prediction,
scientific parameter, scoring rule, bootstrap draw count, model or matrix changes.

Direct interactions use that compact cache. Conditional summaries skip loading
observations when no conditional variants exist; otherwise they append only the
new conditional item files to the compact cached primary observations. Cumulative
CPU accounting is retained across processes. A separate historical RSS high-water
field retains the earlier violation rather than erasing it on resume. The6GBcap
still applies to each fresh process and is not increased.

TDD RED: missing compact reader, missing conditional fast path/history fields, and
a parser test rejecting unbounded whole-file parsing. GREEN regressions verify
identical values, row order, paired bootstrap results, and direct factorial
interactions; correct chunk/dictionary merging; unchanged budget enforcement;
and no observation reload for an absent conditional extension. The exact combined
preflight result is retained in the versioned repair directory and preflight.json.

The previous active source registry, all21source files, failure/status/resource
records, and6,889completed-artifact hashes were preserved before changes. A new
versioned registry references that history and changes only analysis I/O, resource
history reporting, and the computational-report disclosure, plus new regression
tests. Completed training/evaluation/primary-statistics artifacts are reused,
never overwritten or silently recomputed. Publication remains completion-gated.
