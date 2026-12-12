# Statistical Repair Report

Frozen contrasts: 284; undefined observed contrasts with numeric p-values: 114. Guarded saved comparisons still undefined: 114; after rebuilding diagnostics: 0.

The primary source is posterior-weighted exact targets just above one (float64 summation), making xlogy(1-target,1-target) undefined. The old prediction clip does not repair target entropy. New diagnostics convert to float64 first, validate probability bounds, clamp only deviations <=1e-12, then use xlogy for target entropy and cross entropy. Predictions use the frozen 1e-7 clip; support queries remain excluded. Unsupported contexts, gross out-of-range values, and nonfinite eligible predictions remain undefined.

Per-mechanism audit totals (targets repeated for each mechanism, NOT unique episodes): roundoff target entries 196612; gross invalid targets 0; unsupported episodes 0; old undefined mechanism-episode losses 3352; new 0. See numerical_source_audit.csv for unaggregated counts.

Inference uses finite bootstrap replicates only, records their denominator, and suppresses all inference when the observed estimate is undefined. Holm excludes undefined tests but retains every prespecified family row and both family sizes. Both guard-only and numerical-source repairs are published, alongside the frozen old table. Earlier causal hierarchical inference has the same undefined-observed defect; the completion wrapper and factorial implementation guard it. The earlier direct causal interaction path also lacks empty-replicate quantile protection. No historical implementation was changed.

No model forward passes or training were needed. sources.json records all frozen predictions, matrices, diagnostics and audited code. Completion verifies generated report hashes and historical input hashes.
