# ISC-CI Without a Feature-Prevalence Cutoff

Separate sensitivity analysis requested December 7, 2026. Historical results
and the default release-matched pipeline remain unchanged.

Retain every feature positive for at least one of the 293 released object rows.
The original rule was strictly more than three positive object rows (at least
four), not three judges. Remove that object-prevalence rule entirely. Exclude
all-zero columns because they cannot supply a positive support example. Keep
the separate human participant-frequency cutoff (>3) unchanged.

Reuse all 52 existing epoch-40 ISC encoders: 13 conditions, four seeds, only
matched encoder/context feature sources. No Stage 1 retraining or paid API calls.
Preserve the released object projection, original human tasks, scoring,
cross-validation, uncertainty analyses, and 400-epoch ISC-CI training schedule.
The epoch-40 choice was made after inspecting the earlier epoch extension.

For singleton features, cap a requested two-shot episode at one distinct
positive support object and fill the second slot with the original zero padding.
Never duplicate the positive object or fabricate judgments. Support objects are
excluded from queries. Features with at least two positives have exact native
episode-array and random-state parity. Embedding weights and their zero row
remain frozen. Save requested/effective shot counts for every new fit.

This intervention changes both feature inclusion and the effective shot mixture.
Singleton queries contain no remaining positive object. More context classes
also receive fewer episodes per class under the fixed training budget. These
effects preclude attributing any result uniquely to rare-feature content.
Unjudged source-only cells remain the existing operational zeros; this run
does not add applicability judgments. The released projection's unverified
aliases remain documented, with the same verified-object sensitivity analysis.

Released and reconstructed reference checkpoints retain their original context
inventories. Compare each new matched condition against its completed filtered
counterpart using paired item/seed uncertainty and unchanged paper statistics.
Qualitative simulations are summarized separately for each condition and seed.

Reproduce:

```sh
.venv/bin/python ISC-CI_LLM_validation/run_rare_feature_sensitivity.py --stage prepare
.venv/bin/python ISC-CI_LLM_validation/run_rare_feature_sensitivity.py --stage all --workers 2
```

Outputs: `ISC-CI_LLM_validation/artifacts/semantic_retraining_no_prevalence_20261207_v1/`
and the identically named directory under `reports/`. Do not interpret a running
status as a completed comparison; final paired comparisons must also finish.
