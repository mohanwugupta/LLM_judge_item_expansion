# Source-Only V4: Full-Domain ISC Training and Comparisons

Six new conditions (A/B/C, original threshold (>0)/stricter threshold (>=1)), four seeds each. Reuses the full 350-object corrected human baseline, six earlier Luna V3/V3.1 conditions, ten released ISC models and ten literal-human retrains. This is ISC semantic pretraining, NOT ISC-CI or full cross-product V4 completion.

| Condition | Features | Raw norm rho | Human-hub rho (95% seed interval) | Released-hub rho (95% seed interval) | Human triplet agreement |
| --- | ---: | ---: | --- | --- | --- |
| human_stage1_350_original_tasks_fulltargets | 2541 | 1.000 | 0.760 [0.734, 0.779] | 0.756 [0.751, 0.761] | 64.3%-64.4% |
| v3_A | 36183 | 0.329 | 0.111 [0.082, 0.152] | 0.110 [0.082, 0.150] | 59.3%-59.6% |
| v3_B | 34376 | 0.299 | 0.139 [0.124, 0.153] | 0.130 [0.111, 0.152] | 59.2%-59.2% |
| v3_C | 30656 | 0.272 | 0.077 [0.054, 0.100] | 0.062 [0.035, 0.088] | 58.7%-58.8% |
| v3_1_A | 35177 | 0.293 | 0.121 [0.116, 0.128] | 0.129 [0.127, 0.131] | 58.7%-59.0% |
| v3_1_B | 15145 | 0.361 | 0.334 [0.311, 0.356] | 0.316 [0.288, 0.345] | 58.3%-58.4% |
| v3_1_C | 31168 | 0.341 | 0.191 [0.167, 0.227] | 0.181 [0.157, 0.217] | 62.5%-62.6% |
| released_original_isc | 2541 | not assigned | 0.691 [0.635, 0.741] | 0.734 [0.693, 0.770] | 65.2%-65.3% |
| literal_original_human_retrain | 2541 | not assigned | 0.730 [0.679, 0.771] | 0.755 [0.727, 0.780] | 63.7%-63.8% |
| V4 A - Original threshold (>0) | 35177 | 0.290 | 0.102 [0.080, 0.138] | 0.107 [0.084, 0.147] | 60.3%-60.5% |
| V4 A - Stricter threshold (>=1) | 35177 | 0.290 | 0.094 [0.085, 0.105] | 0.100 [0.093, 0.105] | 59.8%-60.0% |
| V4 B - Original threshold (>0) | 15145 | 0.362 | 0.269 [0.204, 0.316] | 0.257 [0.212, 0.293] | 62.9%-63.0% |
| V4 B - Stricter threshold (>=1) | 15145 | 0.363 | 0.268 [0.201, 0.316] | 0.255 [0.208, 0.293] | 63.2%-63.2% |
| V4 C - Original threshold (>0) | 31168 | 0.339 | 0.179 [0.148, 0.201] | 0.174 [0.145, 0.193] | 63.9%-64.0% |
| V4 C - Stricter threshold (>=1) | 31168 | 0.339 | 0.182 [0.136, 0.214] | 0.181 [0.139, 0.207] | 60.5%-60.6% |

## Methods and Scope

Original hash-pinned ISCModel.train, initialization, optimizer and schedule are unedited: 350 objects, 36 task cues, hub64/task16/dependent128, biases, Adam .05, 30 epochs, batch64, CPU. The existing approved full-feature correction and positive object-task adapter are reused; all 355 original auxiliary outputs and 1,050 auxiliary patterns are preserved. Four seeds per new condition, no feature subsampling or new labels.

Original threshold (>0) and stricter threshold (>=1) are both frozen. Neither was selected/refitted using these outcomes. Full feature inventories are retained, including zero-positive columns; no hidden >3-object rule is introduced. Existing automated 33-class task labels and 62 provisional judgment flags are retained, not portrayed as human verified.

Raw norms, learned hub and original human-triplet performance are distinct evaluation levels. Original 234 trials, scoring, tie-to-option-2 convention and all four pre-existing mapping variants are unchanged. Ranges in the table span mapping variants, not uncertainty across seeds. Item/seed intervals and paired differences are exported separately. No in-sample human rating mapping is fitted.

Geometry intervals resample seeds over the fixed 350-object inventory. Human/released self-reference excludes own seed. RDMs, never unaligned hidden coordinates, are averaged. Item intervals reuse the existing crossed item/seed bootstrap and do not fully model dependence among triplets sharing objects.

Paired V4-minus-parent, V4-minus-human and stricter-threshold-minus-original-threshold comparisons retain identical seed/item indices. They are exploratory, multiple unadjusted comparisons, not a formal equivalence/noninferiority claim. Old item-prediction parity is verified to absolute tolerance 1e-12 with exact choice agreement.

A zero outside generated source membership is unjudged, not verified absence. This collection prunes source assignments; it cannot discover applicability at non-source objects. Automatic task labels are reconstructed, not the historical human name-to-task dictionary. Inventory size, sparsity, task exposure, output-loss proportions and update counts still differ despite identical trainer settings. Low BCE across different output inventories is not proof of equivalent convergence.

The current human baseline uses the full original 350 x 2541 environment, original task IDs and auxiliary targets, with the approved terminal-ID-drop correction. Released/literal references retain their historical parsing convention. Original paper name mappings/noisy-control provenance remain incomplete; four mapping reconstructions are shown, not an exact claim to recover archived published item predictions. Full-domain V2 remains unavailable; older reduced 293-object V2/V4 models are not mixed into this matched Stage 1 comparison.

## Interpretation

- V4 A - Original threshold (>0) versus its unjudged parent: majority agreement difference +1.28 to +1.82 percentage points across mappings; all paired intervals in source_data/paired_triplet_differences.csv.
- V4 A - Stricter threshold (>=1) versus its unjudged parent: majority agreement difference +0.85 to +1.39 percentage points across mappings; all paired intervals in source_data/paired_triplet_differences.csv.
- V4 B - Original threshold (>0) versus its unjudged parent: majority agreement difference +4.49 to +4.70 percentage points across mappings; all paired intervals in source_data/paired_triplet_differences.csv.
- V4 B - Stricter threshold (>=1) versus its unjudged parent: majority agreement difference +4.81 to +4.91 percentage points across mappings; all paired intervals in source_data/paired_triplet_differences.csv.
- V4 C - Original threshold (>0) versus its unjudged parent: majority agreement difference +1.28 to +1.50 percentage points across mappings; all paired intervals in source_data/paired_triplet_differences.csv.
- V4 C - Stricter threshold (>=1) versus its unjudged parent: majority agreement difference -2.03 to -2.03 percentage points across mappings; all paired intervals in source_data/paired_triplet_differences.csv.

These are descriptive outcomes, not permission to revise features, thresholds, task labels or training settings against human judgments. No further tuning, paid collection or ISC-CI model training is automatically launched.

Geometry-behavior correlations are exported with and without the human condition for every mapping. Conditions share feature inventories and judgments, so they are not independent samples; these exploratory correlations do not identify a causal mechanism. Raw feature, learned-hub and behavioral rankings need not agree.

## Files

Four figures (geometry, human triplets, between-model RDMs, training diagnostics), each PNG/PDF/SVG. source_data contains complete item predictions, condition summaries, paired intervals, fit/curves, mapping variants and per-seed RDMs. figure_manifest.json binds every protected input/checkpoint and report output. Training checkpoints and per-seed completion manifests remain in the separate versioned training directory.

This report does not run new control-learning Experiments 2/3 or downstream ISC-CI simulations; those are not the matched semantic-pretraining comparison and retain the original documented paper/release gaps. No results from such tasks are implied.

## Presentation Update

Threshold labels are explicit; all numerical results are unchanged. Original data and provenance: [luna_v4_source_isc_20261205_v2](/Users/mg9965/Library/CloudStorage/Box-Box/ResearchProjects/FalseMemoryISC-CI/LLM_judge_item_expansion/ISC-CI_LLM_validation/reports/luna_v4_source_isc_20261205_v2).
