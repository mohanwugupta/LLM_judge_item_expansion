# ISC 70-Epoch Sensitivity Analysis

52 models: 13 conditions x four seeds. Only Stage 1 duration changed. All epoch-30 weights passed bitwise equality to the previous runs; original triplet choices and margins reproduced.
Epoch 70 was specified before evaluation. Epochs 30/40/50/60 are descriptive checkpoints, not candidates selected on human outcomes.
Paired changes from epoch30 use identical seed/item indices; these exploratory checkpoint comparisons are not multiplicity-adjusted or equivalence tests.
Learning curves show optimized BCE and separate pooled/semantic/auxiliary recall and precision. Positive recall alone is not generalization.
Human results reuse 234 original trials and all four frozen stimulus mappings; confidence intervals resample scalar item/seed predictions, never unaligned hidden units.

| Condition | Epoch 30 agreement range | Epoch 70 agreement range |
|---|---:|---:|
| Full human (corrected) | 64.3%-64.4% | 62.6%-62.6% |
| Luna V3 A | 59.3%-59.6% | 59.4%-59.8% |
| Luna V3 B | 59.2%-59.2% | 56.9%-57.2% |
| Luna V3 C | 58.7%-58.8% | 59.8%-60.0% |
| Luna V3.1 A | 58.7%-59.0% | 58.0%-58.2% |
| Luna V3.1 B | 58.3%-58.4% | 57.8%-58.0% |
| Luna V3.1 C | 62.5%-62.6% | 61.1%-61.5% |
| V4 A - Original threshold (>0) | 60.3%-60.5% | 56.8%-57.2% |
| V4 A - Stricter threshold (>=1) | 59.8%-60.0% | 57.8%-58.1% |
| V4 B - Original threshold (>0) | 62.9%-63.0% | 60.7%-61.2% |
| V4 B - Stricter threshold (>=1) | 63.2%-63.2% | 62.7%-62.9% |
| V4 C - Original threshold (>0) | 63.9%-64.0% | 62.5%-62.8% |
| V4 C - Stricter threshold (>=1) | 60.5%-60.6% | 60.0%-60.1% |

Ranges span the four mapping variants, not confidence intervals. Full per-mapping item/seed intervals are in human_triplet_summary.csv.
Geometry is supplied against both a fixed epoch30 human reference and the human models at the matched epoch; human self-reference omits the same seed.
The original control-learning comparisons at epoch 70 are exported separately under controls_70/; CONTROL_RESULTS_READABLE.md uses explicit threshold labels. No thresholds, feature judgments or task labels were changed.
