# Luna ISC Control Learning: Experiments 2 and 3

Literal released control-learning implementation: all-network updates, not a task-only frozen architecture.
Original stimuli, .975 distractor, full-output BCE, five adaptation epochs; Experiment 3 stops at .18 size MAE with a 200-epoch safety guard.
Capped fits remain marked nonconverged and are descriptive only. Four independent semantic seeds per condition; 71 noisy repeats per fit are not independent models.

## Human Agreement

Correlations use the original eight blocked/interleaved x size-match x category-match cells. Human log RT uses correct trials only; human error uses all retained non-random trials.
Intervals resample human participants and semantic seeds independently, not eight factorial cells. Scale-mapping error is leave-one-cell-out, never resubstitution.
Original repeated-measures ANOVAs are saved separately for each semantic seed; their 71 noise draws describe simulated output variability, not semantic-model replication.
Noise is sampled only for scored size outputs with the same marginal law as original full-width output noise. Exact historical RNG trajectories are not claimed.

| Condition | Converged seeds | RT Pearson [95% CI] | Error Pearson [95% CI] |
|---|---:|---:|---:|
| human | 4/4 | 0.523 [0.383, 0.639] | 0.985 [0.906, 0.993] |
| v3_A | 4/4 | 0.561 [0.471, 0.648] | 0.992 [0.921, 0.994] |
| v3_B | 4/4 | 0.527 [0.426, 0.628] | 0.985 [0.903, 0.993] |
| v3_C | 4/4 | 0.498 [0.378, 0.608] | 0.979 [0.893, 0.992] |
| v3_1_A | 4/4 | 0.491 [0.392, 0.594] | 0.969 [0.878, 0.988] |
| v3_1_B | 4/4 | 0.551 [0.455, 0.642] | 0.990 [0.921, 0.994] |
| v3_1_C | 4/4 | 0.572 [0.482, 0.659] | 0.993 [0.929, 0.995] |
| V4 A - Original threshold (>0) | 4/4 | 0.497 [0.378, 0.613] | 0.974 [0.883, 0.989] |
| V4 A - Stricter threshold (>=1) | 4/4 | 0.529 [0.426, 0.630] | 0.983 [0.898, 0.993] |
| V4 B - Original threshold (>0) | 4/4 | 0.557 [0.451, 0.659] | 0.992 [0.922, 0.994] |
| V4 B - Stricter threshold (>=1) | 4/4 | 0.545 [0.442, 0.641] | 0.991 [0.920, 0.993] |
| V4 C - Original threshold (>0) | 4/4 | 0.523 [0.401, 0.633] | 0.985 [0.904, 0.993] |
| V4 C - Stricter threshold (>=1) | 4/4 | 0.540 [0.392, 0.659] | 0.987 [0.900, 0.993] |
| released | 4/4 | 0.595 [0.499, 0.677] | 0.989 [0.928, 0.992] |

## Scope and Limitations

Experiment 2 RoundThings human embeddings concern a different object inventory. Original size-vector split-half cosine distances are reported separately; no invented item correspondences or cross-inventory correlation.
Human condition-profile split-half reliability is supplied, not a universal item-level noise ceiling. The original RoundThings domain AUC is explicitly in-sample, not a predictive validation result.
Interference figures standardize effects by each profile standard deviation because model MAE and human log RT are not the same physical scale; raw original effects remain in the tables.
The released all-network transfer and partial task-bias assignment are retained consistently. Corrected frozen-control experiments are not mixed with these primary results.
V4 here is source-only applicability pruning, not full atomic completion. Both frozen thresholds are retained; no human results tune feature judgments or training.
No additional semantic pretraining, labels, paid calls, or ISC-CI experiments were performed.
