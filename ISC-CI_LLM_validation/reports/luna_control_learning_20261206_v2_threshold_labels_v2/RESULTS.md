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
| human | 4/4 | 0.581 [0.491, 0.671] | 0.988 [0.925, 0.992] |
| v3_A | 4/4 | 0.570 [0.441, 0.671] | 0.993 [0.920, 0.994] |
| v3_B | 4/4 | 0.540 [0.430, 0.641] | 0.986 [0.898, 0.993] |
| v3_C | 4/4 | 0.529 [0.426, 0.631] | 0.991 [0.911, 0.994] |
| v3_1_A | 4/4 | 0.549 [0.437, 0.650] | 0.992 [0.926, 0.995] |
| v3_1_B | 4/4 | 0.577 [0.468, 0.669] | 0.992 [0.929, 0.993] |
| v3_1_C | 4/4 | 0.557 [0.467, 0.646] | 0.993 [0.928, 0.994] |
| V4 A - Original threshold (>0) | 4/4 | 0.532 [0.414, 0.639] | 0.987 [0.904, 0.992] |
| V4 A - Stricter threshold (>=1) | 4/4 | 0.538 [0.431, 0.641] | 0.988 [0.909, 0.994] |
| V4 B - Original threshold (>0) | 4/4 | 0.575 [0.479, 0.668] | 0.988 [0.924, 0.992] |
| V4 B - Stricter threshold (>=1) | 4/4 | 0.577 [0.484, 0.664] | 0.990 [0.920, 0.993] |
| V4 C - Original threshold (>0) | 4/4 | 0.543 [0.436, 0.641] | 0.992 [0.925, 0.994] |
| V4 C - Stricter threshold (>=1) | 4/4 | 0.569 [0.461, 0.668] | 0.993 [0.925, 0.994] |
| released | 4/4 | 0.595 [0.499, 0.677] | 0.989 [0.928, 0.992] |

## Scope and Limitations

Experiment 2 RoundThings human embeddings concern a different object inventory. Original size-vector split-half cosine distances are reported separately; no invented item correspondences or cross-inventory correlation.
Human condition-profile split-half reliability is supplied, not a universal item-level noise ceiling. The original RoundThings domain AUC is explicitly in-sample, not a predictive validation result.
Interference figures standardize effects by each profile standard deviation because model MAE and human log RT are not the same physical scale; raw original effects remain in the tables.
The released all-network transfer and partial task-bias assignment are retained consistently. Corrected frozen-control experiments are not mixed with these primary results.
V4 here is source-only applicability pruning, not full atomic completion. Both frozen thresholds are retained; no human results tune feature judgments or training.
No additional semantic pretraining, labels, paid calls, or ISC-CI experiments were performed.

## Presentation Update

Threshold labels are explicit; all numerical results are unchanged. Original data and provenance: [luna_control_learning_20261206_v2](/Users/mg9965/Library/CloudStorage/Box-Box/ResearchProjects/FalseMemoryISC-CI/LLM_judge_item_expansion/ISC-CI_LLM_validation/reports/luna_control_learning_20261206_v2).
