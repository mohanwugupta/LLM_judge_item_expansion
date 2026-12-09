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
| human350 | 4/4 | 0.578 [0.475, 0.671] | 0.991 [0.928, 0.993] |
| v6350 | 4/4 | 0.577 [0.486, 0.662] | 0.987 [0.917, 0.991] |
| human277 | 4/4 | 0.590 [0.495, 0.687] | 0.987 [0.916, 0.993] |
| v5277 | 4/4 | 0.560 [0.455, 0.654] | 0.991 [0.917, 0.994] |
| v6277 | 4/4 | 0.577 [0.470, 0.687] | 0.992 [0.926, 0.993] |
| random277 | 4/4 | 0.566 [0.462, 0.668] | 0.983 [0.916, 0.990] |
| nova277 | 4/4 | 0.563 [0.463, 0.665] | 0.992 [0.926, 0.994] |
| nova787 | 4/4 | 0.444 [0.320, 0.571] | 0.968 [0.869, 0.988] |
| nova787_matched_vocab | 4/4 | 0.498 [0.366, 0.620] | 0.985 [0.897, 0.994] |
| nova787_verified_aux | 4/4 | 0.444 [0.318, 0.571] | 0.965 [0.870, 0.987] |

## Scope and Limitations

Experiment 2 RoundThings human embeddings concern a different object inventory. Original size-vector split-half cosine distances are reported separately; no invented item correspondences or cross-inventory correlation.
Human condition-profile split-half reliability is supplied, not a universal item-level noise ceiling. The original RoundThings domain AUC is explicitly in-sample, not a predictive validation result.
Interference figures standardize effects by each profile standard deviation because model MAE and human log RT are not the same physical scale; raw original effects remain in the tables.
The released all-network transfer and partial task-bias assignment are retained consistently. Corrected frozen-control experiments are not mixed with these primary results.
V4 here is source-only applicability pruning, not full atomic completion. Both frozen thresholds are retained; no human results tune feature judgments or training.
No additional semantic pretraining, labels, paid calls, or ISC-CI experiments were performed.
