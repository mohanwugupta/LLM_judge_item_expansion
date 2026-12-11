# Bypassing Semantic Learning

Immediate question: Does native ISC help beyond compact statistical inputs?

Theoretical purpose: Identify whether compression or learned organization supplies useful downstream information.

All macros below are descriptive; dataset-specific paired estimates and intervals are in paired_contrasts.csv. Missing correlations are not zero. Scientific conclusions are restricted to these environments, probes and controls.

The primary alternatives were fixed before human scores: replicated PCA/SVD, with single-seed RP/identity pilots and a supplementary raw-input test. Native references were not retrained.

- human_original/ISC64: similarity 0.541 (36 defined dataset/seed statistics); induction 0.475 (20 defined dataset/seed statistics).
- human_original/PCA64: similarity 0.540 (36 defined dataset/seed statistics); induction 0.549 (20 defined dataset/seed statistics).
- human_original/SVD64: similarity 0.543 (36 defined dataset/seed statistics); induction 0.547 (20 defined dataset/seed statistics).
- human_original/RP64: similarity 0.464 (9 defined dataset/seed statistics); induction 0.541 (5 defined dataset/seed statistics).
- human_original/IDENTITY64: similarity 0.172 (9 defined dataset/seed statistics); induction 0.218 (5 defined dataset/seed statistics).
- human_unified/ISC64: similarity 0.540 (36 defined dataset/seed statistics); induction 0.468 (20 defined dataset/seed statistics).
- human_unified/PCA64: similarity 0.546 (36 defined dataset/seed statistics); induction 0.558 (20 defined dataset/seed statistics).
- human_unified/SVD64: similarity 0.551 (36 defined dataset/seed statistics); induction 0.549 (20 defined dataset/seed statistics).
- human_unified/RP64: similarity 0.466 (9 defined dataset/seed statistics); induction 0.420 (5 defined dataset/seed statistics).
- human_unified/IDENTITY64: similarity 0.161 (9 defined dataset/seed statistics); induction 0.085 (5 defined dataset/seed statistics).
- v6/ISC64: similarity 0.528 (36 defined dataset/seed statistics); induction 0.465 (20 defined dataset/seed statistics).
- v6/PCA64: similarity 0.534 (36 defined dataset/seed statistics); induction 0.554 (20 defined dataset/seed statistics).
- v6/SVD64: similarity 0.535 (36 defined dataset/seed statistics); induction 0.549 (20 defined dataset/seed statistics).
- v6/RP64: similarity 0.491 (9 defined dataset/seed statistics); induction 0.438 (5 defined dataset/seed statistics).
- v6/IDENTITY64: similarity 0.205 (9 defined dataset/seed statistics); induction 0.133 (5 defined dataset/seed statistics).
- nova/ISC64: similarity 0.494 (36 defined dataset/seed statistics); induction 0.423 (20 defined dataset/seed statistics).
- nova/PCA64: similarity 0.496 (36 defined dataset/seed statistics); induction 0.397 (20 defined dataset/seed statistics).
- nova/SVD64: similarity 0.493 (36 defined dataset/seed statistics); induction 0.420 (20 defined dataset/seed statistics).
- nova/RP64: similarity 0.405 (9 defined dataset/seed statistics); induction 0.386 (5 defined dataset/seed statistics).
- nova/IDENTITY64: similarity 0.070 (9 defined dataset/seed statistics); induction 0.028 (5 defined dataset/seed statistics).

Across 198 defined four-seed representation/dataset contrasts, 4 statistically compressed alternatives exceed native ISC and 0 favor ISC after the specified Holm correction. These counts are not independent votes and must not be interpreted as a universal learner ranking.

Interpret superiority only against paired intervals, not descriptive rankings. If PCA/SVD matches or exceeds ISC on a task, nonlinear ISC is not necessary for that task under this readout; a residual ISC advantage is compatible with task-dependent organization but not proof of it.

Alternative explanations and limits: Global mean/RMS matching does not match every coordinate covariance or row norm. A targeted human-unified ISC/PCA/SVD centered-and-scaled sensitivity is reported separately as human_unified_Z, not silently substituted for native inputs; it changes spectrum as well as mean and is not a pure mean intervention. Raw changes width and parameter count and is supplementary. RP/identity pilots cannot support four-seed equivalence. Nonsignificance is not equivalence.

Falsifiable next prediction/test: Replicate an identity/RP pilot only by theoretical priority and feasibility, not by selecting its most favorable human score.
