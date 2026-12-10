# Computational Foundations: Frozen Specification

Base73f45d2. New roots computational_foundations_20261210_v1 under artifacts and
reports. No historical changes, paid calls, feature generation, pooling changes,
randomizations or training beyond ISC40/CI400. Initial phases are offline only.

## Questions, Hypotheses And Falsification

2.1: Does semantic learning compress, reorganize or obscure accessible information?
Higher-level purpose: separate cosine geometry from usable information. Compression
predicts matched PCA/SVD readout performance; task organization predicts selective
ISC advantages. Bottleneck predicts raw/compressed advantages. Selective gains
across properties support reorganization. Uniform failure of probes cannot prove
information absence. Compare original human350, V5/V6/historical random277,
five-candidate B nulls (three primary draws), NOVA277/787/matched-vocabulary and
verified-aux controls. Analyze each full training domain separately from common228.

2.2: Does ISC support downstream inference beyond compact statistical inputs?
ISC, PCA64, Gaussian RP64, task-target SVD64 and random identity64 use identical
context matrices and native CI400. Original and unified human contexts use the
same human350 source. Primary replicated alternatives are PCA and SVD on human
original/unified, V6 and NOVA277, selected by theory before new behavioral scores.
RP/identity are single-seed feasibility controls initially; raw is supplementary
and requires a separate width/parameter resource gate. No automatic full crossing.
If all alternatives share a failure, upstream representation is not sufficient
to explain it. A recovered training optimum need not improve human prediction.

2.5: Does disagreement originate in context identification or application?
Hybrid uses the native context-label softmax times the actual aligned matrix,
NOT a replacement of the native128-dimensional context state. Exact, hybrid and
native use identical support/query identities, zero padding and original scorer.
Explicit undefined exact supports remain missing; hybrids/native can extrapolate.
Oracle analytic membership is a labeled generating-context upper bound, not an
autonomous model. Prototypes require independently sampled construction/evaluation
and positive identification validation before any causal claim or oracle training.
Native advantages over a hybrid may reflect information omitted by the label head,
not uniquely better context application. Save continuous effects and original LCA.

2.6: AA-RA-AR+RR, where first stage is ISC. Negative interaction on larger-is-better
metrics means superadditive degradation. Shared AA resampled once per seed, not
once per null draw. Pair items, matrix draws and seeds across all four cells.
Also test mean item prediction and squared prediction errors (not just correlation).
Compensation that appears only in correlation is not a robust integration result.
Information-matched analytic smoothing uses a row-stochastic semantic cosine
kernel with zero self-weight, fixed k10 and equal native/smoothed membership
mixture .5. These assumptions are not selected using human responses and define
a semantic-informed extension, not the original exact Bayesian optimum.

## Representations And Leakage

PCA: centered semantic features, full deterministic Gram eigendecomposition.
RP: independent Gaussian feature projection /sqrt(64); seed recorded.
Identity: seeded iid Gaussian object64. No hidden-coordinate averaging across seeds.
Task SVD: actual full semantic+aux targets Y[o,t,f], zero outside feature task and
inactive pairs. Original unique positive object-task pairs are equally sampled,
P(o,t)=1/M. Unfold columns(t,f), scale Y/sqrt(M). Each feature belongs to exactly
one task; hence A A'=V V'/M including original aux targets. This degeneracy is
reported, not disguised as a nontrivial task-weighting effect. Saxe's deep-linear
account motivates this approximation but is not a theorem about nonlinear ISC:
https://pmc.ncbi.nlm.nih.gov/articles/PMC6561300/ .

Keep native ISC unchanged. Record global/coordinate means, variance and row norms.
For subsequent alternative CI inputs use one affine mean/global-RMS match to the
paired ISC source, no clipping or row normalization. Signed inputs are legitimate
named alternatives; never pass them through a sigmoid just to satisfy a loader.

Nested ridge probes: alpha[.01,.1,1,10,100], outer5object folds/inner3folds,
random seed20261210, training-fold standardization only. Targets selected by
prevalence and numeric verified task IDs before behavior; do not invent original
human task names. Raw target memberships and exact duplicates are excluded;
near-duplicate sensitivity removes Jaccard>=.90 columns. Learned representations
have seen targets: comparisons are explicitly accessibility, NOT held-out-feature
discovery. All objects are known to one-hot encoders; object-disjoint probe tests
do not establish unseen-concept encoding. A genuinely held-out-feature ISC study
is not claimed without matched target-excluded retraining for every representation.
Strict human similarity readouts train on pairs within training objects and test
on pairs within held-out objects; mixed pairs are excluded, never leaked.

## Statistics And Gates

Undefined correlations stay NaN, never zero. Audit Osherson and recompute new
shared-defined contrasts without overwriting previous artifacts. Macro means use
only available dataset statistics and report denominators; descriptive unless
aggregate uncertainty is explicitly computed. Bootstrap2000 clustered item draws,
paired seed and matrix draws; shared references once. Holm by experiment/task
family. Equivalence requires paired CI entirely within +/- .05r.
Freeze representation registry, splits, source/checkpoint hashes before probes.
Use existing checkpoints/milestones; missing milestones are reported, not retrained.
Initial offline results must pass before a deduplicated training fit manifest,
runtime/memory profile and single-seed feasibility launch. Do not label conditional
training, oracle diagnostics, reviewed synthesis or source replication complete
merely because an offline code stage finished. No automatic publication of partial
results as a completed study.
