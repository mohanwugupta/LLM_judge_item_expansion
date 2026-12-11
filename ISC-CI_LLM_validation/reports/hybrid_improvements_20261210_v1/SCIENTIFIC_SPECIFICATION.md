# Hybrid ISC-CI: Frozen Scientific Specification

Base: 03cf6497a1dc48884146ac8cbba9cbe8e70ce5d9. Study version:
hybrid_improvements_20261210_v1. This implements the attached hybrid-modeling
PRD, not the entire mega PRD. Historical artifacts are read-only dependencies.

## Questions And Falsification

3.1: Does explicit information or analytic computation explain the hybrid gain?
Compare Q0 native, Q1 explicit analytic, Q2 reconstructed analytic, Q3 explicit
learned recalibration, Q4 reconstructed learned recalibration, Q5 exact. Frozen
context inference is identical within comparisons. Reconstruction uses nested
object-disjoint ridge, train-only scaling, alpha [.01,.1,1,10,100]; clip predictions
to [0,1]. Report out-of-fold and full-known-object estimates separately. The latter
is accessibility, not unseen-feature discovery. Full known-object ridge uses the
median inner-selected alpha per feature, then all known objects. Representations
are native ISC64 for all four environments, plus PCA/SVD for unified human and V6,
chosen before new scores. No alternative is chosen by favorable human agreement.

Q3/Q4 use exactly the same posterior and membership matrix as Q1/Q2. The learned
readout is sigmoid(a*logit(pX)+b+g*normalized_posterior_entropy), initialized to
the analytic identity. Three fitted scalar parameters, L2 .01 toward identity;
no context/semantic weights change. Fit on 2048 independent native-distribution
episodes with generating-context query labels, evaluate 512 separate episodes;
no human labels, early stopping, or architecture search. This diagnostic readout
has less training exposure than CI400, explicitly reported, not silently equated.
Accessibility predicts reconstruction-dependent losses; an application advantage
requires analytic-versus-learned comparisons with identical inputs. Distributed
native advantages on contextual tasks remain compatible with information omitted
by the label head. No single behavioral macro determines adoption.

3.2: Does integration adapt usefully to evidence quality? Use three independent
B1 intermediate trajectories with first passage at half the corresponding frozen
endpoint's displaced-positive fraction. Preserve source positives, structural
zeros, row/column/domain/task/retention margins and positive object-task pairs.
The three endpoint null draws are reused. Movement is relative to V6, not semantic
truth. Intermediate trajectories are independent, not truncations of old chains.
Initial analytic 3x3 grid uses semantic feature cosine k10 as an explicitly named
raw-input diagnostic; frozen learned-hub k10 is evaluated after the intermediate
ISC40 encoders exist. Preserve raw versus compressed information access labels.
I0 native endpoints reused; new native cells are intact/intermediate,
intermediate/intact, intermediate/intermediate only, three draws/four seeds.
I1 posterior-weighted explicit memberships; I2 fixed half neighbor smoothing;
I3 estimate reliability by held-out training-query Brier losses of these two
channels, including their residual covariance. Weight minimizes paired squared
error, clipped [0,1], with four prespecified entropy bins. I4 logistic scalar gate
on entropy, channel disagreement, and predicted Bernoulli uncertainty, fitted on
the SAME training labels. A gate using actual corruption is oracle-only. Correlated
errors invalidate independent-precision weighting; test this synthetically.
Training-distribution optimum and recovery of intact-environment predictions are
different targets and must both be reported. Human/NOVA replication is offline.

3.3: Does compressed native pooling lose useful support information? Enumerate
all 26,106 singleton/unordered-pair sets on common228, with raw/PCA/SVD/ISC inputs,
native two-slot zero padding, exact posteriors, exact and native query predictions.
Stream matrices in batches; never allocate a supports-by-supports dense tensor.
Nearest pooled neighbors are diagnostic approximate collisions, not impossibility
proofs. Exact collisions receive the equal-mass squared-error lower bound
||p1-p2||^2/4, with explicit weighting and query exclusions. Undefined exact
supports stay missing. Binary mean==1 recovers conjunction with known cardinality;
cardinality, padding, compression and query disagreement are separate analyses.

P0 native reused. P1 masked mean plus cardinality/2. P2 masked mean plus elementwise
product of real supports plus cardinality/2; singleton product is z*z. P3 absolute
difference is analyzed but not trained: for a pair, ab=mean^2-difference^2/4.
With cardinality and singleton convention P2/P3 are information-equivalent, not
necessarily equally accessible to a finite network. Invariant to support order.
P4 explicit conjunction is an information-rich reference, not parameter matched.
Train P1/P2 on human original/unified and V6, four seeds, original CI400 sampler,
loss, Adam .001, batch128, 1024 episodes/epoch, frozen hub64 and both layers128.
Appending inputs adds 128 or 8320 parameters; report the capacity confound and do
not uniquely attribute changes to support information. No new native fits.

## Statistics, Adoption And Scope

Original common228 stimuli, scoring, LCA parameters and seed20260804 are frozen.
Primary measures: original task statistic plus Pearson and mean continuous effects;
directional measures and majority/constant-response baselines are secondary.
CV-fitted human-scale mappings use existing grouped folds, never in-sample fits.
Shared-defined items for every paired contrast; coverage separate. Bootstrap2000
paired item-cluster/seed/draw samples; deterministic models not fake seed replicas.
Holm by experiment/task/metric. Direct factorial AA-RA-AR+RR uses one shared AA.
Undefined correlations remain NaN. Descriptive macros have denominators, no macro
inferential claim. This is retrospective model development, not confirmation.

A modification is eligible for combination only if paired training-query Brier
improves by >=.001 with upper95% difference<0; all primary behavioral dataset
contrasts have lower95% bounds >-.05r and all directional effects >-.05, with
adequate shared coverage >=90%. Nonsignificance is not noninferiority. This strict
gate may yield no combined variant, a legitimate negative finding. H4 is at most
V6/four seeds after independent gates, never a large component factorial. NOVA
pooling extension (four seeds) requires the same primary gate. No hidden-coordinate
alignment or averaging across independent networks. Novel stimuli reuse the prior
candidate bank and require seed robustness; no new behavioral responses.

## Resource Budget And Staging

Single CPU worker, BLAS/torch threads1, process RSS limit6GB, disk budget25GB,
48 CPU-hours initial ceiling; profile retained prefixes before production fits.
Maximum unconditional new native fits: 12 ISC40 and 60 CI400 (36 intermediate,
24 pooling); at most8 conditional extension fits. Frozen readouts/decoders are
separate small supervised fits. Profile/run logs and checkpoint RNG/Adam states
are retained. Stop safely on resource/gate failure; do not mark partial work
complete. No paid calls, new features, thresholds, duration optimization, broad
architecture search or retraining references. Execution: preparation/tests,
application, synthetic/grid integration, targeted fits, pooling, synthesis.
Only completed and hash-verified artifacts may be published.
