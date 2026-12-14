# Functional And Predictive Foundations V1

Reference: 1cf236d8f3b02710b29d891a09b840e0de352468. This successor preserves
all historical code, matrices, checkpoints, predictions and reports. This document
registers the design before new external human outcomes or new neural fits are
evaluated. Actual input identities and fit rows must additionally be frozen in a
machine-readable inventory before production. No paid calls, new features, new
responses, encoder retraining, architecture search or automatic adoption.

## Resource And Execution Gates

Reuse the existing subprocess coordinator, one active neural fit, two analysis
workers, atomic completion records and resumable optimizer/RNG checkpoints.
Keep the existing numeric ceilings: 48 checked CPU-hours, 6 GB RSS per process,
25 GB new study-output artifacts. This study has a separate cumulative ledger;
previous study ledgers and costs are preserved, not reset. Run RED/GREEN plus
relevant regression tests and actual retained-prefix profiling before new fits.
Do not shorten schedules to pass a resource gate. No new orchestration framework.

## A: Functional Control

First produce a source-backed original ISC capability inventory. Distinguish
human observations, supplied-data replay, native-model demonstrations and new
computational controls. The later clean-room audit supersedes earlier claims
that the notebook's noisy Experiment 3 generator was unavailable.

Primary representations: frozen native ISC64, joint R3, objective-matched R3w,
PCA64, SVD64 and RP64, human-unified and V6, paired network seeds 0--3. Preserve
full original encoder-training provenance (human350 / V6277); downstream common
object evaluations are not a replacement for full-domain semantic pretraining.
Do not align hidden axes across models. Original numeric semantic task IDs are
retained; do not invent an original class-name dictionary.

Design A reuses complete native semantic systems where the trained modules exist.
An unconditional joint head is not a task-conditioned controller. Missing native
PCA/SVD/RP control modules are unavailable, not zero-scoring representations.
Native systems saw the original practiced object/task pairs: do not label their
performance on those pairs as held-out downstream control transfer.

Design B freezes each hub and trains the same new controller within each control
family. Two prespecified families only: direct semantic prediction with explicit
feature-task masking, and a native-shaped learned task-conditioned readout
(task16, dependent128, hub64 skip path). Feature counts, object identities,
permitted targets, row order, batches, exposure and optimizer are matched across
representations in each environment. Families have different parameter counts
and explicit gating knowledge; their comparison is not a pure capacity contrast.
Both receive the same feature-task dictionary and positive object/task rows.
Irrelevant zeros never reveal an unobserved positive feature membership.

The common controller includes the existing semantic and auxiliary targets
(36 numeric tasks); semantic tasks 0--32 are primary. Size33/category34 are
separate auxiliary controls and name35 is an identity diagnostic. No claim of
unseen-concept transfer is made. Standardize frozen hubs using training-object
inputs only, identically within each representation. Every tested object retains
a training task. Learned controllers use full-output BCE; direct controllers
train BCE on active task columns with the same full-output denominator and
explicitly zero the inactive outputs. This difference is disclosed, not treated
as a pure capacity manipulation. Two split draws use seeds 20261214/20261215.

Use Adam .05, batch64 and 40 controller epochs as an explicitly named downstream
readout schedule, not new ISC pretraining. Two outcome-blind 20% object/task
holdout draws retain training coverage of every tested object and semantic task.
Holdouts hide downstream task-specific targets, not the semantic encoder's past
exposure. New task definitions unrepresentable by the fixed task vocabulary are
unavailable. Reuse prior target-excluded property and geometry results separately.

Initial maximum: 6 representations x 2 environments x 4 seeds x 2 pair draws x
2 readout families = 192 control fits. No new CI fits are planned: reuse the
existing CI400 native/statistical and joint-learning checkpoints. A targeted
NOVA replication uses at most two already available representations (32 control
fits maximum) only after a same-direction >=.01 relevant balanced-Brier effect,
paired interval excluding zero in both primary environments. No human selection.

Report relevant-positive recall, relevant balanced Brier/calibration, irrelevant
false activation/suppression, competition strata and transfer separately. Include
zero output, unconditional, explicit task mask and full-feature/task-label oracle
baselines. Flag zero-recall suppression; no success claim from suppressing all
outputs. Native/modified control contrasts use paired draw/seed/object/task
resampling and Holm families by control family, regime and primary measure.

## B: Structured Predictive Theory

Verify the exact identity a=(p-p*)X, b=p(Z-X), total=a+b and squared error
a^2+b^2+2ab, without probability clipping that breaks the identity. Retrospective
test-error decompositions are explanations, not prospective predictions.

All prospective descriptors use training-query memberships/errors and training
episodes only. A test posterior p is a permitted inference input; test X, test
error vectors and test downstream losses cannot fit or select a predictor. Freeze
prediction files before scoring them. Previously inspected semantic conditions
are retrospective transfer, not independent confirmation.

T0--T4 are a fixed hierarchy: global MSE; marginal prevalence/bias; relevance-
weighted error; conditional bias plus diagonal/low-rank covariance; joint
context-identification second moments and membership/context cross moments.
Use at most rank8 covariance factors and four fixed posterior-entropy bins, not
an unrestricted feature-by-feature covariance estimate from a few environments.
Report dimensionality, sample counts, shrinkage and extrapolation. Empirical
regularized response functions for learned/corrected application are not exact
mathematical consequences of the direct-application identity.

Reuse old controlled-corruption readouts and the integrated R0/R3/PCA/SVD
reconstructions. Add R3w/RP full-context reconstructions and matched application
readouts only where missing (16 primary readout fits maximum). All application
readouts retain the original 80-pass schedule and training/query masks. No new
native context models or semantic encoders. Test controlled-to-actual-
representation transfer, held-out noise draws/levels/families/query objects,
leave-one-representation-out and leave-one-environment-out where feasible.
All seeds of an experimental condition stay in the same predictive fit/test
group. Neither seeds nor episodes substitute for independent environments.

New E0--E5 use intact X and frozen original episodes/posteriors. Fixed matrices
are primary. Context relevance is derived from seed0 TRAINING mean p_f^2, with
source feature identities preserved. E1/E2 concentrate errors in high/low
relevance quartiles; E3 random; E4 shared original semantic-task error priorities;
E5 independently permutes E4 errors within each feature and truth class.
E5 exactly preserves E4's featurewise FP/FN counts and prevalence distortion.

Freeze common integer FP/FN budgets from training-only native reconstruction
statistics, reduced only for the smallest high/low-quartile feasible capacity,
before any application outcomes. E1--E5 exactly match global error counts and
global FP/FN composition. Required matching tolerance: global MSE <=1e-12,
global FP/FN rates <=1e-12; additionally report featurewise and prevalence
differences (prevalence-distortion tolerance .005). Failure of the latter limits
the causal claim; do not tune matching against downstream performance.
Use two independent draws in each train/validation/test phase, shared across
network seeds. Maximum 80 new readout fits: 5 error conditions x 2 primary
environments x 2 training draws x 4 seeds. Reuse E0 where information/masks match.
Analytical/process-oracle corrections remain explicitly marginal, not joint
Bayes-optimal under correlated errors.

Prediction scoring: RMSE, MAE, calibration, rank correlation, advantage direction,
interaction magnitude and interval coverage, paired over condition/draw/seed and
query/episode clusters. Compare T1--T4 directly with T0; >=5% relative RMSE gain
with paired intervals excluding zero in both primary environments is the
meaningful predictive-improvement gate. Fit regularization inside grouped
training folds only. Never extrapolate silently outside training support.

## C: Independent Human Outcomes

Before eligible external human values are inspected, freeze these rules:
use exact canonical objects or already verified aliases only; no new semantic
guesses, features, object substitutions or outcome-based mappings. Require at
least 20 shared-defined eligible items, >=50% source-item coverage, and, for
contrastive effects, at least five items per manipulation level. Primary exact
sampler comparisons require one/two distinct real premises and positive evidence.
Larger sets are separately flagged unsupported, not silently assigned a posterior.
Coverage failure is dataset incompatibility, not evidence against a theory.

Audit all historical dataset/item/condition/premise/conclusion signatures before
claiming independence. Classify development, unused items, unused conditions,
external, unavailable or incompatible. A new source URL does not establish a new
experiment. Published phenomenon definitions and scoring precede evaluation.
No arbitrary similarity substitute may be named as an external published model.

Freeze model/contrast/scoring records before evaluating eligible human outcomes:
raw/weighted features, sampler-exact, native ISC-CI, joint ISC-CI, PCA-based CI,
training-estimated corrected application and independent learned application.
Use only existing checkpoints, same shared items and original decision rules.
CV-fit human rating-scale mappings where needed. Report human reliability,
majority/constant baselines, source effects and paired seed/item uncertainty.
Behavioral noninferiority margin remains .05; nonsignificance is not equivalence.

Validate premise extension using covariance under the actual sampler reweighting:
for original singleton a and added b, r_f=P({a,b}|f)/P({a}|f), including the
sampler's feature-cardinality mixture masses. It is not automatically the
ordinary sequential likelihood. Zero-evidence cases are undefined. No operational
exact posterior is claimed for three-plus premises.

Curate three to five coherent prospective design families from the frozen 610
records and new nonhuman evidence. Keep increases/decreases, paired seed
stability, confounds and falsification explicit. No new responses. If no external
human dataset passes compatibility/independence gates, report the blocker and
prospective design instead of manufacturing a confirmatory result.

## D And E

D is conditional, not an unrestricted activation search. Trigger only on a
defined unresolved native control/inference advantage or structured-prediction
failure implicating native query computation. Use within-model known-head
inversion and existing checkpoints. No hidden-coordinate mixing, new architecture
or automatic retraining. If no trigger, scientifically deferred is a valid result.

E begins historical evidence collection immediately. Ledger claims need source
tables, configurations, commits, competing explanations and limitations. Preserve
all negative/failed-feasibility findings and prior 32 missing-contrast statuses.
Verify primary literature without priority claims. Produce a presentation-ready
evidence narrative and figure inventory, not slides or a new experimental phase.
