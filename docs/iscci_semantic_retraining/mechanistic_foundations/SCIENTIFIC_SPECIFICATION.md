# Mechanistic Foundations V1

Reference e78936b9ebdeb40e7b516bded0a145f97faa3029. This implements the attached
mechanistic PRD, not an unconstrained extension of mega_prd.md. Old code, inputs,
models, reports and artifacts remain immutable. No paid calls, labels, new human
responses, feature judgments, pooling searches, or duration sweeps are authorized.

## Shared Design

Native ISC40, CI400 x 1,024 episodes, semantic64, context128/dependent128,
original optimizers, original padding, original stimuli/scorers/LCA and four
paired seeds 0--3. The limits remain 48 aggregate checked Python CPU-hours,
6 GB RSS/process, 25 GB new study artifacts and one active neural fit. Actual
profiles and cumulative accounting may stop work; they never silently shorten a
scientific schedule or reset previously consumed resources. Fit inventories,
input hashes and validated code must be frozen before expensive work.

Use existing two independent stratified feature draws 0/1 for initial targeted
held-out tests, with existing exclusions, object splits and auxiliary leakage
masks. Other old partition-family results are audited/reused, not all rerun.
Network seeds are not environmental or feature-draw replications. Original common
behavioral inventory is 228 objects; nonmonotonicity coverage is 52/80 original
items. Missing objects are not guessed or silently replaced. Human results never
select conditions, corruption magnitudes, hyperparameters, integration choices,
stimuli or features. All hidden-coordinate analyses are within a single model.

## A: Objectives And Adequate Probes

Native target y[i,t,f]=X[i,f] I(task[f]=t), on positive object/task pairs.
Native BCE averages over every output, not only the active task's features.
Thus a feature receives negative supervision on other-task rows. Exact task
exposure is n_t/number_of_pairs, with element coefficient
1/(number_of_pairs * full_output_count). Gradient contributions are audited from
fixed outcome-blind samples of at most 32 rows/task and labelled estimates;
task counts and loss coefficients are exact.

R0 is the verified native reference. R1 removes auxiliary rows AND auxiliary
output losses, retaining the original pair ordering, optimizer clock, batch
size and semantic examples. No semantic upsampling is hidden in the intervention.
R2 weights each active semantic task by total_semantic_pairs/(active_tasks*n_t),
keeping total semantic loss mass and auxiliary row weights unchanged. This
equalizes task-example mass, not gradient norm or observed human performance.

R3 uses the native object64, dependent128 and direct hub-output pathway without
the task-input pathway, jointly predicting the binary semantic vector. It keeps
the full output denominator and weights object rows by n_semantic_pairs_for_i /
n_all_pairs_for_i. This changes target weighting as well as task conditioning.
The required R3w control uses the same joint architecture/exposure but soft
targets X[i,f]/n_semantic_pairs_for_i. BCE is affine in its target, so its
task-independent objective is exactly the expectation of R1's task-masked
semantic objective. A tested equality verifies this over all original pairs.
R3/R3w are named objective/architecture interventions, not unique pure tests of
task conditioning. R4 removes hidden sigmoid nonlinearities from the native
factorized task-conditioned model, retaining native logits/BCE, all targets and
optimizer. It also removes nonlinear task/item interactions; it is not described
as changing only hub coordinates.

R5/R6/R7 reuse equally dimensional PCA/SVD/random-projection controls with their
information-matched target provenance explicit. Initial new Stage1 inventory is
120 ISC40 fits: five interventions x two environments x four seeds x (full plus
two existing held-out draws). R0 and statistical references are reused. Representation
checkpoints, optimizer/RNG states, target identities and exposure are preserved.

All representations get the same linear, logistic and 16-tanh nonlinear probes,
same 0.1/1/10 penalties, existing nested object splits and train-only scaling.
Probe optimization uses closed-form ridge or float64 L-BFGS-B, at most 2,000
iterations. Nonlinear probes use exactly two deterministic starts, selected on
training objective alone. Report objective gradient infinity norm and stopping
status for every fit; <=1e-4 is the stationarity diagnostic, not proof of a global
optimum. Compare known-object versus object-disjoint and trained versus excluded
properties separately. Failed optimization never establishes absent information.
No unrestricted architecture search is authorized. A single 32-tanh sensitivity
requires a meaningful >=.01 balanced-Brier deficit with >=90% stationary 16-unit
fits, and must apply equally to every compared representation.

Mechanistic selection for integrated testing is at most two interventions with
same-direction >=.01 balanced-Brier changes, paired intervals excluding zero,
adequate probes and both primary environments represented. Rank by absolute
nonhuman accessibility change, never human prediction. Conditional coherent/
matched-random held-out follow-up and strongest-result NOVA replication require
that gate and measured resource feasibility; they are not an automatic factorial.

## B: Information Quality

Hold intact X, support generation and each frozen context network fixed. Z is
the only manipulated input to query application. N0 is exact X. N1/N2/N3 target
balanced Brier delta using FP=2delta/FN=0, FP=0/FN=2delta, or FP=FN=delta.
N4 mixes X toward feature prevalence, selecting its mixing magnitude from the
registered balanced-error target. N5 shares error draws within original numeric
task groups, preserving marginal expected rates but inducing dependence. N6
resamples prior ISC reconstruction residuals conditional on truth class, with
training donor rows explicit; it matches empirical marginal errors, not their
entire covariance. Any infeasible or imperfect magnitude match is reported.

Levels are .5/1/1.5 times the prior empirical reconstruction balanced error,
bounded below .5; numerical levels, pools and seeds are frozen before readout
training. Use two independent corruption draws. Independent validation/test
realizations are never substituted for the training corruption matrix.

Application comparisons reuse native M0 as an anchor, direct pZ (M1), existing
three-parameter recalibration (M2), the existing rank8 + diagonal learned readout
(M3), training-estimated reliability correction (M4), and explicitly privileged
process-parameter correction (M5). M0 does not receive Z. M4 sees only original
sampler-observed training feature/query targets, excluding supports, held-out
query objects and unsampled features. The feature IDs and binary supervision
are shared training records, not additional inference inputs. M3 receives p and Z,
never a precomputed analytical dot product, native hidden state or oracle data.

Use original 2,048 training / 512 validation / 512 test episodes, support-query
exclusions and fixed 80-pass Adam .01, decay1e-4, batch128. Explicit N0 references
are reusable only when training/query masks match. Register a 160-pass sensitivity
for representative N3/N6 intermediate conditions and retain exact 80-pass prefix
parity; this is a targeted readout-budget test, not an ISC training-duration sweep.

Mask a fixed 20% of query objects from readout fitting and report known-query and
held-out-query results separately. Semantic encoders still learned these concepts:
this is not unseen-concept encoding. Condition-specific adaptation is distinct
from transfer of the N3 intermediate readout to other families/levels without
refitting. The same evaluation corruption is supplied to matched mechanisms.
Targeted exact-posterior replication uses N3/N6 intermediate levels, not a full
posterior x noise Cartesian product. Original-human/NOVA replication targets
those same levels. The complete noise grid gets computational evaluation;
original human tasks use prespecified N0/N3-intermediate/N6-intermediate anchors.

Primary estimand: (learned-analytic)_error - (learned-analytic)_zero on paired
draw x seed x episode losses. Meaningful Brier interaction is .001. Retain the
registered sign convention (positive favors mathematical application), valid
bootstrap denominators, undefined outcomes and correction families. No crossover
is forced if the registered response function does not support one.

## C: Native Nonmonotonicity

Recover original and extended support sets by strict set inclusion, not argument
number or human choice. Record original raw argument logits and original argument2
preference separately from extended-minus-original probability changes. Native
zero padding and all weights remain unchanged. Trace pooled embeddings, context
preactivations, context probabilities, dependent representations and query output.
Exact inference is the actual one/two-support sampler only. Larger sets are OOD
and cannot be called its exact optimum.

Delta_native = Delta_math + Delta_residual is algebraic, not causal mediation.
Context contributions are (p_extended-p_original)*X_query, retaining gaining and
losing mass. Include context ambiguity, reconstruction error, within-model gate
and norm changes, raw margins, continuous human agreement and the constant-choice
majority baseline. The latter is not evidence of nonmonotonic computation.

Audit the rank and conditioning of the centered context-label head. A full-column-
rank centered head can be theoretically injective through softmax, even when
finite-precision probabilities or compact readouts make information difficult to
use. Never assume that a hidden-state advantage proves information was erased
by the label head. Hidden versus label readouts use the same query information,
sampler supervision and fixed rank8, with parameter counts reported, and never
mix coordinates across independently initialized models.

## D, E And Statistics

Freeze predicted directions from A's measured accessibility and B's nonhuman
response functions before evaluating selected representations downstream. First
fix a common context-posterior source while varying reconstructed memberships;
then separately train native CI400 on selected encoders, holding context matrices
and samplers fixed. At most two modified encoders may enter this crossing.
If prerequisite mechanisms are unsupported, document the unsupported connection;
do not invent a causal account or expand the scope to obtain one.

Generate a frozen prospective bank from semantic structure and model predictions,
excluding existing human stimuli. Require >=75% seed-direction consistency and
report balanced increases/decreases; do not manufacture balance if candidates
are unavailable. Include all required competing accounts, environmental statistics,
confounds, human measures and explicit falsification criteria. No new responses.

Reuse paired hierarchical bootstrap, direct interaction and Holm utilities.
Never align hidden units, count seeds as matrix draws, infer interaction from
different significance labels, or infer equivalence from nonsignificance. Preserve
the .05 behavioral noninferiority and original joint adoption gates.

The prior study's 32 missing C contrasts are a separate coverage ledger: 20
computational overlap/exact contrasts have no prediction rows and are deferred;
12 context behavioral comparisons lack shared-defined applicable predictions
and are unavailable. The previous fit-completion flag does not establish their
scientific coverage. Do not rerun unrelated fits to fill the ledger.
