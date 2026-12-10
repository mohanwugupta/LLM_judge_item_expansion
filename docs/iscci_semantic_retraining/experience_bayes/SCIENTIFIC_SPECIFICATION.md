# Frozen Specification: Experiments 1.2 and 2.3

Reference: Experiment 1.1 commit 76e2e6f6b92fb9291e8e224cf1e0cb8f5fa9a2b2.
Scope: offline mathematical experience distributions, exact inference, frozen
checkpoint diagnostics and the existing original human tasks. No neural training,
new randomized matrices, provider calls or new responses. All previous results
remain immutable. This specification precedes implementation and new measurements.

## Questions and Competing Predictions

1. Environmental account: corresponding exact and learned mechanisms should show
   similar V6/random, human-context, NOVA/V6 and expansion differences. Equal
   margins do not imply equal sampled co-occurrence.
2. Learning limitation: neural predictions may depart from the sampler-optimal
   targets; exact inference may better predict particular human tasks. This does
   not make the artificial training distribution a normative theory of humans.
3. Learned generalization: distributed inference can remain informative when no
   exact feature hypothesis exists. Exact coverage and shared-defined comparisons
   must precede this interpretation; unsupported support sizes are a different
   failure mode from zero compatible features.
4. Interaction: environmental differences can have different behavioral effects
   under exact and learned inference. Difference-of-differences are descriptive,
   not causal mediation or a uniquely identified variance decomposition.

## Inventories and Units

Characterize all seven Experiment 1.1 sources on verified common228 (eligible>=4
primary, nonempty sensitivity), plus every distinct actual context inventory in
the completed unified registry and historical human/released/reconstructed
baselines. Analyze all four existing seeds of every registered context condition.
Deduplicate numerical distributions by exact binary matrix and identity/order,
never assume that a projected posterior describes a full-domain checkpoint.
Raw common228 matrices retain original source identities; actual inventory probes
also retain all their training objects, features, minimum thresholds and aliases.
NOVA787 matched-vocabulary and locked-inventory controls remain distinct.

Units: one fixed feature environment, deterministic analytic mechanism, sampled
episodes/supports, original human item clusters, four neural seeds. Bayesian
predictions are not copied into four fictitious independent seeds. Neural seed
resampling is paired; deterministic counterparts use the same item draw only.
No high-dimensional regression across environments, human-outcome tuning or new
feature selection is allowed.

## Generative Protocols

Implemented: context c drawn with prior pi(c), requested r in {1,2} uniformly,
effective t=min(r,n_c). Sample ordered distinct positives. Support has 2 slots,
with zero-padding when t=1. Query contains all N-t real nonsupport objects and
t copies of the padding object; its length is N. Padding targets are zero.
Eligible n_c>0; empty contexts are excluded explicitly before normalization.

Let a_t(c)=sum_r P(r) 1[min(r,n_c)=t]. Ordered support likelihood is
a_t(c) product_i X_ic / (n_c)_t. Unordered likelihood multiplies by t!,
independent of c. Context posterior is normalized prior times this likelihood.
Singletons therefore have a_1=1, not 1/2. Three positive premises have zero
probability under this implemented sampler: report unsupported support size,
not a fabricated exact posterior. Duplicate real supports are also unsupported.

Manuscript: fixed two distinct positive supports, one additional positive and
one negative real query, uniform context prior conditioned on 3<=n_c<N. No
singleton training likelihood. This strictly named protocol is not silently
extended to singletons/three-shot arguments. Its membership posterior and
selection-conditioned balanced-query optimum are separate predictions.

Uniform-compatible diagnostic: equal weights on compatible nonempty contexts,
allowing arbitrary distinct positive support sizes. It is not sampler-correct.
Noisy sensitivity: epsilon=.01; each positive observation independently arises
from (1-epsilon) X_ic/n_c + epsilon/N, with replacement. Retain the implemented
effective-size factor, so unsupported sizes remain unsupported. This is a named
contamination sensitivity, not a fitted prior or a repaired exact posterior.

## Loss-Optimal Predictions

Current loss: .5 CE(context) + .5 BCE(support) + .5 BCE(query), each BCE reduced
by its own slots. Context Bayes optimum is the exact label posterior; retain
duplicate label identities. For implemented exhaustive real queries outside S,
selection probability and the 1/N loss coefficient are context-independent;
the binary optimum equals sum_c P(c|S) X_qc. Real support targets are 1, padding
targets 0, and the query branch never presents a real support object. The shared
feature head is consistent with these targets. For the manuscript query optimum,
positive and negative selection depend on 1/(n_c-2) and 1/(N-n_c), respectively;
conditioning on the selected query generally changes the membership optimum.
Exact identity-observing inference is an upper reference for training risk, not
necessarily attainable from frozen embeddings or mean-pooled inputs.

## Measurements and Prespecified Sampling

Compute exact priors, effective-size masses, real/padding support/query exposures,
one-object support probabilities and ordered pair episode probabilities. Also
report pair/triple positive draws conditional on enough positives, distinguishing
them from actual supports (which never have size 3). Use exact matrix products
for pairs; 512 uniform distinct object triples, seed20261209, for triple entries.
Never materialize an N^3 tensor. Compare within/cross verified category mass and
raw cosine versus co-occurrence geometry; unknown categories remain unknown.

For entropy, information gain and query uncertainty use 128 actual-sampler
episodes per unique inventory, fixed seed. Report Monte Carlo standard errors
and paired empirical bootstrap intervals, not exact expectations. Another 128
uniform distinct one/two-object supports from the common domain diagnose sparse
or incompatible cases (separate from on-distribution means). Save generating
labels, requested/effective sizes, IDs and support probability. Retain entropy
over labels and over exact duplicate-membership groups separately.

Validate before substantive analysis: exhaustive small-support enumeration,
independent/pairwise/parity populations, duplicate contexts, singleton capping,
nonuniform priors, order, padding, excluded support queries, no compatible
contexts and protocol eligibility. Compare with 30,000 actual repository sampler
episodes on the synthetic validation environment and 5,000 on representative
large real inventories. Use prespecified six-standard-error bounds plus 2/M for
rare events, report errors rather than claim exact Monte Carlo equality.

## Neural and Human Evaluation

Frozen checkpoint probes: compare task softmax with exact posterior via posterior
cross entropy/KL, rank, calibration, excess log loss; compare query sigmoid to
membership targets via Brier, cross entropy, ranking and calibration. Save full
context distributions compressed and item-level real-query traces. Stratify by
effective support size, generating prevalence, posterior ambiguity, category
composition, duplicate context groups and query prevalence. OOD uniform supports
are not pooled with episode-weighted estimates. Never align hidden coordinates.

Reuse existing original scorer/predict_task, LCA (100 runs,500 steps,100 burn-in),
stable simulation seed, original stimuli/items, CV scale mapping and clustered
bootstrap primitives. Membership probabilities become logits with fixed numerical
clip1e-7 for the original logit argument scorer; save saturation/undefined status.
This clipping is a numerical scoring convention, not a fit. Preserve probability
predictions separately; do not confuse a probability contrast with logit contrast.

Evaluate implemented membership Bayes, manuscript membership Bayes, manuscript
loss-optimal Bayes, uniform-compatible and noisy sensitivity, raw union-feature
cosine, fixed inverse-prevalence weighted cosine, support-centroid cosine and
the released Tversky contrast/SCM implementations where their metadata apply.
Static scores remain their native scores, not forced membership probabilities;
document compatible tasks and do not fabricate context-sensitive LCA drifts for
static mechanisms. The original taxonomy-dependent SCM is unavailable where its
required taxonomy is not verified. No PCA checkpoint is newly trained.

Bayesian human predictions use the common228 stimuli but each named checkpoint
condition's complete original context inventory. A separate projected-common
analysis is labeled as such. Reuse cached learned item predictions exactly.
Retain all originally represented human tasks, qualitative simulations separately,
coverage for every task/variant, continuous preference contrasts and existing
constant-response baselines. Use 2,000 paired clustered item/seed draws for the
four main comparisons, mechanism contrasts and difference-of-differences; CV
mappings use held-out item clusters and are not refit within bootstrap, matching
the historical procedure. Restrict each contrast to shared finite items BEFORE
refitting CV mappings; do not count undefined scores as negatives or ties.

## Interpretation and Novel Predictions

Compare the four focal environment differences under exact versus learned
inference. Examine residuals by the prespecified support/query strata, without
choosing priors by human performance. Construct at most 24 diagnostic trials from
existing verified object identities using prediction disagreement only, recording
the competing explanation, statistical match, human/LLM instructions and
falsification criterion. Do not collect responses or execute subsequent tests.

Deliver all requested derivations, sampler audit, validation gates, results,
theoretical evidence/alternatives, figures and source tables, item predictions,
scientific manifests and RED/GREEN evidence. Publish only after completion;
stop after 1.2/2.3.
