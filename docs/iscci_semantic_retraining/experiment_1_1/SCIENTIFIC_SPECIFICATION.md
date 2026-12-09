# Experiment 1.1: Statistical Structure as a Candidate Explanation

## Scope and Questions

Implement Phase0 and Experiment1.1 only, using commit
6563207757266c8b4553531c85399c5b2ba85fe9. No cognitive-model training, feature
collection, provider calls, new behavioral predictions or later experiments.
Statistical feature-reconstruction regressions below are measurement diagnostics,
not new cognitive models. Historical inputs, weights and results remain immutable.

Immediate question: what environmental properties could explain differences in
already observed behavior? Higher-level question: which information becomes useful
under particular learning and inference mechanisms? This is exploratory explanation
generation, not causal identification or a search for the best feature space.

The supplied theory note and literature review motivate the comparisons but their
unresolved citation tokens are not bibliographic evidence. Review original
manuscripts and primary sources; preserve supplied documents without rewriting them.

## Competing Explanations Frozen Before New Measurements

| Account | Measurements | Supporting / weakening pattern | Subsequent adjudication, NOT run here |
|---|---|---|---|
| Margins / prevalence suffice | Exact row/column counts, density, rarity | Equal V6/random margins with unequal behavior weakens sufficiency | Replicated independent margin-preserving draws |
| Category-conditioned pairwise organization | Residual within-category feature covariance; category purity; cross-category overlap; spectra | V6/random differ after margins are held fixed; similar global RDMs need not preserve local pairwise entries | Preserve category margins or selected pairwise statistics, validate errors before training |
| Irreducible three-way information | Three-variable maximum-entropy residual conditional on all pairwise marginals, finite-sample null calibration | Residual survives pairwise controls and is stronger in useful environments; weak/unstable residual weakens this account | Pairwise-matched parity/independent or validated realistic nulls |
| Coherent but lower-order redundancy | Duplicate memberships, correlation clusters, spectrum, additive feature predictability | Strong conjunctions but negligible connected information support coherence without irreducibility | Preserve pairwise coherence while changing conjunction residuals |
| Context size / exposure / ambiguity | Eligible inventory size; existing409600/F exposure; support compatibility counts; query disagreement | Original/unified differ on size and competition; content cannot be isolated | Fixed-size prevalence-matched context inventories under fixed total episodes |
| Semantic composition / cross-category bridges | Existing task-label groups; uncertainty; category entropy/bridge memberships | Differences remain plausible beyond prevalence but require coverage qualification | Composition or bridge manipulations with matched deletions/margins |
| Representation reorganization / downstream mechanism | Reused raw/hub/CI geometry, matched-vocabulary expansion, existing item/seed contrasts | Same restricted raw matrix but changed hub/CI behavior localizes a possible transformation pathway | Width-matched common-readout tests, then matched mechanisms in separate authorized experiments |

These accounts are not mutually exclusive. Statistical fit, an RDM correlation,
or a three-way residual does not identify a unique causal mechanism.

## Frozen Domains and Experimental Units

Seven sources: original human ISC semantic norms; original human ISC-CI context
norms; V5-NLI; V6-K10; matched randomized V6; NOVA277; NOVA787. Use existing
verified228-object identities for cross-stage comparisons and277objects for
ISC-specific comparisons. Original human context norms do NOT cover277objects:
mark that view unavailable rather than impute rows. Full350/293/787 analyses are
separate. Random277 has no independently new full-domain realization; deduplicate
aliases. Full NOVA projected onto277/228 may equal matched NOVA exactly after
removing empty columns: test this rather than treat it as a new environment.

Preserve all source feature IDs, descriptions, source hashes and original empty
columns in integrity/marginal audits. Pair/triple analyses use nonempty columns;
feature-density denominators explicitly distinguish original versus active columns.
Uniform-object statistical distributions are not temporal experience distributions.

Human context applicability retains human rater count>3. Verify385contexts on
the historical293rows, then recompute minimum-four eligibility on228objects;
previous expected count325 is a check, not an imposed result. Report all projected
nonempty features as a sensitivity. Other sources use binary source presence.
These new common-domain profiles do not change any previously trained inventory.
Separately tabulate the ACTUAL registered training inventories and their exposure.

NOVA787 detailed original-category metadata is only verified for277objects.
Primary category-conditioned full-NOVA measurements use that verified subset and
report coverage; do not treat missing metadata as a substantive category. Raw/full
spectral and marginal analyses still include all787objects. Automated coarse
auxiliary labels are not substituted for verified detailed taxonomy.

Experimental units: fixed source environments, one constrained randomized matrix,
object rows, sampled feature/object pairs/triples, and four existing network seeds.
Network seeds are not independent environments. Sampling intervals describe the
chosen finite-matrix estimand, not uncertainty across semantic worlds or null draws.

## Mathematical and Statistical Definitions

All logarithms for information are base2. Constant/empty rows and columns are
counted; undefined correlations/similarities are NA, never silently zero-filled.

- Density: sum(X)/(N F); also report active-column density, row counts, column
  prevalence, singleton1, rare2-3, shared>=4 and category coverage.
- Feature covariance: population moment E[AB]-E[A]E[B] across object rows;
  correlation is covariance divided by binary standard deviations. Conditional
  covariance is the object-count-weighted covariance within VERIFIED categories.
- Object overlap XX-transpose is exact; cosine/Jaccard and within/cross-category
  entries exclude diagonals and undefined empty-vector cases. Preserve pair tables.
- Feature pairs: prevalence strata1-3,4-15,16+; sample up to2000unique pairs from
  each unordered stratum combination, with population sizes and inverse-inclusion
  weights. Use identical feature-ID selections for V6/random when inventories match.
  Population-weighted estimates are distinct from deliberately balanced summaries.
- Triple counts are DESCRIPTIVE co-occurrence, not irreducible dependence. Sample
  64unique feature triples within each prevalence bin plus64mixed-bin triples;
  maximum256/environment/view. Save selected IDs and sampling populations.
- For each binary triple, fit the maximum-entropy distribution matching its three
  pairwise2x2 margins using iterative proportional fitting. Add0.5pseudocount to
  each of8cells, record convergence and maximum marginal error. Residual is
  D_KL(P_empirical_smoothed || P_pairwise_maxent). Also report I(A;B|C), which is
  NOT itself evidence of irreducible dependence. No global Ising fit is claimed.
- Calibrate a fixed prevalence-stratified subset of24triples with64multinomial
  parametric draws from each fitted pairwise null, refitting each draw with the
  same pseudocount. Record null mean,95%range, residual excess and exceedance;
  use these as finite-sample diagnostics, not thousands of confirmatory tests.
  Four-way-and-higher dependence can remain even when all triple residuals vanish.
- Object triple co-membership is intersection size/F over sampled distinct object
  triples. Use256uniform triples, save IDs. This is not an episode probability.
- Feature predictability:24prevalence-stratified targets with at least5positive
  and5negative rows;12other predictor columns chosen independently of target
  associations, with fixed RNG. Five object-disjoint stratified folds; fixed C=1
  logistic additive model versus the same main effects plus pair products.
  Save held-out probabilities and log-loss/Brier improvements. This tests sampled
  conditional predictability, not unseen-concept generalization, neural decoding
  or proof of a globally irreducible dependency. Penalization/parameter count are
  competing explanations; validate on synthetic controls first.
- Global structure: exact centered object Gram eigenvalues (not F-by-F allocation),
  singular-value spectrum, participation-ratio and entropy effective dimensions;
  exact duplicate membership groups; complete-link correlation clusters of at
  most256prevalence-stratified nonconstant features. Report sampled clustering
  scope and feature IDs; semantic equivalence is NOT established by covariance.
- Cross-category bridges: membership spans at least2verified detailed categories;
  entropy and minority-category membership fraction accompany that binary flag.
  Category dominance is not evidence that crossing features are unimportant.
- Preliminary context diagnostics: sample2048uniform generating contexts and
  requested support sizes1/2 from the eligible>=4inventory using fixed RNG;
  cap support to available positives and do not alter padding/model inputs.
  Count compatible contexts. For nonsupport queries report binary membership
  entropy under EQUALLY weighted compatible contexts, plus disagreement and
  category composition. This is a descriptive ambiguity diagnostic, NOT the
  sampler-correct Bayesian posterior, analytic experience distribution, or
  Experiment1.2/2.3. No actual human-trial inference is produced. Sensitivity:
 512samples using all nonempty contexts.

Uncertainty: use fixed-seed200resamples of sampled pair/triple/support summaries
where applicable; keep design weights/strata. They are Monte Carlo sampling
intervals conditional on a fixed matrix. Existing behavioral comparisons retain
the original2000crossed item/network-seed intervals. Do not fit a cross-environment
regression, select statistics by behavioral correlation, or infer equivalence
from nonsignificance. Any exploratory association is explicitly descriptive.

## Content Coding and Missing Information

Freeze six nonexclusive groups using the EXISTING collection taxonomy names:
physical={6..14,29};taxonomic={0,1,2,3};functional={21,24,27};behavioral={5};
situational={21..32};relational={15,18,19,20,21,22,23,25,26,27,28,30,31,32}.
Groups can overlap; percentages need not sum to100. Abstract/evaluative remainder
is reported separately. Preserve uncertainty/out-of-inventory/member-conflict flags.

Crucially, collection task IDs are NOT verified original numeric ISC task IDs.
Do not attach these semantic names to human Stage1 numeric groups. Report those
groups as unnamed original tasks unless an independently verified dictionary is
present. For original context descriptions, reuse only unambiguous EXACT cached
description labels; unmatched/conflicting descriptions remain unknown, not newly
classified. Human applicability with automated content labels is not fully
human-validated semantic typing. V5/V6 source-only zeros are operational absence,
not verified negative judgments; randomized positives are deliberately nonsemantic.

## Synthetic Validation and Interpretation Gates

RED tests precede code. Test exact independent binary triples (connected information0),
parity triples (same one-/two-way moments but connected information1bit), and a
strictly pairwise maximum-entropy distribution (raw conjunctions/CMI may be large
but connected residual0). Test finite-sample bias, category confounding,
duplicate/constant features, weighted pair sampling, identity/projection integrity,
empty vectors, and deterministic output. Test additive versus interaction feature
prediction on independent/parity controls. No realistic intervention matrices,
cognitive training, posterior framework or subsequent experiment is authorized.

Synthesis will evaluate four observations, preserving evidence for and against
each explanation, theoretical precedent, confounds and falsification. Recommend
at most three next interventions, specifying what must be matched and which
contrasting outcome would reject the proposed account. Do not execute them.
