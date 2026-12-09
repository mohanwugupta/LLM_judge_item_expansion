# PRD: Statistical and Computational Foundations of Semantic Cognition

## 1. Overarching theoretical objective

Develop a predictive account of how the statistical structure of semantic experience interacts with learning and inference mechanisms to produce different forms of cognition.

Prior work by Rogers and McClelland established that coherent covariation shapes learned semantic representations. ISC extended this framework by integrating semantic learning with cognitive control. ISC-CI further introduced a mechanism through which learned environmental statistics support context inference and dynamically reshape semantic relationships.

These models demonstrate that flexible semantic cognition can emerge through statistical learning. However, several questions remain unresolved:

- Which statistical properties of semantic experience are responsible for particular cognitive phenomena?
- Which computational mechanisms are necessary to learn and exploit these properties?
- Why do some semantic environments support particular cognitive behaviors but not others?
- Can we predict how cognition changes when the structure of experience or the computational mechanism changes?

Our automated feature-space construction pipeline allows us to treat semantic environments as experimental variables rather than fixed inputs to cognitive models.

The objective is not to optimize ISC or ISC-CI against behavioral benchmarks. It is to identify general principles relating environmental structure, learning, representation, inference, and behavior.

## 2. Research framework

Formally, consider cognitive behavior as the outcome of several interacting components:

- X: semantic knowledge, represented initially as an object × feature matrix.
- P: the distribution of experiences generated from that knowledge.
- L: the mechanism that learns semantic representations.
- C: the mechanism that infers and uses context.
- R: the mechanism that translates representations into behavioral predictions.

For behavioral task t:

B(t) = F(t; X, P, L, C, R)

Study 1 manipulates X and P while holding the computational mechanisms fixed.

Study 2 manipulates L, C, and, where appropriate, R while holding the semantic environment fixed.

The final analysis examines interactions between these factors.

### Scope

This PRD covers computational experiments only.

Permitted activities:

- Manipulating existing semantic feature matrices.
- Constructing synthetic semantic environments.
- Changing context inventory composition and sampling distributions.
- Training reference and alternative computational models.
- Analyzing existing human behavioral data.
- Generating novel predictions about human and LLM behavior.

Out of scope:

- New human participant data collection.
- New large-scale semantic feature elicitation or verification.
- V7 feature construction.
- Paid LLM behavioral experiments.
- Unconstrained architecture or hyperparameter optimization.
- DRM memory-model development.

Novel predictions may be prepared for subsequent empirical testing but must not be presented as validated findings.

---

# 3. Theoretical foundations and existing evidence

## 3.1 Core literature

Use the following works to ground the experimental hypotheses.

| Reference | Relevant theoretical contribution |
|---|---|
| Rogers & McClelland (2004), Chapters 3, 6, 7, and 8 | Coherent covariation, semantic learning, induction, and environmental structure |
| McRae et al. (1997) | Behavioral consequences of feature intercorrelations |
| Billman & Knutson (1996) | Human learning of coherent feature dependencies |
| Saxe, McClelland & Ganguli (2019) | Mathematical relationship between environmental structure and representation learning |
| Lambon Ralph et al. (2017) | Interaction between semantic representation and control |
| Giallanza et al., ISC | Emergence of semantic geometry and control from environmental statistics |
| Giallanza, Rogers & Cohen, ISC-CI | Learned context inference and flexible semantic cognition |
| Xu & Tenenbaum (2007) | Bayesian generalization and the size principle |
| Kemp & Tenenbaum (2009) | Structured knowledge and Bayesian inductive inference |
| Suresh et al. (2026), NOVA | Large-scale completion of semantic feature norms |

Particularly relevant sections of the supplied ISC-CI manuscript:

- pp. 15–19: central theoretical assumptions.
- pp. 20–26: training environment and computational implementation.
- pp. 42–44: statistical explanation of nonmonotonicity.
- pp. 46–57: context-dependent induction.
- pp. 79–81: temporal structure and learned context representations.
- pp. 82–85: representational averaging, relational bottlenecks, and relational inference.
- pp. 88–90: interpretability and sample efficiency.
- pp. 90–94: relationship to Bayesian inference.

Literature review and theory notes should be preserved alongside the experimental specification.

## 3.2 Findings motivating this study

Use the existing repository results as the empirical starting point.

| Observation | Unresolved explanation |
|---|---|
| V6 outperforms margin-matched randomized V6 despite comparable raw representational geometry. | Which statistical structure explains the behavioral advantage? |
| Raw features frequently predict similarity better than learned ISC representations. | Is useful information lost, reorganized, or made less accessible? |
| Expanded NOVA improves ISC triplet predictions but not ISC-CI predictions uniformly. | Why do improvements in semantic learning fail to translate into better context inference? |
| Original human context features outperform unified human semantic features on several measures. | Does the advantage reflect feature content, context inventory size, exposure, or sampling? |
| NOVA restores thematic argument preference but not item-level thematic prediction. | Does the model possess the relevant relational information, or does it merely express a general preference? |

Reference repository:

https://github.com/mohanwugupta/LLM_judge_item_expansion

Starting commit:

`6563207757266c8b4553531c85399c5b2ba85fe9`

Use the latest verified descendant if additional relevant results have been committed.

---

# STUDY 1: Statistical foundations of semantic cognition

## Higher-level question

**Which properties of the semantic environment are responsible for the emergence of particular cognitive behaviors?**

### Working hypotheses

H1. Preserving marginal feature statistics and broad semantic geometry is insufficient to preserve all cognitive behavior.

H2. Different cognitive phenomena depend on different forms of statistical structure.

H3. The statistics useful for learning semantic representations differ from those useful for learning contexts.

H4. Context-dependent cognition depends not only on which properties concepts possess, but on the distribution of experiences generated from those properties.

---

## Experiment 1.1 — Comprehensive characterization of existing semantic environments

### Immediate question

What statistical properties differentiate the feature environments that currently produce different behavioral predictions?

### Higher-level purpose

Identify candidate explanatory variables for a general theory relating environmental structure to cognitive behavior.

### Design

Characterize the following existing feature spaces:

1. Original ISC human semantic matrix.
2. Original ISC-CI human context matrix.
3. V5-NLI.
4. V6-K10.
5. Matched randomized V6.
6. NOVA.
7. Full expanded NOVA.

Use the verified common 228-object inventory for cross-stage comparisons. Use the matched 277-object inventory for ISC-specific comparisons.

Report full-domain analyses separately.

For comparisons with the original context inventory, preserve the original human-rater eligibility rules and explicitly document how many contexts survive projection to the common inventory.

Do not assume that the original 385-context inventory retains all 385 features after projection. The previous matched preparation identified 325 eligible contexts on the 228-object domain; verify the current artifact.

### Measurements

#### A. Marginal structure

- Object-level feature counts.
- Feature-level object counts.
- Density.
- Singleton and rare-feature prevalence.
- Feature prevalence distribution.
- Empty objects and features.

#### B. Pairwise structure

- Feature–feature covariance.
- Feature–feature correlations.
- Object–object feature overlap.
- Cosine similarity.
- Jaccard similarity.
- Category-conditioned covariance.
- Within-category and between-category relationships.

#### C. Higher-order structure

- Feature triple co-occurrence.
- Object triple co-membership across contexts.
- Conditional mutual information.
- Feature predictability beyond pairwise models.
- Multi-feature conjunctions.
- Coherent groups of covarying properties.

Use appropriate prevalence-stratified sampling and uncertainty estimates. Avoid interpreting a raw triple-conjunction count as evidence of irreducible higher-order structure.

#### D. Global organization

- Effective dimensionality.
- Singular-value spectrum.
- Redundancy.
- Feature clustering.
- Category structure.
- Cross-category bridge features.

#### E. Semantic content

Use existing semantic-task assignments to characterize:

- Physical properties.
- Taxonomic properties.
- Functional properties.
- Behavioral properties.
- Situational properties.
- Relational properties.

Freeze grouping rules before behavioral analyses. Preserve uncertainty in automated classifications.

#### F. Context structure

For each eligible context:

- Number of member objects.
- Category composition.
- Category entropy.
- Overlap with other contexts.
- Number of competing contexts compatible with support objects.
- Expected context-identification difficulty.
- Expected query-membership predictability.

### Analysis

Relate these measurements to existing behavioral and representation results.

Focus on three comparisons:

- Actual versus randomized V6.
- Original human context features versus unified human semantic features.
- NOVA versus V6 and Leuven.

Do not fit a high-dimensional explanatory regression across a handful of independent feature environments. The purpose of this phase is hypothesis generation.

### Deliverables

- Consolidated feature-space characterization report.
- Full measurement tables.
- Feature and object covariance visualizations.
- Explicit list of competing explanations.
- Ranked candidate statistical interventions.

### Acceptance criterion

The report must identify specific, measurable properties that plausibly explain existing behavioral differences and propose an intervention capable of testing each explanation.

No new cognitive-model training is required.

---

## Experiment 1.2 — Mathematical characterization of experienced context structure

### Immediate question

How do the semantic feature matrix and context-sampling policy jointly determine the statistics experienced by ISC-CI?

### Higher-level purpose

Connect semantic knowledge to actual learning experience mathematically, rather than treating feature applicability and experience as interchangeable.

### Design

Let X(i,c) indicate whether object i possesses feature c.

Let n(c) denote the number of objects possessing feature c, and π(c) denote the probability of sampling context c.

For an ordered pair of distinct positive objects sampled without replacement:

P(i,j) = Σc π(c) X(i,c)X(j,c) / [n(c)(n(c)−1)]

For an ordered triple of distinct positive objects:

P(i,j,k) = Σc π(c) X(i,c)X(j,c)X(k,c) / [n(c)(n(c)−1)(n(c)−2)]

These expressions characterize positive co-occurrence conditional on the appropriate sampling protocol. Context eligibility, support size, and normalization must be handled explicitly.

### Implementation requirements

Implement analytic calculations for:

1. Context prior probabilities.
2. Marginal object exposure.
3. One-object support probabilities.
4. Two-object support probabilities.
5. Positive object triple co-occurrence.
6. Conditional query-membership probabilities.
7. Negative query exposure.
8. Context posterior entropy.
9. Expected information gain.
10. Expected support and query distributions.

Distinguish:

- Feature covariance across objects.
- Object co-membership across features.
- Actual episode co-occurrence induced by sampling.
- Conditional predictions given an observed support set.

These are related but mathematically different quantities.

### Actual implementation audit

The supplied manuscript describes two positive support objects and one positive and one negative query.

The current repository uses:

- Uniform context sampling.
- Requested support sizes of one or two.
- Positive support sampling without replacement.
- Capping of requested support size when insufficient positives exist.
- Original zero-padding behavior.
- Query sets containing all remaining positive objects and negative objects.
- Context-label, support-membership, and query-membership losses.

Inspect the exact sampler and loss reduction before deriving analytic distributions.

Relevant code:

- `iscci_validation/dataio.py`
- `iscci_validation/modeling.py`
- `semantic_retraining/rare_feature_sensitivity.py`
- `semantic_retraining/capacity_exposure.py`

The manuscript-defined environment and implemented environment must be treated as separately named protocols.

### Validation

Use exhaustive enumeration on small synthetic environments.

For larger matrices, compare analytic predictions against Monte Carlo sampling from the actual repository sampler.

Include tests for:

- Singleton contexts.
- Requested two-shot contexts capped to one.
- Duplicate context memberships.
- Uniform and nonuniform context priors.
- Support and query padding.
- Ordered versus unordered support sets.
- Objects appearing in the support set.

### Scientific analysis

Determine whether V6 and randomized V6 induce different experienced co-occurrence structures despite similar raw object geometry.

Determine how much of the original-versus-unified context difference is visible in the induced experience distributions.

### Acceptance criterion

Analytic probabilities must reproduce exact enumeration and agree with sampled frequencies within prespecified Monte Carlo uncertainty.

Save reusable functions for the subsequent statistical interventions and Bayesian baselines.

---

## Experiment 1.3 — Hierarchical statistical interventions

### Immediate question

Which statistical relationships must be preserved to recover the behavioral predictions of real semantic environments?

### Higher-level purpose

Identify the statistical information necessary for different cognitive phenomena, extending established work on coherent covariation.

### Primary environments

Begin with V6 and NOVA on the matched object inventory.

Use the human semantic and context matrices as additional replication environments where the relevant constraints are feasible.

### Intervention hierarchy

| Condition | Statistical structure preserved |
|---|---|
| Real | Original semantic feature assignments |
| N0 | Total density |
| N1 | Exact object and feature margins |
| N2 | Margins and category-conditioned feature prevalence |
| N3-F | N2 plus selected feature–feature pairwise statistics |
| N3-O | N2 plus selected object–object co-occurrence statistics |
| N4 | Lower-order constraints plus selected higher-order dependencies |

N3-F targets the information available for ISC semantic learning.

N3-O targets the information available for ISC-CI context learning.

These are separate intervention branches. Do not assume that preserving feature covariance automatically preserves experienced object co-occurrence.

### Null construction

Implement constrained binary-matrix randomization using appropriate methods:

- Degree-preserving swaps.
- Category-constrained swaps.
- Constrained optimization or simulated annealing.
- Pairwise maximum-entropy or other suitable statistical models where feasible.

Preserve original object identities and feature IDs.

Do not relabel features to make randomized memberships linguistically plausible. These matrices are deliberately synthetic statistical controls, not proposed semantic truth.

Retain original semantic-task labels initially. Report how interventions change task-conditioned output structure.

### Critical methodological requirement

Matching all pairwise statistics while substantially disrupting higher-order structure may be infeasible for some real matrices.

Do not claim that a null preserves pairwise structure unless it passes quantitative verification.

For each generated matrix, report:

- Exact margin agreement.
- Category constraint agreement.
- Pairwise covariance reconstruction error.
- Pairwise object co-occurrence reconstruction error.
- Higher-order reconstruction error.
- Number of changed assignments.
- Overlap with the original matrix.
- Mixing diagnostics.
- Effective dimensionality changes.
- Changes in context eligibility.

A matrix that is essentially identical to the original is not a useful randomized control.

Freeze tolerances using statistical feasibility, not behavioral outcomes.

If simultaneous constraints are infeasible, report the tradeoff explicitly and restrict the scientific claim to the statistics successfully matched.

### Synthetic positive controls

Before attempting realistic high-order nulls, construct synthetic environments with exactly controlled dependencies.

For example, construct environments where three binary properties have:

- Equal individual prevalence.
- Equal pairwise joint distributions.
- Different three-way dependence.

Use independent versus parity-based environments as an initial test.

Match object counts, exposure, and property counts where possible using balanced complementary property encodings.

Additionally construct:

- Coherent pairwise covariance without irreducible higher-order dependence.
- Irreducible higher-order dependence.
- Category-conditioned dependencies.
- Independent control environments.

Counterbalance auxiliary task targets so they do not introduce unintended statistical differences.

These environments establish whether the proposed statistical measurements and computational mechanisms can detect known dependencies.

They are not direct models of natural semantic environments.

### Training design

For realistic matrices, perform the following interventions separately.

#### A. Manipulate ISC learning

Train ISC40 on the manipulated semantic matrix.

Keep the ISC-CI context matrix fixed to its corresponding real reference.

This tests how environmental feature structure affects the representations learned by ISC.

#### B. Manipulate ISC-CI learning

Reuse the original frozen ISC encoder.

Train ISC-CI400 on the manipulated context matrix.

This tests how the structure of context experience affects inference.

#### C. Manipulate both stages

Train ISC and ISC-CI on the same manipulated environment.

This tests their combined contribution.

### Computational staging

1. Generate at least five independent candidate null matrices per intervention family.
2. Validate the statistical constraints offline.
3. Freeze a primary training draw before behavioral evaluation.
4. Run one paired network seed per validated intervention for screening.
5. Replicate prespecified primary contrasts across four paired network seeds and at least three independent matrix draws.
6. Keep exploratory results separate from replicated results.

Selection for replication should follow theoretical relevance and manipulation validity, not favorable human benchmark performance.

### Competing predictions

| Outcome | Interpretation |
|---|---|
| Margin preservation restores behavior | Marginal statistics may be sufficient for the evaluated phenomenon. |
| Category-conditioned preservation restores behavior | Broad category organization contributes beyond marginal statistics. |
| Pairwise preservation restores behavior | The measured pairwise structure may explain the original-versus-random gap. |
| Pairwise preservation fails but higher-order preservation restores behavior | Higher-order information is a candidate requirement. |
| Higher-order effects differ across cognitive tasks | Different cognitive phenomena depend on different statistical information. |
| Effects occur only when ISC training changes | Semantic representation learning is the relevant pathway. |
| Effects occur only when ISC-CI training changes | Context learning is the relevant pathway. |

Failure of a selected pairwise-preserving null does not establish that all pairwise explanations are insufficient. The strength of the conclusion depends on the achieved constraints.

### Acceptance criterion

Produce at least one validated intervention that selectively changes a theoretically relevant statistical property while preserving specified competing properties.

If no realistic higher-order intervention passes feasibility checks, complete the synthetic study and report the limitation rather than proceed with an invalid manipulation.

---

## Experiment 1.4 — Cross-category semantic structure

### Immediate question

Does semantic information connecting different taxonomic categories disproportionately support flexible contextual inference?

### Higher-level purpose

Determine whether particular forms of environmental organization support particular cognitive phenomena.

### Design

Use NOVA and V6 as the primary feature environments.

Construct:

1. Intact semantic matrix.
2. Cross-category membership reduction.
3. Matched random membership reduction.
4. Within-category membership reduction.
5. Category-concentrated feature assignments.

Match the amount of manipulated information and preserve object and feature margins as closely as the intervention permits.

Do not simultaneously require exact category-conditioned margins when the intervention specifically changes those margins.

Quantify residual changes in:

- Overall density.
- Feature prevalence.
- Object feature counts.
- Pairwise covariance.
- Effective dimensionality.
- Context ambiguity.
- Semantic-task composition.

### Training

Initially hold the ISC encoder fixed and manipulate ISC-CI context features only.

For replicated effects, introduce corresponding ISC-only and combined manipulations.

### Primary behavioral targets

- Context-dependent induction.
- Cross-category generalization.
- Context-dependent nonmonotonicity.
- Multi-alternative similarity effects.
- Conventional within-category similarity.

Evaluate thematic reasoning as a secondary target using continuous item-level predictions rather than relying solely on the dominant argument preference.

### Competing predictions

If cross-category removal selectively impairs flexible inference relative to matched random removal, cross-category memberships carry useful context information.

If both removals have similar consequences, generic information loss is a more plausible explanation.

If the manipulation changes conventional similarity and contextual inference equally, the hypothesized behavioral specificity is not supported.

### Acceptance criterion

Report replicated task-specific contrasts and their relationship to the measured change in cross-category structure.

---

## Experiment 1.5 — What makes a semantic feature a useful context?

### Immediate question

Why does the original human ISC-CI context inventory outperform larger unified semantic inventories on several behavioral measures?

### Higher-level purpose

Identify principles determining which aspects of semantic experience support useful context representations.

### Design

Use the verified common context-learning domain.

Hold constant:

- Frozen human ISC encoder.
- Object inventory.
- Number of eligible context features.
- Total training episodes.
- Context architecture.
- Training duration.
- Evaluation procedure.

Use the number of eligible original human contexts on this domain as the target inventory size K.

Construct the following inventories:

| Condition | Selection procedure |
|---|---|
| Original | Original human context features |
| Random unified | Uniform selection from human ISC semantic features |
| Prevalence matched | Unified features matched to original context prevalence |
| Composition matched | Match semantic-task composition where valid labels exist |
| High context information | Select contexts that improve support-based inference |
| Low context information | Lower information selection with matched prevalence |
| High cross-category coverage | Enrich features connecting taxonomic categories |
| Low redundancy | Select features providing relatively nonredundant contextual information |

Feature selection must not use human behavioral outcomes.

Generate independent inventory draws where appropriate.

### Operationalizing context informativeness

For a support set S and possible context C:

Information gain = prior entropy − posterior entropy.

I(S) = H(C) − H(C | S)

Estimate expected information gain over support observations sampled from the corresponding environment.

Also calculate:

- Expected context-posterior uncertainty.
- Number of plausible contexts.
- Effective number of context hypotheses.
- Expected query-membership uncertainty.
- Reduction in query-membership entropy after observing support objects.
- Context coverage across objects.
- Context redundancy.

Important: context entropy reduction is not necessarily equivalent to useful inference.

A feature inventory might make context identification easy while providing little information about novel query objects.

Therefore, separately define:

1. Context-identification informativeness.
2. Query-prediction informativeness.

Use both measures to construct theoretically motivated inventory selections.

### Selection constraints

Match high- and low-information inventories on:

- Number of contexts.
- Feature prevalence distribution.
- Object coverage.
- Semantic composition where feasible.

Report matching error.

Because context informativeness is a property of the full inventory and sampling distribution, recompute it after feature selection.

Do not rank individual features once and assume that their informativeness is invariant to the other selected features.

### Replication environments

After the human-encoder comparison, apply the same inventory-selection rules to:

- V6.
- NOVA.

Test whether a useful selection principle generalizes across semantic environments.

### Competing predictions

| Outcome | Interpretation |
|---|---|
| Random size-matched inventories recover performance | Inventory size and exposure may explain much of the original advantage. |
| Prevalence matching provides additional recovery | Context generality and support distributions matter. |
| Information-selected inventories outperform matched controls | Context informativeness is a candidate explanatory principle. |
| Cross-category selection selectively improves flexible induction | Context bridges contribute to behavioral flexibility. |
| Original contexts retain an advantage over all matched alternatives | Additional semantic content or unmeasured statistical properties remain important. |

### Acceptance criterion

Determine whether the original context advantage can be substantially recovered by a feature-selection rule that is defined independently of behavioral outcomes.

---

## Experiment 1.6 — Context sampling as a manipulation of experience

### Immediate question

Can the same semantic knowledge produce different cognitive behavior solely because contexts are experienced at different frequencies?

### Higher-level purpose

Separate what a cognitive system knows from how it experiences and learns to use that knowledge.

### Design

Hold the feature matrix, encoder, and context inventory fixed.

Manipulate the probability of sampling each context.

| Condition | Context sampling distribution |
|---|---|
| Uniform | Current reference procedure |
| Prevalence weighted | More common properties receive greater exposure |
| Specificity weighted | Narrower properties receive greater exposure |
| Information weighted | More informative contexts receive greater exposure |
| Taxonomic enriched | Increased relative exposure to taxonomic contexts |
| Cross-category enriched | Increased relative exposure to cross-category contexts |

Define exact weighting functions before training.

Avoid zero-probability contexts in primary conditions. Report effective context count, sampling entropy, and expected episode counts.

Include a shuffled-weight control that preserves the distribution of sampling weights while breaking their alignment with semantic properties.

### Constraints

All models retain:

- 400 ISC-CI epochs.
- 1,024 episodes per epoch.
- Identical total training episodes.
- Identical context inventory.
- Identical architecture.

Changing relative sampling frequency intentionally changes both the context prior and the allocation of training exposure.

Use the exact Bayesian model from Study 2 to separate the normative effect of changing the prior from the neural network's ability to learn under that exposure distribution.

### Context inventory size limitation

Experiment 1.5 controls exposure by matching inventory size.

It does not fully establish the effect of equal per-context exposure across unequal-sized inventories. That comparison would require changing the total episode budget or abandoning uniform sampling.

Do not introduce a training-duration extension in this PRD.

### Acceptance criterion

Determine whether prespecified sampling manipulations produce systematic changes in cognitive behavior despite identical underlying semantic knowledge.

---

# STUDY 2: Computational foundations of semantic cognition

## Higher-level question

**Which mechanisms are necessary to learn and use environmental structure in ways that produce human-like cognition?**

### Working hypotheses

H5. ISC may reorganize semantic information in ways that benefit some computations but impair others.

H6. Some apparent benefits of semantic learning may be explained by statistical compression alone.

H7. ISC-CI may approximate probabilistic inference over feature-defined contexts.

H8. The averaging operation and learned context-dependent transformation may limit the kinds of relationships the model can exploit.

---

## Experiment 2.1 — Information preservation through semantic learning

### Immediate question

What information becomes more or less accessible after ISC learns semantic representations?

### Higher-level purpose

Determine whether behavioral failures arise from inadequate semantic knowledge or from the mechanism that organizes that knowledge.

### Representation conditions

For each feature environment, compare:

1. Raw semantic features.
2. PCA64.
3. Random projection64.
4. ISC64 at epoch 40.
5. Existing intermediate ISC checkpoints.
6. SVD-derived representations of the semantic training targets.

The SVD condition should reflect the actual task-conditioned learning environment, not only an unweighted object × feature matrix.

This connects the analysis to Saxe et al.'s account of environmental singular structure and learning dynamics.

### Primary environments

- Human Leuven.
- V5.
- V6.
- Randomized V6.
- NOVA.

Include full NOVA as an expansion sensitivity analysis.

### Analysis A: Direct geometry

Compare:

- Human semantic similarity.
- Human triplet judgments.
- Within-category geometry.
- Cross-category geometry.
- Effective dimensionality.
- Singular subspaces.
- Preservation of task-relevant dimensions.

Use the existing evaluation infrastructure.

### Analysis B: Common-readout probes

Train identical regularized probes on each representation to predict:

- Physical properties.
- Taxonomic membership.
- Functional properties.
- Situational and relational properties.
- Cross-category feature membership.
- Human similarity judgments.
- Context membership.

Use object-disjoint evaluation splits.

For pairwise behavioral prediction, prevent the same objects from appearing in both training and test pairs in the strict generalization analysis.

Use nested validation for regularization.

Raw high-dimensional features require separate reporting because their readout parameter count differs from the width-matched conditions.

### Analysis C: Information not used during representation learning

Where feasible, train a small set of ISC and compression controls with prespecified feature columns or feature groups excluded from representation training.

Assess whether the excluded information can be predicted from retained information.

This is stronger than probing properties that the representation was already explicitly trained to reproduce.

Be explicit about whether a probe measures:

- Accessibility of previously trained information.
- Generalization to untrained semantic properties.
- Transfer of a readout to held-out objects.

A one-hot ISC model trained on all objects does not demonstrate generalization to unseen concepts merely because a downstream probe holds out some of those objects.

### Competing predictions

| Outcome | Interpretation |
|---|---|
| ISC outperforms PCA and random projections | Task-based learning organizes useful information beyond simple compression. |
| PCA matches ISC | Much of the relevant structure may be explained by low-dimensional environmental statistics. |
| Raw geometry is better but ISC probes recover the information | Learning changes accessibility rather than necessarily eliminating information. |
| ISC probes consistently recover less information | Representation learning may be a bottleneck for the evaluated property. |
| Different properties show different trajectories | Semantic learning changes the usefulness of different information types. |

### Acceptance criterion

Identify which behavioral and semantic information is preserved, amplified, or made less accessible by ISC learning under common readout conditions.

Do not infer absence of information solely from failure of a linear probe.

---

## Experiment 2.2 — Bypass ISC learning

### Immediate question

Does ISC's learned representation provide a necessary advantage for subsequent context inference?

### Higher-level purpose

Determine whether the structure of the semantic representation or the inference mechanism explains downstream cognitive behavior.

### Design

Train identical ISC-CI models using alternative frozen object representations.

| Input representation | Dimension |
|---|---:|
| ISC hub | 64 |
| PCA | 64 |
| Random projection | 64 |
| SVD-based semantic representation | 64 |
| Random object embedding | 64 |
| Raw semantic features | Original feature count |

The random object embedding is a control for learning context memberships from object identities without meaningful pretrained semantic geometry.

Use identical context-feature matrices and object inventories.

Normalize representations using a prespecified method. Include sensitivity analyses for activation scale, centering, and normalization.

Preserve the current zero-padding convention for the reference comparison.

### Primary conditions

Human, V6, and NOVA semantic environments.

### Training

Use the same:

- 128-dimensional context layer.
- 128-dimensional context-dependent layer.
- ISC-CI400 training schedule.
- Context sampling.
- Learning objectives.
- Behavioral scorers.

Raw-feature conditions change input dimensionality and model parameter count. Treat them as supplementary upper-information comparisons, not width-matched controls.

### Additional crossing

For selected environments, hold the context matrix constant while changing the source of object embeddings.

This separates semantic representation quality from context-feature quality.

### Acceptance criterion

Determine whether semantic task learning improves downstream context inference beyond equally compact statistical representations.

Report interactions between input representation and semantic environment.

---

## Experiment 2.3 — Exact Bayesian inference over the ISC-CI environment

### Immediate question

Does ISC-CI learn an approximation to the probabilistically optimal inference rule implied by its training environment?

### Higher-level purpose

Establish which aspects of flexible semantic cognition require learned context representations and which can arise directly from environmental statistics.

### Mathematical model

Let c denote a feature-defined context and π(c) its prior probability.

For an observed support set S:

Posterior(c | S) ∝ π(c) × Likelihood(S | c)

For distinct positive support objects sampled without replacement:

Likelihood(S | c) = product of context memberships divided by the falling factorial of context size.

The exact implementation must additionally account for the probability of observing a particular effective support size under the actual sampler.

For example, singleton contexts always generate effective one-object support sets, whereas eligible multi-object contexts generate both one- and two-object support sets.

Define the predicted membership probability for a query object q as:

P(q belongs | S) = Σc P(c | S) X(q,c)

### Two Bayesian protocols

Implement separately:

1. The theoretical membership posterior under the semantic context model.
2. The Bayes-optimal target prediction under the actual training sampler and loss structure.

Derive the second explicitly rather than assuming the two are identical.

For real query objects outside the support set, verify whether the actual exhaustive-query sampling protocol makes the two predictions equivalent.

Account separately for padding and support-membership targets.

### Required comparison models

| Mechanism | Description |
|---|---|
| Raw overlap | Cosine similarity of raw semantic features |
| Weighted overlap | Fixed prevalence-based feature weighting |
| Prototype inference | Similarity to the support-set centroid |
| Feature contrast | Tversky-style shared and unique feature weighting |
| Similarity coverage | Original SCM comparison where taxonomic inputs are available |
| Exact Bayesian inference | Explicit posterior over eligible feature-defined contexts |
| ISC-CI | Learned context inference |
| PCA + ISC-CI | Learned inference without ISC semantic training |

Reuse existing original-paper comparison models where available.

Do not claim that a simple similarity-model comparison is novel; the original ISC-CI manuscript already includes these comparisons.

Our contribution is the matched-environment probabilistic comparison and its interaction with controlled environmental interventions.

### Cases without a compatible context

Some support sets may have no single feature shared by every member.

For these cases:

- Report zero posterior normalizer explicitly.
- Do not silently return a uniform posterior.
- Evaluate coverage separately.
- Implement a separately named noisy-likelihood Bayesian sensitivity with parameters fixed independently of human outcomes.

This tests whether distributed context representations generalize beyond the explicit feature-defined hypothesis space.

### Analysis A: Agreement with the normative model

Compare ISC-CI's:

- Context-label probabilities.
- Query-membership predictions.
- Calibration.
- Ranking of candidate contexts.
- KL divergence or cross-entropy to the analytic posterior.
- Prediction error relative to Bayes-optimal membership.

Evaluate across:

- Support size.
- Feature prevalence.
- Context ambiguity.
- Cross-category support sets.
- Rare contexts.
- Sampling distributions from Experiment 1.6.

### Analysis B: Human behavioral prediction

Compare all compatible inference mechanisms against identical human behavioral items.

For ordinary induction, use the same support and query objects.

For bidirectional similarity, apply the same directional scoring and averaging convention.

For multi-alternative judgments, use a common decision mechanism where compatible, including the original leaky competing accumulator procedure.

Report incompatible mechanisms or required task-specific extensions rather than silently changing the evaluation.

### Competing predictions

| Outcome | Interpretation |
|---|---|
| ISC-CI closely approximates Bayesian predictions | Learned context inference may implement a form of amortized probabilistic inference. |
| Bayesian inference predicts humans better | Neural learning or representational constraints may limit ISC-CI. |
| ISC-CI predicts humans better on compatible contexts | Learned distributed structure may provide useful inductive biases beyond the exact feature posterior. |
| ISC-CI succeeds primarily where no exact context exists | Continuous representations may support generalization beyond explicit feature-defined hypotheses. |
| Both models change similarly under sampling interventions | Behavioral changes may follow directly from changes in environmental priors. |
| Models respond differently to sampling | Learning dynamics or architectural constraints contribute beyond normative inference. |

### Acceptance criterion

Produce a mathematically validated Bayesian baseline and identify the conditions under which ISC-CI approximates or diverges from it.

No paid calls or neural training are required for the analytic comparison itself.

---

## Experiment 2.4 — Limits of mean-based context representations

### Immediate question

What information about support objects becomes unavailable when ISC-CI represents a context using their mean embedding?

### Higher-level purpose

Identify the computational information necessary for flexible semantic inference.

### Reference mechanism

ISC-CI computes a mean over the frozen representations of support objects, including the current padding convention.

This operation can obscure:

- Individual object identities.
- Variance among support objects.
- Feature-specific disagreement.
- Complementary relationships.
- Some higher-order relationships.
- Support cardinality when not independently represented.

However, mean pooling is not universally incapable of encoding conjunctions. For binary raw features and known support size, the mean contains information about whether all support objects possess a property.

Likewise, a learned embedding may make support-set means sufficiently discriminable on a finite inventory.

The limitation must be tested rather than assumed.

### Analysis A: Existing checkpoints

Enumerate or sample support sets and characterize:

- Distance between their mean representations.
- Differences in exact context posteriors.
- Differences in query-membership predictions.
- Differences in human behavioral predictions where available.
- Differences in support dispersion and composition.

Find support sets that are close in mean representation but imply different contexts.

Do not treat approximate mean collisions as exact architectural impossibilities.

### Analysis B: Controlled synthetic environments

Construct support-set pairs with exactly matched means but different theoretically relevant relationships.

Use these to demonstrate which information is mathematically inaccessible to a mean-only mechanism.

Then test whether analogous limitations arise in learned semantic representations.

### Analysis C: Targeted alternative mechanisms

Compare:

1. Original mean pooling.
2. Mean plus explicit support size.
3. Mean plus featurewise dispersion.
4. Shared-feature or conjunction-sensitive pooling.
5. Permutation-invariant learned set pooling.

For each alternative, identify the additional information retained.

Match output width and approximate trainable parameter count where feasible. Include parameter-count controls when necessary.

Do not conduct a broad attention or transformer architecture sweep.

### Padding diagnostic

The current implementation represents one-item supports using a zero-padded second slot.

Consequently, one- versus two-item comparisons involve both changes in semantic content and changes in the magnitude of the pooled representation.

Reuse existing mean-neutral-padding analyses where applicable.

Include:

- Native padding.
- Masked mean over real support objects.
- Explicit support-size input.

Separate inference-time interventions on existing models from newly trained mechanisms. Inference-time changes may create inputs outside the training distribution.

### Primary behavioral targets

- Within-category nonmonotonicity.
- Context-dependent nonmonotonicity.
- Context-dependent categorization.
- Multi-premise induction.
- Multi-alternative context effects.

### Acceptance criterion

Identify at least one class of inference for which the information available to mean pooling differs materially from that available to a theoretically motivated alternative.

Evaluate whether that difference produces better predictions on existing human data or generates a diagnostic novel prediction.

---

## Experiment 2.5 — Localize failures within learned context inference

### Immediate question

When ISC-CI fails, is the problem identifying the context, applying that context to a query, or converting the result into a behavioral prediction?

### Higher-level purpose

Determine which components of the computational mechanism account for successful and unsuccessful semantic inference.

### Intervention A: Exact context posterior

Replace learned context-label probabilities with the exact Bayesian posterior and compute query membership directly from the feature matrix.

This tests the contribution of context identification without requiring neural context-dependent transformation.

### Intervention B: Oracle context representation

For episodes with an objectively defined generating context, supply information about that context directly to an appropriate context-conditioned mechanism.

Use context representations derived from training episodes or an explicitly trained context-conditioned module.

Do not assume that a one-hot context label can be substituted directly for ISC-CI's 128-dimensional learned context representation.

For human behavioral trials, use oracle interventions only where the relevant context is independently defined.

### Intervention C: Learned versus analytic context application

Compare:

- Learned context posterior plus analytic membership.
- Exact posterior plus analytic membership.
- Native learned context representation plus learned membership.
- Explicit context-conditioned query model.

These comparisons help distinguish posterior estimation from the application of semantic knowledge.

### Intervention D: Behavioral readout

For tasks requiring additional decision computations, particularly multi-alternative similarity, compare inference mechanisms using the same behavioral decision rule.

Inspect whether differences originate in:

- Semantic prediction.
- Context-dependent representations.
- Evidence accumulation.
- Final decision scoring.

### Acceptance criterion

Produce a mechanistic failure analysis indicating whether each tested intervention improves the relevant intermediate computation and whether that improvement carries through to behavior.

An improvement following an oracle intervention does not establish that the original representation lacks all relevant information.

---

# INTEGRATED EXPERIMENT: Environment × Mechanism

## Experiment 2.6 — Cross statistical interventions with computational mechanisms

### Immediate question

Do different mechanisms depend on different properties of the semantic environment?

### Higher-level purpose

Develop general principles relating environmental structure and computational mechanisms to cognitive behavior.

### Design

Cross the most informative validated interventions from Study 1 with the computational mechanisms from Study 2.

The intended design includes:

| Mechanism | Real | Margins | Category structure | Pairwise preserved | Higher-order preserved |
|---|---|---|---|---|---|
| Direct feature overlap | ✓ | ✓ | ✓ | ✓ | ✓ |
| Weighted feature inference | ✓ | ✓ | ✓ | ✓ | ✓ |
| Exact Bayesian inference | ✓ | ✓ | ✓ | ✓ | ✓ |
| PCA64 + ISC-CI | ✓ | ✓ | ✓ | ✓ | ✓ |
| ISC64 + ISC-CI | ✓ | ✓ | ✓ | ✓ | ✓ |
| Targeted context-pooling alternative | ✓ | ✓ | ✓ | ✓ | ✓ |

This table defines the scientific design space, not authorization to launch every possible training combination.

Run analytic comparisons broadly because they are inexpensive.

Prioritize neural-model comparisons involving statistically valid manipulations and prespecified hypotheses.

### Main analyses

Estimate:

1. Environmental intervention effects within each mechanism.
2. Mechanism effects within each environment.
3. Environment × mechanism interactions.
4. Task-specific intervention effects.
5. Environment × mechanism × task interactions.

The interaction analyses are the central scientific result.

### Example theoretical predictions

- If a mechanism depends primarily on pairwise semantic structure, preserving that structure should recover its predictions even when selected higher-order dependencies are disrupted.
- If context-dependent inference depends on higher-order object co-occurrence, altering that structure should affect multi-premise inference more than conventional pairwise similarity.
- If nonlinear semantic learning exploits feature dependencies unavailable to linear compression, ISC should benefit more than PCA from the corresponding environmental structure.
- If learned context inference approximates Bayesian inference, both mechanisms should respond systematically to changes in context priors.
- If a pooling mechanism cannot access a necessary support-set property, providing that information should improve predictions specifically for trials requiring it.

These predictions are hypotheses, not assumptions built into the analysis.

### Strong theoretical outcomes

| Pattern | Implication |
|---|---|
| A statistical intervention affects all mechanisms similarly | The manipulated information may be a general computational requirement. |
| An intervention affects learned mechanisms but not analytic ones | Learning transforms or exploits the information in a mechanism-specific way. |
| An intervention affects inference but not semantic representation | The information primarily contributes to context-dependent computation. |
| Different mechanisms produce different behavioral effects from the same environment | The computational assumptions matter independently of semantic knowledge. |
| Effects generalize across feature environments | Candidate general principle rather than a dataset-specific result. |

### Acceptance criterion

Produce replicated, interpretable interaction effects that support or constrain specific theoretical accounts.

Do not summarize the entire factorial experiment using a single aggregate model-performance ranking.

---

# 4. Common behavioral evaluation framework

Evaluate compatible models on all existing original ISC and ISC-CI human experiments.

| Phenomenon | Dataset or measure |
|---|---|
| Semantic similarity | Nine human similarity datasets |
| Property induction | Five argument-strength datasets |
| Similarity asymmetry | Original directional judgments |
| Context effects | Original multi-alternative similarity judgments |
| Thematic reasoning | Original thematic arguments |
| Nonmonotonicity | Original context-dependent nonmonotonicity |
| Semantic representation | Original ISC similarity triplets |
| Semantic control | Original ISC control-learning experiments where applicable |

Keep original qualitative simulations separate from observed human behavioral data.

### Measurement policy

For every dataset, report:

- Original paper statistic.
- Continuous behavioral prediction.
- Pearson and Spearman correlations where appropriate.
- Directional agreement.
- Calibrated prediction errors.
- Human reliability where available.
- Constant-response or trivial baselines.
- Evaluation coverage.
- Paired uncertainty intervals.

### Thematic reasoning limitation

The current thematic dataset has a substantial imbalance in which argument humans prefer.

Do not use directional agreement alone as evidence of thematic understanding.

Analyze:

- Overall argument preference.
- Item-level continuous predictions.
- Prediction margins.
- Human judgment strength.
- Performance relative to constant-response baselines.

Any novel thematic prediction set must distinguish sensitivity to relational information from a general argument-preference bias.

### Common evaluation domain

Use identical behavioral items within every primary paired comparison.

Use maximum valid coverage as a separately reported secondary analysis.

No silent concept substitution or fabricated behavioral data.

---

# 5. Generate novel predictions without collecting new behavioral data

## Experiment 3.1 — Model disagreement and theoretical prediction library

This is a computational deliverable emerging from Studies 1 and 2, not a new human experiment.

### Immediate question

Under what conditions do the competing theoretical accounts make different behavioral predictions?

### Higher-level purpose

Translate the computational findings into falsifiable predictions about cognition that can later be tested empirically.

### Prediction families

Generate candidate trials involving:

1. Matched pairwise semantic overlap but different higher-order structure.
2. Matched context prevalence but different query informativeness.
3. Identical semantic knowledge with different context-exposure distributions.
4. Rare shared features competing with broad semantic similarity.
5. Cross-category contextual relationships competing with taxonomy.
6. Support sets with similar means but different internal relationships.
7. Cases in which the Bayesian and learned inference models disagree.
8. Cases in which alternative semantic learning mechanisms disagree.

### Stimulus selection

Generate candidate stimuli using only feature-space properties and model predictions.

Do not select stimuli based on observed human responses to those same trials.

Where existing human datasets are used for secondary validation, clearly identify their role and prevent leakage into confirmatory prediction sets.

Balance stimulus presentation, response positions, support sizes, and obvious lexical or taxonomic confounds where feasible.

### Output format

For every candidate trial, save:

- Stimulus objects.
- Experimental manipulation.
- Competing hypotheses.
- Predictions from each computational mechanism.
- Predicted direction and magnitude of the effect.
- Relevant feature descriptions and statistics.
- Reason the models disagree.
- Potential human experimental instructions.
- Potential LLM experimental prompts.
- Main confounds.
- Proposed falsification criterion.

### Human predictions

Distinguish predictions about:

- Existing semantic knowledge.
- Learning from newly constructed environments.
- Changes in experience distributions.
- Immediate contextual inference.

Do not present computational predictions as established human findings.

### LLM predictions

Generate hypotheses about whether LLMs will behave more like:

- Static feature-overlap mechanisms.
- Bayesian context inference.
- Mean-based learned context inference.
- More expressive relational mechanisms.

Any future LLM evaluation must use prespecified prompts, novel stimuli, and independent scoring.

No paid LLM calls are authorized by this PRD.

### Acceptance criterion

Produce a curated library of theoretically diagnostic trials capable of differentiating competing explanations in future human or LLM experiments.

---

# 6. Statistical and scientific standards

## 6.1 Experimental units

Distinguish:

- Independent semantic environments.
- Independent randomized matrix draws.
- Network initialization seeds.
- Human behavioral items.
- Human participants.

Network seeds are not independent environmental interventions.

Where applicable, quantify uncertainty across both matrix draws and network seeds.

## 6.2 Primary comparisons

Before each experiment, freeze:

- Immediate scientific question.
- Higher-level theoretical question.
- Competing hypotheses.
- Intervention.
- Controlled properties.
- Primary outcome metrics.
- Expected result under each hypothesis.
- Alternative outcomes.
- Falsification criteria.
- Replication procedure.

Do not select the primary outcome after examining behavioral results.

## 6.3 Statistical evaluation

Use existing paired item/seed bootstrap procedures where appropriate.

Extend uncertainty estimates to include independent environment draws for randomized interventions.

Use hierarchical or crossed analyses when justified by the experimental design.

Report exploratory and confirmatory comparisons separately.

Account for multiple comparisons within prespecified families of confirmatory tests.

Do not infer equivalence merely from nonsignificant differences. Define a meaningful equivalence margin before claiming that a manipulated environment recovers reference behavior.

## 6.4 Scientific interpretation

Distinguish evidence that:

- A property contributes to behavior.
- A property is sufficient under a specified mechanism.
- A property is necessary within an evaluated class of environments and mechanisms.
- A mechanism provides a useful inductive bias.
- A mechanism is supported as an account of human cognition.

The computational experiments alone cannot establish that humans use the same mechanism or experience the same environment distribution.

---

# 7. Execution workflow

## Phase 0 — Preparation

- Audit existing code, datasets, and checkpoints.
- Freeze the common object inventories.
- Freeze original behavioral datasets.
- Establish reference conditions.
- Create a deduplicated experiment registry.
- Establish mathematical and statistical definitions.

## Phase 1 — Offline scientific analysis

Run:

- Experiment 1.1: Feature-space characterization.
- Experiment 1.2: Analytic experience distributions.
- Experiment 2.3: Exact Bayesian baselines.
- Experiment 2.1: Existing-representation analysis.
- Experiment 2.4A: Existing mean-pooling diagnostics.

These analyses should be completed before substantial neural retraining.

## Phase 2 — Statistical intervention feasibility

Construct:

- Synthetic dependency environments.
- Hierarchical realistic null matrices.
- Cross-category interventions.
- Matched context inventories.
- Context sampling distributions.

Validate every manipulation offline.

Produce an intervention-feasibility report and exact training manifest before execution.

## Phase 3 — Primary environment interventions

Run:

- Experiment 1.3.
- Experiment 1.4.
- Experiment 1.5.
- Experiment 1.6.

Initially use reference ISC and ISC-CI mechanisms.

## Phase 4 — Primary mechanism interventions

Run:

- Experiment 2.1 held-out-information extensions.
- Experiment 2.2.
- Experiment 2.4 targeted alternatives.
- Experiment 2.5.

Keep the underlying semantic environments fixed.

## Phase 5 — Integrated theoretical experiments

Run the prespecified environment × mechanism comparisons.

Replicate primary effects across independent environment draws and network seeds.

## Phase 6 — Scientific synthesis and novel predictions

- Consolidate all empirical results.
- Compare competing theoretical explanations.
- Identify supported and unsupported hypotheses.
- Generate novel diagnostic behavioral predictions.
- Establish remaining uncertainties.
- Prepare manuscript-oriented figures and a presentation.

Do not proceed automatically to human experiments or new feature collection.

---

# 8. Scientific analysis requirements

For every experiment, produce an analysis document containing:

## Research question

What immediate uncertainty does this experiment address?

## Theoretical purpose

How does resolving this uncertainty contribute to the larger theory?

## Predictions

What would each competing account predict?

## Manipulation validation

Did the intervention change the intended property?

Which other properties changed?

## Results

What happened at the feature-space, representation, inference, and behavioral levels?

## Explanation

What computational pathway could explain the result?

## Alternatives

What other explanations remain compatible with the data?

## Falsification

Which theoretical predictions were unsupported?

## Implications

What can we conclude about semantic cognition, and what remains specific to the evaluated model?

## Next diagnostic prediction

What future observation would help discriminate the remaining explanations?

A completed training run is not a completed scientific experiment without this analysis.

---

# 9. Engineering requirements

## 9.1 Reference model configuration

Preserve the established reference settings:

| Component | Configuration |
|---|---|
| ISC training | 40 epochs |
| ISC hub | 64 dimensions |
| ISC-CI training | 400 epochs |
| ISC-CI context layer | 128 dimensions |
| ISC-CI context-dependent layer | 128 dimensions |
| ISC-CI episodes per epoch | 1,024 |
| Primary seeds | 0, 1, 2, 3 |

Alternative architectures, pooling functions, sampling policies, and representation inputs must be explicitly named experimental conditions.

Do not modify the reference implementation in place.

Use the minimum-four-object context protocol as the initial reference unless an experiment specifically manipulates eligibility. Retain the previously established unfiltered protocol as a sensitivity condition where informative.

## 9.2 Reuse existing artifacts

Reuse exact-match:

- Feature matrices.
- Semantic-task labels.
- Auxiliary targets.
- Frozen ISC encoders.
- ISC-CI checkpoints.
- Existing behavioral predictions.
- Original scoring implementations.
- Statistical analysis functions.

Use source and configuration hashes to verify reuse.

Do not silently recompute or overwrite historical results.

## 9.3 TDD and red-to-green testing

Before implementing each new component, create failing tests.

Required coverage:

- Feature-matrix integrity.
- Marginal-statistics preservation.
- Pairwise covariance matching.
- Higher-order intervention validation.
- Synthetic dependency recovery.
- Analytic support-set probabilities.
- Analytic query distributions.
- Bayesian posterior normalization.
- Exact enumeration parity.
- Monte Carlo sampler parity.
- Context prior sampling.
- Context inventory size matching.
- Representation dimensionality.
- Held-out probe integrity.
- Frozen encoder preservation.
- Mean-pooling collision tests.
- Padding and support cardinality.
- Oracle context intervention validity.
- Original behavioral scorer parity.
- Paired evaluation integrity.
- Independent matrix-draw replication.
- Reproducible novel-prediction generation.

Record RED and GREEN evidence in the scratchpad.

## 9.4 Computational resource management

Before each training phase:

- Enumerate every planned fit.
- Deduplicate equivalent configurations.
- Estimate local computational requirements.
- Identify reusable checkpoints.
- Establish the primary and supplementary comparisons.
- Record the execution budget.

Do not launch an exhaustive factorial sweep.

Where a staged design is used, retain all exploratory outcomes and distinguish subsequent replication from discovery.

No paid API calls are permitted.

---

# 10. Required deliverables

## 10.1 Integrated theoretical report

Produce a report organized around scientific questions rather than implementation chronology.

The report should address:

1. Which statistical properties of semantic environments explain existing behavioral differences?
2. Which properties causally influence learned semantic representations?
3. Which properties causally influence context inference?
4. What does semantic learning contribute beyond statistical compression?
5. When does ISC-CI approximate Bayesian inference?
6. What information is lost or inaccessible under particular context mechanisms?
7. Which effects generalize across feature spaces and computational mechanisms?
8. Which theoretical hypotheses were rejected or remain unresolved?
9. What novel behavioral predictions follow?

## 10.2 Required figures

- Overall environment–learning–inference framework.
- Characterization of the existing semantic environments.
- Induced context and object co-occurrence distributions.
- Statistical preservation and disruption across null environments.
- Behavioral consequences of hierarchical statistical interventions.
- Cross-category intervention effects.
- Context informativeness and selection effects.
- Context sampling intervention effects.
- Raw versus learned information-preservation results.
- Statistical compression versus ISC learning.
- Bayesian versus learned context-inference predictions.
- Mean-pooling and alternative-mechanism comparisons.
- Environment × mechanism interaction figures.
- Novel behavioral predictions.

Every figure must have a machine-readable source table.

## 10.3 Durable research artifacts

Preserve:

- Experiment specifications.
- Frozen hypotheses.
- Source matrices.
- Generated interventions.
- Randomization seeds.
- Constraint diagnostics.
- Analytic probability calculations.
- Model configurations.
- Checkpoints.
- Intermediate representations.
- Human item-level predictions.
- Statistical outputs.
- Novel prediction libraries.
- Reproducibility manifests.

## 10.4 Presentation

Produce a research presentation explaining:

- The theoretical problem.
- The established literature.
- Why the existing findings motivate the new studies.
- What each experiment tests.
- What the results imply about semantic cognition.
- Which explanations remain unresolved.

## 10.5 Repository publication

Publish completed computational results and reproducibility artifacts in a new versioned directory.

Include a consolidated scientific report and concise README.

Preserve existing results and experimental history.

---

# 11. Final success criterion

The project succeeds if it identifies and validates principles that explain how particular statistical properties of semantic experience interact with particular computational mechanisms to produce particular cognitive behaviors.

Success does not require ISC-CI to outperform every comparison model.

A theoretically informative failure of ISC-CI is as valuable as a successful prediction if it reveals which information or computation is necessary for the behavior.

The strongest outcome would be a set of computationally grounded, falsifiable predictions about how changing semantic experience changes cognition.

The scientific contribution is not the identification of a single optimal semantic feature space. It is an explanation of why different semantic environments and computational mechanisms produce different forms of cognition.