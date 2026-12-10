Implement Experiments 1.2 and 2.3 of the Statistical and Computational Foundations of Semantic Cognition PRD, building on the completed Experiment 1.1 at commit `76e2e6f6b92fb9291e8e224cf1e0cb8f5fa9a2b2`.

Implement only this stage. Do not train new ISC or ISC-CI models, construct new randomized environments, collect semantic features, or make API calls.

# 1. Scientific objectives

## Experiment 1.2 — Mathematical characterization of semantic experience

**Immediate question:** How do the semantic feature matrix and the context-sampling procedure jointly determine the statistical relationships that ISC-CI experiences during training?

**Higher-level question:** Which properties of semantic experience give rise to particular cognitive phenomena?

Experiment 1.1 characterized the statistical structure of semantic feature matrices. However, these matrices do not directly specify the distribution of experiences encountered by the learner.

We now want to mathematically characterize that distribution and determine whether it explains behavioral differences between existing models.

## Experiment 2.3 — Exact Bayesian inference

**Immediate question:** To what extent does ISC-CI approximate the probabilistically optimal inference mechanism implied by its training environment?

**Higher-level question:** Which computational mechanisms are necessary to transform semantic knowledge into human-like cognition?

By deriving an exact Bayesian inference model from the same semantic environments used to train ISC-CI, we can separate the predictions implied by environmental statistics from the predictions that emerge through neural learning.

Together, these experiments should help localize behavioral differences to the environment, representation learning, context inference, or their interaction.

# 2. Preparation

Review:

- The full theoretical PRD.
- Experiment 1.1 results and competing explanations.
- The supplied ISC-CI manuscript, particularly pp. 20–26 and 90–94.
- Existing unified and expanded training results.
- Existing behavioral evaluation infrastructure.
- Current sampler, model, and loss implementation.

Relevant implementation files include:

- `iscci_validation/dataio.py`
- `iscci_validation/modeling.py`
- `semantic_retraining/rare_feature_sensitivity.py`
- `semantic_retraining/capacity_exposure.py`
- Existing unified training and evaluation modules.

Before implementation, produce a frozen scientific specification describing the competing hypotheses, mathematical assumptions, primary comparisons, and predicted outcomes.

Use the verified common 228-object domain for primary comparisons across semantic environments. Separately analyze the actual historical training inventories associated with each checkpoint.

Do not conflate a posterior calculated over a projected matrix with the posterior implied by the environment on which a model was actually trained.

# 3. Experiment 1.2 — Derive the statistics of semantic experience

Let X(i,c) indicate whether object i possesses feature c.

Let n(c) denote the number of objects belonging to context c, and π(c) denote the probability of sampling that context.

## 3.1 Audit the generative process

Explicitly reconstruct the current training sampler.

The repository implementation differs from the manuscript in several respects, including:

- Requested support sizes of one or two.
- Capping of support size for rare contexts.
- Zero padding.
- Exhaustive remaining-object queries rather than one positive and one negative query.
- Separate context-label, support-membership, and query-membership losses.

Treat the manuscript protocol and the actual implemented protocol as separately named generative models.

Derive the primary mathematical results from the implemented protocol.

## 3.2 Analytic measurements

For every existing semantic environment, calculate:

- Context prior probabilities.
- Marginal object exposure probabilities.
- One-object support probabilities.
- Two-object support probabilities.
- Pairwise positive object co-occurrence.
- Three-object positive co-occurrence.
- Conditional query membership.
- Negative query exposure.
- Context posterior entropy.
- Expected information gain from observing support objects.
- Expected query-membership uncertainty.
- Context ambiguity and effective hypothesis count.
- Context redundancy.

Explicitly distinguish feature covariance across objects from object co-occurrence across sampled contexts.

For example, for ordered pairs of distinct objects sampled without replacement:

P(i,j | two-shot) ∝ Σc π(c) X(i,c)X(j,c) / [n(c)(n(c)−1)]

Include the appropriate support-size probabilities and eligibility normalization. Derive the corresponding three-object and conditional query expressions.

Avoid dense materialization of unnecessary high-order tensors. Use exact sparse calculations or prespecified sampling procedures where appropriate.

## 3.3 Validation

Validate all mathematical calculations against:

1. Exhaustive enumeration of small synthetic environments.
2. Monte Carlo samples from the actual repository sampler.
3. Independent, pairwise-dependent, and parity-based synthetic environments.

Test edge cases involving:

- Singleton contexts.
- Requested versus effective support size.
- Duplicate context memberships.
- Nonuniform context priors.
- Support and query padding.
- Ordered versus unordered supports.
- Query objects appearing in the support set.
- Support sets with no compatible contexts.

Report numerical errors and Monte Carlo uncertainty.

Do not proceed to substantive interpretation until these checks pass.

## 3.4 Scientific comparisons

Organize the results around four unresolved findings from Experiment 1.1.

### A. V6 versus randomized V6

**Immediate question:** Does randomization alter experienced object co-occurrence even when feature prevalence and broad raw geometry are preserved?

Compare:

- Pairwise experienced co-occurrence.
- Category-conditioned co-occurrence.
- Three-object co-occurrence.
- Context ambiguity.
- Context redundancy.
- Query predictability.

Determine whether the behavioral gap is accompanied by differences in the actual experience distributions.

### B. Original versus unified human contexts

**Immediate question:** Does the original context inventory produce a more useful distribution of experience than the unified human semantic inventory?

Compare:

- Marginal object exposure.
- Context competition.
- Context prevalence.
- Cross-category support probabilities.
- Query predictability.
- Expected information gain.
- Episodes per context.

Distinguish statistical differences caused by inventory content from those associated with inventory size and exposure.

### C. NOVA versus V6 and Leuven

**Immediate question:** Does NOVA's richer semantic knowledge produce greater context ambiguity, and does this ambiguity remain after accounting for the actual sampling probabilities and size principle?

Replace the preliminary uniform-compatible-context entropy estimates from Experiment 1.1 with sampler-correct measurements.

Determine whether NOVA remains more ambiguous under the mathematically appropriate posterior.

### D. Expanded NOVA

**Immediate question:** How does expanding the learning environment change the experienced statistical relationships among existing concepts when their raw feature assignments remain unchanged?

Compare NOVA277, NOVA787, and the matched-vocabulary expansion condition.

Separate changes caused by:

- Added concepts.
- Changes in feature prevalence.
- Additional eligible contexts.
- Changes in support-set probabilities.
- Changes in expected query membership.

Report statistics on the original concepts under each complete training environment, not only after restricting every matrix to the original objects.

# 4. Experiment 2.3 — Exact Bayesian inference

## 4.1 Derive the normative model

For each semantic environment, calculate the posterior probability over feature-defined contexts given a support set S:

Posterior(c | S) ∝ π(c) × Likelihood(S | c)

The likelihood must follow the actual generative process audited in Experiment 1.2.

For distinct positive support objects sampled without replacement, the likelihood is proportional to the product of their context memberships divided by the falling factorial of context size.

Account explicitly for the probability of observing each effective support size.

Calculate posterior-predictive query membership:

P(q belongs | S) = Σc Posterior(c | S) X(q,c)

Separately derive the Bayes-optimal predictions under the actual support/query loss and sampling protocol.

Verify when these coincide with the theoretical membership posterior and when they differ.

The objective is not to create the best-fitting Bayesian cognitive model. It is to establish the normative predictions implied by the environment used to train ISC-CI.

## 4.2 Required Bayesian variants

Implement:

1. Exact posterior inference under the actual training sampler.
2. Exact inference under the manuscript-defined sampler.
3. Uniform weighting of compatible contexts as a diagnostic baseline.
4. A separately named noisy-likelihood Bayesian sensitivity condition.

For the noisy-likelihood condition, select parameters using synthetic validation or prespecified assumptions independent of human behavioral outcomes.

Do not tune context priors or likelihood parameters to maximize human behavioral prediction.

When no compatible context exists, explicitly report the undefined exact posterior and evaluation coverage. Do not silently substitute a uniform distribution.

## 4.3 Comparison mechanisms

Compare the Bayesian models against:

- Raw feature cosine similarity.
- Prevalence-weighted feature overlap.
- Support-centroid similarity.
- Tversky feature contrast.
- Similarity coverage model where applicable.
- Existing ISC-CI checkpoints.

Reuse existing implementations and predictions wherever their definitions match.

The original ISC-CI manuscript already compares several static similarity models. Our contribution is the matched-environment comparison between normative inference and learned inference.

# 5. Determine what ISC-CI actually learns

For each existing checkpoint, compare its predictions against the Bayesian model derived from its actual training environment.

## 5.1 Context identification

Compare:

- Predicted context-label probabilities.
- Exact posterior probabilities.
- Context ranking.
- Cross-entropy.
- KL divergence where mathematically defined.
- Calibration.
- Excess predictive loss relative to the normative model.

Account for context-label identity, ordering, and duplicate memberships.

## 5.2 Query inference

Compare:

- Predicted membership probabilities.
- Exact posterior-predictive membership.
- Ranking of query objects.
- Calibration.
- Brier score.
- Log loss.
- Prediction residuals.

Analyze performance separately by:

- Support size.
- Context prevalence.
- Context ambiguity.
- Within-category versus cross-category supports.
- Feature redundancy.
- Query prevalence.
- Presence or absence of compatible exact contexts.

## 5.3 Competing explanations

Test the following accounts.

### Environmental account

Behavioral differences between feature spaces arise primarily because their experience distributions imply different predictions.

Prediction: the Bayesian models should reproduce substantial portions of the behavioral differences observed between their corresponding ISC-CI models.

### Learning-limitation account

The relevant information is available in the environment, but ISC-CI does not learn to exploit it effectively.

Prediction: the exact Bayesian model should outperform ISC-CI on the relevant human behavioral measures, particularly in conditions where ISC-CI deviates from normative inference.

### Learned-generalization account

Distributed semantic and context representations allow ISC-CI to generalize in ways that exceed inference over explicitly represented feature contexts.

Prediction: ISC-CI should have advantages on particular classes of inference, especially when exact feature-defined hypotheses are insufficient.

### Interaction account

The contribution of learned context inference depends on the statistical properties of the environment.

Prediction: the advantage or disadvantage of ISC-CI relative to exact Bayesian inference should vary systematically across semantic environments and behavioral tasks.

Do not assume that Bayes-optimal prediction under the constructed training distribution is necessarily optimal prediction of human cognition.

# 6. Human behavioral evaluation

Evaluate all compatible models against the existing human behavioral datasets.

Include:

- Nine similarity datasets.
- Five property induction datasets.
- Similarity asymmetry.
- Context effects.
- Thematic reasoning.
- Context-dependent nonmonotonicity.

For every comparison, use identical stimulus identities and behavioral items.

Preserve original-paper scoring procedures.

For multi-alternative similarity judgments, use the same decision mechanism where compatible, including the original evidence-accumulation procedure.

Report incompatible comparisons explicitly rather than inventing task-specific adaptations that favor a particular model.

For thematic reasoning and nonmonotonicity, report continuous item-level predictions and constant-response baselines alongside directional agreement.

Separate original qualitative simulations from observed human behavioral data.

Use paired statistical comparisons and existing seed/item bootstrap procedures. Do not treat deterministic Bayesian predictions as independent network seeds.

# 7. Decompose the existing behavioral gaps

This is the central scientific synthesis of the experiment.

For each major comparison, report:

| Comparison | Bayesian behavioral difference | ISC-CI behavioral difference | Difference between mechanisms |
|---|---|---|---|
| V6 vs. randomized V6 | Calculate | Existing/recomputed | Calculate |
| Original vs. unified human contexts | Calculate | Existing/recomputed | Calculate |
| NOVA vs. V6 | Calculate | Existing/recomputed | Calculate |
| NOVA277 vs. NOVA787 | Calculate | Existing/recomputed | Calculate |

Examine whether the environmental manipulation produces similar effects under exact inference and learned inference.

Do not interpret this descriptive comparison as a uniquely identified causal mediation analysis.

Where the mechanisms respond differently, investigate which support-set or query properties predict their disagreement.

The goal is to determine which subsequent interventions would most efficiently adjudicate among competing explanations.

# 8. Generate novel behavioral predictions

Using only model predictions and existing feature spaces, construct a small library of diagnostic trials where mechanisms disagree.

Prioritize:

- Rare shared properties versus broad semantic similarity.
- Matched raw similarity but different context posterior predictions.
- Contexts with comparable prevalence but different ambiguity.
- Cross-category versus taxonomic generalization.
- Support sets for which exact Bayesian inference is undefined but ISC-CI produces informative predictions.
- Cases where actual and randomized semantic environments imply different generalization.

For each trial, record:

- Stimuli.
- Relevant statistical properties.
- Competing theoretical explanations.
- Predictions from each model.
- Why the predictions differ.
- Potential human experimental instructions.
- Potential LLM evaluation prompts.
- A proposed falsification criterion.

Do not collect new human or LLM responses.

# 9. Scientific interpretation

For each experiment, explicitly document:

1. Immediate scientific question.
2. Higher-level theoretical question.
3. Competing explanations.
4. Mathematical or experimental prediction.
5. Results.
6. Evidence supporting and contradicting each explanation.
7. Remaining uncertainties.
8. Implications for semantic cognition.
9. The next intervention that would most efficiently resolve the remaining uncertainty.

The analysis must explain what we learned about the relationship between environmental structure and cognitive mechanisms, not merely report which model achieved higher behavioral correlations.

# 10. Deliverables

Produce a new versioned experiment directory containing:

- `SCIENTIFIC_SPECIFICATION.md`
- `MATHEMATICAL_DERIVATIONS.md`
- `SAMPLER_AUDIT.md`
- `VALIDATION.md`
- `EXPERIMENT_1_2_RESULTS.md`
- `EXPERIMENT_2_3_RESULTS.md`
- `THEORETICAL_SYNTHESIS.md`
- `COMPETING_EXPLANATIONS.md`
- `NOVEL_PREDICTIONS.md`
- `RECOMMENDED_INTERVENTIONS.md`
- Machine-readable analytic statistics.
- Item-level predictions.
- Paired behavioral comparisons.
- Publication-quality figures and source tables.
- Reproducibility manifest.
- RED/GREEN TDD evidence.

Required figures should include:

1. Semantic feature geometry versus experienced co-occurrence geometry.
2. Context ambiguity before and after sampler-correct posterior weighting.
3. Bayesian versus learned context-label predictions.
4. Bayesian versus learned query predictions.
5. Behavioral comparisons across environments and mechanisms.
6. Decomposition of the major existing behavioral gaps.
7. Illustrative model-disagreement trials.

# 11. Constraints

- No new ISC or ISC-CI training.
- No new semantic feature collection.
- No API calls.
- No new randomized feature environments.
- No architecture or training-duration changes.
- No fitting Bayesian priors to human behavioral outcomes.
- No modification of historical checkpoints or results.
- Reuse existing artifacts with verified provenance.
- Validate mathematical calculations before interpreting them.
- Use TDD and record RED/GREEN evidence.
- Preserve all primary and negative findings.

# 12. Completion criterion

This stage is complete when we have established:

1. How existing semantic feature spaces induce different distributions of experience.
2. What predictions follow mathematically from those distributions.
3. How closely ISC-CI approximates those predictions.
4. Which behavioral differences can be explained by environmental statistics alone.
5. Which differences require further investigation of learned computational mechanisms.
6. Which controlled feature-space interventions should be conducted next.

Commit and push the completed analysis and reproducibility artifacts.

Stop after Experiments 1.2 and 2.3. Do not automatically proceed to statistical interventions or neural retraining.