# Implementation Command: Computational Foundations of Semantic Cognition

Implement the next stage of Study 2 of the Statistical and Computational Foundations of Semantic Cognition PRD.

Use commit `73f45d2eb2ff72d75cd58d11010976e9c4fc400e` or its latest verified descendant as the starting point.

Implement:

- Experiment 2.1: Information preservation through semantic learning.
- Experiment 2.2: Bypassing ISC semantic learning.
- Experiment 2.5: Localizing successes and failures within context inference.
- A targeted component of Experiment 2.6: Interactions between semantic representation learning and contextual learning.

Do not automatically implement alternative pooling architectures, additional feature-space randomizations, new feature collection, or human/LLM behavioral experiments.

# 1. Overarching theoretical objective

Develop a predictive theory of how the statistical structure of semantic experience interacts with computational mechanisms to produce particular forms of cognition.

The completed environmental interventions have established several important constraints:

1. Marginal feature statistics and category-conditioned feature prevalence are insufficient to recover the behavioral predictions of actual V6.
2. Increasing the amount of semantic information available for exact Bayesian inference does not necessarily improve learned inference.
3. Semantic representation learning and context learning both contribute to behavioral predictions.
4. Preserving valid semantic information at either learning stage reduces the consequences of randomization at the other stage.
5. Cross-category enrichment appears to benefit conventional similarity more than induction, although this finding requires replication.

The next objective is to explain these observations computationally.

We want to identify what each learning stage contributes, what information it makes available, and how information from different sources interacts during inference.

The objective is not to identify the highest-performing architecture.

---

# 2. Preparation and consolidation

Review:

- The original theoretical PRD.
- The original ISC and ISC-CI manuscripts.
- Rogers and McClelland's work on coherent covariation.
- Saxe, McClelland and Ganguli (2019).
- The completed feature-space characterization.
- The mathematical characterization of semantic experience and Bayesian inference.
- The completed causal environment experiments.

Relevant reports:

`ISC-CI_LLM_validation/reports/semantic_characterization_20261209_v1/`

`ISC-CI_LLM_validation/reports/experience_bayes_20261209_v1/`

`ISC-CI_LLM_validation/reports/causal_environments_20261210_v1/`

Audit and reuse all compatible matrices, representations, checkpoints, predictions, and behavioral scoring infrastructure.

Before conducting new experiments, produce a scientific specification containing the immediate question, higher-level theoretical question, competing explanations, diagnostic predictions, and falsification criteria for each experiment.

## 2.1 Improve the previous scientific synthesis

The previous causal-environment reports contain extensive result tables but insufficient theoretical interpretation.

Produce a concise synthesis explaining:

- Which hypotheses were supported.
- Which hypotheses were weakened.
- Which observations require additional explanation.
- Why the proposed computational experiments address those uncertainties.

Do not reproduce the same large result tables across multiple reports.

Correct the theoretical framing to reflect that the historical original-versus-unified neural similarity deficit largely disappears on the common228 domain with identical encoders. The main remaining finding is a failure of learned inference to benefit from additional information that improves exact Bayesian prediction.

Audit the treatment of undefined correlations, particularly in the small Osherson dataset. Missing correlations must not enter aggregate statistics as zero. Recompute shared-defined contrasts where necessary, documenting any corrections without altering historical artifacts.

---

# EXPERIMENT 2.1 — What does semantic learning do to information?

## Immediate question

What semantic information becomes more or less accessible when ISC learns distributed representations?

## Higher-level theoretical question

How does learning transform the statistical structure of semantic experience into representations that support particular forms of cognition?

## 2.1.1 Competing hypotheses

### H1: Statistical compression

ISC primarily extracts dominant statistical relationships already present in the semantic environment.

Prediction: representations obtained through dimensionality reduction should preserve comparable information and support comparable downstream predictions.

### H2: Task-dependent organization

ISC learns a representation that emphasizes information useful across its semantic training tasks.

Prediction: ISC representations should support better access to task-relevant information than equally compact statistical representations, even when their raw cosine geometry is less human-like.

### H3: Representational bottleneck

ISC learning makes some useful semantic information less accessible.

Prediction: raw or compressed feature representations should outperform ISC under common readout conditions for particular properties and behaviors.

### H4: Selective reorganization

Learning benefits some forms of semantic computation while impairing others.

Prediction: representation advantages should depend systematically on the information being retrieved and the behavioral task being modeled.

## 2.1.2 Representation conditions

Compare:

| Representation | Purpose |
|---|---|
| Raw semantic features | Information available before semantic learning |
| PCA64 | Dominant linear statistical structure |
| Random projection64 | Compression without learned semantic organization |
| Task-conditioned SVD64 | Statistical structure of ISC's actual training targets |
| ISC64 | Learned task-dependent semantic representation |
| Random object embedding64 | Object identity without meaningful semantic geometry |

Reuse existing ISC checkpoints at epochs 5, 10, 20, 30 and 40 where available.

Do not train longer-duration ISC models.

For the task-conditioned SVD condition, derive the statistical input from the actual object × task × feature training targets. Account for the ISC task-sampling procedure and auxiliary supervision.

Explain precisely how the task-conditioned data are unfolded into a matrix and weighted.

A comparison to Saxe et al.'s mathematical account should be treated as a theoretically motivated approximation. Do not assume that the original deep-linear learning results apply directly to ISC's nonlinear architecture.

## 2.1.3 Semantic environments

Analyze:

- Original human ISC.
- V5.
- Actual V6.
- Historical randomized V6.
- New B1 margin-preserving nulls.
- New B2 category-constrained nulls.
- NOVA277.
- NOVA787.
- NOVA787 matched-vocabulary control.

Use the verified common object inventories and corresponding exact-match checkpoints.

Keep full-domain analyses separate from matched-domain comparisons.

## 2.1.4 Analysis A: Representational geometry

Compare:

- Object–object representational similarity.
- Human pairwise similarity.
- Existing human triplet judgments.
- Within-category geometry.
- Cross-category geometry.
- Effective dimensionality.
- Singular-value spectra.
- Principal subspace alignment.
- Feature-specific representational geometry.
- Domain-specific semantic organization.

Determine whether ISC learning systematically amplifies or attenuates particular statistical modes of the environment.

Analyze learning trajectories using existing intermediate checkpoints.

Do not equate poorer cosine similarity with information loss.

## 2.1.5 Analysis B: Common-readout information probes

Apply comparable regularized readouts to each representation.

Evaluate access to:

- Physical properties.
- Functional properties.
- Behavioral properties.
- Taxonomic information.
- Situational information.
- Cross-category feature memberships.
- Context-defining properties.
- Human similarity judgments.

Use object-disjoint training and evaluation splits.

For human pairwise similarity prediction, include a strict analysis in which training and test pairs do not share objects.

Prespecify regularization grids and use nested validation.

Use identical probe architectures for width-matched representations. Report raw high-dimensional features separately because they permit a larger number of readout parameters.

### Prevent trivial feature leakage

When predicting semantic feature membership from raw features, exclude the target feature from the input.

When appropriate, also exclude duplicate or nearly identical target columns as a sensitivity analysis.

For PCA, SVD, and ISC, explicitly distinguish:

1. Probing information already available during representation training.
2. Predicting information withheld from representation training.
3. Generalizing a trained readout to held-out objects.

A probe of information that ISC was explicitly trained to reproduce is an accessibility measurement, not evidence of discovering previously unavailable information.

Likewise, holding objects out of the probe training set does not demonstrate that a one-hot ISC encoder can represent entirely unseen concepts.

For held-out-feature comparisons, ensure that the corresponding target information is excluded before fitting every representation. Do not compare a target-excluded raw representation against a learned representation trained directly on that target and interpret the difference as superior generalization.

## 2.1.6 Analysis C: Localize the NOVA expansion effect

NOVA277 and NOVA787 have identical raw semantic memberships among the original matched objects, yet their learned representations and predictions differ.

Reuse:

- NOVA277 encoders.
- NOVA787 encoders.
- NOVA787 matched-vocabulary encoders.
- Existing verified-auxiliary-supervision controls.

Apply identical readouts to representations of the original objects.

Determine whether expansion changes:

- Accessibility of specific properties.
- Semantic category organization.
- Cross-category relationships.
- Context membership predictability.
- Human behavioral prediction.

This analysis should identify whether expansion reorganizes existing knowledge or merely changes activation scale, representation geometry, or downstream accessibility.

## 2.1.7 Required conclusions

For every representation, explain:

- What information is accessible.
- Which information becomes less accessible.
- Which properties benefit from semantic learning.
- Whether those benefits exceed dimensionality reduction.
- How the findings depend on the underlying semantic environment.

A failed linear probe does not establish that a representation contains no relevant information.

---

# EXPERIMENT 2.2 — Does learned semantic organization benefit context inference?

## Immediate question

Does ISC provide an advantage for subsequent context inference beyond equally compact statistical representations?

## Higher-level theoretical question

Which computations are required to transform environmental information into representations that support flexible cognition?

## 2.2.1 Design

Replace the frozen ISC hub with alternative object representations.

Train otherwise identical ISC-CI models.

| Condition | Frozen object representation |
|---|---|
| R0 | Original ISC64 |
| R1 | PCA64 |
| R2 | Random projection64 |
| R3 | Task-conditioned SVD64 |
| R4 | Random object embedding64 |
| R5 | Raw semantic features |

The random object embedding control is important. It tests whether ISC-CI can learn useful context predictions from object identities without pretrained semantic organization.

## 2.2.2 Primary environments

Start with:

1. Human unified semantic features.
2. Actual V6.
3. NOVA277.

Use the common228 context domain, with representations derived from their corresponding frozen semantic training environments.

Reuse exact-match ISC-CI reference checkpoints where possible.

For the human environment, include the original versus unified context inventories using the identical full-human350 semantic representation source.

This allows us to test whether changing the representation resolves the inability of ISC-CI to exploit the additional information available in the unified inventory.

## 2.2.3 Matching requirements

Hold constant:

- Context membership matrix.
- Object identities.
- Context eligibility.
- Sampling distribution.
- Support and query construction.
- Padding.
- Context and dependent layer widths.
- Training objectives.
- Learning rate and optimizer.
- Number of training episodes.
- Behavioral scoring.

Use the fixed ISC-CI400 protocol.

All primary width-matched representations contain 64 dimensions.

Document and control representation magnitude, centering, variance, and norm distributions.

Preserve the native ISC representation as the original reference. Include matched preprocessing comparisons rather than silently changing the original reference.

The raw-feature condition changes input dimensionality and trainable parameter count. Treat it as a supplementary information-rich condition, not an isolated comparison of representation quality.

Report parameter counts for every model.

## 2.2.4 Staged training

First complete the offline representation analyses.

Then train the width-matched alternative representations using one paired seed to establish computational feasibility.

Freeze the primary replicated comparisons based on scientific relevance, not favorable human behavioral scores.

Replicate primary comparisons across seeds 0, 1, 2 and 3.

Do not launch every possible representation × environment × inventory combination.

Before training, produce an explicit fit manifest with expected computational requirements and the scientific purpose of each fit.

## 2.2.5 Evaluate normative and behavioral inference

For each model, measure:

- Context posterior KL divergence.
- Excess query Brier and log loss.
- Context and query calibration.
- Human similarity.
- Human induction.
- Asymmetric similarity.
- Multi-alternative context effects.
- Context-dependent nonmonotonicity.
- Thematic reasoning.

Use exact Bayesian inference over the corresponding context inventory as a normative reference.

Determine whether alternative object representations make the model better at approximating the training-distribution optimum, better at predicting human cognition, or both.

These are separate objectives.

## 2.2.6 Competing outcomes

| Outcome | Theoretical interpretation |
|---|---|
| ISC outperforms PCA and SVD | Learned task organization may provide useful information beyond linear compression. |
| PCA or SVD matches ISC | Much of the useful semantic structure may be explained by statistical compression. |
| Raw features outperform ISC | Semantic compression or learned organization may limit downstream inference. |
| Random embeddings match ISC | Context learning may recover sufficient information without pretrained semantic organization. |
| ISC benefits contextual inference but not conventional similarity | Semantic learning may selectively organize information for flexible computation. |
| Alternative representations improve unified-context inference | Representational accessibility becomes a stronger explanation of the previous Bayesian/neural gap. |
| All representations fail similarly | The limitation may arise downstream of semantic representation learning. |

Interpret each outcome relative to the controls actually achieved.

---

# EXPERIMENT 2.5 — Where do learned inference advantages and failures arise?

## Immediate question

When ISC-CI differs from exact Bayesian inference, is the difference caused by context identification, context application, semantic representation, or behavioral readout?

## Higher-level theoretical question

What computations allow a learning system to use environmental knowledge flexibly, and when do those computations introduce limitations or beneficial inductive biases?

## 2.5.1 Computational decomposition

Separate the following components:

1. Semantic object representation.
2. Support-set representation.
3. Context identification.
4. Context-dependent query representation.
5. Membership prediction.
6. Behavioral decision mechanism.

Do not assume that the context-label output fully captures the information contained in the learned context representation.

The context-label head is an observable readout, not necessarily the internal state causally responsible for query prediction.

## 2.5.2 Experiment A: Learned context posterior with analytic membership

For each existing ISC-CI checkpoint, obtain the probability distribution predicted by its context-label head.

Compute query-membership predictions analytically:

Predicted membership(q | S) = Σc learned posterior(c | S) × X(q,c)

Compare:

| Mechanism | Context inference | Query application |
|---|---|---|
| Exact Bayesian | Exact posterior | Analytic membership |
| Learned-posterior hybrid | ISC-CI context-label probabilities | Analytic membership |
| Native ISC-CI | Learned context representation | Learned context-dependent query computation |

This is a new hybrid readout. It does not replace the context-label head inside the native neural computation.

Evaluate all three mechanisms on identical support/query combinations.

Determine whether the discrepancy between Bayesian and neural predictions appears primarily when estimating the context or when applying context information to the query.

## 2.5.3 Experiment B: Compare the hybrid and native models

The native model may exploit information in its continuous context representation that is not captured by its context-label probabilities.

Test whether native query predictions systematically outperform the hybrid readout on:

- Unambiguous contexts.
- Ambiguous contexts.
- Rare contexts.
- Cross-category supports.
- Supports with no exact compatible feature.
- Conventional similarity.
- Context-dependent induction.

If the hybrid approximates native behavior, explicit context probabilities may capture much of the relevant computation.

If native behavior differs substantially, investigate information in the learned context representation and query transformation.

This difference alone does not establish that the native model possesses a qualitatively superior representation.

## 2.5.4 Experiment C: Oracle context information

Construct a library of synthetic or sampled training episodes with objectively known generating contexts.

Compare context-dependent query predictions when:

1. Context is inferred from support objects.
2. Context is specified using a validated representation derived from its training episodes.
3. The exact posterior is supplied to an explicit context-conditioned readout.
4. The generating context is supplied to an explicit context-conditioned readout.

Use independently defined context identities, not human behavioral responses.

An exact context posterior cannot simply be substituted for the native 128-dimensional context representation. These are different representational formats.

Implement any necessary context-conditioned readout as a separately named diagnostic mechanism.

For interventions using context prototypes, validate that those representations actually encode the intended context. Report the possibility of distribution shift.

Treat oracle results as diagnostic upper bounds, not as fair autonomous inference comparisons.

## 2.5.5 Experiment D: Behavioral readout

Determine whether apparent advantages of native ISC-CI depend on the behavioral decision mechanism.

For multi-alternative similarity, reuse the original evidence-accumulation procedure wherever compatible.

Compare exact, hybrid, and native predictions using matched decision parameters.

Report:

- Directional context effects.
- Continuous effect magnitude.
- Context-dependent rankings.
- Sensitivity to numerical saturation.
- Sensitivity to converting probabilities into logits.
- Constant-response baselines.

Do not tune decision parameters against human behavioral outcomes.

The small existing context-effect dataset and weak continuous correlations mean that strong directional agreement alone is insufficient evidence of superior contextual understanding.

## 2.5.6 Primary environments

Prioritize:

- Original human contexts.
- Unified human contexts.
- Actual V6.
- B1 margin-preserving nulls.
- B2 category-constrained nulls.
- NOVA277 and NOVA787.

Reuse existing checkpoints wherever possible.

## 2.5.7 Required conclusions

For each major behavioral finding, determine whether the evidence favors:

- Inadequate environmental information.
- Limited semantic accessibility.
- Inaccurate context identification.
- Limited context application.
- Useful distributed generalization.
- Differences in behavioral decision computation.

Report explanations that remain observationally compatible with the results.

Do not claim unique causal localization when the proposed interventions cannot isolate a component.

---

# EXPERIMENT 2.6 — How do semantic learning and context learning interact?

## Immediate question

Can valid semantic representations compensate for corrupted contextual experience, and can valid contextual experience compensate for degraded semantic representations?

## Higher-level theoretical question

How do different forms of learned knowledge jointly support flexible cognition?

This question emerges directly from the completed causal environment experiments.

## 2.6.1 Existing evidence

The B1 margin-null experiment produced the following descriptive average correlations:

| Environment | Similarity | Induction |
|---|---:|---:|
| Actual ISC and actual CI | .528 | .465 |
| Randomized ISC only | .453 | .412 |
| Randomized CI only | .488 | .449 |
| Randomized ISC and CI | .386 | .354 |

The category-constrained null produces a similar pattern.

The combined deficit appears larger than the sum of the individual deficits. This motivates a compensation hypothesis, but the direct factorial interaction remains to be established.

## 2.6.2 Analysis A: Direct factorial interaction test

Reuse the complete existing four-cell design.

| | Actual CI environment | Randomized CI environment |
|---|---|---|
| Actual ISC environment | AA | AR |
| Randomized ISC environment | RA | RR |

For each behavioral measure, calculate:

Interaction = AA − RA − AR + RR

Report the sign convention explicitly.

Under a performance metric where larger values are better, a negative interaction in this formulation indicates that combined randomization causes a larger deficit than predicted by adding the individual deficits.

Calculate:

- Environment effects within each learning stage.
- The direct interaction.
- Paired uncertainty intervals.
- Task-specific interactions.
- Replication across B1 and B2.
- Sensitivity to the behavioral metric.

Use identical behavioral items across all four cells.

Pair network seeds and independent matrix draws correctly. The shared actual reference must remain shared in the resampling procedure; do not create artificial independent observations by duplicating it.

Distinguish an interaction in behavioral correlation from an interaction in underlying predictions. Include item-level prediction or loss analyses to assess whether the result depends on the nonlinear correlation metric.

Do not infer an interaction from individual significant or nonsignificant comparisons.

## 2.6.3 Analysis B: Identify the source of compensation

Use the representation probes and hybrid inference mechanisms from Experiments 2.1 and 2.5.

Investigate whether the protective effect of a valid ISC encoder is associated with:

- Accessible semantic properties.
- Preserved concept geometry.
- Cross-category information.
- Accurate inference despite corrupted context memberships.
- Smoother or more coherent query predictions.

Investigate whether valid contextual learning can recover useful predictions from degraded semantic representations.

Compare intermediate computations across the four learning-stage conditions.

The goal is to explain the interaction rather than simply establish that it exists.

## 2.6.4 Analysis C: Information-matched Bayesian comparison

The previous CI-only experiment revealed:

| Task | Exact Bayesian deficit | ISC-CI deficit |
|---|---:|---:|
| Similarity | .132 | .041 |
| Induction | .101 | .016 |

However, exact Bayesian inference operates on the corrupted context matrix, whereas ISC-CI also receives a valid pretrained semantic representation.

Therefore, this is not a fully information-matched comparison of inference mechanisms.

Construct explicit analytic models that can access both sources of information.

For example:

- Context-only exact Bayesian inference.
- Semantic-only feature inference.
- Context inference supplemented by a semantic representation.
- Fixed similarity-based smoothing of context membership.
- A model combining semantic and contextual membership evidence.

Choose a small number of mathematically interpretable integration rules.

Any additional parameters must be fixed using synthetic environments, training-distribution objectives, or prespecified assumptions independent of human behavioral outcomes.

Do not optimize weights to fit the existing human benchmarks.

These analytic models should be labeled as semantic-informed extensions, not as the original exact Bayes optimum.

Where feasible, provide these models access to the same frozen semantic representations used by ISC-CI.

The purpose is to test whether the neural compensation effect can be explained by access to additional information, or whether a particular learned computation is required.

## 2.6.5 Analysis D: Targeted alternative-representation crossing

Use the most diagnostic existing actual and randomized context environments.

Compare ISC64, PCA64, and the appropriate statistical or identity-based control representations.

Test whether a valid PCA representation protects against corrupted context learning to the same extent as a valid ISC representation.

Do not launch the full representation × matrix × mechanism factorial.

Use a staged design and replicate the prespecified comparisons across independent environments and network seeds.

## 2.6.6 Competing explanations

### Information availability account

Either learning stage can compensate because it supplies semantic information that is missing or corrupted at the other stage.

Prediction: analytic models with access to both information sources should reproduce much of the compensation effect.

### Learned integration account

Compensation depends on how semantic and contextual information are combined within the learned context-dependent representation.

Prediction: native ISC-CI should exhibit compensation not adequately recovered by the information-matched analytic models.

### Representation accessibility account

Semantic learning organizes information in a way that makes it particularly useful when contextual evidence is incomplete or unreliable.

Prediction: ISC representations should protect against contextual degradation more effectively than matched statistical representations.

### Independent contributions account

Semantic and context learning contribute independently, without a reliable interaction.

Prediction: direct factorial interactions should be negligible within meaningful prespecified equivalence bounds.

## 2.6.7 Required conclusions

Determine:

- Whether the compensation effect is statistically supported.
- Whether it generalizes across B1 and B2.
- Whether it depends on the behavioral task.
- Whether it requires learned semantic representations.
- Whether it requires learned integration.
- Whether access to both sources of information is sufficient.

---

# 3. Integrated theoretical synthesis

Organize the final scientific synthesis around the following questions.

## Question 1: What does semantic learning contribute?

Does semantic learning preserve, compress, reorganize, or obscure information?

Which transformations are useful for which cognitive behaviors?

## Question 2: What does context learning contribute?

Which inference problems can be solved directly from environmental statistics?

Which problems benefit from learned context representations or context-dependent query computations?

## Question 3: How do these processes interact?

Can information acquired through semantic learning compensate for limited contextual experience?

Can context learning compensate for inadequate semantic representations?

What computational mechanisms explain this compensation?

## Question 4: Can we predict when these effects occur?

Identify candidate properties of semantic environments that predict:

- When statistical compression will be sufficient.
- When task-dependent semantic learning will be useful.
- When explicit Bayesian inference will be sufficient.
- When learned contextual inference will provide additional benefit.
- When multiple information sources can compensate for one another.

Do not claim a general predictive law unless the evidence supports generalization beyond the evaluated environments.

---

# 4. Novel computational predictions

Generate diagnostic predictions about human and LLM cognition without collecting new responses.

Prioritize predictions concerning:

1. Selective degradation of semantic versus contextual knowledge.
2. Compensation between previously acquired semantic knowledge and immediate contextual experience.
3. Differences between statistical compression and task-dependent learning.
4. Cases in which semantic knowledge overcomes misleading contextual evidence.
5. Cases in which contextual evidence overrides degraded semantic representations.
6. Situations where Bayesian, hybrid, and native neural inference make opposing predictions.

For each prediction, provide:

- Immediate question.
- Higher-level theoretical implication.
- Experimental manipulation.
- Stimuli or synthetic learning environment.
- Competing model predictions.
- Expected behavioral effect.
- Potential human or LLM experimental procedure.
- Falsification criterion.

Screen stimuli for semantic plausibility.

Establish robustness across independent environment draws and model seeds.

Do not select extreme disagreements from a single checkpoint and present them as robust predictions.

---

# 5. Execution order

## Phase 0 — Audit and synthesis

- Verify existing source artifacts and checkpoints.
- Improve the previous causal environment synthesis.
- Freeze hypotheses and primary contrasts.
- Establish the experimental registry.

## Phase 1 — Offline representation analysis

- Experiment 2.1.
- Existing checkpoint geometry.
- Common-readout probes.
- NOVA expansion analysis.
- Task-conditioned SVD and compression controls.

No new cognitive-model training during the initial offline phase.

## Phase 2 — Offline computational localization

- Experiment 2.5 learned-posterior hybrid.
- Native versus analytic query predictions.
- Existing context-dependent representations.
- Matched behavioral readouts.
- Experiment 2.6 direct factorial interaction analysis.

## Phase 3 — Targeted mechanism training

- Experiment 2.2 alternative frozen representations.
- Replicated width-matched comparisons.
- Validated oracle/readout diagnostics where training is necessary.
- Targeted compensation comparisons.

## Phase 4 — Information-matched analytic comparisons

- Semantic-informed Bayesian extensions.
- Comparison against learned integration.
- Mechanistic explanation of compensation.

## Phase 5 — Scientific synthesis

- Adjudicate competing explanations.
- Identify supported and unsupported theoretical hypotheses.
- Generate novel behavioral predictions.
- Recommend the next minimal experiments.

Stop after this phase.

---

# 6. Statistical requirements

Preserve the statistical standards from the original PRD.

In particular:

- Use identical shared-defined behavioral items for primary paired comparisons.
- Report available-item coverage separately.
- Account for network seeds and independent matrix draws.
- Do not treat deterministic analytic mechanisms as multiple independent seeds.
- Test interactions directly.
- Report continuous predictions alongside directional agreement.
- Use constant-response baselines.
- Prespecify multiple-comparison families.
- Use meaningful equivalence margins rather than interpreting nonsignificance as equivalence.
- Treat undefined statistics explicitly.
- Separate exploratory and confirmatory analyses.
- Retain all negative results.

Report macro averages descriptively unless uncertainty is explicitly calculated for the corresponding aggregate estimand.

---

# 7. Engineering requirements

Reuse the existing:

- ISC40 infrastructure.
- ISC-CI400 infrastructure.
- Frozen checkpoint registry.
- Feature-space characterization functions.
- Exact Bayesian inference implementation.
- Human behavioral evaluation.
- Original decision and scoring procedures.
- Hierarchical paired statistical analysis.

Preserve native reference settings:

- ISC: 40 epochs.
- ISC hub: 64 dimensions.
- ISC-CI: 400 epochs.
- ISC-CI context and dependent widths: 128.
- ISC-CI: 1,024 episodes per epoch.
- Primary network seeds: 0, 1, 2, 3.

Alternative inputs and readouts are explicitly named experimental conditions.

No training-duration extensions.

Use TDD and retain RED/GREEN evidence.

Required tests include:

- PCA, SVD and random-projection integrity.
- Representation preprocessing.
- Feature-target leakage prevention.
- Object-disjoint probe evaluation.
- Frozen embedding preservation.
- Context-label alignment.
- Analytic membership reconstruction.
- Hybrid readout correctness.
- Oracle intervention validity.
- Bayesian comparison parity.
- Behavioral scorer parity.
- Four-cell interaction calculations.
- Hierarchical resampling with shared reference cells.
- Missing-statistic handling.
- Checkpoint and resumption integrity.

Before any new cognitive-model training, produce a deduplicated fit manifest and computational resource estimate.

Do not repeat completed experiments unnecessarily.

---

# 8. Required deliverables

Create a new versioned experiment directory containing:

- `SCIENTIFIC_SPECIFICATION.md`
- `PREVIOUS_RESULTS_SYNTHESIS.md`
- `EXPERIMENT_2_1_RESULTS.md`
- `EXPERIMENT_2_2_RESULTS.md`
- `EXPERIMENT_2_5_RESULTS.md`
- `LEARNING_STAGE_INTERACTIONS.md`
- `INFORMATION_MATCHED_INFERENCE.md`
- `COMPETING_EXPLANATIONS.md`
- `THEORETICAL_SYNTHESIS.md`
- `NOVEL_PREDICTIONS.md`
- `RECOMMENDED_NEXT_EXPERIMENTS.md`
- `COMPUTATIONAL_MANIFEST.md`

Include:

- Representation matrices.
- Probe predictions and evaluation splits.
- Intermediate context representations.
- Analytic and hybrid inference predictions.
- Item-level behavioral predictions.
- Interaction estimates and uncertainty intervals.
- Model checkpoints.
- Publication-quality figures and machine-readable source tables.
- Reproducibility manifests.
- RED/GREEN test evidence.

## Required figures

1. Environmental statistics and learned representational geometry.
2. Information accessibility across representation conditions.
3. Learning trajectories from existing ISC checkpoints.
4. Raw, PCA, SVD and ISC representation comparisons.
5. Downstream context inference across frozen representations.
6. Exact Bayesian, hybrid and native inference comparisons.
7. Localization of context identification versus query application.
8. Four-cell semantic-learning × context-learning interaction.
9. Information-matched analytic versus learned compensation.
10. Diagnostic novel behavioral predictions.

## Scientific reporting requirement

Each experimental report must explain:

1. What question the experiment answers.
2. Why that question matters for the larger theory.
3. What competing explanations predict.
4. What actually happened.
5. What computational explanation accounts for the result.
6. What alternative explanations remain.
7. Which theoretical claims are weakened or supported.
8. What new prediction follows.

Do not substitute generic conclusions or repeated performance tables for scientific analysis.

---

# 9. Constraints

- No new semantic feature collection.
- No paid API calls.
- No new human or LLM behavioral data.
- No training-duration extensions.
- No broad architecture search.
- No alternative pooling architectures in this stage.
- No new large-scale feature-space randomizations.
- No human-outcome-based model or parameter selection.
- No modification of historical results.
- Preserve all scientific and computational artifacts.

Commit and push the completed results.

Stop after this stage and recommend subsequent experiments based on the evidence.

---

# 10. Scientific success criterion

This stage succeeds if we can explain what semantic representation learning and context learning contribute individually and jointly to cognitive behavior.

In particular, we want to determine whether the apparent ability of learned systems to compensate for degraded information arises from:

- Access to multiple information sources.
- Statistical compression.
- Task-dependent semantic organization.
- Learned context inference.
- Context-dependent integration.
- Behavioral decision computation.

The strongest outcome would be a computational explanation that predicts when preserving one form of knowledge can compensate for limitations in another.

Success does not require ISC-CI to outperform the alternative mechanisms.

A simpler mechanism that explains the same behavior would be a substantive theoretical finding.

The overarching objective remains a predictive account of how the statistical structure of experience interacts with computational mechanisms to produce cognition.