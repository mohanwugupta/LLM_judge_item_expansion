# Implementation Command: Causal Manipulations of Semantic Environments

Implement the next stage of the Statistical and Computational Foundations of Semantic Cognition PRD, building on the completed Experiments 1.1, 1.2, and 2.3.

Use commit `9809e63f08c2ef1d2889ea4b04039ae372e612df` or its latest verified descendant as the starting point.

Implement two experimental programs:

- Experiment A: Context inventory composition and informativeness (PRD Experiment 1.5, incorporating elements of 1.4).
- Experiment B: Hierarchical statistical randomization (PRD Experiment 1.3).

Do not automatically proceed to architecture interventions, new feature collection, or human or LLM behavioral experiments.

## 1. Overarching scientific objective

Develop a predictive theory of how the statistical structure of semantic experience interacts with computational mechanisms to produce particular forms of cognition.

Our previous experiments established three important observations:

1. Exact Bayesian inference reproduces the approximate magnitude of the V6 versus randomized V6 behavioral gap.
2. Unified human semantic features improve conventional similarity predictions under exact Bayesian inference but impair predictions under ISC-CI.
3. ISC-CI sometimes produces better context-sensitive behavioral predictions than exact Bayesian inference.

These observations suggest that environmental structure and learned computation make different contributions to cognitive behavior.

The objective of this stage is to move from descriptive comparisons to controlled causal interventions.

For every manipulated environment, evaluate:

- What statistical information the environment contains.
- What experience distribution the environment generates.
- What predictions follow from exact Bayesian inference.
- What predictions emerge through neural learning.
- How both mechanisms correspond to human behavior.

The scientific objective is not to maximize behavioral prediction scores. It is to identify explanatory principles that generalize across environments and mechanisms.

---

# EXPERIMENT A: What makes a semantic context useful?

## A.1 Immediate scientific question

Why does the original human ISC-CI context inventory support better learned similarity predictions than the unified human semantic inventory, despite the unified inventory supporting better exact Bayesian similarity predictions?

## A.2 Higher-level theoretical question

Which properties of semantic experience determine whether a learning mechanism can successfully acquire and use the information available in its environment?

This experiment tests whether the usefulness of semantic knowledge depends on its organization, contextual composition, redundancy, and learnability rather than simply its amount.

## A.3 Motivation

The existing results establish the following:

| Measure | Original human contexts | Unified human contexts |
|---|---:|---:|
| Actual historical context inventory | 385 | 1,528 |
| Nominal episodes per context | 1,064 | 268 |
| Exact Bayesian similarity correlation | .558 | .668 |
| ISC-CI similarity correlation | .580 | .528 |
| Context-posterior entropy, common228 | 3.354 bits | 5.799 bits |
| Query-membership entropy, common228 | .244 bits | .160 bits |
| Prevalence-standardized cross-category feature fraction | .585 | .254 |

These results motivate several competing explanations. They do not yet establish which explanation is correct.

## A.4 Competing hypotheses

### H-A1: Exposure and inventory-size account

The larger unified inventory allocates fewer training episodes to each context and introduces greater competition among context labels.

Prediction: reducing the unified inventory to the size of the original inventory should reduce the learned-versus-exact discrepancy.

### H-A2: Semantic organization account

The original context inventory contains properties that organize concepts more usefully for flexible inference.

Prediction: original contexts should retain a behavioral advantage after matching inventory size and feature prevalence.

### H-A3: Cross-category structure account

Contexts connecting concepts across taxonomic categories provide useful information for flexible cognition.

Prediction: enriching cross-category contexts should selectively improve context-dependent inference relative to prevalence-matched controls.

### H-A4: Context informativeness account

Some context inventories generate experiences that make relevant information easier to identify and use.

Prediction: inventories constructed using sampler-correct informativeness measures should produce systematic changes in learned inference.

### H-A5: Mechanism-dependent account

The same context inventory may be useful under one inference mechanism but difficult to exploit under another.

Prediction: environmental manipulations should produce different behavioral effects under exact Bayesian inference and ISC-CI.

## A.5 Experimental domain

Use the verified common 228-object domain.

Determine the number of eligible original ISC-CI contexts on this domain using the established minimum-four-object eligibility rule.

Experiment 1.1 identified 325 eligible contexts. Verify this against the frozen artifacts.

Use the same frozen human ISC encoder within every matched comparison.

Use existing encoder checkpoints rather than retraining ISC.

Before interpreting the new interventions, establish whether the original-versus-unified Bayesian/neural reversal persists on this common domain with the identical frozen encoder.

The previously observed reversal was obtained using historical 293-object training inventories. Do not assume it automatically generalizes to the new common-domain experiment.

## A.6 Experimental conditions

Construct the following context inventories.

| Condition | Context selection |
|---|---|
| A0 — Original | Original eligible human ISC-CI context inventory |
| A1 — Unified full | All eligible unified human semantic features |
| A2 — Random matched | Random sample of K unified contexts |
| A3 — Prevalence matched | K unified contexts matched to the original prevalence distribution |
| A4 — Cross-category enriched | K unified contexts with elevated cross-category coverage, matched on prevalence |
| A5 — Cross-category depleted | K unified contexts with reduced cross-category coverage, matched on prevalence |
| A6 — High context identifiability | K contexts selected to reduce uncertainty about context identity |
| A7 — Low context identifiability | K contexts selected to increase uncertainty about context identity |
| A8 — High query informativeness | K contexts selected to increase information about query membership |
| A9 — Low query informativeness | K contexts selected to decrease information about query membership |

K is the verified number of eligible original contexts.

A0 and A1 are reference conditions.

A2 and A3 establish the contribution of inventory size and prevalence.

A4 and A5 test cross-category organization.

A6–A9 test whether identifying contexts and predicting additional context members require different environmental properties.

Construct and evaluate A0–A5 first. Proceed to A6–A9 only after validating the informativeness selection procedure and its computational feasibility.

## A.7 Context inventory matching

Where appropriate, match conditions on:

- Number of context labels.
- Feature prevalence distribution.
- Object-level context coverage.
- Context membership counts.
- Semantic composition where verified labels are available.
- Duplicate context memberships.
- Effective number of distinct membership patterns.

Some properties cannot be matched exactly while manipulating others. Document these tradeoffs explicitly.

Do not invent semantic categories for the original human numerical task labels.

Preserve actual feature membership assignments. This experiment selects existing columns rather than editing their semantic content.

Generate multiple independently selected inventories for stochastic selection conditions.

## A.8 Define context informativeness mathematically

Reuse the sampler-correct Bayesian framework from Experiments 1.2 and 2.3.

Separately characterize:

### Context identification

- Prior context entropy.
- Expected posterior context entropy.
- Expected context information gain.
- Effective number of posterior hypotheses.
- Entropy over unique context membership groups.

### Query prediction

- Prior query-membership uncertainty.
- Expected posterior query-membership uncertainty.
- Expected reduction in query-membership uncertainty following support observations.
- Positive and negative query predictability.
- Context-dependent changes in query rankings.

Do not treat low posterior entropy as automatically indicating useful semantic information.

An inventory can produce low uncertainty simply because it contains very few hypotheses or provides little meaningful generalization.

Account for baseline prevalence, prior entropy, duplicate labels, coverage, and support-set difficulty.

Context informativeness is a property of the complete inventory and its sampling distribution. Recompute it after inventory selection.

Do not select features using human behavioral prediction scores.

## A.9 Offline manipulation validation

Before neural training, evaluate every candidate inventory using:

- Experiment 1.1 feature-space characterization.
- Experiment 1.2 analytic experience distributions.
- Experiment 2.3 exact Bayesian inference.
- Raw and prevalence-weighted feature-overlap models.

Increase the precision of the previous entropy estimates. Use exact computation where feasible and larger Monte Carlo samples with uncertainty estimates otherwise.

Demonstrate that each intended manipulation produces a meaningful change in the target property while adequately preserving its specified controls.

Freeze matching tolerances and selection criteria before examining human behavioral performance.

Reject invalid manipulations rather than training models on environments that cannot answer the intended question.

## A.10 Neural training

Train ISC-CI using the validated context inventories.

Hold constant:

- Frozen ISC encoder within matched comparisons.
- Object inventory.
- Context and dependent layer widths.
- Training objectives.
- Query sampling.
- Support sampling and padding.
- Optimizer.
- Total training episodes.
- Behavioral scoring.

Use the existing ISC-CI400 reference protocol:

- 400 epochs.
- 1,024 episodes per epoch.
- 409,600 total episodes.
- Context width 128.
- Context-dependent width 128.
- Learning rate .001.
- Batch size 128.
- Seeds 0, 1, 2, and 3 for replicated primary comparisons.

Do not extend training duration.

Reuse reference checkpoints if and only if encoder, context matrix, sampler, and training configuration hashes match exactly.

## A.11 Primary analyses

For each environment and computational mechanism, measure:

1. Human similarity prediction.
2. Human property-induction prediction.
3. Similarity asymmetry.
4. Multi-alternative context effects.
5. Context-dependent nonmonotonicity.
6. Thematic reasoning, using continuous item-level predictions.
7. Context posterior KL divergence.
8. Excess query Brier loss and log loss.
9. Context and query calibration.
10. Coverage of supported inference trials.

The main outcome is the environment × mechanism interaction, not an overall performance ranking.

### Diagnostic comparisons

| Comparison | Scientific interpretation |
|---|---|
| A1 versus A2 | Contribution of inventory reduction under fixed total exposure |
| A2 versus A3 | Contribution of context prevalence |
| A0 versus A3 | Residual original-context advantage |
| A4 versus A5 | Contribution of cross-category organization |
| A6 versus A7 | Contribution of context identifiability |
| A8 versus A9 | Contribution of query informativeness |
| Bayesian versus ISC-CI across conditions | Mechanism-dependent effects of semantic organization |

Inventory reduction jointly changes context count, exposure allocation, and the hypothesis space. Do not describe A1 versus A2 as a pure manipulation of exposure.

## A.12 Theoretical predictions

If inventory reduction closes the neural performance gap without a corresponding Bayesian improvement, learning constraints become a stronger explanation.

If cross-category enrichment improves both mechanisms, the effect may arise directly from the available environmental information.

If cross-category enrichment selectively benefits ISC-CI, this suggests that learned context representations exploit that structure differently.

If query informativeness predicts behavioral improvement but context identifiability does not, the ability to predict relevant objects may matter more than identifying the generating context label.

If none of the matched inventory manipulations explain the original advantage, additional semantic or computational properties must be investigated.

## A.13 Replication

Once the primary human-context comparisons are complete, evaluate whether the same selection principles generalize to V6 and NOVA.

Begin with offline Bayesian comparisons.

Replicate the most theoretically diagnostic conditions using frozen V6 and NOVA encoders.

Select replication conditions based on intervention validity and scientific relevance, not because they achieve the best behavioral scores.

---

# EXPERIMENT B: Which statistical properties explain the value of semantic knowledge?

## B.1 Immediate scientific question

Which statistical relationships account for the behavioral advantage of actual V6 over margin-matched randomized V6?

## B.2 Higher-level theoretical question

Which properties of semantic environments are sufficient to produce particular cognitive phenomena, and which computational mechanisms exploit those properties?

This experiment extends Rogers and McClelland's work on coherent covariation by systematically isolating statistical properties within realistic semantic feature inventories.

## B.3 Motivation

The preceding experiments found:

- Identical object-level and feature-level margins between actual and randomized V6.
- Comparable global agreement with Leuven raw feature-norm geometry.
- Substantial differences in category-conditioned covariance.
- Greater feature redundancy in actual V6.
- Differences in experienced positive support co-occurrence.
- Limited evidence that irreducible three-way feature dependence explains the behavioral gap.

Most importantly:

| Behavioral gap: actual minus randomized V6 | Bayesian inference | ISC-CI |
|---|---:|---:|
| Similarity | +.194 | +.207 |
| Induction | +.250 | +.228 |

The approximate recovery of the neural behavioral gap under exact Bayesian inference indicates that meaningful differences already exist in the environmental information.

The next objective is to identify those differences causally.

## B.4 Competing hypotheses

### H-B1: Category-conditioned structure

The behavioral advantage arises from local statistical relationships within and across semantic categories.

Prediction: category-constrained randomization should preserve more behavioral structure than margin-only randomization.

### H-B2: Pairwise feature structure

The advantage depends on particular feature–feature covariance relationships.

Prediction: preserving selected pairwise feature statistics should recover additional behavior beyond category-conditioned margins.

### H-B3: Experienced object relationships

The advantage depends on the object co-occurrence distributions generated by context sampling rather than raw feature covariance alone.

Prediction: preserving sampler-induced object co-occurrence should recover context-dependent behavioral predictions more effectively than preserving raw cosine geometry alone.

### H-B4: Redundancy and coherent feature organization

Actual semantic environments contain overlapping properties that provide converging evidence for meaningful relationships.

Prediction: preserving or restoring redundancy should improve particular behavioral predictions beyond marginal constraints.

### H-B5: Irreducible higher-order dependencies

The relevant behavior depends on information not recoverable from the controlled lower-order statistics.

Prediction: behavioral differences should persist after validated lower-order matching and should diminish when the relevant higher-order information is restored.

This is currently a lower-priority hypothesis because the preceding characterization did not provide strong evidence for it.

## B.5 Primary feature environment

Use actual V6 and the existing constrained randomized V6 environment as references.

Preserve:

- Original V5 positive assignments.
- Frozen object identities.
- Feature identities.
- Semantic-task assignments.
- Existing K10 candidate constraints.
- Structural zeros outside the permitted completion domain.

Randomization must operate only on eligible completion assignments.

Use the matched 277-object domain for ISC training and the nested 228-object domain for ISC-CI.

Where feasible, preserve margins within the nested 228-object domain and its complement, so that restricting the manipulated matrix does not inadvertently alter context eligibility or feature prevalence.

Document any constraints that cannot be satisfied simultaneously.

## B.6 Hierarchical null environments

Construct the following increasingly constrained randomization conditions.

| Condition | Preserved statistical information |
|---|---|
| B0 — Actual | Original V6 semantic assignments |
| B1 — Margin null | Object and feature margins |
| B2 — Category null | Margins and category-conditioned feature prevalence |
| B3-F — Feature-pair null | B2 plus selected feature–feature covariance relationships |
| B3-O — Object-pair null | B2 plus selected object–object relationships induced by context sampling |
| B4-R — Redundancy-controlled null | Lower-order constraints plus selected redundancy statistics |
| B5 — Higher-order null | Lower-order constraints plus selected higher-order dependencies, conditional on feasibility |

The B3-F and B3-O conditions are separate branches. Feature covariance and experienced object co-occurrence are not interchangeable.

Complete B1 and B2 first.

Implement feasibility studies for B3-F, B3-O, and B4-R.

Do not proceed automatically to B5. A scientifically interpretable higher-order experiment requires successful lower-order matching and sufficient remaining freedom to manipulate higher-order structure.

## B.7 Statistical randomization requirements

Use appropriate constrained randomization methods, including:

- Degree-preserving binary swaps.
- Category-constrained swaps.
- Constrained optimization.
- Simulated annealing or other justified approaches.

For each generated matrix, measure:

- Object and feature margin preservation.
- Category-conditioned prevalence.
- Within-category feature covariance.
- Global feature covariance.
- Raw object geometry.
- Sampler-induced support co-occurrence.
- Positive co-membership statistics.
- Feature redundancy.
- Duplicate membership patterns.
- Effective dimensionality.
- Context eligibility.
- Higher-order information.
- Number and proportion of changed assignments.

Preserving category-conditioned feature prevalence does not guarantee preservation of category-conditioned covariance. Measure both separately.

Do not interpret a high global rank correlation as exact pairwise matching.

Quantify deviations using multiple appropriate metrics, including entry-level errors and prevalence-stratified analyses.

A matrix that is nearly identical to actual V6 is not an informative randomized control.

Document mixing diagnostics, residual structure, feasible swap counts, and differences across independently generated matrices.

## B.8 Synthetic validation

Before applying constrained randomization to realistic feature matrices, validate the procedures using synthetic environments with known structure.

Include:

1. Independent features.
2. Coherent pairwise dependencies.
3. Category-conditioned dependencies.
4. Irreducible higher-order dependencies.
5. Controlled redundancy.

Verify that the intervention procedures preserve and disrupt the intended statistics.

If a constrained realistic null cannot adequately change the target property without changing competing properties, report the feasibility limitation.

Do not use an invalid statistical intervention to draw a theoretical conclusion.

## B.9 Bayesian-first evaluation

This is a required addition to the original PRD.

Evaluate all statistically valid null environments using exact Bayesian inference before training neural models.

For each randomization family, determine:

- Whether the manipulation changes human behavioral predictions.
- Whether preserving a particular statistical property recovers the actual-V6 behavioral advantage.
- Whether recovery differs across similarity, induction, and context-sensitive tasks.
- Whether the change is associated with raw geometry, experienced co-occurrence, context ambiguity, or another measured property.

Compare against raw and weighted feature-overlap models.

Freeze the primary neural-training conditions using manipulation validity and theoretical coverage, not favorable Bayesian correlations with human behavior.

Do not treat an exploratory Bayesian screen as independent confirmation of subsequent neural results on the same human items.

## B.10 Neural localization experiments

For the primary validated null families, separately manipulate the two learning stages.

### Condition B-ISC

Train ISC40 on the manipulated semantic environment.

Keep the ISC-CI context membership matrix fixed to actual V6.

Question: Does the manipulated statistical property change semantic representation learning?

### Condition B-CI

Keep the actual V6 ISC encoder frozen.

Train ISC-CI400 on the manipulated context environment.

Question: Does the manipulated statistical property change context learning and inference?

### Condition B-BOTH

Train ISC40 and ISC-CI400 on the corresponding manipulated environment.

Question: How do the effects of semantic learning and context learning combine?

Use existing exact-match reference checkpoints.

Preserve the reference architecture, training objectives, and training durations.

The primary localization comparison should use B1 and B2. Extend to the other statistically valid null families only after reviewing computational feasibility.

## B.11 Replication requirements

Generate at least five independent candidate null matrices for each primary intervention family.

Validate their statistical constraints before behavioral evaluation.

Use at least three independent matrix draws for replicated primary contrasts.

Use paired network seeds 0, 1, 2, and 3.

Randomized matrices and network seeds are different experimental units. Account for both when estimating uncertainty.

Do not treat repeated training on one randomized matrix as independent evidence about the environmental manipulation.

## B.12 Primary theoretical analyses

Estimate:

1. Statistical structure preserved by each intervention.
2. Behavioral recovery under exact Bayesian inference.
3. Behavioral recovery under static feature models.
4. Behavioral recovery under ISC-CI.
5. Changes in learned ISC geometry.
6. Context posterior divergence.
7. Query-prediction deviations from exact inference.
8. Environment × mechanism interactions.
9. Environment × learning-stage interactions.
10. Task-specific effects.

Quantify recovery of the actual-versus-random gap using absolute effect sizes and paired uncertainty intervals.

Do not interpret a recovery ratio as a uniquely identified causal percentage.

Use equivalence margins when claiming that a constrained null recovers actual-environment behavior.

## B.13 Competing theoretical outcomes

| Result | Interpretation |
|---|---|
| Category preservation recovers behavior | Local category structure is a candidate explanatory property. |
| Pairwise preservation recovers additional behavior | Specific pairwise relationships contribute beyond marginal organization. |
| Experienced co-occurrence preservation selectively recovers induction | Context-generated experience may be more informative than raw semantic geometry. |
| Bayesian recovery occurs without neural recovery | The information remains available but the learner does not exploit it effectively. |
| Neural recovery exceeds Bayesian recovery | Learning may introduce an additional useful inductive bias. |
| ISC-only manipulation changes behavior | Representation learning is an explanatory pathway. |
| CI-only manipulation changes behavior | Context experience and inference are explanatory pathways. |
| Behavioral gaps remain after validated lower-order matching | More complex structure becomes a stronger candidate explanation. |

Every interpretation must be conditional on the statistical properties actually preserved and manipulated.

---

# 2. Integrated theoretical analysis

The central scientific contribution of these experiments is the comparison between environmental information and learned computation.

For each primary intervention, construct a report containing:

- Statistical change to the semantic environment.
- Change in the induced experience distribution.
- Change in exact Bayesian predictions.
- Change in learned ISC representations.
- Change in ISC-CI predictions.
- Change in agreement with human behavior.
- Evidence supporting each competing explanation.
- Evidence contradicting each explanation.
- Remaining uncertainties.

Organize the final synthesis around three questions.

## Question 1: What information matters?

Which statistical properties of semantic environments produce meaningful changes in cognitive predictions?

## Question 2: What does learning contribute?

When does learning exploit available information, fail to exploit it, or produce useful departures from exact inference?

## Question 3: Which properties matter for which behaviors?

Do conventional similarity, induction, asymmetric similarity, and context-dependent judgments require different statistical information or computational mechanisms?

Identify candidate general principles that could explain results across more than one feature environment.

Do not conclude that human cognition necessarily uses the tested mechanism solely because that mechanism predicts human behavioral data.

---

# 3. Generate novel behavioral predictions

Use the validated environmental manipulations to generate novel predictions about human and potentially LLM cognition.

Prioritize predictions in which competing mechanisms disagree about the consequences of changing semantic experience.

For example:

- Two environments preserve raw similarity but induce different patterns of contextual inference.
- Cross-category context exposure changes induction without substantially changing conventional similarity.
- Increasing context ambiguity benefits exact inference but impairs learned inference.
- Preserving category structure restores particular behavioral effects despite substantial changes in feature assignments.
- Identifying a context becomes easier without improving predictions about its members.

For each prediction, provide:

- The proposed environmental manipulation.
- Stimuli or synthetic learning environment.
- Statistical properties held constant.
- Predicted outcomes under competing models.
- Theoretical rationale.
- Potential human experimental procedure.
- Potential LLM evaluation procedure.
- Falsification criterion.

Screen candidate stimuli for semantic plausibility and feature-assignment artifacts.

Evaluate prediction robustness across independent environments and network seeds rather than selecting extreme disagreements from a single checkpoint.

Do not collect new behavioral responses.

---

# 4. Execution stages

## Stage 0 — Preparation

- Review the PRD, literature review, and preceding experiment reports.
- Freeze hypotheses, primary metrics, statistical controls, and reference configurations.
- Verify source hashes and checkpoint reuse.
- Establish RED tests before implementing new components.

## Stage 1 — Context inventory feasibility

- Construct and validate A0–A5.
- Characterize their experience distributions.
- Evaluate exact Bayesian predictions.
- Investigate feasibility of A6–A9.

## Stage 2 — Constrained randomization feasibility

- Construct independent B1 and B2 environments.
- Validate all statistical constraints.
- Evaluate exact Bayesian and static-model predictions.
- Investigate B3-F, B3-O, and B4-R feasibility.

## Stage 3 — Primary neural experiments

- Train matched context-inventory models.
- Train the ISC-only, CI-only, and combined primary randomization conditions.
- Replicate prespecified primary contrasts.
- Reuse checkpoints wherever possible.

## Stage 4 — Conditional extensions

Proceed to informativeness selection, pairwise-preserving nulls, or redundancy interventions only where the statistical manipulations are validated and computationally feasible.

Do not launch every possible factorial combination.

Do not proceed automatically to higher-order intervention B5.

## Stage 5 — Scientific synthesis

- Analyze all primary results.
- Evaluate competing explanations.
- Identify generalizable findings and failures.
- Generate novel predictions.
- Recommend the next mechanistic experiments.

Stop at the completion of this stage.

---

# 5. Statistical requirements

- Use the same human behavioral items for all primary paired comparisons.
- Report available-item coverage separately.
- Preserve original-paper scoring.
- Report continuous predictions alongside directional agreement.
- Include constant-response baselines.
- Use paired uncertainty estimates across behavioral items, matrix draws, and network seeds.
- Keep deterministic Bayesian predictions as single deterministic predictions.
- Account for multiple comparisons within prespecified confirmatory families.
- Do not infer equivalence from nonsignificant results.
- Clearly separate exploratory results from replicated primary comparisons.
- Report interactions directly rather than relying on differences in individual significance tests.
- Retain negative findings and unsuccessful manipulation attempts.

For context effects and thematic reasoning, report item-level behavior alongside original directional statistics. The small context-effect sample and substantial thematic response imbalance limit strong theoretical claims based on directional agreement alone.

---

# 6. Engineering requirements

Create a new versioned study directory.

Reuse the existing:

- Feature-space characterization framework.
- Analytic experience-distribution framework.
- Bayesian inference implementation.
- ISC40 training infrastructure.
- ISC-CI400 training infrastructure.
- Existing checkpoint registry.
- Original behavioral scoring.
- Paired statistical analysis infrastructure.

Before launching training, produce an explicit run manifest listing:

- Every planned fit.
- Reused checkpoints.
- Independent matrix draws.
- Network seeds.
- Primary and supplementary comparisons.
- Estimated computational requirements.
- Expected scientific purpose of each fit.

Use TDD and record RED/GREEN evidence.

Required tests include:

- Frozen matrix integrity.
- Inventory size and prevalence matching.
- Cross-category enrichment validity.
- Context informativeness selection.
- Analytic sampler consistency.
- Constrained randomization invariants.
- Nested object-domain preservation.
- Pairwise matching diagnostics.
- Independent matrix generation.
- Bayesian posterior validity.
- Frozen encoder preservation.
- Reference scorer parity.
- Paired statistical analysis.
- Resume and reproducibility integrity.

No paid API calls, feature collection, architecture changes, or training-duration extensions are permitted.

---

# 7. Required deliverables

Produce:

- `SCIENTIFIC_SPECIFICATION.md`
- `EXPERIMENT_A_RESULTS.md`
- `EXPERIMENT_B_RESULTS.md`
- `INTERVENTION_VALIDATION.md`
- `BAYESIAN_NEURAL_COMPARISONS.md`
- `COMPETING_EXPLANATIONS.md`
- `THEORETICAL_SYNTHESIS.md`
- `NOVEL_PREDICTIONS.md`
- `RECOMMENDED_NEXT_EXPERIMENTS.md`
- `COMPUTATIONAL_MANIFEST.md`
- Generated feature matrices and inventory selections.
- Complete manipulation diagnostics.
- Analytic experience statistics.
- Item-level Bayesian and neural predictions.
- Statistical contrast tables.
- Model checkpoints.
- Reproducibility manifests.
- Publication-quality figures with machine-readable source tables.
- RED/GREEN test evidence.

Each experimental report must begin with its immediate scientific question and higher-level theoretical purpose.

Each report must conclude with what the results establish, what they rule out, what remains unresolved, and which experiment could adjudicate the remaining explanations.

Commit and push the completed results to the repository.

---

# 8. Final scientific success criterion

This stage is successful if it identifies validated statistical interventions that explain why particular semantic environments produce different cognitive predictions.

It must also establish whether the effects arise directly from environmental information, depend on learned computation, or reflect an interaction between the two.

Success does not require improved ISC-CI performance.

A theoretically informative failure is a successful scientific result.

The overarching objective remains a predictive account of how the structure of experience interacts with computational mechanisms to produce cognition.