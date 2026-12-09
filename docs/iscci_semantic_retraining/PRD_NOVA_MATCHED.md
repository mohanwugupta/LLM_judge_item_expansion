# PRD: NOVA-Trained ISC and ISC-CI — Identifying the Semantic Foundations of Human Cognition

## 1. Scientific objective

Determine whether training ISC and ISC-CI on a richer, exhaustively verified semantic feature space improves the models' ability to reproduce human cognitive phenomena.

Our ultimate goal is to develop an automated procedure for constructing semantic feature spaces for arbitrary words, enabling computational modeling of phenomena that extend beyond existing human semantic norms.

Our V6 experiments demonstrated that recovering missing object–feature associations improves similarity and induction predictions but substantially degrades thematic reasoning. NOVA provides an opportunity to investigate whether a feature space with substantially richer cross-category relationships resolves these limitations.

Beyond evaluating NOVA as an alternative training dataset, we aim to identify which statistical properties and types of semantic information are necessary to reproduce different cognitive phenomena.

## 2. Reference materials

### NOVA

Suresh et al. (2026). *AI-Enhanced Semantic Feature Norms for 786 Concepts*. Topics in Cognitive Science.

Paper: https://doi.org/10.1111/tops.70037

Repository: https://github.com/Knowledge-and-Concepts-Lab/llm-norms-cogsci2025

Available dataset: `verified_matrix_cogsci2025.parquet` or corresponding CSV.

### Existing project

Use the current repository and the completed V6 follow-up experiments at commit `50d0dc0fc54ad5e6a846f3a9a07585ad82879ade` as the starting reference.

Reuse the existing ISC40 → ISC-CI400 training infrastructure, human behavioral datasets, semantic-task classification procedure, evaluation methods, and historical model checkpoints.

## 3. Current motivation

The previous NOVA comparison identified 277 conservatively matched objects across the original ISC and NOVA inventories.

| Feature-space property | Leuven | V6-K10 | NOVA |
|---|---:|---:|---:|
| Density | 4.39% | 1.77% | 10.44% |
| Singleton features | 11.2% | 35.6% | 10.2% |
| Effective dimensionality | 21.6 | 52.3 | 25.4 |
| Within-category cosine similarity | .669 | .404 | .553 |
| Between-category cosine similarity | .046 | .017 | .278 |

NOVA's feature space contains substantially more cross-category overlap. Whether this information produces better learned semantic representations or improves ISC-CI behavioral predictions remains unknown.

### Primary research questions

1. Can NOVA-trained ISC and ISC-CI reproduce human cognitive behavior as well as or better than Leuven-trained models?
2. Does NOVA recover thematic reasoning while maintaining strong similarity and induction predictions?
3. Which properties of NOVA's feature space contribute to its behavioral predictions?
4. Can these properties guide the construction of improved LLM-generated semantic feature spaces?

---

# Phase 1: Dataset preparation

## 4. Establish a matched object inventory

Download and hash the original NOVA feature matrix.

Audit the discrepancy between the 786 concepts reported in the paper and the 787 rows in the published dataset.

Reuse the existing conservative 277-object mapping. Independently verify that the mapping is consistent with the original ISC object identities and auxiliary training targets.

Pay particular attention to polysemous concepts, such as *plane*, where identical words may refer to different objects.

### Primary matched-domain experiment

Use the same conservatively matched object inventory for all feature sources:

- Human Leuven.
- V5-NLI.
- V6-K10.
- Randomized V6-K10.
- NOVA.

Remove feature columns that have no positive assignments within the matched domain. Do not remove features based on human behavioral outcomes.

For ISC-CI training, construct a common projection using verified mappings to the original ISC-CI inventory. Do not assume that all 277 ISC objects belong to the original 293-row ISC-CI domain.

### Behavioral evaluation coverage

Before training, determine which original behavioral items remain evaluable.

An item is eligible only if all required stimulus, support, and query objects are available.

Report:

- Number of retained items per dataset.
- Number and percentage of excluded items.
- Reasons for exclusions.
- Human judgment distributions on retained versus excluded items.
- Existing historical model performance restricted to the identical retained items.

Freeze the evaluation subset before examining new model results.

Do not impute missing stimuli or silently substitute synonyms.

## 5. Assign NOVA semantic-task labels

Assign NOVA features to the original 33 ISC semantic-task categories using the existing automated classification procedure.

### Requirements

1. Reuse existing exact-description classifications where semantically valid.
2. Preserve feature wording, negation, modality, frequency, and specificity.
3. Identify features that require new classification.
4. Use the established classification and adjudication procedure for unresolved features.
5. Preserve uncertain classifications, out-of-taxonomy flags, and classifier disagreements.
6. Do not silently introduce new semantic-task categories.

Produce a classification feasibility report before making paid calls.

Report the number of reusable labels, unresolved labels, expected API expenditure, conservative budget bound, and proposed collection protocol.

Paid classification requires separate authorization.

Do not perform additional feature generation or applicability verification.

---

# Phase 2: Matched ISC and ISC-CI training

## 6. Experimental conditions

Train the following feature-source conditions on the matched object domain.

| Condition | Feature source |
|---|---|
| Human | Original Leuven semantic features |
| V5 | NLI-consolidated Luna features |
| V6 | K10 applicability-completed Luna features |
| V6-Random | Margin-matched randomized K10 completion |
| NOVA | Published AI-enhanced semantic features |

The primary experiment compares feature sources under identical learning procedures and object coverage.

Historical full-domain models remain additional reference conditions, but their training domains differ.

## 7. Stage 1 — ISC training

Train each condition using:

- Four paired random seeds.
- 40 training epochs.
- Original ISC architecture and learning objective.
- Original 64-dimensional semantic hub.
- Original 33 semantic-task categories.
- Original auxiliary task definitions and targets, restricted to the matched objects.
- Identical optimizer, learning rate, batch size, and training protocol.

Object-dependent input and output dimensions must be adapted to the common object inventory consistently across conditions.

Do not change the learning architecture or feature weighting in the primary comparison.

### Save checkpoints

Save semantic checkpoints at epochs 5, 10, 20, 30, and 40, including optimizer and RNG state.

These checkpoints will support analyses of how feature structure is transformed during learning.

### Evaluate

- Training loss.
- Semantic precision and recall.
- Auxiliary task performance.
- Learned semantic hub geometry.
- Agreement with human similarity triplets.
- Original ISC control-learning experiments where sufficient stimulus coverage exists.
- Within-category and cross-category representational structure.
- Effective dimensionality across training.

Compare raw feature geometry with learned hub geometry. Determine whether NOVA's richer feature structure survives semantic learning.

## 8. Stage 2 — ISC-CI training

Transfer frozen epoch-40 ISC embeddings into ISC-CI.

For each feature-source condition, train two variants:

### Filtered

Retain semantic context features applicable to at least four objects in the matched ISC-CI training inventory.

For the Leuven condition, preserve the original human-rater eligibility rules where applicable.

### Unfiltered

Retain all eligible nonempty context features using the established capped-support sampler.

### Training settings

- Four paired seeds.
- 128-dimensional context and context-dependent layers.
- 400 epochs.
- Original optimizer, learning objective, episode structure, support sampling, and padding.
- Original scoring procedures.

Keep training exposure constant in the primary experiment. Report differences in context inventory size, episodes per feature, feature prevalence, and effective support size.

Do not interpret fixed training duration as equivalent exposure per feature.

### Total primary training workload

- 20 ISC fits.
- 40 ISC-CI fits.
- Additional control-learning simulations where applicable.

Run one seed per condition as an engineering smoke test. Complete all four paired seeds after confirming correct execution and scorer parity, regardless of whether the preliminary behavioral results are favorable.

---

# Phase 3: Cognitive and representational evaluation

## 9. Human behavioral predictions

Evaluate all original ISC-CI task families on the frozen common item subset.

| Task family | Primary question |
|---|---|
| Similarity | Does the model recover human similarity judgments? |
| Induction | Does it recover human property generalization? |
| Asymmetry | Does it reproduce directional differences in inference? |
| Context effects | Does it adapt generalization to the inferred context? |
| Thematic reasoning | Does it recover relationships beyond taxonomic similarity? |
| Nonmonotonicity | Does it reproduce cases where additional evidence weakens induction? |

Preserve original paper statistics and report supplementary measures separately.

For thematic reasoning, examine continuous argument-score differences and overall argument preference in addition to directional agreement. The original thematic dataset is highly imbalanced in its human-preferred argument direction.

Where appropriate, separately evaluate the original qualitative simulation phenomena.

### Comparisons

Report:

- Performance for every individual dataset.
- Descriptive aggregate similarity and induction correlations.
- Paired item/seed bootstrap confidence intervals.
- NOVA versus Leuven.
- NOVA versus V6.
- NOVA versus randomized V6.
- Filtered versus unfiltered conditions.

Do not treat overlapping confidence intervals or nonsignificant differences as evidence of equivalence.

## 10. Representation analysis

Evaluate the pipeline at three levels:

1. Raw semantic feature matrices.
2. Learned ISC semantic representations.
3. ISC-CI context and context-dependent representations.

At each applicable level, quantify:

- Object RDM agreement.
- Within-category and between-category similarity.
- Effective dimensionality.
- Feature prevalence and covariance.
- Context-dependent changes in object relationships.
- Membership prediction.
- Feature generalization from support to query objects.

Determine which representational properties survive training and which are lost or amplified.

Relate these changes to differences in human behavioral prediction without treating descriptive correlations as causal evidence.

---

# Phase 4: Identify which semantic information matters

## 11. NOVA feature-space ablations

The objective is to identify which properties of NOVA contribute to cognitive behavior.

All ablations must reuse existing NOVA feature assignments. No additional LLM calls are required.

Prespecify sampling procedures and ablation rules before examining their behavioral effects.

### Experiment A: Density ablation

Randomly remove positive NOVA associations to create progressively sparser feature spaces.

Target:

- 100% of original positive associations.
- 75%.
- 50%.
- 25%.

Include additional density-matched Leuven and V6 targets where feasible.

Record features or objects that lose all positive assignments.

**Question:** Does richer semantic coverage itself improve cognitive behavior?

### Experiment B: Cross-category structure ablation

Reduce the extent to which individual features connect objects from different semantic categories.

Construct a reproducible intervention that preferentially removes cross-category feature memberships.

Compare against a randomly thinned NOVA matrix with the same number of removed associations.

Preserve feature and object prevalence as closely as feasible. Report achieved constraints rather than claiming exact matching where it is impossible.

**Question:** Does cross-category semantic structure support thematic reasoning and context-dependent inference?

### Experiment C: Functional and relational feature ablation

Use the original semantic-task labels to construct provisional groups of:

- Physical properties.
- Taxonomic properties.
- Functional properties.
- Thematic and relational properties.
- Other properties.

Freeze the grouping rules before behavioral evaluation.

Remove functional and relational feature groups separately and jointly.

Compare against random feature removal matched on feature count and prevalence.

**Question:** Are functional and relational features particularly important for thematic reasoning?

### Experiment D: Physical and taxonomic feature ablation

Remove physical and taxonomic feature groups separately and jointly.

Use matched random feature-removal controls.

**Question:** Are physical and taxonomic features particularly important for conventional similarity and category-based induction?

### Experiment E: Feature-prevalence matching

Construct a NOVA-derived matrix whose feature-prevalence distribution approximates V6.

Preserve as much of NOVA's original semantic content as possible while matching the distribution of shared versus rare features.

Report the quality of the prevalence match and any accompanying changes in density, object coverage, and semantic-category composition.

**Question:** Do the differences between NOVA and V6 arise from how widely features are shared?

### Experiment F: Higher-order structure randomization

Randomize NOVA's object–feature assignments while preserving:

- Total number of positive cells.
- Object-level feature counts.
- Feature-level object counts.

Generate multiple independently seeded randomized matrices.

Additionally construct a category-constrained randomization that preserves broad category-specific feature prevalence where feasible.

**Question:** Does meaningful feature covariance contribute to cognitive behavior beyond density, prevalence, and broad category structure?

## 12. Computational staging of ablations

Avoid launching a large training sweep immediately.

### Step 1: Offline feature analysis

Construct and evaluate all proposed ablation matrices without training neural networks.

Verify that each manipulation changes its intended target and quantify unintended changes.

### Step 2: Exploratory training

Train one paired seed per prespecified primary ablation and its matched control.

Use the original filtered ISC-CI protocol initially.

Reuse existing NOVA checkpoints whenever the semantic encoder is intentionally held constant.

### Step 3: Localize effects

For ablations that produce informative behavioral changes, separately manipulate:

- ISC training features while holding ISC-CI contexts constant.
- ISC-CI context features while holding the ISC encoder constant.

This determines where the manipulated semantic information contributes to behavior.

### Step 4: Replicate

Extend informative effects across four paired seeds and independent matrix draws.

Report exploratory and replicated findings separately.

Do not select an ablation solely because it produces favorable human behavioral scores.

---

# Phase 5: Resolve remaining learning confounds

## 13. Context-training exposure

NOVA may contain substantially more eligible context features than Leuven.

Compare fixed-duration training against an exposure-matched sensitivity analysis using a frozen NOVA encoder.

Calculate the training duration required to approximate the original Leuven episodes per feature. Begin with intermediate checkpoints rather than automatically launching a very long training run.

If necessary, separately examine:

- Training exposure.
- Hidden-layer capacity.
- Support-size distributions.
- Context-feature sampling.

Do not simultaneously change these factors in a way that prevents interpretation.

## 14. Semantic learning diagnostics

If NOVA reproduces useful raw semantic structure but that structure deteriorates during ISC training, analyze the saved intermediate checkpoints.

Examine whether learning progressively emphasizes taxonomic structure or suppresses cross-category relationships.

Investigate semantic-task-specific learning trajectories before proposing changes to architecture or feature weighting.

---

# Phase 6: Synthesis and implications for automated feature generation

## 15. Decision framework

| Finding | Implication for future work |
|---|---|
| NOVA improves both similarity and thematic reasoning | Broader applicability verification is a promising direction for V7. |
| NOVA improves thematic reasoning but reduces similarity | Different semantic information may support different cognitive phenomena. |
| Cross-category ablation selectively impairs thematic reasoning | Prioritize recovering cross-category feature relationships. |
| Functional/relational ablation selectively impairs thematic reasoning | Improve elicitation and verification of functional and relational properties. |
| Density-matched NOVA retains its advantage | Feature organization matters beyond the amount of semantic information. |
| Randomized NOVA loses predictive performance | Meaningful feature organization contributes beyond marginal statistics. |
| NOVA also fails despite richer feature coverage | Investigate ISC learning and ISC-CI context inference rather than simply collecting more features. |

The final recommendation should explain how these findings inform a scalable feature-generation pipeline for novel words and DRM datasets.

Do not automatically launch V7 feature collection.

## 16. Deliverables

Produce a consolidated research report containing:

1. Scientific motivation and research questions.
2. NOVA object-mapping and feature-classification audit.
3. Matched-domain training methods.
4. Original human behavioral comparisons.
5. Raw and learned representation analyses.
6. Feature-space ablation results.
7. Evidence supporting or contradicting each proposed explanation.
8. Remaining uncertainties.
9. Recommendations for the next generation of automated semantic features.

### Required figures

- Feature prevalence distributions across Leuven, V5, V6, and NOVA.
- Within-category and cross-category semantic overlap.
- ISC training and representational learning curves.
- Human behavioral performance across all task families.
- Filtered versus unfiltered comparisons.
- Ablation effects with matched controls.
- Changes in semantic structure across the full modeling pipeline.

Preserve raw data, predictions, checkpoints, model configurations, ablation matrices, and reproducibility manifests.

---

# Engineering and execution requirements

## 17. TDD and red-to-green testing

Before implementation, write failing tests covering:

- Original NOVA data loading and integrity.
- Object mapping and polysemy safeguards.
- Identical object inventories across matched conditions.
- Complete behavioral item coverage checks.
- Semantic-task classification integrity.
- Auxiliary target reconstruction.
- Training and checkpoint reproducibility.
- Original scorer parity.
- Feature ablation and randomization constraints.
- Paired seed and item evaluation.
- API accounting and budget enforcement.

Record RED and GREEN test evidence in the scratchpad.

## 18. Constraints

- Preserve all existing scientific results.
- Use new versioned experiment directories.
- No paid calls without explicit authorization.
- No additional semantic feature elicitation or applicability judgments.
- Do not tune models or select features against original human behavioral benchmarks.
- Report all deviations from the original ISC and ISC-CI training procedures.
- Distinguish matched-domain comparisons from historical full-domain comparisons.
- Do not silently repair or reinterpret uncertain object mappings.

## 19. Execution order

1. Prepare NOVA and freeze the matched object and behavioral evaluation inventories.
2. Estimate semantic-task classification costs and obtain authorization if necessary.
3. Train the matched ISC and ISC-CI conditions.
4. Evaluate human behavioral and representational recovery.
5. Construct all offline feature-space ablations.
6. Run exploratory ablation training and matched controls.
7. Replicate informative findings.
8. Complete targeted exposure and representation-learning diagnostics.
9. Integrate the findings and publish the completed results to the repository.
