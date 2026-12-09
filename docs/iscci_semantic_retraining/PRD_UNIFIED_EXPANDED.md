# PRD: Unified and Expanded ISC–ISC-CI Training

## 1. Scientific objective

Determine how the source of semantic information and the breadth of the semantic training environment affect the ability of ISC and ISC-CI to reproduce human cognitive phenomena.

The original ISC model learned semantic representations for 350 objects. ISC-CI subsequently learned context-dependent inference over a smaller object inventory using a separate semantic feature matrix.

These restrictions were partly a consequence of the available semantic norm datasets. Our automated feature-construction pipeline and the availability of NOVA allow us to relax these restrictions.

We want to establish whether ISC-CI can learn effectively from the same semantic feature space and object inventory used to train ISC, and whether expanding that semantic environment improves predictions about human cognition.

Ultimately, this will establish a scalable training pipeline that can be applied to arbitrary concepts and new behavioral datasets, including DRM false-memory experiments.

## 2. Primary research questions

1. **Implementation validity:** Does our implemented training pipeline recover the behavior of the original ISC and ISC-CI models when using the original human training data?
2. **Unified feature learning:** Does using the same semantic feature matrix for ISC and ISC-CI improve behavioral predictions relative to the original separate-dataset pipeline?
3. **Feature-space quality:** How do Leuven, our automatically generated V6 features, and NOVA compare when trained on equivalent object inventories?
4. **Expanded context learning:** Does ISC-CI benefit from learning over the entire object inventory available to ISC?
5. **Expanded semantic learning:** Does training both models on the full NOVA inventory improve predictions about the original human behavioral experiments?

## 3. Reference materials

Use repository commit `1626415f003c5756c11f295ecd3a319e8b61c9b8`, or the latest verified descendant, as the starting point.

Relevant existing resources:

- Original ISC and ISC-CI implementations and released checkpoints.
- Full-domain human ISC40 training.
- Original-domain ISC-CI400 training.
- V5-NLI and V6-K10 feature matrices and checkpoints.
- NOVA-only ISC and ISC-CI training.
- Existing NOVA object-identity and task-classification audits.
- Original human behavioral datasets and scoring infrastructure.

NOVA source:
https://github.com/Knowledge-and-Concepts-Lab/llm-norms-cogsci2025

NOVA paper:
https://doi.org/10.1111/tops.70037

---

# Phase 1: Freeze the training pipeline

## 4. Fixed training configuration

Do not conduct further training-duration or architecture optimization.

### ISC

| Parameter | Value |
|---|---:|
| Training epochs | 40 |
| Semantic hub width | 64 |
| Task representation width | 16 |
| Task-dependent representation width | 128 |
| Semantic-task categories | 33 |
| Auxiliary tasks | 3 |
| Learning rate | .05 |
| Batch size | 64 |
| Seeds | 0, 1, 2, 3 |

### ISC-CI

| Parameter | Value |
|---|---:|
| Training epochs | 400 |
| Context representation width | 128 |
| Context-dependent width | 128 |
| Episodes per epoch | 1,024 |
| Batch size | 128 |
| Learning rate | .001 |
| Task loss weight | .5 |
| Seeds | 0, 1, 2, 3 |

Reuse the established native learning objectives, optimizer, support sampling, padding, and evaluation procedures.

ISC-CI receives the frozen epoch-40 ISC semantic representations. Do not update ISC during ISC-CI training.

Object- and feature-dependent dimensions may change as required by the training inventory. Hidden-layer dimensions and learning rules remain fixed.

Save intermediate ISC checkpoints for diagnostics, but use epoch 40 for every primary comparison.

---

# Phase 2: Validate the original pipeline

## 5. Experiment A — Original human-data replication

### Question

Does our implemented pipeline recover the original models' predictions when trained on the original human semantic datasets?

### Conditions

| Condition | ISC | ISC-CI |
|---|---|---|
| A0: Released originals | Original released human-trained model | Original released human-trained model |
| A1: Reconstructed original | Existing reconstructed implementation | Original human context data |
| A2: Current implemented pipeline | Human semantic matrix, 350 objects | Original human context matrix, 293 rows |

Reuse existing checkpoints and predictions wherever their configuration and data provenance match exactly.

Do not retrain previously completed models unnecessarily.

### Evaluation

Compare:

- ISC semantic learning.
- Learned object representational geometry.
- Original ISC human similarity triplets.
- Original ISC control-learning experiments.
- All original ISC-CI human behavioral experiments.
- Original qualitative simulation phenomena.

Explicitly identify deviations between the released models and the current implementation, including differences in training seeds, data parsing, object projection, and training duration.

The objective is to establish a trustworthy behavioral reference, not require identical hidden-unit activations.

---

# Phase 3: Unified semantic feature training

## 6. Experiment B — Same feature space across ISC and ISC-CI

### Question

What happens when ISC-CI learns from the same underlying semantic feature matrix used to train ISC?

For each condition, ISC learns semantic representations using the full semantic training matrix and original auxiliary tasks.

ISC-CI then learns contexts defined by columns of that same semantic matrix.

Do not use the auxiliary name, size, or category output dimensions as additional context features. The unified context inventory consists of the semantic features themselves.

Semantic-task labels remain relevant to ISC training but are not required as ISC-CI context inputs.

### Training conditions

| Condition | ISC feature source | ISC-CI feature source | ISC objects | ISC-CI domain |
|---|---|---|---:|---|
| B1: Human unified restricted | Original human semantic matrix | Same matrix | 350 | Original ISC-CI domain |
| B2: Human unified expanded | Original human semantic matrix | Same matrix | 350 | All 350 |
| B3: V6 restricted | V6-K10 | Same matrix | 350 | Original ISC-CI domain |
| B4: V6 expanded | V6-K10 | Same matrix | 350 | All 350 |
| B5: NOVA restricted | NOVA | Same matrix | 277 | Verified 228-object subset |
| B6: NOVA unified | NOVA | Same matrix | 277 | All 277 |

The original human semantic matrix contains 2,541 semantic features before domain-dependent removal of empty columns.

The restricted human and V6 conditions should preserve the historical 293-row ISC-CI projection for direct comparison with previous experiments. Separately report a verified, deduplicated-object sensitivity analysis.

### Context eligibility

Train each condition under two previously established protocols:

1. **Filtered:** Retain features applicable to at least four object rows.
2. **Unfiltered:** Retain all nonempty semantic features using the established capped-support sampler.

For the unified human matrix, use its existing semantic presence assignments. Do not invent human response frequencies or apply the separate original context-norm rater threshold to features lacking such counts.

Preserve the original rater threshold in the original-pipeline replication conditions where those data exist.

### Isolating the expansion effect

Within each feature source, reuse the identical frozen ISC encoder across restricted and expanded ISC-CI conditions.

The primary expansion comparison allows context eligibility to be recomputed over the expanded domain.

Additionally, construct a feature-locked comparison that retains the same context-feature IDs across restricted and expanded domains, where feasible.

This is necessary because expanding the object inventory can produce two changes:

- More objects contributing to learning each context.
- More features becoming eligible as contexts.

The feature-locked comparison helps isolate the first effect.

Record any unavoidable changes in support eligibility and sampling.

---

# Phase 4: Matched feature-source comparison

## 7. Experiment C — Equivalent objects, different semantic feature spaces

### Question

How much of the behavioral variation across models is attributable to differences in their semantic feature spaces rather than their training object inventories?

### Matched domain

Reuse the conservatively matched 277 original ISC objects shared by Leuven, V6, and NOVA.

Use the existing verified 228-object ISC-CI subset for the restricted conditions.

Freeze object identities and evaluation eligibility before training.

### Conditions

| Feature source | ISC objects | Restricted ISC-CI | Unified ISC-CI |
|---|---:|---:|---:|
| Human Leuven | 277 | 228 | 277 |
| V5-NLI | 277 | 228 | 277 |
| V6-K10 | 277 | 228 | 277 |
| Randomized V6 | 277 | 228 | 277 |
| NOVA | 277 | 228 | 277 |

Train all five feature sources with identical object inventories and the fixed ISC40 protocol.

For each source, compare restricted and unified ISC-CI learning using the frozen encoder.

Reuse the completed NOVA277 encoder and NOVA228 ISC-CI models if all relevant configurations match.

The existing restricted NOVA results previously reused historical full-domain comparison models. These new conditions establish the actual matched-training-domain comparison.

### Randomized control

Reuse the existing randomized V6 condition as a historical reference.

For the matched 277-object comparison, construct a new randomized control that preserves object and feature prevalence within that domain, subject to feasible K10 candidate constraints.

The existing 350-object random matrix restricted to 277 objects is not an exact feature-margin match within the reduced domain.

Document mixing, structural zeros, achieved margins, and randomization seeds.

### Primary comparisons

- Human versus V5.
- Human versus V6.
- Human versus NOVA.
- V5 versus V6.
- V6 versus randomized V6.
- V6 versus NOVA.
- Restricted versus unified ISC-CI within every feature source.

Report filtered and unfiltered training separately.

---

# Phase 5: Fully expanded NOVA training

## 8. Experiment D — Train on the full NOVA semantic environment

### Question

Does expanding the semantic environment substantially beyond the original ISC object inventory improve cognitive modeling?

NOVA provides 787 published concept rows and 8,202 semantic feature columns. The paper reports 786 concepts. Preserve the published inventory unless an independently justified identity or data-integrity issue requires exclusion.

### 8.1 Data preparation

Download, hash, and audit the full published NOVA matrix.

Establish:

- Unique concept identities.
- Duplicate or ambiguous object names.
- Feature identities.
- Original object mappings.
- Compatibility with existing semantic-task labels.
- Availability of auxiliary size and category targets.

Do not restrict NOVA to the original 277 matched objects for this experiment.

### 8.2 Semantic-task classification

Reuse the 6,993 NOVA feature labels already collected.

Classify the remaining features required for the full inventory using the established 33-category automated classification procedure.

Preserve:

- Canonical feature descriptions.
- Classification uncertainty.
- Out-of-taxonomy flags.
- Classifier disagreements.
- Provenance of reused and newly assigned labels.

Do not introduce new semantic-task categories.

### 8.3 Auxiliary tasks for novel objects

Inspect the original ISC implementation and task definitions before generating auxiliary targets.

Preserve the original three auxiliary tasks:

- Object identity/name.
- Size.
- Category.

Object identity targets can be constructed automatically using the expanded inventory.

For size and category targets:

1. Reuse original targets for verified overlapping objects.
2. Determine whether the original target semantics can be recovered from existing NOVA metadata or other reliable sources.
3. Use the established automated classification approach where compatible targets remain unavailable.
4. Preserve uncertainty and any objects that cannot be faithfully classified.

Do not force novel objects into incompatible categories without documenting the consequences.

If the original auxiliary task definitions cannot accommodate the expanded inventory, report the issue and propose the smallest justified adaptation. Preserve an original-compatible sensitivity condition where feasible.

Produce an API cost estimate for any additional classification before collection. Paid calls require explicit authorization.

### 8.4 Full-domain ISC training

Train ISC on the full audited NOVA object inventory using all nonempty NOVA semantic features.

Use:

- Four paired seeds.
- 40 epochs.
- Original architecture and learning objective.
- Original semantic-task categories.
- Compatible auxiliary targets.

Adapt only inventory-dependent input and output dimensions.

### 8.5 Full-domain ISC-CI training

Reuse the full NOVA-trained ISC encoder across the following context-learning conditions.

| Condition | ISC domain | ISC-CI domain |
|---|---:|---:|
| D1: Matched NOVA baseline | 277 | 228 |
| D2: Unified matched NOVA | 277 | 277 |
| D3: Expanded ISC, restricted ISC-CI | Full NOVA | 228 |
| D4: Expanded ISC, unified original intersection | Full NOVA | 277 |
| D5: Fully expanded NOVA | Full NOVA | Full NOVA |

These conditions allow us to determine whether additional objects contribute through ISC semantic learning, ISC-CI context learning, or both.

Specifically:

- D1 versus D2 tests expansion of context learning.
- D1 versus D3 tests expansion of ISC semantic learning while holding the context domain fixed.
- D2 versus D4 tests expansion of ISC semantic learning on the larger matched context domain.
- D3 versus D5 and D4 versus D5 test expansion of context learning while holding the full NOVA encoder fixed.

### Feature-vocabulary control

The full NOVA encoder uses a larger semantic feature inventory than the matched NOVA encoder.

Therefore, D1 versus D3 and D2 versus D4 change both object exposure and potentially the feature vocabulary.

To isolate object exposure more precisely, construct a secondary full-domain NOVA encoder restricted to the original 6,993 matched-domain semantic features, where applicable.

Compare that encoder with the matched NOVA encoder before attributing improvements uniquely to the additional objects.

Keep this sensitivity analysis separate from the primary full-NOVA experiment.

Train filtered and unfiltered ISC-CI variants using the established context eligibility rules.

---

# Phase 6: Behavioral evaluation

## 9. Original human experiments

Evaluate every model against all applicable original human behavioral datasets.

### ISC

- Original human semantic similarity triplets.
- Original ISC control-learning experiments, where all required stimuli and targets are available.

### ISC-CI

| Task family | Number of original datasets |
|---|---:|
| Similarity | 9 |
| Induction | 5 |
| Asymmetry | 1 |
| Context effects | 1 |
| Thematic reasoning | 1 |
| Nonmonotonicity | 1 |
| Total | 18 |

Use the existing original-paper scoring infrastructure.

Report original paper statistics separately from supplementary correlations, calibrated prediction errors, and directional agreement.

For thematic reasoning and nonmonotonicity, include continuous argument-score predictions and constant-response baselines. Do not interpret a general argument preference as evidence of successful item-level prediction.

Evaluate original qualitative simulation phenomena separately from observed human data.

## 10. Evaluation-domain policy

Use two evaluation scopes.

### Common-item evaluation

Compare models on exactly the same human behavioral items for which all required object identities are available in every compared model.

Freeze this subset before inspecting new predictions.

This is the primary scope for comparisons across feature sources and training domains.

### Maximum-coverage evaluation

Evaluate each model on all original behavioral items it can validly represent.

This establishes whether expanded training increases the range of human experiments that the model can address.

For every model and dataset, report:

- Original item count.
- Retained item count.
- Excluded item count.
- Object-identity exclusions.
- Human judgment distributions for retained and excluded items.

Do not silently substitute concepts or compare scores obtained on different item subsets as though they were paired.

## 11. Additional NOVA human behavioral data

Inspect the availability of the human triadic similarity judgments collected in the NOVA paper.

If these judgments are publicly available or can be obtained through authorized sources, evaluate:

- Raw NOVA feature vectors.
- Raw Leuven and V6 feature vectors where applicable.
- ISC semantic representations.
- ISC-CI predictions using a prespecified compatible task formulation.

The original NOVA paper reports 1,424 triplets selected to produce disagreement between human-only and AI-enhanced semantic representations.

Report this selected-item design explicitly. Do not treat these triplets as an unbiased sample of general similarity judgments.

The currently available NOVA matrix does not establish that these behavioral trial data are accessible. Document their availability rather than inventing or reconstructing human responses.

---

# Phase 7: Representation and learning analyses

## 12. Compare representations throughout the pipeline

Analyze representations at three levels.

| Level | Measurements |
|---|---|
| Raw semantic features | Density, prevalence, effective dimensionality, covariance, within-category and cross-category overlap |
| ISC semantic hub | Human RDM agreement, human triplet prediction, effective dimensionality, category structure |
| ISC-CI | Context RDMs, context-dependent object geometry, membership predictions and human behavioral recovery |

For expanded models, evaluate geometry both across their entire training inventory and on the original common object subset.

This allows us to determine whether learning additional concepts changes the representations of existing concepts.

## 13. Context-training diagnostics

For each condition, report:

- Number of context features.
- Number of eligible support objects per feature.
- Expected episodes per feature.
- Effective support-set sizes.
- Singleton prevalence.
- Query positive prevalence.
- Membership precision and recall.

The number of training episodes per feature will vary as the context inventory expands.

Treat this as an explanatory variable and limitation, not authorization to extend training.

All primary models remain fixed at 40 ISC epochs and 400 ISC-CI epochs.

---

# Phase 8: Analysis and interpretation

## 14. Primary hypotheses and diagnostic outcomes

| Result | Interpretation |
|---|---|
| Human unified matches or improves original-pipeline performance | A separate ISC-CI feature dataset may not be necessary. |
| Expanded ISC-CI improves predictions with the encoder fixed | Learning contexts over a broader semantic environment contributes to cognitive behavior. |
| Expanded ISC improves predictions with the context domain fixed | Broader semantic learning changes representations in behaviorally useful ways. |
| Fully expanded NOVA improves across tasks | A broader semantic environment may support improved generalization. |
| NOVA improves thematic preference but V6 improves similarity | Different feature-space properties may contribute to different cognitive phenomena. |
| Expanded training degrades behavior | Additional objects or contexts may alter feature covariance, dilute training exposure, or introduce incompatible semantic structure. |
| Actual V6 outperforms matched randomized V6 | Meaningful semantic assignments contribute beyond density and marginal prevalence. |

These outcomes motivate hypotheses. They do not establish a unique mechanism without appropriate controls.

## 15. Statistical analysis

Use four paired seeds for all primary newly trained conditions.

Reuse established paired item/seed bootstrap procedures with 2,000 draws.

Report:

- Individual dataset statistics.
- Descriptive macro-average similarity and induction correlations.
- Directional agreement and continuous prediction metrics.
- Paired differences and uncertainty intervals.
- Seed-level variability.
- Evaluation coverage.

Do not treat overlapping confidence intervals as establishing model equivalence.

Do not select conditions, thresholds, or features based on favorable human behavioral outcomes.

---

# Phase 9: Deliverables

## 16. Consolidated research report

Produce a report organized around the five primary scientific questions.

Include:

1. Motivation for the unified training pipeline.
2. Original-pipeline replication results.
3. Unified human-feature results.
4. Matched feature-source comparisons.
5. Restricted-versus-expanded context-learning comparisons.
6. Full NOVA training and evaluation.
7. Representation and learning analyses.
8. Remaining uncertainties and proposed next steps.
9. Implications for constructing semantic feature spaces for arbitrary words.

### Required figures

- Original versus unified training pipeline.
- Training object and feature coverage across conditions.
- Feature prevalence and density.
- ISC semantic learning curves.
- Learned geometry on common original objects.
- All 18 original ISC-CI human dataset results.
- Restricted versus expanded ISC-CI performance.
- Matched versus fully expanded NOVA performance.
- Human behavioral evaluation coverage.
- Filtered versus unfiltered context training.

Preserve individual dataset results. Do not rely solely on aggregate performance.

---

# Engineering requirements

## 17. Reuse and efficiency

Before training, create an experiment registry identifying every required condition.

For each condition, record:

- Feature-matrix hash.
- Object inventory.
- Task-label hash.
- Auxiliary-target hash.
- Encoder checkpoint.
- Context inventory.
- Training configuration.
- Seed.
- Existing checkpoint availability.

Deduplicate equivalent training conditions across phases.

Reuse existing checkpoints whenever the complete training configuration and source data match. Recompute evaluation outputs where a common item subset requires them.

Report the actual number of new training runs and estimated local computational requirements before execution.

## 18. TDD and red-to-green testing

Implement failing tests before each new pipeline component.

At minimum, test:

- Exact reconstruction of original training datasets.
- Unified semantic feature identities across ISC and ISC-CI.
- Restricted and expanded object inventories.
- Feature eligibility on expanded domains.
- Feature-locked comparison integrity.
- Frozen encoder reuse.
- Expanded object input and output dimensions.
- Auxiliary target validity.
- Novel object identity and polysemy handling.
- Exact checkpoint reproduction.
- Original scorer parity.
- Common-item behavioral evaluation.
- No leakage of human evaluation outcomes into training or feature selection.
- API budget enforcement where necessary.

Record RED and GREEN evidence in the scratchpad.

## 19. Constraints

- Lock ISC training at 40 epochs.
- Lock ISC-CI training at 400 epochs.
- No hidden-layer architecture changes.
- No V7 feature elicitation or applicability completion.
- No paid calls without explicit authorization.
- No silent object substitutions.
- Preserve all existing scientific results.
- Preserve raw matrices, labels, checkpoints, predictions, and manifests.
- Do not automatically launch additional feature ablations or training-duration sweeps.

## 20. Execution order

1. Audit existing checkpoints and build the deduplicated experiment registry.
2. Compile original-pipeline replication comparisons.
3. Train unified human and expanded V6 context-learning conditions.
4. Complete the matched-domain feature-source comparison.
5. Prepare the full NOVA feature inventory and auxiliary targets.
6. Estimate and obtain authorization for any necessary new classifications.
7. Train full-domain NOVA ISC.
8. Train all restricted and expanded NOVA ISC-CI conditions.
9. Complete common-item and maximum-coverage human behavioral evaluations.
10. Integrate representation and behavioral results.
11. Publish completed results and reproducibility artifacts to the repository.

Do not stop training a prespecified condition because its preliminary behavioral predictions are unfavorable.

The final report should establish whether the unified, expanded pipeline is a suitable foundation for subsequent automated semantic feature generation and DRM modeling.