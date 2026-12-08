# PRD: V6 Follow-up — Semantic Structure and Cognitive Model Recovery

## 1. Scientific objective

Develop an automated procedure for constructing semantic feature spaces that allows ISC and ISC-CI to reproduce human cognitive phenomena for arbitrary sets of words.

V6 demonstrated that recovering missing object–feature associations substantially improves ISC-CI similarity and induction predictions. However, thematic reasoning deteriorated, and the improvements in raw feature geometry did not translate directly into more human-like ISC hub representations.

The objective of these follow-up experiments is to determine which properties of the semantic feature space account for these improvements and failures, and identify the most promising route toward scalable semantic feature construction.

## 2. Current evidence

Use commit `81dce780ee6591fcd584a1e34277de427ad606d3` as the initial reference point.

| Measure | V5-NLI | V6-K10 | Random V6 |
|---|---:|---:|---:|
| Raw human feature-RDM agreement | .372 | .606 | .617 |
| Learned ISC hub agreement with human-trained hubs | .269 | .107 | .140 |
| ISC-CI induction | .411 | .517 | .368 |
| ISC-CI similarity | .444 | .510 | .337 |
| Thematic directional agreement | 63.4% | 19.4% | 26.3% |
| Context directional agreement | 83.5% | 92.1% | 90.9% |

These ISC-CI results use the original minimum-four-object context cutoff.

The current results motivate four hypotheses:

- Semantic applicability judgments contribute useful higher-order structure beyond density and aggregate object similarity.
- Neighbor-based completion may preferentially strengthen taxonomic relationships at the expense of thematic relationships.
- The semantic encoder and context-learning stages may respond differently to changes in feature structure.
- Exhaustive feature verification may recover important cross-category relationships that neighbor-based completion misses.

These are hypotheses to investigate, not established conclusions.

---

# Phase 1: Offline diagnostic analyses

## Experiment 1: Identify the source of thematic reasoning failures

### Question

Why does V6 improve similarity and induction while substantially reducing thematic reasoning performance?

### Implementation

Reuse the existing V5, V6, randomized V6, human-trained, reconstructed, and released model predictions.

For every thematic test item:

- Recover the original stimuli, human responses, model predictions, and argument scores.
- Calculate changes in model predictions from V5 to V6.
- Identify items where V5 agreed with humans but V6 did not, and vice versa.
- Examine raw feature overlap, ISC hub similarity, ISC-CI context similarity, context-dependent object similarity, and membership predictions where available.
- Identify which newly added feature associations connect the relevant objects.

Analyze feature structure across the established 33 semantic-task categories. Where those categories are insufficient, construct transparent provisional groupings of physical, taxonomic, functional, thematic, and relational features using existing labels and offline methods.

Compare:

- Within-category versus between-category feature overlap.
- Changes in feature prevalence and covariance.
- Representation of taxonomic versus thematic relationships.
- Relative similarities among the objects involved in each argument.
- Whether changes reflect reduced thematic sensitivity or a general shift in argument preference.

Analyze the randomized completion condition using the same procedures.

### Deliverables

- Item-level thematic error analysis.
- Representative examples of recovered and degraded predictions.
- Feature-category and cross-category overlap figures.
- Ranked candidate explanations with supporting and contradictory evidence.

### Cost

No additional API calls or model training.

---

## Experiment 2: Compare V6 with NOVA

### Question

Does exhaustive applicability verification recover forms of semantic structure that our K10 procedure misses?

### Data source

Suresh et al., *AI-Enhanced Semantic Feature Norms for 786 Concepts*.

Repository:
https://github.com/Knowledge-and-Concepts-Lab/llm-norms-cogsci2025

The publicly available repository currently describes a completed binary matrix with 787 rows and 8,202 features. Reconcile this with the paper's reported 786 concepts before analysis.

### Implementation

Download and inspect the public NOVA matrix.

Establish exact, semantically defensible object mappings between:

- NOVA.
- Original ISC human norms.
- Original ISC-CI object inventory.
- V3.1-B, V5, V6, and randomized V6.

Report exact matches, ambiguous mappings, and missing objects separately. Do not silently substitute near-synonyms.

On matched objects, compare:

- Feature density and prevalence.
- Singleton proportions.
- Within-category and between-category overlap.
- Effective dimensionality.
- Feature covariance structure.
- Object representational dissimilarity matrices.
- Agreement with existing human similarity judgments.

Evaluate whether NOVA better preserves the relationships involved in thematic reasoning items. Do not claim that raw NOVA features reproduce ISC-CI thematic behavior without training the model.

Assess the feasibility of training ISC and ISC-CI on NOVA, including object coverage, semantic-task classification, and auxiliary target compatibility.

### Deliverables

- NOVA coverage and compatibility audit.
- Comparative semantic geometry figures.
- Comparison against existing human behavioral data.
- Recommendation on whether NOVA should become an additional cognitive-model training condition.

### Cost

No additional API calls.

---

# Phase 2: Localize the cognitive-model bottleneck

## Experiment 3: Cross ISC encoders with ISC-CI context features

### Question

Does the V6 improvement in similarity and induction, and deterioration in thematic reasoning, originate from the semantic encoder or the context-learning stage?

### Design

| ISC encoder | ISC-CI context features | Status |
|---|---|---|
| V5 | V5 | Existing |
| V5 | V6 | New |
| V6 | V5 | New |
| V6 | V6 | Existing |

Reuse the existing epoch-40 ISC checkpoints.

Train the two missing conditions using four paired seeds and the original ISC-CI architecture, sampler, optimizer, and 400-epoch training duration.

Use the original minimum-four-object context cutoff for the primary analysis. Repeat the crossed conditions without prevalence filtering as a secondary analysis.

### Additional human-reference experiment

Cross the existing human-trained ISC encoder and V6 encoder with human and V6 context features.

| ISC encoder | ISC-CI context features | Status |
|---|---|---|
| Human | Human | Existing |
| Human | V6 | New |
| V6 | Human | New |
| V6 | V6 | Existing |

Use the matched retrained human encoder, rather than silently mixing released and newly trained encoders.

The primary analysis uses the original prevalence cutoff. This experiment establishes whether replacing either component with human-derived information selectively repairs remaining failures.

### Evaluation

Evaluate all six original human task families:

- Similarity.
- Induction.
- Asymmetry.
- Context effects.
- Thematic reasoning.
- Nonmonotonicity.

Also evaluate context RDMs, context-dependent representations, membership predictions, and precision/recall stratified by feature prevalence.

Estimate encoder effects, context-feature effects, and their interaction using paired item/seed comparisons.

### Interpretation

- If thematic deterioration follows the V6 context features, investigate context learning and the distribution of semantic properties sampled during training.
- If it follows the V6 encoder, investigate semantic representation learning.
- If it depends on their combination, investigate the interaction between the learned object space and context inference.

Document differences in context inventory size, episodes per feature, and effective support size. These are potential explanatory variables.

### Cost

No additional API calls. Twenty-four new ISC-CI fits across the primary and secondary crossed designs.

---

## Experiment 4: Incremental semantic completion

### Question

How much applicability completion is necessary to recover human behavior, and does increasing completion produce a trade-off between taxonomic and thematic reasoning?

### Design

Reuse the 50,495 positive associations recovered during V6-K10.

Construct nested completion levels:

| Completion fraction | Approximate positive associations |
|---:|---:|
| 0% | 18,790 |
| 25% | 31,414 |
| 50% | 44,038 |
| 75% | 56,661 |
| 100% | 69,285 |

The 0% and 100% conditions already exist.

Use fixed-seed stratified sampling to create intermediate matrices while preserving, as closely as possible, the distribution of added associations across objects, feature prevalence, and semantic categories.

Construct a second independent nested subsampling sequence to assess sensitivity to the sampled associations.

### Computational staging

1. Evaluate raw feature geometry for all matrices.
2. Train the three intermediate conditions from the first sequence using one paired seed as an exploratory screening experiment.
3. Extend to four paired seeds and the second sequence if the pilot reveals systematic changes that warrant replication.

Use ISC40 followed by ISC-CI400. Begin with the original context cutoff.

If Experiment 3 identifies one stage as the dominant source of behavioral changes, additionally perform a cheaper stage-specific completion ablation with the other stage held constant.

### Evaluation

Plot completion fraction against:

- Raw semantic geometry.
- Learned ISC hub geometry.
- Human triplet prediction.
- All six ISC-CI behavioral task families.
- Within-category and between-category overlap.
- Feature prevalence and covariance.

Do not select an optimal completion fraction solely by maximizing agreement with existing human benchmarks.

### Cost

No additional API calls. Reuse existing positive judgments.

---

## Experiment 5: Strengthen the randomized completion controls

### Question

Which aspects of semantic organization account for V6's behavioral advantage over randomized completion?

### Design

Construct the following controls using the existing V6 feature inventory:

| Control | Preserved structure |
|---|---|
| Global random completion | Total number of added positive associations |
| K10 random completion | Total positives and candidate retrieval pool |
| Margin-matched K10 completion | Candidate pool and object/feature frequencies |

The existing randomized V6 matrix implements the third control.

Generate at least five independent matrices per control type. Verify achieved constraints and report deviations, structural zeros, mixing diagnostics, and overlap with the original V6 additions.

Compare raw geometry and higher-order feature structure before training any new cognitive models.

Train a small set of prespecified randomized matrices with paired seeds to assess whether the existing V6 behavioral advantage generalizes across randomization draws. Do not select random matrices according to their human agreement scores.

### Additional analyses

Compare V6 and randomized matrices on:

- Feature–feature co-occurrence.
- Pairwise and conditional feature covariance.
- Within-category and between-category co-occurrence.
- Higher-order feature conjunctions.
- Feature membership predictability from other features.

Test whether these properties explain differences in downstream cognitive predictions that are not captured by the object RDM alone.

### Cost

No additional API calls.

---

# Phase 3: Assess scalable feature completion

## Experiment 6: Local applicability classifier benchmark

### Question

Can inexpensive local models recover potentially valid semantic associations without relying on paid LLM inference for every cell?

### Motivation

NOVA used Flan-T5 XXL to screen approximately 6.4 million associations and GPT-4o to reverify proposed positives. We want to determine whether a comparable procedure can be applied to our automatically generated feature vocabulary.

### Implementation

Use the existing 147,384 V6-K10 applicability judgments as an initial reference dataset.

Construct a stratified benchmark of 2,000–5,000 associations, covering:

- Positive and negative judgments.
- Uncertain judgments, reported separately.
- Different feature prevalence levels.
- Different semantic-task categories.
- Within-category and cross-category relationships.

Compare feasible locally runnable models, including:

- Flan-T5 variants.
- Existing DeBERTa NLI model.
- Suitable small instruction-tuned open-weight models.

Include Flan-T5 XXL only if local hardware and runtime requirements make it practical.

Test simple atomic True/False prompts and appropriate NLI formulations. Preserve uncertainty where the model permits it.

### Evaluation

Report:

- Sensitivity and specificity.
- Precision and recall.
- Signal detection d′.
- AUROC and precision–recall curves where continuous scores are available.
- Fraction of associations forwarded for Luna verification.
- Local inference throughput and memory.
- Estimated total cost of exhaustive screening followed by selective verification.

Use held-out objects and features to assess generalization. Tune screening thresholds on a development subset and evaluate once on a separate test subset.

Prioritize high positive recall for screening, since false negatives at this stage would never reach the verification model.

Luna judgments are proxy labels, not independent human ground truth. Agreement on K10 candidates also does not establish performance outside K10.

### Deliverables

- Classifier comparison report.
- Runtime and memory benchmark.
- Recommended screening configuration.
- Estimated cost of a NOVA-style exhaustive verification pipeline.

### Cost

No paid API calls during this benchmark. Public model downloads and local compute may be required.

---

## Experiment 7: V6-B feature-first exhaustive pilot

### Question

Does K10 miss important semantic relationships, particularly those connecting objects across conventional semantic categories?

### Design

Evaluate 100 existing V5-NLI features against all 350 original ISC objects.

Use a fixed prevalence-stratified sample, additionally covering semantic categories and relational properties. Preserve known inclusion probabilities so that any population-level estimates can account for the sampling design.

Compare applicability outcomes across:

- Original V5 positive assignments.
- K10 candidate associations.
- K20 minus K10 candidate associations.
- Associations outside K20.

Freeze all neighbor masks before new judgments.

### Collection procedure

Use feature-first prompts with batches of approximately 50 objects and explicit object IDs.

Require a positive, negative, or uncertain response for every requested object.

Include a prespecified overlap sample for comparison against existing K10 judgments and to assess consistency across object-first and feature-first prompting.

Perform a small batch-size and order-sensitivity check before scaling.

### Evaluation

Measure:

- Positive yield by neighbor rank.
- Estimated missed-positive recall of K10 and K20 relative to the feature-first judgments.
- Within-category versus between-category positive yield.
- Recovery of functional and relational properties.
- Agreement with existing K10 judgments.
- Actual cost per evaluated association and per newly accepted positive association.

Use the results to assess whether larger semantic neighborhoods are adequate or whether exhaustive screening is warranted.

### Budget

Previous expected cost: approximately $1.32 for 100 features.

Previous conservative accounting bound: approximately $8.55.

Recalculate both estimates using the actual frozen protocol, including overlap checks, retries, and adjudication.

Do not launch paid collection until the revised budget and authorization are confirmed. Reuse the transactional accounting infrastructure.

---

# Phase 4: Integrate the findings

## Decision framework

Use the results of the preceding experiments to determine the next feature construction procedure.

| Finding | Recommended response |
|---|---|
| Thematic failures follow V6 context features | Investigate context sampling, feature prevalence, and relational feature coverage |
| Thematic failures follow V6 encoders | Investigate semantic-task structure and representation learning |
| Completion improves behavior gradually | Continue expanding applicability coverage |
| Completion improves some phenomena while degrading others | Investigate feature types and covariation rather than density alone |
| NOVA captures relevant missing relationships | Consider exhaustive completion and NOVA-trained cognitive models |
| Local screening recovers positives reliably | Implement a staged local-screening and LLM-verification pipeline |
| Feature-first retrieval finds many positives outside K20 | Move beyond neighbor-based candidate selection |
| V6 advantages persist across random controls | Strengthen the account based on meaningful semantic feature organization |

Do not automatically launch another production collection or architecture sweep. Produce an evidence-based recommendation first.

## Final deliverables

Create a consolidated report containing:

1. Current scientific questions and hypotheses.
2. Methods and results for each follow-up experiment.
3. Comparisons against all relevant historical conditions and original human behavioral data.
4. Evidence supporting or contradicting each hypothesis.
5. Remaining uncertainties.
6. Recommended next-generation feature construction pipeline.
7. Estimated costs of scaling to novel concepts and DRM word lists.

Include publication-quality figures, individual dataset results, uncertainty estimates, source manifests, and reproducible commands.

## Engineering requirements

### TDD and red-to-green testing

Before implementing each experiment, write failing tests for its critical scientific and engineering assumptions.

At minimum, test:

- Object and feature mapping integrity.
- Exact reproduction of existing baseline matrices.
- Nested completion sampling.
- Randomization constraints and independent seeds.
- Encoder/context-feature configuration integrity.
- Training and checkpoint reuse.
- Original scorer parity.
- Held-out classifier evaluation.
- Correct treatment of uncertain, negative, missing, and unjudged associations.
- Complete structured-response parsing.
- Budget enforcement and resumability.

Record RED and GREEN test evidence in the scratchpad.

### Reproducibility

- Preserve all historical experiments and checkpoints.
- Create new versioned directories.
- Hash source matrices, configurations, and model checkpoints.
- Record fixed seeds and sampling procedures.
- Reuse existing training and evaluation infrastructure.
- Preserve the original 350-object ISC domain and explicitly document the inherited 293-row ISC-CI projection limitations.
- Do not silently modify original architectures, scoring procedures, or training targets.
- Report any necessary deviations before interpreting comparisons.

### Execution order

Run Experiments 1 and 2 first. Experiments 3–6 may proceed in parallel where computational resources permit.

Use single-seed pilots where appropriate, followed by paired-seed replication for substantive conclusions.

Experiment 7 requires separate paid-collection authorization.

Conclude with the integrated report and publish all completed results to the repository.
