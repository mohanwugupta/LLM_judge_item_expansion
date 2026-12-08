# V6-K10: Full ISC → ISC-CI Training and Evaluation

## Objective

Determine whether the substantial improvement in semantic feature coverage from V6-K10 translates into more human-like learned representations and behavioral predictions.

V6-K10 increased raw feature-RDM agreement with human norms from ρ = .372 to .606, reduced singleton prevalence from 81.1% to 35.4%, and increased positive object–feature associations from 18,790 to 69,285.

We now want to determine whether these improvements survive through the full cognitive modeling pipeline.

## 1. Training conditions

Train three conditions:

- **V5-NLI:** Consolidated feature matrix before applicability completion.
- **V6-K10:** Consolidated feature matrix after applicability completion.
- **V6-K10 Random:** Density-matched randomized completion within the same K10 candidate pool. Preserve the number of added positive cells per object and feature as closely as possible.

Reuse existing human-trained, V3, V3.1, V4, and released reference models for comparison.

Including V5 establishes how much improvement comes from completion rather than consolidation. The randomized control tests whether the improvement exceeds what can be explained by the semantic-neighbor retrieval procedure and increased density alone.

## 2. Stage 1 — ISC training

Train ISC on all 350 objects using the established full-domain pipeline.

- Four paired seeds per condition.
- 40 epochs, matching the current production protocol.
- Original architecture, optimizer, auxiliary targets, and semantic-task structure.
- Assign consolidated features to the existing semantic-task categories using the established automated classification procedure. Reuse existing classifications wherever valid and report conflicts.
- Preserve all nonempty semantic features without applying the downstream object-prevalence cutoff.

Evaluate training convergence, semantic and auxiliary precision/recall, learned object geometry, human similarity triplets, and the original ISC control-learning experiments.

Compare against all previously trained ISC conditions and the original human behavioral data.

## 3. Stage 2 — ISC-CI training

Transfer the newly learned, frozen 64-dimensional ISC object embeddings into ISC-CI.

For each condition, train two variants:

- Original prevalence cutoff: features applicable to at least four object rows.
- No prevalence cutoff: retain all nonempty features using the established capped-support sampling procedure.

Use the original 293-object projection, 128-dimensional hidden layers, 400 epochs, and four paired seeds. Preserve all previous training settings to maximize comparability.

Do not introduce larger architectures or extended training durations in this initial comparison.

## 4. Evaluation

Evaluate all three levels of the pipeline:

**Feature space**
- Density and prevalence distributions.
- Cross-object overlap.
- Human feature-RDM agreement.

**Learned representations**
- ISC semantic hub geometry.
- ISC-CI context representations.
- Context-dependent object representations.
- Membership predictions.

**Human behavioral prediction**
- ISC similarity triplets and control-learning experiments.
- All six ISC-CI human behavioral task families across the original 18 task/dataset combinations.
- Original qualitative simulation phenomena, reported separately.

Reuse the original scoring procedures, paired item/seed uncertainty analyses, and verified-object sensitivity analyses.

Compare the new conditions with the existing human-trained, released, reconstructed, V3, V3.1, and V4 models. Report both aggregate and individual dataset results.

## 5. Primary questions

1. Does V6 improve learned semantic representations relative to V5?
2. Does V6 improve human behavioral prediction at both stages?
3. Does semantic completion outperform density-matched randomized completion?
4. Does increased feature sharing reduce the performance penalty from removing the ISC-CI prevalence cutoff?
5. How much of the remaining gap with the human-trained models persists?

## 6. Deliverables

Produce a consolidated research report with:

- Full training and evaluation methods.
- Learning curves.
- Comparative figures across historical and new conditions.
- Individual human-task results and uncertainty.
- Interpretation of the primary questions.
- Remaining uncertainties and recommended follow-ups.

Preserve checkpoints, raw predictions, feature matrices, randomization procedures, manifests, and reproducibility artifacts.

## Constraints

- Reuse existing training and evaluation infrastructure.
- Preserve all historical experiments.
- Retain original positive, negative, uncertain, and unjudged association provenance. Explicitly document how these states are translated into training targets.
- No additional feature generation or applicability judgments.
- No paid API calls without separate authorization. If semantic-task classification requires new calls, report the missing classifications and estimated cost first.
- Do not tune architecture, thresholds, or training duration against human behavioral results.
- Follow TDD, update the scratchpad, and publish the completed results to the repository.