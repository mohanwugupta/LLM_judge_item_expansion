# Coding Agent Prompt: Diagnose Contextual Reasoning Failures in Retrained ISC Models

## Objective

Investigate why independently retrained ISC semantic representations support human-like similarity and induction but fail to reproduce some context-dependent cognitive phenomena from the original ISC-CI paper.

The goal is to identify **which computational mechanism is responsible**, rather than simply improving behavioral performance.

Use the existing repository, checkpoints, evaluation scripts, and completed human behavioral validation. Prioritize lightweight diagnostics before expensive retraining.

Follow test-driven development (TDD), mandatory RED → GREEN testing, and maintain a persistent scratchpad.

## 1. Scientific motivation

Our recent end-to-end experiment established:

| Pipeline | Mean similarity r | Mean induction r | Nonmonotonicity argument-2 preference |
|---|---:|---:|---:|
| Released ISC-CI | .557 | .522 | .797 |
| New human → human | .511 | .540 | .297 |
| V2 → V2 | .454 | .563 | See saved results |
| V4 calibrated → V4 calibrated | .446 | .543 | .412 |
| Random → random | .021 | .096 | See saved results |

The human participant median preference for nonmonotonicity is approximately .848.

The original baseline passed all 33 fidelity checks, making a general failure of the evaluation reconstruction less likely.

The new human semantic encoder uses a modified training environment:

- 293 objects rather than 350.
- 385 retained semantic features rather than the original full feature inventory.
- 32 semantic task classes rather than the original 33.
- No auxiliary size, category, or naming training tasks.
- A modified no-hidden-bias architecture.
- Corrected training targets.
- Different training optimization settings.

The new ISC models converged, and the human-trained model showed task-dependent semantic RSA improvement. Nevertheless, the human-trained pipeline failed to reproduce the original nonmonotonicity preference.

**The central question is whether this failure reflects semantic information, context-sensitive representation, downstream context inference, or the transformation from model predictions into behavioral choices.**

We want experiments that separate these possibilities.

## 2. Research questions

### Q1. Where does the nonmonotonicity effect disappear?

Does it disappear in the semantic representation, the inferred context, the context-dependent output logits, or the final LCA choice process?

### Q2. Does ISC-CI actually use inferred context?

Do different support examples produce meaningfully different context representations and corresponding changes in predictions?

How does this differ between the original model, new human model, V2, V4, and randomized controls?

### Q3. Why does the original semantic encoder support the effect when the new human encoder does not?

Which differences in ISC pretraining contribute to the loss of context-dependent reasoning?

Prioritize:

- Semantic task taxonomy
- Auxiliary size/category/naming supervision
- Architecture and bias configuration
- Changes in semantic representation geometry and activation distributions

Do not assume any factor is responsible before testing it.

## 3. Engineering instructions

### TDD and RED → GREEN

For every new implementation:

1. Write a failing test for the intended behavior.
2. Run the test and document the RED result.
3. Make the minimum implementation change.
4. Run the test and document GREEN.
5. Refactor while preserving tests.
6. Run relevant existing scientific regression tests.
7. Record the outcome and next action.

Do not weaken tests or change scientific definitions to obtain passing results.

### Scratchpad

Continue:

`docs/iscci_semantic_retraining/SCRATCHPAD.md`

Create a dedicated section for this investigation.

Record:

- Hypothesis
- Diagnostic or experiment
- Files and checkpoints used
- Test commands and RED/GREEN evidence
- Results
- Interpretation
- Remaining uncertainty
- Next experiment

Maintain a separate scientific decision log for any intervention that changes model training.

### Existing experiments

Do not modify or overwrite previous checkpoints, human observations, feature matrices, evaluation protocols, or figures.

Use a new versioned output directory.

Do not generate new LLM judgments or tune models based on behavioral outcomes.

## 4. Phase 1: Trace the nonmonotonicity computation

**Do this before training anything new.**

Inspect the existing original-paper simulation and human behavioral evaluation code.

Identify the complete computational path from stimulus to predicted preference.

For the original released ISC-CI model and the new human → human pipeline, extract the following for every original nonmonotonicity item:

1. Input premise and conclusion objects.
2. Context inferred from the support examples.
3. Context-independent semantic representations of the relevant objects.
4. Context-dependent representations.
5. Raw model output logits or argument-strength scores.
6. Scores for each competing argument.
7. Inputs supplied to the LCA decision process.
8. Final predicted choice probabilities.
9. Human response data and item identifier.

Use the exact original stimulus ordering, score definitions, LCA parameters, and random-number protocol.

### Primary analysis

For each item, compare the released model against the new human model.

Determine whether the models disagree because:

- They rank the two arguments differently before LCA.
- Their raw argument-strength differences have different magnitudes.
- They infer substantially different contexts.
- Their rankings agree but the LCA maps their scores to different choice probabilities.

Quantify the proportion of disagreements arising before versus after the choice mechanism.

Examine score distributions, absolute magnitudes, relative score differences, and any scaling differences entering LCA.

**Important:** Do not assume that an incorrect preference rate means the internal argument rankings are incorrect. Differences in logit scale or calibration could alter final choices even when relative ordering is preserved.

Do not fit new LCA parameters to human outcomes. Any normalization or scaling sensitivity analysis must be explicitly labeled diagnostic and specified independently of human response performance.

### Control

Run the same trace for the original reconstructed pipeline.

If released and reconstructed original models agree but both differ from the new human model, that provides evidence that the difference originates upstream of the reconstructed behavioral evaluation.

### Deliverables

- Per-item computation traces
- Released-versus-new-human prediction comparisons
- Pre-LCA versus post-LCA disagreement analysis
- Plots of score distributions and argument preferences
- A short report identifying the earliest stage at which the predictions diverge

## 5. Phase 2: Test whether inferred context causally changes model predictions

The original ISC-CI framework relies on context inference.

We need to determine whether the new models use context in the same way as the original.

### Models

Use existing checkpoints:

- Released ISC-CI
- Reconstructed original ISC-CI
- New human → human
- V2 → human
- V4 calibrated → human
- Random → human

No training is necessary.

### Diagnostic interventions

For a fixed query object, compare predictions under:

**A. Original context**

Use the support examples specified in the original experiment.

**B. Alternative meaningful context**

Replace the support set with a contrasting support set from the same original stimulus design, where available.

**C. Swapped inferred context**

Compute context representations from two support sets, then swap those representations while holding the query and remaining model computations fixed.

**D. Constant-context diagnostic**

Replace the inferred context representation with a fixed, explicitly documented reference, such as the mean context representation over a prespecified context set.

This last intervention may produce out-of-distribution inputs. Report it as a diagnostic rather than a realistic alternative behavioral condition.

Preserve matched stimuli, support sizes, and scoring across models.

### Measures

- Change in context representations
- Change in context-dependent representations
- Change in output logits
- Change in argument-strength differences
- Change in predicted preferences
- Change in original context-effect magnitude
- Recovery or loss of the original nonmonotonicity pattern

Where possible, compare intervention effects on the same item within each model.

### Key interpretation

If the new human model's predictions barely change when context changes, this suggests weak contextual sensitivity.

If its predictions change substantially but in the wrong direction, the problem may instead concern how the semantic representations interact with inferred contexts.

If its context-dependent logits reproduce appropriate argument rankings but LCA preferences differ, investigate the decision-stage mapping.

Avoid treating these possibilities as mutually exclusive.

### Deliverables

A within-model context intervention analysis, plus direct comparisons with the original reference.

## 6. Phase 3: Determine which properties of the semantic representations matter

Use the existing models to compare the original released ISC encoder against the new human-trained encoder.

Examine:

- Mean and variance of semantic activations
- Activation saturation
- Pairwise cosine similarity distributions
- Semantic RDMs
- Within-category and between-category similarity
- Context-independent versus context-dependent RSA
- Similarity among the specific objects involved in nonmonotonicity items

Pay special attention to the original contextual stimuli rather than relying only on global semantic RDM correlations.

For example, an encoder may recover overall category structure but fail to encode the relationships needed for particular context-dependent argument comparisons.

Compare whether the original and new representations capture the semantic relationships needed to produce the original model's argument rankings.

Use common objects and valid comparisons. The 350-object original and 293-object new inventories must never be silently conflated.

### Important limitation

Representations from separately initialized networks have arbitrary hidden-unit coordinates. Do not compare individual unit values as though corresponding dimensions have the same meaning.

Use representational geometry, invariant measures, and model-specific activation statistics.

### Deliverables

- Original-versus-new semantic geometry comparison
- Item-specific semantic analysis
- Relationship between representation properties and contextual failures

## 7. Phase 4: Targeted ISC pretraining ablations

Only begin this phase after completing the no-training diagnostics.

The goal is to identify whether particular components of the original ISC training procedure are necessary for the contextual effects.

Start with the existing newly trained human ISC condition.

Use the same 293 objects and frozen 385-feature human matrix wherever possible.

### Reference condition

**A0: Current new human ISC**

Reuse its existing checkpoints.

- Current 32-task taxonomy
- No auxiliary targets
- Current bias configuration
- Current semantic training settings

Do not retrain this baseline unnecessarily.

### Candidate ablations

**A1: Restore the full 33-task semantic taxonomy**

The current taxonomy deliberately omits *Associated object*.

Determine what is required to restore the original class using the human feature labels and the original taxonomy.

Independently audit the assignments without consulting human behavioral results.

If restoring the class changes feature-to-task assignments, save a new taxonomy version and retrain from scratch.

Do not invent associated-object feature targets.

**A2: Restore auxiliary supervision**

Train the human semantic model with the original-style size, category, and naming tasks in addition to the semantic tasks.

Use the corresponding original metadata where the 293-object mapping is verified.

Document exactly which additional human-derived information enters training.

Separate auxiliary training effects from the original 350-object versus 293-object inventory difference.

**A3: Restore the original bias configuration**

Train with the original ISC bias settings while holding feature inventory, task assignments, and other settings fixed.

Verify the forward graph and trainable parameters against the original implementation.

### Experimental design

Run one-factor-at-a-time comparisons against A0 first, using four paired seeds.

Do not automatically run a large factorial.

Compare the conditions on:

1. Stage 1 feature-prediction convergence
2. Semantic geometry
3. Task-dependent RSA
4. Direct human similarity prediction
5. Full ISC-CI behavioral performance, especially contextual effects

For any modified Stage 1 encoder, train a fresh downstream ISC-CI model using the same human feature matrix and frozen downstream training protocol.

Use four paired seeds.

### Training-budget controls

The auxiliary-task manipulation changes the training objective and the number of examples. Match the scientifically relevant training settings and report the exposure of semantic versus auxiliary tasks.

Do not conclude that a training component caused an effect if the manipulation also changes unreported training exposure, loss weighting, or convergence.

Where exact matching is impossible, document the remaining confounds and use a controlled sensitivity analysis.

### Combining components

Only after individual ablations should we consider combinations, such as:

- Full taxonomy + auxiliary tasks
- Full taxonomy + original biases
- All restored components

Choose combinations based on which mechanisms remain unresolved, not which condition produces the highest human behavioral correlation.

Do not select or optimize model configurations using the human evaluation outcomes.

The original 350-object, full-feature environment remains a separate reconstruction reference. Do not present comparisons across different training inventories as single-factor ablations.

## 8. Phase 5: Explain the results mechanistically

Create a final synthesis organized around the following functional pipeline:

**Semantic learning → Context inference → Context-dependent integration → Argument scoring → Choice realization**

For each stage, report:

- What information it receives
- What computation it performs
- Evidence that it works in the original model
- Evidence that it works in the new human model
- Evidence from LLM-trained models
- What remains uncertain

Use the results to identify the earliest supported explanation for the nonmonotonicity failure.

Examples of possible conclusions:

- The new encoder does not preserve task-relevant semantic structure.
- The encoder contains relevant information, but ISC-CI does not retrieve it appropriately under inferred context.
- The model produces appropriate context-dependent argument rankings, but the score-to-choice mapping changes the observed preferences.
- Several training modifications contribute to the failure.

Do not force a single explanation if the evidence supports multiple interacting mechanisms.

## 9. Required figures

Produce a concise set of figures:

**Figure 1: Where the nonmonotonicity effect disappears**

Compare original and new human models at the argument-score and choice stages.

**Figure 2: Context intervention effects**

Show how changing or swapping contexts alters predictions within each model.

**Figure 3: Semantic geometry for the original contextual stimuli**

Compare relevant relationships in the released ISC, new human ISC, V2, V4, and randomized controls.

**Figure 4: Original ISC component ablations**

Show the effect of restoring task taxonomy, auxiliary supervision, and bias configuration on contextual behavior, alongside similarity and induction.

Include item-level predictions and uncertainty in supplementary outputs.

## 10. Success criteria

This project succeeds when we can make a defensible statement about **why** the new human-trained ISC pipeline differs from the original model on context-dependent reasoning.

Completion requires:

1. All original references and new checkpoints pass loading and source-integrity checks.
2. We can trace every nonmonotonicity prediction from support examples to final choice.
3. Pre-LCA and post-LCA differences have been quantified.
4. Context interventions are implemented and validated.
5. Relevant semantic relationships have been compared on matched stimuli.
6. Targeted pretraining ablations are implemented and evaluated where justified.
7. Every new component has RED → GREEN test evidence.
8. Previous scientific artifacts remain unchanged.
9. All results, failures, and unresolved questions are documented.
10. The final report separates computational evidence from speculative explanations.

A negative result or an ablation that fails to recover the original effect is still a valid scientific outcome.

## 11. Execution instructions

Begin by auditing the existing checkpoints and the nonmonotonicity evaluation path.

**Prioritize Phases 1–3. These should use existing checkpoints and require no model retraining.**

After those diagnostics, implement the smallest set of Stage 1 ablations that can separate the remaining explanations.

Use TDD throughout, maintain the scratchpad, and preserve source manifests and item-level outputs.

Do not run an expensive broad sweep or change the scientific evaluation protocol.

### Final research question

**Which components of ISC semantic learning and downstream context inference are necessary for recovering human context-dependent reasoning, and why do the new semantic representations support similarity and induction without reproducing the original nonmonotonicity effect?**