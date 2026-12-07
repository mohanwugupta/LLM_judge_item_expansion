# PRD: Human Behavioral Validation of Retrained ISC Semantic Representations

**Status:** Ready for implementation  
**Repository:** Current local `IntegratedSemanticsControlContextInference`  
**Workspace:** `ISC-CI_LLM_validation/`  
**Development:** TDD, mandatory RED → GREEN testing, persistent scratchpad  
**Primary objective:** Test whether semantic representations learned from human, LLM-generated, and randomized feature norms can reproduce the original ISC-CI paper's human behavioral results.

## 1. Research goal

We have independently retrained ISC semantic representations on 12 feature spaces. All 48 new semantic models converged on their task-conditioned training targets. However, convergence does not establish that the representations predict human behavior.

We now need to test whether these representations can support human-like semantic similarity, induction, and context-sensitive judgments.

The project should answer three questions:

1. **Semantic learning:** Do the new ISC representations predict human similarity judgments before downstream training?
2. **Model reconstruction:** Can the existing pipeline reproduce the original ISC-CI model's predictions when given the original pretrained semantic representations and human feature norms?
3. **Full pipeline:** Can ISC-CI models trained with independently learned LLM semantic representations reproduce human behavior without relying on the original human-pretrained encoder?

Our central comparison is the performance of the complete pipeline against independently observed human judgments, not merely agreement with another model.

## 2. Scope and existing work

### Reuse the current experiment

Do not regenerate feature spaces or retrain Stage 1 ISC models as part of this experiment.

Reuse the completed semantic checkpoints and associated artifacts from the November 3 provisional training run.

Current conditions:

| Semantic source | Available Stage 1 seeds |
|---|---:|
| Human | 4 |
| Randomized human | 4 |
| V2 | 4 |
| V3 A/B/C | 4 each |
| V3.1 A/B/C | 4 each |
| V4 fixed-B locked | 4 |
| V4 fixed-B calibrated | 4 |
| V4 ensemble source-only | 4 |

The two large V4 completed ensembles remain deferred and should not block this study.

Also retain these original-model references:

- Original released ISC semantic models, with their existing checkpoint metadata.
- Original released ISC-CI checkpoints.
- `og_historical`, reproducing the historical ISC training environment.
- `og_corrected`, reproducing the original environment with the documented parsing correction.

The historical and corrected original controls are diagnostic references. They were trained with the original 350-object, 36-task, 2,896-output environment and did not achieve the strict new-model convergence criterion. Do not portray them as converged equivalents.

### Existing evaluation infrastructure

Inspect and reuse:

- `run_validation.py`
- `evaluate_validation.py`
- `run_paper_simulations.py`
- `run_human_behavior_validation.py`
- `HUMAN_BEHAVIOR_VALIDATION.md`
- Protocol 1.1.0 configuration and fidelity checks
- Existing original-paper simulation notebooks and data
- Prior model and human-behavior prediction tables
- Prior bootstrap and figure-generation utilities

Inspect the actual local code before implementing any new adapter. The public GitHub fork may not contain these newer files.

The original human judgments, stimuli, subject data, scoring formulas, mappings, and cross-validation rules must remain unchanged.

## 3. Engineering requirements

### Mandatory TDD

Every implementation milestone must use:

1. **RED:** Write the test first and demonstrate the expected failure.
2. **GREEN:** Implement the smallest change that passes.
3. **REFACTOR:** Clean up the implementation while preserving test results.
4. **REGRESSION:** Rerun the relevant existing scientific-fidelity tests.
5. **DOCUMENT:** Record the evidence and decision in the scratchpad.

Do not skip or weaken a test to make the pipeline pass.

Do not run full training before smoke tests, transfer tests, and original-model fidelity checks pass.

### Persistent scratchpad

Create or continue:

`docs/iscci_semantic_retraining/SCRATCHPAD.md`

Use a dedicated section:

`Human Behavioral Validation — November 2026`

For each milestone, record:

- Objective
- Files inspected or changed
- Test and command
- Expected RED failure and actual output
- Implementation
- GREEN result
- Regression results
- Scientific decisions
- Errors and unresolved questions
- Next action

Preserve earlier entries. Never overwrite the previous semantic-training scratchpad.

## 4. Milestone 1: Audit checkpoints, data, and evaluation code

### Objective

Confirm that every Stage 1 semantic checkpoint can be loaded and evaluated consistently.

Inspect the existing provisional training artifacts, especially:

- `REPORT.md`
- `RESULTS.md`
- `condition_summary.csv`
- `model_seed_results.csv`
- `object_crosswalk.csv`
- `released_self_agreement.csv`
- Stage 1 checkpoint and representation files
- Stage 1 training manifests

Create a manifest containing:

| Field | Requirement |
|---|---|
| Semantic source | Stable condition ID |
| Semantic seed | Original training seed |
| Checkpoint path | Verified local path |
| Feature source | Matrix ID and hash |
| Task classification | Taxonomy version and hash |
| Object inventory | Exact names and ordering |
| Representation dimensions | 293 × 64 for new models |
| Stage 1 convergence | Recorded, not inferred |
| Checkpoint hash | SHA-256 |
| Training configuration | Exact source configuration |

For original ISC checkpoints, record their actual 350-object inventory and model settings.

### Object mapping

The existing original-to-new crosswalk contains:

- 266 unambiguous matches
- 24 unmatched names
- Three category conflicts

Preserve this mapping for comparisons involving original 350-object ISC representations.

Do not infer semantic aliases or silently relabel mismatched objects.

If the original ISC-CI pipeline contains an authoritative mapping or saved 293-object embedding table, verify it separately against the original artifacts before using it. Do not assume that a partially matched 350-object checkpoint can support all 293 evaluation objects.

**Tests**

- Every declared checkpoint exists and loads.
- Representation shapes and object IDs match manifests.
- Wrong or duplicated object IDs raise errors.
- Missing objects cannot be silently replaced with zero or random embeddings.
- Checkpoint hashes match saved provenance.
- Existing artifacts remain unchanged.

**Deliverable:** Audited model registry and object mapping report.

## 5. Milestone 2: Reproduce the original ISC-CI human baseline

This is the first major scientific validation gate.

### Objective

Confirm that the current pipeline reproduces the original ISC-CI paper's behavioral predictions before testing the newly trained representations.

### Reference comparisons

Evaluate:

**A. Released ISC-CI checkpoints**

Load the existing released ISC-CI checkpoints and reproduce their saved behavioral predictions directly.

These form the authoritative released-model reference.

**B. Reconstructed original pipeline**

Initialize fresh ISC-CI models with the original released ISC semantic representations and train them on the human Leuven feature matrix using the existing downstream protocol.

This tests whether the pipeline reconstructs the original model from its components.

**C. Historical and corrected ISC semantic controls**

Evaluate the independently retrained original ISC semantic checkpoints where their object mappings permit.

If all required objects can be mapped through the verified original procedure, transfer them into fresh ISC-CI models.

Otherwise, restrict these controls to direct representational evaluation and clearly labeled common-object behavioral analyses when valid.

Do not manufacture full-coverage predictions for unmapped objects.

### Downstream training protocol

Preserve the previously verified ISC-CI training procedure:

- 400 epochs
- 1,024 episodes per epoch
- Batch size 128
- Adam learning rate 0.001
- Task-loss weight 0.5
- One- and two-example support sets
- Four downstream seeds, 0–3
- Frozen semantic embeddings
- Random initialization of all other trainable weights

Reuse the existing episode sampler, padding behavior, optimizer, and checkpoint format.

The baseline does not need to reproduce exact weights from independently initialized historical runs. It must pass the established deterministic item-scoring checks and the previously approved statistical-reconstruction criteria.

Preserve the original failure records. In particular, do not quietly change tolerances to resolve the previously documented PDF-versus-notebook stochastic context discrepancy.

### Tests

- Released checkpoints reproduce saved deterministic item predictions.
- Scoring matches the unmodified original model graph.
- Frozen semantic embeddings remain frozen.
- Training configurations match the validated protocol.
- Reconstructed baseline results pass the established statistical-fidelity gate.
- Existing baseline prediction files remain byte-identical.

**Deliverable:** `ORIGINAL_BASELINE_VALIDATION.md`, with numerical comparisons, failures, and exact reproduction commands.

**Gate:** Do not interpret any new LLM behavioral results until this reference passes, or any remaining baseline discrepancy is explicitly documented and scientifically assessed.

## 6. Milestone 3: Direct prediction of human similarity judgments

### Objective

Determine whether the newly trained ISC semantic representations predict observed human similarity judgments without any ISC-CI training.

This directly tests the quality of the semantic representations learned during Stage 1.

### Human data

Reuse the original ISC-CI paper's human similarity data for the nine domains:

1. Birds
2. Clothing
3. Fish
4. Insects
5. Mammals
6. Reptiles
7. Tools
8. Vehicles
9. Weapons

Use the original stimulus pairs, observed ratings, preprocessing, and reliability measures.

### Model predictions

For each Stage 1 checkpoint, extract the frozen 64-dimensional context-independent representation for every relevant object.

For pair \((a,b)\), calculate cosine similarity:

\[
s(a,b)=
\frac{\mathbf h_a^\top\mathbf h_b}
{\|\mathbf h_a\|\|\mathbf h_b\|}
\]

Compare the model similarities with observed human ratings using the original evaluation's domain-specific Pearson correlation.

Do not pool all nine domains into a single correlation.

Preserve the original human reliability calculation and describe what it measures. Do not treat it as an unconditional upper bound on model performance.

### Representation levels

Evaluate three separate predictors:

1. Raw source feature matrix
2. Learned ISC context-independent semantic hub
3. Original released ISC semantic hub, as a reference

For the original reference, use the validated object mapping.

For new models, evaluate all valid original-paper items. Run an additional common-item analysis when necessary to compare them fairly with original 350-object ISC representations.

### Statistical outputs

Save:

- Individual human ratings
- Individual model predictions
- Model seed
- Domain
- Stimulus pair and stable item ID
- Pearson correlation
- Prediction error where defined in the existing protocol
- Number of valid pairs
- Missingness
- Human reliability
- Paired uncertainty intervals

Average model results across seeds only after calculating the appropriate individual-seed statistics.

Do not average hidden-unit vectors across independently initialized networks.

### Core comparisons

- Original released ISC versus new human-trained ISC
- New human ISC versus randomized-human ISC
- New human ISC versus every LLM condition
- Raw features versus learned semantic hub within each condition
- Source quality versus human similarity prediction

For the latter, evaluate whether higher human feature-RDM agreement predicts higher human behavioral similarity agreement. Treat this as exploratory because the feature sources are related.

**Tests**

- Identical vectors produce cosine similarity 1.
- Pair ordering is correct.
- Human stimulus IDs map to the correct model objects.
- Missing items are reported rather than silently dropped.
- Pearson calculations match reference fixtures.
- All nine domains have correct human item counts.
- Changing the model seed changes only model predictions, not human observations.
- Raw-feature and hub predictions are not accidentally conflated.

**Deliverable:** Direct ISC-to-human similarity results for every available Stage 1 model.

## 7. Milestone 4: Test task-dependent semantic representations

### Objective

Check whether the newly trained ISC models reproduce a central representational result from the original ISC paper: task context should change which semantic properties are emphasized.

This is a separate evaluation from the ISC-CI human behavioral benchmark.

### Procedure

Using the original ISC representational analysis as the reference:

1. Extract each object's context-independent hub representation.
2. Extract its context-dependent representation under a supplied semantic task.
3. Construct the task-relevant feature representation for the object.
4. Calculate representational similarity correspondence using the original RSA method.
5. Compare the context-independent and context-dependent correspondence.

Run this analysis for the original released ISC, reconstructed original controls, newly trained human ISC, randomized ISC, and LLM-trained ISC models.

The original released analysis provides a reference of approximately:

- Context-independent correspondence: 0.377
- Context-dependent correspondence: 0.524

These values come from the original analysis and must not be treated as required targets for the modified 293-object training environments.

The current new models use 32 implemented task classes rather than the planned 33. Verify whether this reflects a genuinely empty original class or a classification error. Report the result.

Human feature-to-task classification remains provisionally unreviewed. The test must use the frozen existing assignments and identify the results as exploratory until classification review is complete.

### Tests

- Correct task identity is supplied for each representation.
- Context-independent representations are unchanged across task cues.
- Context-dependent representations respond to task cues.
- RSA matches the original implementation on reference fixtures.
- No unavailable task is silently substituted.
- Model results remain linked to the corresponding taxonomy version.

**Deliverable:** Task-dependent RSA comparison across original, human, randomized, and LLM-trained ISC models.

## 8. Milestone 5: Transfer new ISC representations into ISC-CI

### Objective

Test whether newly learned semantic representations support the downstream ISC-CI architecture.

For each Stage 1 model, initialize a fresh ISC-CI model using its learned semantic embeddings.

Use the exact same downstream training procedure as the original reference.

### Primary experiment: Matched source models

Train the 12 currently available matched conditions:

| ISC semantic source | ISC-CI feature source |
|---|---|
| Human | Human |
| Random human | Random human |
| V2 | V2 |
| V3 A/B/C | Corresponding V3 matrix |
| V3.1 A/B/C | Corresponding V3.1 matrix |
| V4 fixed-B locked | V4 fixed-B locked |
| V4 fixed-B calibrated | V4 fixed-B calibrated |
| V4 source-only | V4 source-only |

With four paired Stage 1 and Stage 2 seeds, this yields **48 new ISC-CI runs**.

For the primary design, pair semantic seed 0 with downstream seed 0, and so on. Record both seed identities separately.

If the original 350-object models are also transferred, create separate condition IDs. Never overwrite or relabel the released model reference.

### Focused crossed controls

After completing the matched experiment, run:

| Semantic source | ISC-CI feature source | Question |
|---|---|---|
| Random human | Human | Can human contexts compensate for corrupted semantics? |
| Human | Random human | Can human semantics compensate for corrupted contexts? |
| V2 | Human | Can LLM-learned semantics support human contexts? |
| Human | V2 | Can human semantics support LLM contexts? |
| V4 fixed-B calibrated | Human | Can generated/completed semantics support human contexts? |
| Human | V4 fixed-B calibrated | Can human semantics support generated/completed contexts? |

These six crosses add 24 downstream runs.

Do not launch the complete 196-pair factorial in this experiment. First establish whether the pipeline works and which mechanisms account for observed failures.

### Transfer checks

- Exact 293 × 64 semantic embedding alignment
- Frozen embedding parameters
- Correct padding representation
- Correct source matrix
- Correct output-head dimensions
- Newly initialized downstream parameters
- Deterministic seed and configuration handling
- Original graph/scorer parity
- Saved checkpoint reconstruction

**Deliverable:** Newly trained, independently initialized ISC-CI models with frozen human-, LLM-, and randomized-feature-derived semantic representations.

## 9. Milestone 6: Human behavioral evaluation of the complete pipeline

### Objective

Evaluate the new models against the same observed human behavior used in the original ISC-CI paper.

Do not construct a new behavioral benchmark.

Use the frozen protocol 1.1.0 and its existing source data.

### Human behavioral outcomes

| Outcome | Primary metric |
|---|---|
| Semantic similarity | Pearson correlation within each of nine domains |
| Inductive reasoning | Dataset-specific Pearson correlation across five datasets |
| Similarity asymmetry | Original directional and item-level metrics |
| Context-dependent similarity | Original effect direction and magnitude |
| Context-specific categorization | Original choice/preference measures |
| Context-dependent nonmonotonicity | Original argument-preference measures |

Retain the five original induction datasets: Bhatia Experiment 1, Bhatia Experiment 3, Han Experiment 2, Osherson Experiment 4, and Rips.

For contextual similarity, retain the original human-defined subsets: 38 positive-direction sets for direction agreement and all 41 sets for magnitude comparisons.

For asymmetry, retain the original significant-item subset separately from the broader item-level evaluation.

Use the existing LCA implementation and the authoritative common random seed from protocol 1.1.0.

### Prediction levels

For every condition, save and evaluate:

1. Raw input features
2. Newly trained ISC context-independent semantic representations
3. Full trained ISC-CI predictions

Direct hub similarity scores and full ISC-CI contextual judgments are not interchangeable. Report them separately.

### Evaluation rules

- Keep human observations fixed.
- Use the original stimulus sets.
- Preserve original scoring definitions.
- Preserve five-fold cross-validation for rating mappings.
- Do not refit evaluation mappings on test folds.
- Retain individual-item predictions before aggregation.
- Use the existing paired item/seed uncertainty procedures.
- Report the original human reliability estimates.
- Preserve each condition's valid-item coverage.
- Do not reinterpret argument-2 preference as percentage accuracy.
- Do not tune the model to maximize human behavioral correlations.

Human behavioral validation is an external test, not a source of training or model-selection feedback.

**Tests**

- Original paper item-probe predictions remain correct.
- All original human observations are loaded unchanged.
- Original scoring functions reproduce reference values.
- Cross-validation uses only training-fold information.
- Stochastic simulation seeds remain fixed as specified.
- Every reported aggregate traces to saved item-level predictions.
- Behavioral metric denominators and directions are correct.
- Existing historical evaluation files remain unchanged.

**Deliverable:** Complete human behavioral results for all newly trained matched conditions and focused crosses.

## 10. Milestone 7: Comparisons and analysis

Organize the analysis around three scientific questions.

### A. Does learning new semantics improve human behavioral prediction?

Compare the new human-trained ISC model with the original released semantic reference.

This is an informative but not strictly matched architectural/data comparison because the original training environment differs.

Within the new shared 293-object environment, compare human, randomized, and LLM-derived semantic sources.

### B. Are behavioral failures attributable to semantic learning or downstream context learning?

Use the crossed controls.

For example:

- If V2 semantics with human contexts perform well, but V2 semantics with V2 contexts perform poorly, downstream context learning may be a limiting factor.
- If human semantics with V2 contexts outperform V2 semantics with V2 contexts, the learned semantic representation may be limiting performance.
- If randomized semantics fail under human contexts, meaningful structure in Stage 1 matters for the downstream task.

Interpret these as experimental comparisons, not automatically as additive causal components.

### C. Does representational alignment predict behavioral alignment?

Compare Stage 1 geometry, direct human similarity prediction, and full ISC-CI performance.

Evaluate whether the conditions that recover human feature structure are also those that predict observed human similarity and induction judgments.

Do not assume this relationship must be monotonic. Prior feature-space experiments showed that stronger Leuven geometry did not consistently translate into better contextual behavior.

### Statistical reporting

- Four Stage 1 seeds and four paired downstream seeds
- Condition-specific means and seed variability
- Item-level paired contrasts
- Existing 2,000-draw bootstrap procedures where applicable
- Coverage and missingness
- Separate original-model reference uncertainty
- Prespecified human, random, V2, and V4 comparisons

Do not treat training seeds as independent human datasets.

Distinguish the scientific result from the engineering success criteria: a poor behavioral correlation is a valid outcome, not a failed implementation.

## 11. Implementation plan: RED → GREEN gates

| Milestone | RED test | GREEN requirement |
|---|---|---|
| M1: Inventory | Incomplete checkpoint registry | All references resolve with valid provenance |
| M2: Original baseline | Missing or incorrect original prediction | Released-model fidelity checks pass |
| M3: Direct similarity | Incorrect item mapping or correlations | Valid nine-domain human similarity results |
| M4: Task-dependent RSA | Incorrect task cue or RSA calculation | Original RSA fixtures reproduced |
| M5: Embedding transfer | Embedding misalignment or unfrozen gradients | Exact frozen transfer |
| M6: ISC-CI training | Incorrect sampling, loss, or model graph | Valid training and original graph parity |
| M7: Human evaluation | Mismatched scores or human observations | Original protocol reproduced |
| M8: Crossed controls | Misidentified source combinations | Every configured pairing runs correctly |
| M9: Statistics | Wrong pairing or missing coverage | Correct paired comparisons and uncertainty |
| M10: Preservation | Historical artifact changed | Original artifacts remain unchanged |

At each gate:

1. Run and document RED.
2. Implement and document GREEN.
3. Run focused regression tests.
4. Update the scratchpad.
5. Continue only when the gate passes.

Do not require the scientific outcomes to exceed a particular correlation to declare a test GREEN.

## 12. Execution controls

Add a small orchestration layer using existing local utilities.

Suggested commands:

```bash
python ISC-CI_LLM_validation/semantic_retraining/evaluate_isc_human.py \
  --condition human \
  --all-seeds

python ISC-CI_LLM_validation/semantic_retraining/validate_original_pipeline.py \
  --dry-run

python ISC-CI_LLM_validation/semantic_retraining/run_behavioral_transfer.py \
  --semantic-source v2 \
  --context-source v2 \
  --all-seeds

python ISC-CI_LLM_validation/semantic_retraining/summarize_human_behavior.py
```

These are proposed interfaces, not verified existing commands. Adopt local naming conventions and validate the actual implementation.

Required functionality:

- `--dry-run`
- `--resume`
- `--evaluate-only`
- `--condition`
- `--semantic-source`
- `--context-source`
- `--seed` / `--all-seeds`
- `--output-dir`

Do not begin the complete training cohort without a passing baseline and one successful short training/evaluation smoke test.

Save all outputs in a new versioned directory. Never overwrite historical checkpoints, predictions, or reports.

## 13. Required output artifacts

Suggested directory:

```text
ISC-CI_LLM_validation/
  artifacts/
    semantic_behavior_20261103/
      manifest.json
      original_baseline/
      direct_similarity/
      task_dependent_rsa/
      transferred_models/
      matched_conditions/
      crossed_controls/
      behavioral_predictions/
      statistics/

  reports/
    semantic_behavior_20261103/
      AUDIT.md
      ORIGINAL_BASELINE_VALIDATION.md
      RESULTS.md
      figures/
      source_data/
```

Keep the following information for every output:

- Semantic source and seed
- Context source and seed
- Stage 1 and Stage 2 checkpoint hashes
- Feature matrix hash
- Taxonomy and classification hash
- Human dataset and item IDs
- Model prediction and human observation
- Evaluation configuration and seed
- Valid-pair coverage
- Software/code provenance

## 14. Required figures

### Figure 1: Learned semantics versus human similarity

Display direct hub-to-human similarity correlations for the original reference, human-trained model, random control, and LLM models.

Show all nine domains and the original human reliability estimates.

### Figure 2: What does semantic training add?

Compare raw features, newly learned semantic representations, and full ISC-CI performance for the same human similarity datasets.

This tests how each stage changes human predictive validity.

### Figure 3: Original versus new pipeline performance

Compare the original released ISC-CI reference, reconstructed original pipeline, newly trained human pipeline, and matched LLM pipelines on the five induction datasets and original similarity tasks.

### Figure 4: Context-dependent reasoning

Show original context-effect direction and magnitude, as well as thematic and nonmonotonicity preference measures.

Preserve the observed human choice proportions.

### Figure 5: Source-crossing controls

Compare human, random, and LLM semantic sources crossed with human, random, and LLM context sources.

Emphasize whether performance changes primarily when the semantic representation or downstream context matrix changes.

### Supplementary results

- Stage 1 task-dependent RSA
- Per-seed results
- All conditions and datasets
- Human observation reliability
- Missing-item coverage
- Checkpoint and source provenance
- Original historical/corrected controls
- Original versus new object mapping

## 15. Acceptance criteria

The project is complete when:

1. The original released ISC-CI evaluation is reproduced under the existing fidelity protocol.
2. The original semantic-to-ISC-CI training path is reconstructed or any blocking discrepancy is documented.
3. Every available Stage 1 checkpoint has been evaluated against the nine human similarity domains.
4. The new ISC models have been assessed for task-dependent semantic structure.
5. All 12 matched conditions have completed four downstream seeds, or any incomplete condition is explicitly reported.
6. The focused crossed controls have been evaluated.
7. Original similarity, induction, and contextual human tasks have been scored with the frozen protocol.
8. Individual human observations and model predictions are saved.
9. Original and new model inventories are compared without unverified object mappings.
10. TDD RED → GREEN evidence exists for all implementation milestones.
11. Original artifacts and model checkpoints remain unchanged.
12. The results separate direct semantic learning from downstream context inference.
13. The report gives a clear answer to which LLM feature sources yield the most human-like predictions, on which tasks, and how much of that performance comes from newly trained semantic representations.

## 16. Non-goals

Do not:

- Regenerate or rejudge LLM feature spaces.
- Retrain ISC models unless an independently justified scientific correction is required.
- Change the 32-class provisional taxonomy during this evaluation.
- Use human behavioral outcomes to revise taxonomy assignments.
- Train the two deferred large V4 completed ensembles.
- Run all 196 possible crosses.
- Change original human datasets or scoring procedures.
- Tune for human behavioral correlations.
- Implement DRM false-memory experiments yet.

If task-class review later leads to corrected ISC checkpoints, evaluate those as a new versioned experiment rather than retroactively replacing this run.

## 17. Instructions to the coding agent

**Begin with the repository audit and original released-model behavioral replication.**

Use the existing training and evaluation code wherever possible. Avoid rebuilding the original-paper simulation and human-validation procedures.

Once the original reference passes, implement direct ISC-to-human similarity evaluation. This provides the first substantive result without requiring new ISC-CI training.

Next, test task-dependent semantic representations and embedding transfer.

Only then train the matched ISC-CI cohort and focused crossed controls.

Use TDD for every new component, preserve a detailed scratchpad, and run regression tests after each milestone.

The final report must answer:

**Can LLM-generated semantic feature spaces train ISC representations that, when used in ISC-CI, reproduce human semantic similarity, induction, and contextual reasoning without relying on the original human-pretrained semantic encoder?**