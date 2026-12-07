# Encoder Mechanism Diagnostics

Implements `PRD_ISC_encoder_diff.md` in the separate
`semantic_retraining_encoder_diagnostics_20261103` artifact/report namespaces.
Previous models, human observations, training protocols and figures are read-only.
New feature-class assignments remain provisional and await human verification.

## Commands

Run from the repository root with the scientific Python environment activated.
Use the same installed dependencies as the preceding human-comparison study.
Four CPU workers suffice; these commands do not reserve cluster GPUs or make
LLM API calls.

```bash
# Inspect the planned scope without writing or training.
python ISC-CI_LLM_validation/run_isc_encoder_diagnostics.py --stage all --dry-run

# Audit sources and run the existing-checkpoint diagnostics only.
python ISC-CI_LLM_validation/run_isc_encoder_diagnostics.py --stage diagnostics --workers 4

# Complete the small, frozen ablation/control design and reports.
python ISC-CI_LLM_validation/run_isc_encoder_diagnostics.py --stage all --workers 4

# Re-evaluate completed fits without training anything.
python ISC-CI_LLM_validation/run_isc_encoder_diagnostics.py --stage all --evaluate-only --workers 4

# Rebuild figures and the synthesis from saved predictions.
python ISC-CI_LLM_validation/run_isc_encoder_diagnostics.py --stage report

python -m pytest -q ISC-CI_LLM_validation/tests
```

`--output-dir` and `--report-dir` accept separate versioned paths with the
`semantic_retraining_` prefix. Required existing inputs include the preceding
human-comparison study, converged human/V2/V4/random encoders, fixed30 human
encoders, frozen human matrices, original data and released checkpoints.
Missing inputs fail rather than silently reconstructing or substituting them.
Saved models resume only with matching source signatures and identities.
Do not change frozen decisions or reuse the namespace for another design.

Stages are also individually available: `audit`, `trace`, `contexts`, `geometry`,
`decisions`, `train`, `evaluate`, `evaluation-geometry`, `schedule-probe`,
`count-probe`, and `report`. The default is `diagnostics`, not training.
An existing diagnostic manifest is source/hash-checked before ablations begin.

## Completed Scope

Read-only diagnostics use six conditions with four seeds each: released ISC-CI,
original-semantic reconstruction, human/human, V2/human, calibrated fixed-B
V4/human, and random/human. They retain the original 80 nonmonotonicity pairs
and the actual LCA contextual-similarity task's 41 sets.

Primary training reuses A0 and adds four seeds each of:

- A3: original biases and initialization.
- A2: verified-only original-style size/category/naming supervision.
- A0 semantic-exposure control: A2's training-only semantic repetition budget.
- A2 shuffled size/category control: matched graph, patterns, marginals and
  budget, with naming retained.

This creates 16 semantic and 16 fresh downstream fits. A2 uses auxiliary targets
only for 266 verified objects, never guessed targets for the remaining 27.
All conditions retain the 293-object/385-feature semantic inventory. Auxiliary
heads necessarily change capacity, dense negative supervision and loss dilution;
the matched controls and per-seed exposure/error tables document these limits.
Budget controls need not meet the convergence threshold and are labeled honestly.

The separately frozen exploratory A4 reference reuses all four existing fixed30
human encoders and adds four fresh downstream fits, not new semantic training.
Its learning-rate/budget/stopping bundle is not an isolated learning-rate test;
the source encoders remain nonconverged. It was motivated by existing geometry,
not by selecting a successful behavioral condition or seed.

A1 (restored 33-class taxonomy) remains blocked on independently reviewed,
behavior-blinded feature assignments. No associated-object targets are invented.
No combinations or broad sweep were run.

## Scoring and Interpretation

The source implementation uses **raw argument-logit ordering**, not LCA, for
nonmonotonicity. Strict `argument2 > argument1` is retained; ties are False and
not reverse preference or chance accuracy. All 80 pairs share their conclusion.
Swapping contexts reverses the paired margin, and constant context forces ties.
Common positive scaling or a common offset cannot change this native ranking.

Actual LCA logits, drift inputs and choice probabilities are separately traced
on contextual similarity with the original parameters and row/distractor RNG.
Native effects must replay saved predictions. No choice parameters are fitted.
Constant-context interventions are explicitly out-of-distribution diagnostics.

Per-unit contributions and both endpoint-gate decompositions are within-model
algebra, not neuron alignment or unique causal attribution. Original 350-object
references use only the 266 verified mappings; the released 293-object semantic
table is kept distinct. Only semantic hubs transfer into fresh ISC-CI training,
not the Stage 1 task-context or context-dependent weights.

The exploratory support-count diagnostic uses the existing 1,317 frozen probe
supports and 293 queries, excluding queries in the support. Human ratings and
nonmonotonicity outcomes do not fit the baseline. Centered margins are explicitly
non-native diagnostics, not improved benchmark scores or calibrated probabilities.

All new downstream fits retain the original 400-epoch protocol, human contexts,
human items, scoring, grouped cross-validation and 2,000-draw item/seed uncertainty.
Human outcomes never change feature decisions, thresholds, labels or training.

## Outputs

Within `ISC-CI_LLM_validation/artifacts/semantic_retraining_encoder_diagnostics_20261103`:

- `audit.json`, `preservation_initial.json`: source and prior-artifact integrity.
- `trace/`: item scores/choices, contexts, hubs, projections, gates and readouts.
- `contexts/`: within-model interventions and complete actual-LCA numeric traces.
- `geometry/`: activation distributions, matched-object RDMs and item geometry.
- `training_decisions.json`: immutable primary training decisions.
- `semantic_models/`, `downstream_models/`: new fits with training manifests.
- `evaluation/`: all original item/trial predictions, task RSA, direct similarity,
  exposure, convergence, uncertainty and metadata-coverage sensitivity.
- `schedule_probe_decision.json`, `schedule_probe/`: secondary A4 reference.
- `count_probe_rule.json`, `count_probe/`: independent support-count diagnostic.
- `qa/`: final numerical, integrity and figure-rendering checks.

The matching report directory contains `RESULTS.md`, four SVG/PDF/300-dpi PNG
figures, source tables and a hashed manifest. Scientific decisions and remaining
confounds are recorded in [ENCODER_DIAGNOSTIC_DECISIONS.md](ENCODER_DIAGNOSTIC_DECISIONS.md).
TDD evidence, results and unresolved questions are in [SCRATCHPAD.md](SCRATCHPAD.md).
