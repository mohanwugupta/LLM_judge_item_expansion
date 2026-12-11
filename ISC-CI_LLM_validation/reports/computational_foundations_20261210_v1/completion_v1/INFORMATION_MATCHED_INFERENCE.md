# Information-Matched Inference

Immediate question: Can access to both sources explain compensation?

Theoretical purpose: Avoid confounding an inference mechanism with privileged semantic input.

All macros below are descriptive; dataset-specific paired estimates and intervals are in paired_contrasts.csv. Missing correlations are not zero. Scientific conclusions are restricted to these environments, probes and controls.

The fixed k10/.5extension applies semantic-neighbor smoothing to contextual membership with the same frozen semantic encoder, using no human-fitted weights. Semantic-only inference is reported as a distinct source.

- human_original_ISC64: informed induction 0.483 (20 defined dataset/seed statistics), native 0.475 (20 defined dataset/seed statistics), context-only exact 0.426 (5 defined dataset/seed statistics).
- human_unified_ISC64: informed induction 0.456 (20 defined dataset/seed statistics), native 0.468 (20 defined dataset/seed statistics), context-only exact 0.343 (5 defined dataset/seed statistics).
- v6_ISC64: informed induction 0.527 (20 defined dataset/seed statistics), native 0.465 (20 defined dataset/seed statistics), context-only exact 0.489 (5 defined dataset/seed statistics).
- nova_ISC64: informed induction 0.260 (20 defined dataset/seed statistics), native 0.423 (20 defined dataset/seed statistics), context-only exact 0.292 (5 defined dataset/seed statistics).
- Direct native-minus-informed interaction intervals on shared-defined items: 1 below zero, 1 above zero, out of 36 task/dataset contrasts. These are unadjusted95%intervals, not an aggregate test or causal percentage.

The extension remains undefined when its context-only posterior has zero evidence; it is not claimed to solve every unsupported context. Deterministic semantic-only predictions are deduplicated across identical input inventories rather than counted as four inference seeds.

Alternative explanations and limits: This tests one interpretable integration rule, not every analytic model. The smoothing extension uses the same64-dimensional frozen encoder; semantic-only feature inference has access to raw semantic memberships and is a different information-rich baseline, not an exactly matched compressed-input comparison. Any remaining neural advantage can reflect a better integration rule, continuous hidden information or behavioral readout. The original exact model is optimal for its specified context sampler, not necessarily for human cognition.

Falsifiable next prediction/test: If information availability is sufficient, fixed semantic-informed models should reduce the context-only deficit on new corruption draws without fitting human responses.
