# Localizing Inference Differences

Immediate question: Does the label posterior explain native query behavior?

Theoretical purpose: Separate explicit label identification from use of a distributed context representation.

All macros below are descriptive; dataset-specific paired estimates and intervals are in paired_contrasts.csv. Missing correlations are not zero. Scientific conclusions are restricted to these environments, probes and controls.

- human_original_ISC64: native similarity 0.541 (36 defined dataset/seed statistics); hybrid 0.524 (36 defined dataset/seed statistics); exact 0.514 (9 defined dataset/seed statistics).
- human_unified_ISC64: native similarity 0.540 (36 defined dataset/seed statistics); hybrid 0.637 (36 defined dataset/seed statistics); exact 0.654 (9 defined dataset/seed statistics).
- v6_ISC64: native similarity 0.528 (36 defined dataset/seed statistics); hybrid 0.603 (36 defined dataset/seed statistics); exact 0.609 (9 defined dataset/seed statistics).
- nova_ISC64: native similarity 0.494 (36 defined dataset/seed statistics); hybrid 0.496 (36 defined dataset/seed statistics); exact 0.536 (9 defined dataset/seed statistics).
- human_original, paired training-distribution diagnostics: mean context KL=0.354; native-minus-hybrid query Brier excess=+0.01159, paired95%CI[+0.00976,+0.01347]. Negative favors native query computation; positive favors analytic application of the label head. These intervals resample both episodes and the four seeds, not human judgments.
- human_unified, paired training-distribution diagnostics: mean context KL=0.381; native-minus-hybrid query Brier excess=+0.00412, paired95%CI[+0.00361,+0.00469]. Negative favors native query computation; positive favors analytic application of the label head. These intervals resample both episodes and the four seeds, not human judgments.
- v6, paired training-distribution diagnostics: mean context KL=0.557; native-minus-hybrid query Brier excess=+0.00495, paired95%CI[+0.00328,+0.00703]. Negative favors native query computation; positive favors analytic application of the label head. These intervals resample both episodes and the four seeds, not human judgments.
- nova, paired training-distribution diagnostics: mean context KL=1.106; native-minus-hybrid query Brier excess=+0.01183, paired95%CI[+0.00922,+0.01529]. Negative favors native query computation; positive favors analytic application of the label head. These intervals resample both episodes and the four seeds, not human judgments.
- Fixed LCA numerical sensitivities: maximum per-model directional-change fraction=0.000; maximum mean absolute effect change=0.00000. No directional changes were observed for these clips; this does not establish continuous validity or robustness to all decision parameters.

Prototype validation passed for 133/144 checkpoints on independently sampled held-out episodes. Failed prototypes are not used as valid oracles. Exact and generating-context analytic readouts are explicit matrix-membership oracles, not substitutions for a native128-dimensional state. Native/hybrid/query-excess errors, ambiguity, prevalence, cross-category supports, calibration and coverage are saved item-wise. Original scorer parity is checked and LCA uses fixed decision parameters. Clip and probability/logit sensitivities are recorded rather than tuned.

Alternative explanations and limits: The label head need not exhaust information in the hidden context state. A hybrid/native difference does not uniquely identify failed application. Prototype decoding validates a fixed context library, not every global context ID, and averaged prototypes may be OOD.

Falsifiable next prediction/test: A true identification bottleneck predicts improved query prediction when independently validated context information is supplied; failures despite valid identification instead implicate application/readout.
