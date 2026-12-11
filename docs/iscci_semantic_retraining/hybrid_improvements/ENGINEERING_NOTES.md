# Implementation Notes

The original ISC manuscript and ISC-CI manuscript were read from the local source
PDFs, including ISC-CI pp23-24 (supervision and mean context formation). The
completed foundations reports and mega_prd.md supplied the prior experimental
constraints. No new behavioral parameters are derived from paper summaries.
Actual released scorers, frozen common228 stimuli and verified checkpoints are
the computational reference.

The decoder uses a vectorized primal ridge solution, with the SAME alpha grid,
object folds, train-only standardization and nested selections as the earlier
probe. A test checks numerical parity against that earlier implementation. This
avoids thousands of separate iterative target fits without changing the ridge
objective. Full-known-object estimates and object-disjoint estimates remain
separate. All concepts were known to the frozen one-hot semantic encoders.

Original item_fidelity reconstructs a native architecture, so it is not an
appropriate adapter/pooling parity check. The new scorer_parity instead passes
the SAME named experimental mechanism through the unedited released argument
helper and our existing batching helper. NaN coverage must agree as well as
finite logits. It does not claim that an experimental mechanism equals native.

Original induction includes three-premise items. New pooling supports these as
out-of-training-domain evaluations: masked mean, real-cardinality/2, and product
over the real inputs; singleton product is squared embedding. All training stays
one/two-shot. Stored padding and query representations remain unchanged.

The positive synthetic collision has distinct contexts in an explicit binary
matrix, with exact posteriors and query targets. A native mean collision imposes
an equal-mass .25 Brier floor. Products resolve that example, not all possible
collisions: coordinate-rearranged pairs can also share means AND products.
Approximate realistic collisions do not prove impossibility.

The full analytic reliability grid has exact context posteriors. It is labeled
separately from the native-label-head integration comparisons. Exact context-only
predictions are deduplicated across irrelevant semantic-network seeds. True
semantic-hub-dependent predictions retain their real four-seed variation. Shared
actual/actual endpoints are counted once, not once per matrix draw.

Readout fitting uses2048fresh generating-context episodes;512independent episodes
measure its computation. This is not409600CItraining episodes. Normative and
intact-reference targets differ when the training environment is corrupted.
Covariance-aware integration uses correlated residuals, not independent-evidence
precision addition. Neither the corruption fraction nor human responses fit its
parameters. Eligibility prefers cardinality over product if both pass, and only
combines independently supported components. The source matrices never change.

Additional mathematical validity diagnostics do not add fits or alter frozen
intermediate matrices. Movement characterization distinguishes all eligible
completion positives from initially swappable positives under valid double-edge
switches; this is not a claim about global graph reachability. Report both
denominators. A mask-only OOD probe changes the singleton context mean without
adding cardinality or changing weights/queries/padding; pair predictions remain
identical. This separates an input-rescaling effect from P1's extra count access,
but does not isolate their roles in a newly trained model.

Publication remains a separate completed-study stage. Launching a process is not
completion, and completion is not remote publication. Final gates check all fits,
children, scorer parity, frozen code/checkpoints, reports and eight figure sources.
