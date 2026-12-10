# Development Corrections and Interpretation Safeguards

This is a new, versioned offline analysis. No historical matrix, checkpoint,
training configuration or behavioral result was changed.

## Numerical Diagnostics

Initial posterior-predictive sums occasionally exceeded1by floating-point
roundoff. Binary entropy/logloss then became undefined despite a valid underlying
probability. A RED regression test reproduced this; bounding the mathematically
defined probability to[0,1] produced GREEN. All54experience inventories were
recomputed with identical support plans and seeds. Their earlier diagnostic files
remain under `initial_numerical_diagnostics/inventories`, not as primary estimates.

The primary neural aggregate is
`all_neural_probe_statistics_corrected.csv.gz`. Losses were recomputed from the
already saved full neural probability arrays and bounded exact targets; no new
neural forward passes were required. Support identity equality was checked.
Per-model original probe tables are retained as initial derivation records, not
the primary corrected query-loss summary. Context probabilities/KL are unchanged.

## Protocol Semantics

The exact implemented protocol disallows repeated real supports. The prespecified
noisy sensitivity instead uses iid draws with replacement, which can legitimately
repeat an object. A RED/GREEN test caught an overly broad duplicate rejection.
All noisy prediction sets were recomputed; previous ones remain in
`initial_numerical_diagnostics/noisy_cache`. No actual-sampler posterior or feature
assignment was changed by this sensitivity correction.

Undefined exact inference is not a negative prediction. The historical trial
wrapper requires finite neural predictions, so a new item-only wrapper reuses its
item definitions and native argument scorer while preserving explicit NA/status.
Its defined-item prediction parity is tested. In particular, NaN drift arrays
never enter an accumulator and turn into accidental argmax choices.

## Released Static Comparison Functions

The original module's `data`, `models` and `utils` dependencies are loaded from
its own preserved directory and the caller's module namespace is restored.
Binary inputs are serialized as numerically identical floating-point values for
the original SCM's in-place division. Its category index is explicitly named
`Name`. Batches stay below the228-object matrix size to avoid its equal-shape
paired/cross-matrix cosine ambiguity. No upstream scientific code was edited.

Tversky's input cutoff1interprets the already frozen binary positives; it does
not rethreshold human rater counts or revise judgments. Its original single-
premise limitation is preserved. The original summed-premise overlap is centroid
cosine. Raw union cosine and fixed inverse-prevalence overlap are separately named
matched-matrix diagnostics. Static context-sensitive accumulator inputs are marked
incompatible rather than invented.

## Scientific Comparisons

The full787-versus277NOVA environment contrast uses actual historical inventories.
The restricted228context comparison is a separate encoder-only control with
mathematically unchanged Bayesian predictions. Matched-vocabulary and locked-
inventory controls remain separate. Shared-defined paired comparisons and
available-item descriptive summaries are both retained and explicitly distinguished.

All deterministic mechanisms contribute once to item resampling, not four fake
network seeds. The vectorized bootstrap reproduces the original statistics under
repeated-item weights. Additional uncertainty uses paired sampled probes and
existing model seeds, not independent semantic environments. Scale mappings use
held-out item clusters and do not fit a Bayesian prior or likelihood to humans.

The initial validation gate ran9tests and30,000synthetic sampler episodes. Further
TDD added coverage/parity, original-static integration, roundoff, query-ID safety,
unordered support and crossed-bootstrap tests. The final suite has18new tests;
the combined new/Experiment1.1 measurement regression has40tests. Final stdout
and hashes are saved separately in the artifact bundle. Development snapshots
may contain deliberately superseded diagnostics; current code, corrected tables,
the final manifest and the named primary reports define the released analysis.
