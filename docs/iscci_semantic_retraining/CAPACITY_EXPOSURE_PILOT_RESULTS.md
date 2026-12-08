# Capacity x Exposure Pilot Results

All four primary cells completed, with twelve milestone evaluations,24/24
original-scorer checks passed, and exact128/400 baseline weight parity. Seed0
only. Original frozen semantic inputs, judgments and sampler were unchanged.
No wider sweep was launched. The frozen numerical reports are preserved.

## Human Prediction

| Dimensions | Epochs | Induction mean r | Similarity mean r | Nonmonotonicity human-direction agreement |
|---|---:|---:|---:|---:|
| 128 | 400 | .394 | .236 | 20.0% |
| 512 | 400 | .463 | .299 | 26.2% |
| 128 | 1600 | .431 | .290 | 28.7% |
| 512 | 1600 | .457 | .305 | 21.2% |

Correlation columns are descriptive equal-weight means over five induction
datasets and nine similarity domains, not pooled correlations. The released
seed0 similarity mean was .559. Other directions were mixed: asymmetry agreement
was44%,52%,34%,30% in table order; context73.2%,80.5%,85.4%,85.4%; thematic58.6%,
48.3%,48.3%,51.7%. These changes are not uniform human-task recovery.

Nonmonotonicity argument2 preference is a DIFFERENT statistic:15.0%,16.25%,
28.75%,13.75% in table order, versus87.5% released seed0. Do not confuse it
with human-direction agreement above. The historical79.7% released reference
is a four-seed mean, not this pilot's seed0 value. Item-bootstrap intervals
and paired original-statistic contrasts are in statistics/. No interval here
captures between-training-seed uncertainty.

## Shared-Feature Learning

Fixed one-shot probes, all remaining real query objects, micro precision/recall:

| Dimensions | Epochs | Shared>=2 precision | Shared>=2 recall | Prevalence>=4 recall |
|---|---:|---:|---:|---:|
| 128 | 400 | 97.34% | 11.85% | 2.26% |
| 512 | 400 | 99.52% | 11.85% | 2.23% |
| 128 | 1600 | 99.67% | 11.66% | 2.02% |
| 512 | 1600 | 99.67% | 11.66% | 2.02% |

Singleton and shared-feature SUPPORT recall were100% in all four cells.
Singleton held-out query recall is undefined, not zero. Per-feature counts,
macro statistics, finer prevalence groups and requested-two-shot probes are
also saved. These measure consistency with the existing operational matrix;
source-only zeros are not independently verified negative judgments.

More capacity/exposure did not improve recovery of other positive objects
sharing a feature. The models became slightly more selective, not more complete.
Excellent support recall therefore must not be interpreted as broad feature
learning. High precision with low recall is consistent with conservative,
support-specific prediction; it does not establish a unique causal mechanism.

Mean training objective over the final50 epochs decreased from2.010 to1.980,
1.928 and1.912 in table order. Lower loss did not translate to improved shared
query recall. Context-RDM agreement with released seed0 was .388,.379,.382,.363;
dependent-RDM agreement improved .257,.295,.297,.330. Representation recovery
is therefore also mixed, not a global match. Hidden units were not aligned.

## Decision

The pilot provides partial support for capacity/exposure limiting some external
human predictions, but does NOT explain away the no-cutoff deficit or show that
the large feature space has been learned adequately.512/400 is the most
economical candidate for replication: its induction gain is larger than the
128/1600 gain and similarity is comparable, without four times the episodes.
Combining capacity and exposure adds little mean similarity gain and does not
improve induction over512/400 or shared-feature recall.

Propose, but do not automatically run, a four-paired-seed factorial replication
of all four cells on this same V4-B matrix. Require reproducible shared-feature
and external human-task evidence before extending unchanged contrasts across
other feature spaces. Keep the negative shared-feature finding as an explicit
outcome; do not tune feature judgments or thresholds to these human results.

## Files

- [Frozen numerical report](../../ISC-CI_LLM_validation/reports/semantic_retraining_capacity_exposure_20261207_v1/RESULTS.md)
- [Learning and feature prediction figure](../../ISC-CI_LLM_validation/reports/semantic_retraining_capacity_exposure_20261207_v1/capacity_exposure_learning.png)
- [All human-task figure](../../ISC-CI_LLM_validation/reports/semantic_retraining_capacity_exposure_20261207_v1/all_human_tasks.png)
- [Protocol and reproduction](CAPACITY_EXPOSURE_PILOT.md)

## Why the Cutoff May Help

### Confirmed Matrix and Exposure Differences

The unfiltered V4-B matrix has12,434 features and17,691 positive cells:
10,070 singleton features(81.0%),1,874 with2-3 positive rows,490 with>=4.
Singletons are spread over267 object rows. Under uniform-feature sampling,
81% of episodes therefore target singleton features, and90.49% of all episodes
are effectively one-shot after support capping. A singleton has no positive
query left once its positive object is used as support.

At400epochs the nominal expected episodes per feature are about33 unfiltered
versus836 with the original490-feature cutoff. At1600epochs the unfiltered
expectation is132, still about6.35 times fewer than the filtered400-epoch fit.
The pilot therefore does not rule out all exposure limitations: four times
the epochs did not match a25.4-fold increase in feature classes. Capacity alone
is insufficient to restore the behavioral profile in this single-seed pilot.

These are SOURCE-ONLY applicability matrices, not full cross-object completion.
Ungenerated cells are operational zeros, not independently verified negatives.
The feature `It has a roof` has only the carriage row positive, for example;
`It has tusks` has only elephant positive in this projected matrix. That is
recorded coverage under a particular feature text, not proof that the property
is truly unique in the world. Feature texts were inspected through the saved
source_resolutions.csv candidate-ID mapping; examples were not added or altered.

### Mechanistic Inferences, Not Unique Causes

More feature columns may represent specific phrasing or incompletely observed
applicability rather than more useful shared semantic dimensions. The original
cutoff indirectly favors traits independently recorded for several objects.
Training the unfiltered matrix can reward recognizing a support object and
rejecting everything else, even when the underlying property is actually shared.
The100% support recall/very low shared-query recall pattern is consistent with
this, but cannot uniquely establish it as the cause of the behavioral gap.

Feature-classification ambiguity is also structural. The model receives object
embeddings, not a feature description: different singleton feature IDs for the
same object have exactly the same singleton context input. No increase in hidden
width can make those identical inputs uniquely identify different task labels.
This ambiguity also occurs for shared features in one-shot training; the pilot
does not measure its unique contribution to the original-versus-LLM gap.

Do not attribute every discrepancy to LLM features. The retrained human-feature
pipeline itself differs from the released model on some tasks. Compare against
both matched retrained-human controls and the released reference, separately.
Among the tested V4-B variants, the original cutoff remains stronger overall,
especially on similarity/nonmonotonicity; it is not the winner on every task.

### A Defensible Next Cutoff, Not an Automatic Run

| Minimum positive object rows | Retained V4-B features | Positive cells |
|---:|---:|---:|
| 1 | 12,434 | 17,691 |
| 2 | 2,364 | 7,621 |
| 3 | 910 | 4,713 |
| 4 (original rule) | 490 | 3,453 |

Minimum3 has a task-based rationale: a two-positive support set still leaves
one positive object for a query. Minimum4 leaves at least two. Minimum2 permits
one-shot generalization but leaves no positive query in its two-shot episodes.
Counts follow the inherited293-row convention; released aliases/row reuse are
unchanged and are not independent semantic identity evidence.

An exploratory minimum3 condition is therefore a reasonable compromise, not a
claim of an optimal threshold. Freeze its rationale/settings before external
evaluation; do not search for a cutoff maximizing human correlations. Keep
the current>=4 baseline and do not automatically launch this or a broader sweep.
More complete cross-object applicability and carefully audited paraphrase
consolidation address a different problem than capacity or frequency pruning;
they would need separate authorization and preserve scientific provenance.
