# Interim Feasibility: Not Final Cognitive Results

Immediate question: can the proposed environmental interventions be constructed
while retaining their specified controls?

Higher-level purpose: separate environmental information from learning mechanisms
without selecting interventions for their human prediction scores.

## Completed Offline Checks

| Intervention | Independent candidates | Valid | Primary training draws |
|---|---:|---:|---:|
| A2 random325 | 5 | 5 | 3 |
| A3 approximately prevalence matched325 | 5 | 5 | 3 |
| A4/A5 cross-category contrast | 5 pairs | 5 pairs | 3 pairs |
| B1 margin/task-stratified null | 5 | 5 | 3 |
| B2 category/task-stratified null | 5 | 5 | 3 |
| A6/A7 context-information contrast | 5 searches | 0 pairs | 0 |
| A8/A9 query-information contrast | 5 searches | 1 pair | 0 |
| B3-F selected feature-pair preservation | 3 | 0 | 0 |
| B3-O experienced object-pair preservation | 3 | 0 | 0 |
| B4-R redundancy preservation | 3 | 0 | 0 |

All feature inventories retain original memberships. Cross-category selections
preserve exact coarse prevalence-bin quotas and the frozen approximate count and
degree-distribution tolerances. They do not match every individual row degree or
every exact prevalence count. Original maximum prevalence171 exceeds unified134.

Both B nulls preserve original V5 positives, K10 structural zeros, full277 margins,
common228/complement feature margins, and row-by-task/CI-retention degrees. B2
additionally preserves category-by-feature margins. The historical random control
does not impose all these additional controls and remains a separate reference.
No chain is claimed to be a uniformly sampled equilibrium null.

Exact singleton/pair support enumeration normalizes correctly. Independent native
sampler checks pass for A0/A1 (512samples each) and the two selected A8/A9
inventories (8192samples each). These finite MC checks validate computation, not
the cognitive usefulness of low entropy. Complete-inventory selection-aware query
baselines are distinct from naive feature-prevalence baselines.

## Conditional Failures

B3-F final selected-count MAE .293-.355, below its start but above the required.10;
only70.7-74.6%exact matches versus required90%. B3-O normalized pair RMSE
.105-.114 exceeds.05. B4-R selected duplicate equality48.4-51.6%versus99%, and
global duplicate-count error12.1-12.3%versus5%.

Implementation budget clarification: these searches used20,000static proposals
per branch, approximately5,200valid checkerboards, rather than20,000accepted or
valid checkerboards. These are failures under this finite search budget, not
proof that the targets are unattainable. They do not justify interpreting a null
cognitive effect or relaxing matching tolerances after seeing behavior.

## Production State

55offline tests passed. Both native trainers resume exactly on synthetic prefix
tests. Original-scoring parity passed on one reused actual V6 model. Resource
profiling retained safe prefixes and estimated6.4-12.8hours for the primary queue
with two workers. Approximately7.2GBcheckpoint disk was forecast; measured peak
profile RSS was1.4GBper process.

The detached coordinator has started A0/A1 training. This note does not assert
that the original/common-domain reversal replicated or that any manipulation
improved cognition. The original-versus-unified common-domain interpretation gate
is generated after all eight reference fits and their evaluations. Conditional
source-inventory replication and empirical synthesis are not yet complete.

## Conclusions

Established: feasible primary inventory and lower-order randomization controls.
Ruled out by design: unintended changes in semantic task-pair eligibility, native
training duration, width, padding and frozen encoders within A comparisons.
Unresolved: actual behavioral effects, mechanism interactions, finite-chain
exploration and source generalization. The next decisive analysis is the matched
common-domain A0/A1 comparison, followed by the already frozen primary contrasts.
