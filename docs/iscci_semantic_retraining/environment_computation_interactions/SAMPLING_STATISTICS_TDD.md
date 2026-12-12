# Saved Sampling And Query Statistics

This bounded sidecar owns only environment_interactions_sampling_statistics.py,
its test file, and this document. It does not edit the A/E implementations,
historical modules, model outputs, checkpoints or existing report tables.
Runtime writes are NEW report tables/provenance; shared budget() performs the
parent's normal resource accounting. No preparation, fitting, prediction or
model-loading call is made.

## Parent Integration

```python
from semantic_retraining import environment_interactions_sampling_statistics as stats

# After A.summarize() has saved and completed A/statistics/all_items.csv.gz:
stats.run()

# Final report only; no E3 result tables before ALL24 readouts are complete:
stats.independent_query_summary()
```

Functions return machine-readable status/count dictionaries. run() may safely
be invoked before A finishes: all prespecified comparisons remain as undefined
pending rows, not silently omitted or described as results. Neither function
creates an A/E completion marker or changes an existing one. E3 returns
awaiting_all_24_readouts without writing its final tables until all24 are done.
The parent retains source freezing, scheduling, report rendering and publication.

## Statistical Contract

A job identities come from OUTPUT/A/manifest.json: environment, policy, draw,
seed and id. Filenames are not parsed for network seed identity. Structured
policies have one fixed prior (draw=-1), not three fabricated environmental
replicates. Shuffled policy families require all3 draws0-2 and all4 paired
network seeds0-3. A missing job or paired unit gives undefined primary inference.

For each own/common_uniform distribution compare native-uniform_native,
explicit-native, explicit-uniform_explicit,
uniform_posterior_reweighted-uniform_explicit, and
explicit-uniform_posterior_reweighted. Primary metrics are excess_brier,
excess_logloss and context_kl. Two additional stored diagnostics,
own_prior_excess_brier/logloss, retain the training-prior target separately from
the evaluation-distribution target; they are not silently pooled with it.
Negative computational differences favor the first mechanism.

Mechanisms are joined by episode identity within distribution and job. Across
paired seeds, episode inventories, generating contexts and support cardinality
must match. Production readers also check the CSV episode indices/labels against
saved own/common NPZ traces, and hash support/generating arrays across seeds.
Different prior draws retain their own episode populations. No comparison joins
independently sorted arrays with mismatched identities or silently drops NaNs.

Reuse E.computational_bootstrap for draw/seed/episode uncertainty. This resamples
paired seed indices across prior draws and paired episode indices across the
seeds/mechanisms within each selected draw. Fixed-prior uncertainty is conditional
on that prior, not evidence from independent prior manipulations. Record valid,
invalid and requested bootstrap counts and the finite-draw p denominator.
Undefined observed differences have undefined CIs and p-values. Holm uses only
finite p-values while retaining full prespecified families and their counts.
For A computational tests, families are evaluation_distribution/target_prior/
metric; for behavioral tests they are task/metric. Raw differences and corrected
p-values remain separate from scientific interpretation.

The direct behavioral interaction is:

```text
(native_policy - native_uniform) - (exact_policy - exact_uniform)
```

Read only OUTPUT/A/statistics/all_items.csv.gz. Match A_exact_env_policy and
A_exact_env_A0_uniform against A_env_policy_native and
A_env_A0_uniform_native. Reuse C.interaction with those four zero-sum
coefficients and its shared item-cluster/draw/seed bootstrap. Fixed exact cells
have seed=-1, and the uniform reference has draw=-1, indexed once rather than
treated as extra independent interventions. Report Pearson, original paper
statistics and mean continuous effects separately. No difference-in-significance
argument is made.

All behavioral outcomes come from the original common228 task inventory, not
the available contrast rows. Use the intersection of defined items across every
cell/draw/seed; report original/shared denominators and maximum available items.
Validate human, cluster and paper-selection metadata against the original
inventory. Only human numeric differences <=1e-12 from CSV roundtrips are
canonicalized on an in-memory copy; substantive differences are rejected.
No criteria, item identities, directional selectors or scoring rules are relaxed.

E3 aggregates explicit/known/OOF readouts for unified human/V6 across4 seeds.
Readout diagnostics already contain matched native Q0, analytic Q1/Q2 and
recalibrated Q3/Q4 computational baselines, so no models are rerun. Computational
metrics are Brier/logloss; the readout does not change context inference.
Behavioral readout frames are matched against the corresponding frozen hybrid
statistics/all_items rows with the same original-item and covariance-preserving
bootstrap rules. All24 completion records, original reference statistics and
input hashes must verify. Each primary comparison uses4 seeds, not singleton
per-job uncertainty. Failed held-out convergence leaves
analytical_superiority_interpretable=false, even when a loss contrast is defined.

## New Report Files

All result tables include difference, ci_low, ci_high, p_centered_bootstrap,
holm_p, requested_bootstrap_draws, valid_bootstrap_draws,
invalid_bootstrap_draws, p_denominator, status, family_tests and
family_defined_tests. Missing observations never receive nominal p-values.

| Relative To REPORT | Additional Key Columns |
| --- | --- |
| A/paired_computational_intervals.csv | environment,policy,evaluation_distribution,target_prior,a,b,metric,matrix_draws,model_seeds,episodes,prior_draw_ids,independent_prior_draws,fixed_prior_not_independent_replication,expected_models,available_models |
| A/prior_mechanism_interactions.csv | environment,policy,task,dataset,metric,contrast,coefficients,model_seeds,environment_draw_ids,network_seed_ids,original_items,shared_items,shared_coverage,maximum_available_items |
| A/sampling_statistics_provenance.json | status,expected_jobs,completed_jobs,computational_rows,behavioral_rows,computational_defined,behavioral_defined,sources,source_code_sha256,no_model_calls,no_input_writes |
| E/independent_query_computational.csv | environment,membership,a,b,metric,model_seeds,episodes,convergence_pass,analytical_superiority_interpretable |
| E/independent_query_behavior.csv | environment,membership,a,b,task,dataset,metric,model_seeds,original_items,shared_items,shared_coverage,maximum_available_items,convergence_pass,analytical_superiority_interpretable |
| E/independent_query_statistics_provenance.json | status,completed_jobs,computational_rows,behavioral_rows,sources,source_code_sha256,no_model_calls,no_input_writes |

E3 computational Holm families use metric; behavioral families use task/metric.
The schemas describe NEW tables only; old A and E report tables are untouched.
Source registries include the sidecar and the reused E/C statistical code plus
the actual saved input/complete records. Atomic report replacement supports
rerunning the sidecar as additional outputs become available.

## RED Evidence

Tests were written before the module existed. Actual command:

```sh
env PYTHONPATH=ISC-CI_LLM_validation OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest ISC-CI_LLM_validation/tests/test_environment_interactions_sampling_statistics.py -q
```

Initial RED: exit2, ImportError for the absent statistics module during
collection. Raw log /tmp/sampling_statistics_red.log.

Additional RED cycles were executed before adding each integration safeguard:

```text
Saved trace: TypeError: _trace_identity() got an unexpected keyword argument 'frame'
1 failed,16 passed in11.50s

Provenance/completion: two scientific safeguards absent
2 failed,15 passed in9.18s

Cross-artifact metadata: ValueError: Matched human/item metadata changed: human
1 failed,17 deselected in3.25s
```

The metadata RED used a1e-15 cross-artifact numeric perturbation and also requires
a .01 change to be rejected. Tests were not weakened; implementation now checks
against original outcomes with the explicit numerical tolerance above.

## GREEN And Actual Availability

Final targeted command used the sidecar, E controls, A sampling and C mechanism
test files. Actual result:76 passed in10.44s, exit0. Of these,18 are sidecar
cases. Raw log /tmp/sampling_statistics_green_final.log.

Tests cover episode/distribution identity, duplicate rows, manifest-only seed/
prior identities, fixed-versus-shuffled replication, paired covariance
cancellation, missing jobs/seeds/outcomes, undefined observed losses and
correlations, shared-item coverage, human metadata, exact finite-only inference,
no model/fit calls, completion gates, source hashes and read-only inputs.
An end-to-end24-job fixture verifies36 E3 computational comparisons and54
behavioral comparisons for one synthetic dataset, while hashing every simulated
source before/after. This is fixture validation, NOT completed neural evidence.

Actual repository invocation (exit0):

```python
stats.run()
# awaiting_sampling_outputs: expected_jobs64, completed_jobs0
# computational_rows400, behavioral_rows432
# computational_defined0, behavioral_defined0

stats.independent_query_summary()
# awaiting_all_24_readouts: expected_jobs24, completed_jobs0
```

The400 planned A rows comprise240 primary metric rows plus160 explicitly
labeled training-prior diagnostic rows. The432 direct interactions are8
environment/policy families x18 original outcomes x3 metrics. All are pending,
not negative findings. No final E3 CSVs were emitted on the real-data invocation.
With full original outcomes, E3 will emit36 computational and972 behavioral
rows. No new fit, checkpoint load, model evaluation or source-artifact rewrite
occurred.

## Source Hashes

| Source Or Evidence | SHA256 |
| --- | --- |
| Sidecar implementation | 0b90aaf7a1b418dcdf4d7fdfe19c66f0e56613dd859429fb1fbb25843f83c402 |
| Sidecar tests | 70eae0b54584369db3beaeee031be71b9dd5aed06aef9baffd5ae3e39cada046 |
| Initial RED log | a8627dabf7c07f09b11edaa0485db5f14b66c4aa262a030a8e8653b728c12370 |
| Saved-trace RED log | 9400e4dadd1e06d22f8df5d82e66e85ae8154374e48c398b95a4f7e7213162e7 |
| Provenance RED log | b1095aa769c2af029562cd3e66547210942c5828c15e74bd465e0f39b652fe7d |
| Metadata RED log | 0e50213b5144542bd4c55708a4a98d7a4d6e6400f4d04e38c169b5c99f155537 |
| Final GREEN log | d80d47906e63b512df345466ec0593f830e630ec173e90295c52fc5f1af4437f |
| Final availability/production log | 6fb7cde5e93fa9661c77a23ac4295aec8356427b6b7e9ea0405ce4a9b34f8214 |

The durable excerpts/counts above preserve RED/GREEN evidence; raw logs remain
at their stated /tmp paths for inspection. The parent source registry owns the
final study-wide code/artifact hashes and publication.
