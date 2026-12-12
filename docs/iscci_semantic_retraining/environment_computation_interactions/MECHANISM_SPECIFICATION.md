# Workstream C: Environment by Mechanism

## Frozen Design

Implements attached C1-C7 and mega_prd.md Experiment 2.6. The objective is an
explanatory interaction, not an aggregate performance ranking. No human outcomes
enter preparation, condition selection, compression, normalization or training.
Existing matrices and representation checkpoints are read-only. No null search,
representation retraining, new responses, pooling sweep or sampling factorial.

Reference environments: actual V6 (B0), three validated primary B1 draws, three
validated primary B2 draws, historical randomized V6 (B_reference_random), original
human, unified human, and NOVA277. Historical random is not a B1 replicate.

The minimal neural extension is prespecified independently of behavioral results:

| Representation | Stages | Draws | Seeds | Cells | Existing | New |
|---|---|---|---|---|---|---|
| PCA64 | ISC, CI, BOTH | B1/B2 x 3 | 0-3 | 72 | 12 B1 CI | 60 |
| SVD64 | CI only | B1/B2 x 3 | 0-3 | 24 | 0 | 24 |
| Total | | | | 96 | 12 | 84 |

SVD ISC-only and BOTH are deferred, not failed experiments. There is no automatic
expansion gate. A later theoretical justification and explicit budget/design
revision would be required. Other environments receive reuse and cheap analytics
only. Native ISC64 CI fits are reused across all three stages. PCA's complete
stage design tests whether environmental sensitivity arises in semantic learning,
contextual experience, or their interaction. CI-only SVD is a targeted contextual
replication rather than an unrestricted factorial.

ISC-only: manipulated saved semantic representation, identical B0 context matrix.
CI-only: identical B0 representation, manipulated context matrix. BOTH: both
manipulated. Reuse saved PCA/SVD arrays with the existing global-moment matching
to the paired ISC64 seed before selecting the verified common228 rows. There is
no new PCA/SVD fitting. Verify names, common indices, source hashes, checkpoint
matrix contents, seed, CI400 settings and frozen embedding equality.

Native CI: width128, 400 epochs, 1,024 episodes/epoch, seeds0-3. Retain only
milestones2,100,400, final checkpoint and original Adam/RNG resumption states.
The parent owns study-wide 6GB RSS, 25GB storage and 48CPUh limits and the single
active-fit lock. C forecasts native tensor/Adam sizes for each actual matrix
width, includes native milestone model copies and evaluation allowance, and
scales prior V6 timing by output width with a 2x contingency. This is a forecast,
not a guarantee or a separate 25GB allocation. Training must pass the global
preflight and source/code registry verification; check budget each epoch.

## Coverage and Scoring

Audit raw overlap, inverse-prevalence weighted overlap, exact Bayesian inference,
PCA64CI, SVD64CI, ISC64CI, explicit learned-posterior context application. Use the
existing original item/scoring and fixed LCA procedures. No replacement human
scorer or decision tuning. Static baselines have no compatible context-dependent
LCA representation; preserve missingness rather than inventing one. Exact
impossible supports remain undefined. Explicit application is indexed by its
representation (e.g. explicit_ISC64), never pooled across representation families.

Static/exact baselines are context-matrix analytical alternatives, not claims of
neural stage-matched information access. Mechanistic stage comparisons are
native versus PCA with the corresponding fixed inputs; SVD is CI-only.

Reuse only hash-recorded completed prediction leaves; compute missing cheap
analytical predictions broadly. Frozen-model evaluation writes only under C.
Probe all B-family mechanisms on the SAME B0 episode bank, object IDs, supports,
and B0 exact query targets. Exclude support objects from query scores. Save native
and explicit probabilities, support/feature/object IDs, own-context posterior KL,
Brier and Brier excess, stable clipped log loss and excess, and calibration bias.
Own-context KL is diagnostic only: it is not substituted for performance under
the common fixed evaluation distribution. Non-B environments use their own
reference bank and are not treated as matched environmental null draws.

## Estimands and Uncertainty

Primary environment by mechanism contrast, separately for B1/B2, stage, task and
dataset: (null_other - B0_other) - (null_native - B0_native). Also estimate direct
environment by stage contrasts, semantic by contextual factorials
BOTH - ISC - CI + B0, and the difference of PCA and native factorials. Additional
static-versus-exact interactions use the context-matrix baseline definition.
Task moderation uses direct differences of these effects, not significance
differences; retain task and dataset identity and original response statistic.

Every component uses shared-defined items. Match explicit environmental draw,
network seed, item and item-cluster IDs; never match groups by array position.
Require the complete frozen draw0-2/seed0-3 inventory for primary conclusions.
Reject duplicate IDs, ragged draw/seed grids and inconsistent human/item metadata.
Fixed B0 references are broadcast algebraically, not counted as independent
environmental replicates. Analytic seed=-1 is a deterministic quantity.

Use the existing cluster-weight bootstrap and original paper statistics. Draw
environmental IDs, paired network seed IDs and item clusters jointly across all
contrast components. Seed draws are shared across matrix draws to retain paired
initializations. Center covariance inputs for numerical stability. Report the
observed direct contrast, percentile interval, centered bootstrap p-value,
requested/finite/undefined replicate counts, common coverage and maximum
available coverage. An undefined observed statistic has no interval or p-value,
even if some bootstrap replicates are finite. Holm correction excludes undefined
tests; retain the prespecified interaction family labels. Qualitative phenomena
without human responses are descriptive only. No inference from aggregate ranks.

## API and Parent Integration

Module: semantic_retraining.environment_interactions_mechanisms.

- prepare(): outcome-blind immutable manifest and coverage/cost audit; resumable.
- jobs(): list of96 fit-cell dictionaries (84 new,12 reuse); each has id, kind,
  directory, checkpoint, representation, family/environment, stage, draw, seed,
  matrix, embedding, reuse, epochs and episodes_per_epoch.
- fit(job_or_id): one guarded native fit, resumable Adam/RNG, global fit lock.
- evaluate(job_or_id, record=None): scoring/probes into C only; no fitting.
- offline(record=None): broad cheap analytics, historical frozen-model scoring,
  and evaluations of newly completed jobs.
- run(allow_training=False): offline and analysis by default; parent may enable
  the frozen job list only after preflight/global code_registry.
- interaction(frame, coefficients, metric, draws, seed, item_seed): reusable direct
  paired estimator; returns result dictionary and matched bootstrap samples.
- analytic_predictions(), query_metrics(), coverage_table(), planned_contrasts(),
  uncertainty(), validate_checkpoint(), verify_sources(): reusable helpers.

Artifacts: commonstudy.OUTPUT / 'C'. Reports: commonstudy.REPORT / 'C'.
No shared pipeline, configuration, old source or historical results edits.

## Reporting Contract

Parent renders root reports, figures and HTML from these C tables. Numerical
outputs are generated, not transcribed into this specification.

| File under REPORT/C | Columns |
|---|---|
| coverage_audit.csv | environment,family,draw,mechanism,status,checkpoints,stages,planned_cells,historical_random_not_B1 |
| coverage_observed.csv | family,mechanism,stage,draw,seed,task,dataset,total_items,defined_items |
| interaction_estimates.csv | contrast,interaction_family,family,mechanism,stage,outcome,task,dataset,metric,estimate,ci_low,ci_high,p_centered_bootstrap,holm_p,finite_replicates,requested_replicates,undefined_replicates,shared_items,maximum_available_items,environment_draw_ids,network_seed_ids,fixed_reference_not_environment_replication |
| task_interactions.csv | contrast,interaction_family,family,mechanism,stage,task_a,dataset_a,task_b,dataset_b,metric,estimate,ci_low,ci_high,p_centered_bootstrap,finite_replicates,requested_replicates,undefined_replicates |
| pending_contrasts.csv | contrast,interaction_family,family,mechanism,stage,outcome,task,dataset,metric,reason |
| qualitative_descriptive.csv | outcome,task,dataset,mean_prediction,interpretation |
| resource_forecast.json | estimated_cpu_hours,estimated_disk_bytes,new_ci_fits,reused_ci_cells,new_isc_fits,milestones,reference_context_width,evaluation_excluded,timing_contingency,extrapolation_not_a_guarantee |
| status.json | complete,interaction_rows,pending_contrasts,training_launched |
| RESULTS.md | Numerical findings from the completed direct estimates, intervals, coverage and explicit pending-cell limitations |

Machine-readable per-item inputs live in OUTPUT/C/analytic and evaluation leaves.
Each completed leaf has hash-verified complete.json and inputs.json. Missing
cells produce pending records, never an apparent successful full analysis.

Figure6 uses interaction_estimates.csv directly: facet behavioral
environment_x_mechanism rows by family, stage, task and dataset, map mechanism to
series, and plot estimate with ci_low/ci_high. Use metric=paper_statistic for
the original task statistics; do not combine incomparable task scales into one
ranking. Computational panels use outcome=computational and dataset as the
metric name. task_interactions.csv supplies explicit task-moderation intervals.
