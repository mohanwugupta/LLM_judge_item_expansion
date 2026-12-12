# Workstream E Controls Specification

Frozen scientific scope: E1/E2/E3 of the environmental/computational interactions
PRD, governed by mega_prd.md and the prior hybrid scientific specification.
Historical hybrid modules, checkpoints and outputs are read-only. This module
does not call old preparation or fit planners. New artifacts use OUTPUT/E;
new reports use REPORT/E. Original scorer definitions and common228 identities
are reused. No semantic encoder or context-inference training is authorized.

## E1: Numerical And Inferential Repairs

Reproduce the frozen 114 undefined log-loss contrasts with numeric p-values.
Preserve two distinct repairs: inference guards applied to the saved diagnostics,
and regeneration from saved probability/item traces after repairing their source.
Never silently replace an undefined observed statistic with a finite-case mean.

Convert probabilities and targets to float64 before calculation. Validate bounds;
only overshoot within 1e-12 is numerical roundoff and may be clamped to [0,1].
Gross invalid/nonfinite eligible probabilities, nonfinite targets, unsupported
contexts and empty query domains remain undefined with explicit status. Exclude
support queries using their original identities. Retain the original prediction
clip of 1e-7. Entropy and cross entropy use scipy.special.xlogy, including exact
zero/one targets. Record exact-zero/one predictions, clipped targets, gross invalid
values, nonfinite entries, support exclusions and unsupported episodes. Target
counts are per mechanism; do not describe their sum as unique sampler episodes.

The paired bootstrap resamples independent environment draws, paired network
seeds and shared episodes, in that order. Network seeds are not independent
environment manipulations. Use the frozen 2000 draws and bootstrap seed20261219.
Undefined observed statistics suppress CIs and p-values even when some bootstrap
draws happen to be finite. Nonfinite replicates are excluded only from inference,
with requested/valid/invalid draw counts and p_denominator=valid+1 when used.
An empty finite set yields undefined inference, never nominal significance.
Holm uses finite p-values only within the original experiment/metric family;
every prespecified row remains, with full and finite family sizes recorded.

Inspect prior causal hierarchical differences, factorial statistics, completion
wrappers, direct interactions and Holm code. Execute constant-prediction boundary
probes; distinguish dynamically reproduced defects from source-code findings.
Hash audited source files and all reused inputs. Preserve frozen-vs-guarded-vs-
numerically-repaired tables. Completion/resumption verifies input and output hashes.

## E2: Adoption Audit

Regenerate the complete expected outcome inventory with original item_table on
the verified common228 task trials, NOT from available contrast rows or Q1.
All original similarity/induction datasets, asymmetry, context, thematic and
nonmonotonicity are included. Phenomena without human numeric outcomes remain
descriptive and are not fabricated as noninferiority tests.

Audit Q1_explicit, I_adaptive, P_cardinality and P_product for original human,
unified human and V6. Compare to Q0_native. For every original task/dataset check
Pearson and the original paper statistic, with original paper-selected directional
items and stable correlation moments. Shared items must be finite in both
mechanisms for ALL four paired seeds0-3, and match original human values, clusters
and selection flags. Coverage denominator is the original item inventory, not
either model's surviving rows. Missing original outcomes or seeds fail coverage.
Per-model maximum available coverage cannot substitute for paired coverage.

Frozen criteria are unchanged: computational Brier difference <=-.001 with
upper95<0; EVERY primary behavioral lower95>-.05; shared coverage >=90% for every
outcome. Paired Brier uncertainty uses seed20261218 and 2000 bootstrap draws.
Outcome CIs reuse original paired item-cluster/seed resampling and statistics.
Classify computational/behavioral/coverage failure separately. Per-dataset
classifications are undefined, reliable deterioration (upper95<-.05), noninferior
(lower95>-.05), or inconclusive precision. Equality at -.05 does not pass.
Neither nonsignificance nor incomplete coverage establishes noninferiority.
Report frozen/new decisions side by side, including responsible datasets.

## E3: Independent Application

One prespecified compact architecture, no architecture search: rank8 bilinear
interaction plus independently trainable diagonal interaction, additive vector
terms and a bias. For C contexts the parameter count is 2*C*8+3*C+1. Its only
inputs are learned context probabilities and the query membership vector.
The analytical dot-product scalar is neither an input nor an initialization.
The diagonal interaction starts random near zero, not at a mathematical solution.
No native query prediction, exact posterior or CI hidden representation is input.

24 separate readout jobs: unified human/V6 x seeds0-3 x explicit/known/OOF
memberships. Frozen nested decoders are reused; known and object-OOF results
remain distinct. Original human/NOVA are targeted replication only when a
specific scientific need is documented. jobs() is empty because there are no
native fits; readout_jobs() supplies list-of-dict fit metadata for deduplication.

Training uses exactly the same 2048 unique sampler episodes as Q3/Q4,
seed20261212, generating-context membership labels, and original support-query
exclusions. Adam .01, weight_decay1e-4, batch128, fixed80 passes. Record unique
episodes, repeated presentations, query-label exposures, updates and parameters.
Validation512 uses seed20261214; test512 reuses frozen seed20261213 episodes.
No human outcome enters training, selection or convergence. No early stopping.
Validation is diagnostic only: absolute difference of mean BCE in the last two
20%-of-budget windows <=.001 indicates a plateau, not a global optimum. Failed
convergence forbids an analytical-superiority interpretation. There is no
additional duration sweep or continuation selected using test/human outcomes.

Compare native, mathematical application, prior mathematical recalibration and
the independently learned mechanism on the same test episodes; reuse native/
analytic/recalibrated predictions. For finished readouts run original behavioral
scoring and upstream parity, without modifying decision/LCA settings. Per-seed
episode contrasts are diagnostics, not substitutes for a four-seed primary test.

## Execution Contract

- prepare(): verify prior source/report/parent-snapshot hashes; freeze E manifest
  and complete original outcome inventory. No model fitting.
- jobs(): [] (no new native training).
- readout_jobs(): 24 dictionaries with id, kind='readout', directory, reference_id,
  environment, seed, checkpoint, matrix, membership and exposure/cost metadata.
- run(allow_training=False): resumable E1/E2 production, then E3 status only.
- run(allow_training=True): E1/E2 plus explicitly authorized readout execution.
- run_readout(job): independently requires parent preflight passed=true and
  study.verify(), then shared training_lock()/budget(). No bypass flag.
- stable_diagnostic(p,truth,support,posterior=None,exact=None,generating=None,
  prevalence=None): old (diagnostics, calibration) return contract; numerical
  audit in diagnostics.attrs['numerical_audit']; unsupported rows preserved.

Readout checkpoints atomically retain model/optimizer/shuffle RNG, completed
passes and validation curves, with input hashes and optimization identity.
Completed artifacts verify hashes before reuse; partial work is not marked
complete. No E root completion marker is written while E3 remains outstanding.
Resources retain 6GB/process, 25GB/study, 48CPU-hours and one heavy worker.
Provisional readout cost is .05-.25 CPU-hours/job (1.2-6 total), to be profiled by
the parent before scheduling; no long training is launched during implementation.

## Reporting Contract

All filenames below are relative to REPORT/E. Parent rendering may read them;
it must not interpret incomplete E3 status as completed negative evidence.

- STATISTICAL_REPAIR_REPORT.md, ADOPTION_GATE_AUDIT.md,
  INDEPENDENT_QUERY_APPLICATION.md: self-contained report fragments with actual
  counts/status from production, not prospective success claims.
- paired_computational_contrasts.csv: experiment,family,a,b,metric,difference,
  ci_low,ci_high,p_centered_bootstrap,holm_p,matrix_draws,model_seeds,episodes,
  undefined_observations,requested_bootstrap_draws,valid_bootstrap_draws,
  invalid_bootstrap_draws,p_denominator,status,family_tests,family_defined_tests.
- guarded_saved_computational_contrasts.csv: same schema, guard-only repair.
- computational_old_vs_new.csv: keys experiment,family,a,b,metric; frozen columns
  suffixed _old, guarded columns _guarded; final repaired columns unsuffixed.
- numerical_source_audit.csv: root,reference,mechanism,target_roundoff_clipped,
  target_gross_invalid,target_nonfinite,prediction_roundoff_clipped,
  prediction_gross_invalid,prediction_nonfinite,prediction_exact_zero,
  prediction_exact_one,unsupported_episodes,old_undefined_logloss,
  new_undefined_logloss. Targets repeat across mechanisms.
- earlier_statistics_audit.csv: implementation,audit,observed_defined,p_defined,
  defect,source,source_sha256.
- original_outcome_inventory.csv: task,dataset,item_id,cluster_id,human,
  paper_selected. Frozen expected denominator, independent of model availability.
- adoption_outcomes.csv: environment,component,experiment,task,dataset,metric,
  difference,ci_low,ci_high,p_centered_bootstrap,holm_p,status,classification,
  original_items,shared_items,shared_coverage,coverage_pass,bootstrap counts.
- adoption_gates.csv: environment,component,difference,ci_low,ci_high,
  computational_improvement,behavioral_noninferiority,coverage_pass,eligible,
  computational_gate_failure,behavioral_gate_failure,coverage_gate_failure,
  failed_datasets (JSON list),bootstrap counts.
- adoption_old_vs_new.csv: environment,component; frozen _frozen and current
  _new overlapping fields, including eligible_frozen/eligible_new.
- independent_query_application_status.csv: id,environment,seed,membership,
  status; completed jobs add fit_information fields including converged,
  parameters,episode_presentations,gradient_updates,validation_tail_change.

Per-readout OUTPUT/E/readouts/<id> contains query_diagnostics.csv with
episode,mechanism,excess_brier,excess_logloss,status and computational_comparisons.csv
with a,b,metric,difference,CI/bootstrap columns. These are per-seed diagnostics;
the parent should aggregate paired four-seed item/episode results for inference.
