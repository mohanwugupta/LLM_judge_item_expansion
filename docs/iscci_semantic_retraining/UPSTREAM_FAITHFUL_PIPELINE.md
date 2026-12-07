# Upstream-Faithful ISC -> ISC-CI Pipeline

Version `isc-upstream-faithful-2`, introduced 2026-11-22. Use this original-first
profile for subsequent comparisons. Old studies/configurations remain unchanged.

## Current Result

Original ISC core RSA **passed**: released .3766/.5240; native fresh ten
.3674/.5079. The strict fresh-encoder downstream check **failed 3/33** required
statistics (Vehicles similarity, Weapons similarity, asymmetry R-squared).
Native nonmonotonicity preference was .59375 versus released .796875. All scorer
parity checks passed. This is partial replication, not complete ISC-CI fidelity.
**No adapted human or LLM fits have run.** They remain blocked by the gate.
See [the numerical report](../../ISC-CI_LLM_validation/reports/semantic_retraining_upstream_faithful_20261122_v2/RESULTS.md).

## Reference Versus Adaptation

The literal reference trains ten independent original ISC models, then four fresh
ISC-CI models all sharing fresh semantic model0, as in the released pipeline. Released weights are
never fresh-fit initialization: they supply the reproduction comparison and
fixed numeric row-provenance mapping only.

The adapted arm uses original-style training with current feature matrices and
frozen Qwen32 labels. Human is the default four-seed pilot; other enabled sources
are explicitly requested after reference replication passes.

| Setting | Literal Reference | Adapted Current Data |
| --- | --- | --- |
| Objects | 350 | 293 |
| Semantic outputs | 2,541 | Current frozen inventory |
| Task inputs | Original33 +3 auxiliary | Qwen32 +3 auxiliary |
| Size/category/naming | Original targets, all350 objects | Original metadata for266 verified mappings only |
| Biases/initialization | Enabled; original uniform[-.01,.01] | Same policy, different shapes |
| Optimization | Adam .05, batch64, fixed30 epochs | Same |
| Targets | Literal loader, including last-ID defect | Approved corrected full-vector targets |
| Stage 2 contexts | Original human385 | Matched condition's matrix |
| Stage 2 schedule | 400epochs,1024episodes, batch128, Adam .001, task-loss .5 | Same |
| Padding/scoring | Zero row, two-slot mean, original raw logits | Same; no mean-neutral intervention |

Original numeric task IDs are already in the original training file: no Qwen
labels or new named-class dictionary are required for the literal reference.
Adapted32 labels remain provisional/unreviewed. No Associated object memberships
are invented. The original parsing defect is historical-only, not restored in
corrected current matrices.

## Implementation and Gates

`semantic_retraining/upstream_faithful.py` executes selected definitions from the
pinned original `models.py`/`data.py` without changing their bodies. Optional
plotting imports are bypassed; the native constructor, initialization, Adam,
`.train` loop and original metric callbacks remain intact. All7,057 original
input/target rows match our historical adapter, including1,532 zero-target rows.
The original reversed-argument logged BCE is not mistaken for the optimized
BCEWithLogitsLoss; actual post-training errors are recorded separately.
Fixed30 completion is never relabeled as strict convergence.

Existing ISC-CI training/scoring modules stay unchanged. Tests compare their
initialization/loss/updates/every parameter against the unedited native fit.
The original public ISC-CI launcher is missing; exact historical optimizer/RNG
provenance cannot be recovered from the release.

The293-row mapping is recovered once from numerical agreement between released
ISC model0's sigmoid hubs and the saved ISC-CI table, retaining source-row reuse.
The same fixed original indices select each fresh encoder's own hubs; mapping
is not re-fit across networks' arbitrary coordinates. This numeric provenance
does not approve extra semantic aliases or metadata for the adapted arm.

Before any adapted training:

1. Verify pinned sources, frozen matrices/Qwen mappings, literal original row
   parity and transfer provenance.
2. Reproduce core ISC Analysis2 with ten fresh and ten released models using
   the original filtering/sampling and10,000 draws. Both correlations must be
   within the previously specified absolute .05 tolerance.
3. Train four fresh downstream models from freshly trained ISC hubs. Released
   deterministic statistics must match numerically; reconstructed originals use
   the existing frozen released-seed statistical envelope. All original scorer
   parity and required behavioral checks must pass.
4. Block adaptation if either gate fails. Retain failures without tuning
   thresholds, seeds, labels, features or optimizer settings to behavioral results.

These gates test core representational/original ISC-CI behavioral replication,
not every original ISC reaction-time/control simulation or formal equivalence.
CPU/runtime differences and unknown historical seeds preclude bitwise claims.

## Commands

```bash
python ISC-CI_LLM_validation/run_semantic_retraining.py --profile upstream-faithful --dry-run
python ISC-CI_LLM_validation/run_semantic_retraining.py --profile upstream-faithful --stage all --workers 4

# Only after both frozen reference gates pass:
python ISC-CI_LLM_validation/run_semantic_retraining.py --profile upstream-faithful --stage adapted --conditions human v2 v3_1_B v4_b_calibrated --workers 4

# Rebuild the completed local reference report without training:
python ISC-CI_LLM_validation/run_semantic_retraining.py --profile upstream-faithful --config ISC-CI_LLM_validation/configs/upstream_faithful.json --stage report

python -m pytest -q ISC-CI_LLM_validation/tests/test_upstream_faithful.py
```

Stages: `prepare`, `original`, `rsa`, `reference`, `adapted`, `report`, `all`.
`all` defaults to adapted human only, not every LLM or deferred large ensemble.
Original semantic seeds are always0-9; downstream/adapted seeds are always0-3.
Finished fits are hash-verified and reused. Unfinished original/downstream fits
restart; no native mid-epoch optimizer/RNG resume is claimed.

Invocations without `--profile` retain legacy dispatch for reproducibility.
Use the explicit new profile as the canonical original-first pipeline; archived
old configurations/checkpoints are not rewritten.

The profile defaults to `configs/upstream_faithful_fresh.json`, a fully fresh
reference fit with no dependency on the local draft-fit cache. The local results
use the explicit `upstream_faithful.json` replay configuration, which adopts the
same native fits already completed in this authorized reconstruction. No fresh
portable rerun was launched after the replication failure. `--conditions` selects
the evaluated adapted cohort; include human when comparing it with LLM sources.

## Dependencies and Outputs

Original RSA requires compatible Numba/llvmlite. Locally Numba0.62.1 requires
llvmlite>=0.45, while the global environment has0.44. Compatible llvmlite0.45.1
was installed **only** in `/private/tmp/iscci-original-rsa-deps`. Local commands use:

```bash
export PYTHONPATH=/private/tmp/iscci-original-rsa-deps${PYTHONPATH:+:$PYTHONPATH}
export MPLCONFIGDIR=/private/tmp/iscci-semantic-mpl
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

The temporary directory must exist. On the cluster use a compatible environment,
not the macOS build. No global package or original analysis algorithm was changed.

```text
ISC-CI_LLM_validation/artifacts/semantic_retraining_upstream_faithful_20261122_v2/
ISC-CI_LLM_validation/reports/semantic_retraining_upstream_faithful_20261122_v2/
```

Outputs include protocol/source hashes, original data audit/transfer map, native
training/checkpoints, RSA draws and gates, fresh downstream fits, original human
item/trial predictions, scorer/coverage checks, per-seed and paired item/seed
uncertainty, adapted provenance and actual errors/convergence. `RESULTS.md`
retains failed as well as successful replication checks. Prior scientific
artifacts are hash-snapshotted and verified unchanged before reporting.

The portable fresh configuration writes to
`semantic_retraining_upstream_faithful_fresh_20261122` under artifacts/reports;
the paths above identify the completed local replay result, not a claim that a
second fresh run has already completed.

Version2 adopts the same ten completed native fits and original RSA draws from
the version1 draft, checking all output hashes and archived execution source.
It does not retrain or select semantic seeds. Four draft downstream fits had
already started with varying semantic seeds when the binding discrepancy was
caught. They are preserved but excluded before any behavioral evaluation; the
source-signature guard stopped the draft. The strict reference fixes semantic0
in advance, not by selecting a favorable behavioral result.
