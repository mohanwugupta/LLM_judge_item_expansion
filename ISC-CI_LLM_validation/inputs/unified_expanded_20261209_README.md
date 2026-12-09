# Unified and Expanded ISC / ISC-CI Results

Completed fixed ISC40/ISC-CI400 study, published December9,2026.
Start with `../reports/unified_expanded_20261208_v1/CONSOLIDATED_RESULTS.md`
and `../../docs/iscci_semantic_retraining/UNIFIED_EXPANDED_WORKFLOW.md`.

## Contents

Reports, figures, per-item predictions, uncertainty tables and recovery documentation
are committed directly under `reports/unified_expanded_20261208_v1`.

Git LFS archives `unified_expanded_20261209_outputs.part*.tar.gz` preserve:

- Complete semantic matrices, task labels and auxiliary labels/provenance.
- Frozen training registry, evaluation eligibility, named object identities and probes.
- All25 newly fitted ISC encoders and their5/10/20/30/40 semantic milestones,
  including native optimizer/RNG resume states.
- All224 newly fitted ISC-CI checkpoints, final epoch400 optimizer/RNG states,
  frozen embeddings, training curves and membership diagnostics.
- All newly fitted control-adaptation results and checkpoints.
- Three reused matched-domain seed0 encoders (human/V5/V6) that were not included
  in the earlier NOVA-only publication.

Each archive is independently extractable and below the Git LFS per-object safety
ceiling. `unified_expanded_20261209_publication_manifest.json` records every member's
SHA256 and every archive's size/hash. The builder verified archived bytes, not
just intended filenames. Archive parts must all be extracted.

Existing reference models and inputs are reused from earlier publications:
`nova_20261208_outputs.tar.gz`, `v6_full_pipeline_20261208_outputs.tar.gz`,
`luna_isc40_70_20261207_outputs.tar.gz`, and the original reference/input bundles
described by their READMEs. Reused control-directory symlinks are NOT followed;
their dependencies and checkpoint hashes remain in the registry/manifests.

## Restore

From the repository root:

```sh
git lfs pull --include='ISC-CI_LLM_validation/inputs/unified_expanded_20261209_outputs.part*.tar.gz,ISC-CI_LLM_validation/reports/unified_expanded_20261208_v1/**' --exclude=''
cd ISC-CI_LLM_validation
for archive in inputs/unified_expanded_20261209_outputs.part*.tar.gz; do tar -xzf "$archive"; done
```

Retrieve/extract the earlier dependency bundles when loading reused checkpoints.
Archives contain only regular files, with paths relative to the validation root.
Recorded provenance retains original absolute paths. On another machine, establish
an explicit path relocation/new execution manifest; do not silently rewrite
scientific source hashes or mistake missing dependency files for a reason to retrain.

## Exclusions

No credentials, environment secrets, live budget databases/backups, raw provider
receipts, downloaded pretrained embedding weights or runtime locks are published.
Paid labeling cost was conservatively accounted at$0.3401455 under the separately
authorized$20 cap; no training or publication API spending was incurred.

Redundant raw prediction caches, raw representation caches, and intermediate
ISC-CI epochs100/200/300 are excluded. Final per-item outputs and human data/scorer
sources are retained; these caches can be regenerated from fixed checkpoints and
frozen probes without retraining or paid calls. All excluded files remain intact
in the original local workspace.

The canonical completion flag is `artifacts/.../pipeline_status.json`, not the
legacy per-job `status.json`. Control protocol recovery is explicitly posthoc
and documented in `reports/.../controls/SCOPE_RECOVERY.md`; no numerical results,
labels, scoring settings or trained weights were changed by that repair.
