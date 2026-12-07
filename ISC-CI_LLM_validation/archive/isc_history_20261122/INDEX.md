# Archived ISC History

Archived on 2026-11-22 when the primary workflow became the directly imported
original ISC trainer. Start new work with `../../isc_training.py` and
`../../../docs/iscci_semantic_retraining/ISC_TRAINING.md`.

## Contents

- `source_snapshot.tar.gz`: 77 pre-cleanup source/config/documentation files,
  including the previous dispatcher and native batch script. Contains a
  `SOURCE_HASHES.json` inventory. No model weights, secrets or large data bundled.
- `artifacts/`: historical semantic-retraining runs, including provisional,
  original-first, native, diagnostics, human comparisons and repaired controls.
- `reports/`: corresponding historical reports and label audits.
- `relocations.json`: every old path, archive destination and per-file checksum.

Twenty-five generated artifact/report directories were moved, not deleted.
Their old paths are relative symbolic links to this archive. Original metadata,
checkpoints, labels and numeric results retain their bytes; saved absolute-path
references still resolve. The links are local compatibility, not a new portable
data-distribution mechanism. Generated data/reports remain ignored by Git.

Some frozen modules/configs stay at their original source paths because
historical manifests hash them and Python modules derive their root there.
Changing them or replacing them with stubs would invalidate those experiments.
The complete pre-cleanup source snapshot here is the actual code archive;
in-place files are compatibility dependencies, not another primary trainer.

The archive is read-only history. Old output-directory guards deliberately reject
writing through links into this archive. To execute an old workflow, extract the
snapshot into a separate checkout or supply a copied config with a new output
directory and an explicit `--profile legacy`, `--profile upstream-faithful`, or
`--profile archived-native`. Existing final artifacts should not be overwritten.

## Not Moved

The pinned upstream repository, tracked frozen feature matrices and input bundles,
current Qwen classification archive, clean-room evidence/environment, original
ISC-CI validation/figures, and the new `artifacts/isc_training_*` runs are not
part of this move. Full V4 ensembles remain deferred, not discarded.

`archive_isc_history.py --apply` performed this one-time move and verified all
file hashes. It refuses conflicting destinations or a changed frozen source
snapshot. Do not rerun it after modifying current source as a generic cleanup.
