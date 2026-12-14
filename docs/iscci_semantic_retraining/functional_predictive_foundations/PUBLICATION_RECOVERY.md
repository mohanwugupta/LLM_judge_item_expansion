# Publication Recovery

The scientific study completed all 192 controller fits, 96 application readouts,
424 inference cases, reports and ten figures. Its original source registry,
scientific completion marker and reproducibility manifest remain unchanged.

The initial publisher verified fifteen gzip bundles but stopped before committing:
raw results plus archives occupied 25,444,993,087 bytes, above the unchanged
25,000,000,000-byte study ceiling. This was a packaging failure, not failed science.

The publication-only `ISC-CI_LLM_validation/publication_compaction.py` utility
uses the original inclusion rules and third-party license exclusions. It verifies
scientific completion and all source/report hashes, records checksums of the
obsolete unpublished gzip copies, and rechecks every retained raw source before
removing only those regenerable archive copies. No scientific result is deleted.

Replacement regular-member tar archives use Zstandard level 3 with a 128 MiB
long-distance window, one compression thread, and the same 900 MB raw partition size.
Each archived member is decompressed and SHA256-verified against its raw source.
The larger matching window can compress repeated checkpoint content that gzip's small
dictionary cannot exploit. This changes storage encoding, not model outputs.
The existing public `zstd` command is used because this Python build lacks `_lzma`;
the scientific Python environment is not rebuilt or modified.

Original CPU/spending records and scientific snapshots are not reset. A separate
packaging ledger includes subprocess CPU, resumed-attempt CPU and all replacement
archive/temporary bytes under the same CPU, RSS and disk limits. The original
storage overage is retained explicitly in the cleanup audit rather than hidden.

Reproduce from the repo root:

```bash
.venv/bin/python -m pytest -q ISC-CI_LLM_validation/tests/test_publication_compaction.py ISC-CI_LLM_validation/tests/test_functional_*.py
.venv/bin/python ISC-CI_LLM_validation/publication_compaction.py --build
```

The generated `inputs/functional_predictive_foundations_v1_publication_manifest.json`
records all members, archive hashes, excluded third-party originals and compression
settings. The audit is in `artifacts/functional_predictive_foundations_v1/publication_recovery_v1/`.
Code, tests, documentation, reports, figures, the publication manifest, and all
replacement archives are committed; bulk files use Git LFS. Never run the old
gzip publisher as the recovery command.

To restore downloaded bundles, use `zstd -dc --long=27 <bundle.tar.zst> | tar -xf - -C ISC-CI_LLM_validation`
for each archive, then verify its members using the publication manifest. Archive
members are relative to that validation directory, not the repository root.

TDD: three initial expected missing-module failures preceded implementation.
The next run exposed the environment's missing `_lzma`; tests retained their
byte-exact roundtrip, tamper, membership, traversal and cleanup-scope assertions
while the implementation switched to an installed compressor executable. All 46 new-study
and packaging tests then passed in 5.80 seconds. The frozen scientific preflight
record of 434 passing regression tests is preserved unchanged.

An initial XZ packaging attempt was stopped because compression was slow. Its
partial, regenerable archive was discarded, never a raw result. The measured
Python/compressor CPU was conservatively charged as 180 CPU-seconds in the
recovery ledger; its original readings and the reason are retained in
`compressor_switch.json`. Zstandard is checked by the identical byte-level tests.

Final recovery: all 8,212 selected files passed byte-exact verification across
15 Zstandard bundles (7,906,178,509 bytes), versus 12,344,986,332 bytes in the old
gzip copies. Raw results plus replacement archives totaled 21,007,852,438 bytes,
below the unchanged 25 GB cap. The full relevant regression rerun passed 437 tests
in 50.88 seconds, with only the same two upstream pandas warnings. Its raw log is
retained in the recovery directory. The original scientific reports, source
registry and completed checkpoint hashes are unchanged.
