# Stage 1 Feature Dictionary Recheck

Date: 2026-11-24. Source investigation only. No feature judgments, task
assignments, training inputs, running models or historical results changed.

## Correction to the Previous Explanation

Feature descriptions are available in the original Leuven archive. The missing
piece is a verified association between those descriptions and the 2,541
numeric outputs in the ISC release. Earlier explanations should not be read as
proof that the descriptions or a recoverable mapping do not exist. The earlier
offline dictionary scanner looked for explicit numeric ID/text columns in the
ISC CSVs, numeric `.ex` records and the trusted pickle; it did not reconstruct
the ordering from the original bilingual workbooks.

## Sources Rechecked

1. [Original ISC repository](https://github.com/tylergiallanza/IntegratedSemanticsControl),
   live public tree `4ecc76d4817fb927d2ad79dfbe1ff44ea72affc0`, matching our pinned
   checkout. Examined the data inventory, CSV schemas, loader, and notebook
   source. The semantic training file has numeric feature IDs; none of these
   inspected sources supplies their explicit description dictionary.
2. [Leuven authors' resources](https://ppw.kuleuven.be/gert-storms/resources),
   linking the
   [original archive](https://www.dropbox.com/scl/fi/h71t5mgbctmew3cj3rvkj/BRM2008_LeuvenConceptData.zip?rlkey=icm5fn2z0mvq0qgbnmxceyh3y).
   Reused the already downloaded `upstream/BRM2008_LeuvenConceptData.zip`, SHA-256
   `1cf73f812a8288778614223b7bd07ece3ab5db1d4d28df4f1a559a4522c06af2`.
   The archive includes English and Dutch feature descriptions, fruit and
   vegetable data, individual raters and sum sheets. A sheet named `sum` is not
   an additional rater.
3. [Published ISC ablation repository](https://github.com/andrewnam/isc_ablation_cogsci),
   pinned at `b8c34e6bda31288cc092860269f0dcfacecda625`. Its
   [task table](https://github.com/andrewnam/isc_ablation_cogsci/blob/b8c34e6bda31288cc092860269f0dcfacecda625/data/tasks.tsv)
   names all 36 numeric task IDs. This is a task-class dictionary, not a
   dictionary of 2,541 individual features. Its numeric `context_features.pt`
   tensor was also retrieved and checked as described below.
4. [Another ISC implementation](https://github.com/CalculatorAddict/ISC-ablations/tree/ad3233ecb5846b19e1d124dd012f22e19bc656ac)
   contains the same style of numeric `.ex` input and metadata, not an explicit
   feature-description mapping in its inspected file inventory.

Searches are evidence of what was inspected, not proof that no supplementary,
historical or author-held preprocessing table exists.

## Concrete Findings

### Original Raw Feature Texts

The 13 Type-I exemplar workbooks corresponding to the ISC semantic categories
(excluding professions and sports) contain:

- 3,178 category-specific feature rows.
- 2,465 distinct English strings after stripping surrounding whitespace only.
- 2,485 distinct Dutch strings under the same normalization.

The raw row export preserves both languages, workbook, sheet and Excel row.
Repeated strings remain repeated; no semantic consolidation or task annotation
has been inferred. All `original_feature_id` fields are blank and
`id_mapping_verified` is false. These counts are NOT a conclusion that ISC
omitted or invented features. Translation, preprocessing, duplicate handling or
a different source version could explain the discrepancy; none is established.

The two Type-II domain matrices plus Type-I fruit/vegetable workbooks also do
not directly yield 2,541 distinct English strings: their trimmed union is 2,465.
Therefore simply numbering the current archive's English strings would not
recover the released ISC inventory.

### Named Numeric Task IDs Recovered From a Replication

Downloaded files were verified against pinned Git blob hashes:

| File | Git blob | SHA-256 |
|---|---|---|
| tasks.tsv | e72d852ed7dfe64f9320882c67481060ed8ae190 | 7a87afe5a23b7b3cf4dc885508da2d44f7e217111c689f627dc9e5a8f4598dc1 |
| context_features.pt | 5441165e34a49a4bdc988dbebc4b2f78810cb29e | e55fb9d8a195617a2ae6cbae87fe9dcf79b016b19d4a4a235d6ed89911e637d3 |

Loaded the public tensor with `torch.load(weights_only=True)`, not arbitrary
unpickling. It is a boolean tensor of shape 36 x 350 x 2,896. Independently
constructed the same tensor from the original numeric tasks and literal-loader
matrix: all 36,489,600 cells match exactly. The corrected full-target matrix
differs by the already documented 6,007 restored associations.

This provides strong provenance for interpreting the replication's named task
IDs in the original ISC environment. For example, 0 is Systemic, 13 is Object,
31 is Material, 32 is Building, and 33/34/35 are Size/Category/Name. It is a
replication-source interpretation, not a newly discovered original author file.
Do not silently replace the frozen Luna taxonomy or assignments with this table.

The original numeric pickle cannot simply be stacked into that tensor: its 36
arrays have different widths. A failed exploratory stack operation was corrected
by constructing the complete original tensor from the explicit feature-task IDs.
No production file was changed in that failed read-only check.

### Why Applicability Fingerprints Alone Cannot Fully Identify Names

The corrected 350 x 2,541 semantic matrix has 2,044 distinct column patterns.
Adding the original task ID gives 2,330 distinct task/pattern combinations.
There are **340 feature IDs in 129 non-singleton groups**, each containing
multiple columns with exactly the same task and all 350 binary values. The
largest such group contains 14 IDs. An applicability-only lookup cannot choose
between their different names without additional evidence.

A check against the smaller existing 293 x 1,995 text-labelled matrix also does
not justify positional reuse. Among 267 literal normalized-name overlaps, only
3/22/70/150 same-position columns match at raw-count cutoffs >0/>1/>2/>3,
respectively. Those overlap identities are not a replacement for the verified
crosswalk; this was only a negative test of a tempting shortcut. The full-domain
source files and their actual preprocessing must establish the mapping.

## Outputs

Saved separately under
`ISC-CI_LLM_validation/artifacts/stage1_dictionary_recheck_20261124_v1/`:

- `audit.json`: scope, counts, hashes and tensor-parity results.
- `raw_typeI_feature_rows.csv`: raw bilingual feature rows with source locations;
  explicitly not a verified numeric ID mapping.
- `indistinguishable_original_feature_groups.csv`: full-domain same-task/profile
  ambiguity groups, without any guessed descriptions.
- `sources/tasks.tsv` and `sources/context_features.pt`: pinned public sources.

Parsing dependencies `xlrd==2.0.2` and `pypdf==6.1.1` were installed only under
`/private/tmp/iscci_mapping_deps_20261124`; the active training environment and
its requirements were not modified.

## Remaining Requirement

The complete original-ID-to-description mapping is **not recovered yet**.
The most direct missing evidence is the feature-label vector, annotated source
matrix, or preprocessing/export script that produced `leuven_rum_nozeroes.ex`.
An author-provided copy would resolve the ordering/preprocessing issue without
guessing. Any automated reconstruction must establish source coverage, original
task grouping and matrix agreement, and preserve non-identifiable cases rather
than declaring a nearest match verified.

This is distinct from the budget question. No V2 model calls were launched and
the shared $50 ledger was not changed. Current ISC training continues unchanged.

## Automated Matching Function (Follow-Up)

After the investigator requested a Python lookup, implemented
`leuven_expansion.luna_dictionary_audit.match_applicability_columns(reference, source)`.
It aligns rows by explicit object identities, packs the binary feature columns
into lookup keys, returns all exact candidate matches, and identifies one-to-many
or many-to-one ambiguity. Missing raw cells remain unknown, not negative. An
all-zero comparison without positive evidence does not identify a feature.
Even a unique profile is named as a candidate rather than automatically declared
an authentic historical label lookup.

Added the reproducible driver
`ISC-CI_LLM_validation/audit_stage1_dictionary_matching.py`. It reads all 13
Type-I category workbooks directly, uses only the sum sheet as the sum of the
four actual participant sheets, retains bilingual description pairs, and matches
objects on category plus normalized literal name. Duplicate source names,
unmatched objects and contradictory repeated cells remain unresolved. There
are 320 unambiguous literal object matches; the other 30 are explicitly listed
instead of silently substituting synonyms or aligning by row position. Bilingual
pair keys give 2,519 source candidates in these sum sheets; this is not the same
as counting distinct English strings in participant1's labels.

### Actual Results

| Source binarization hypothesis | Unique partial candidates | Ambiguous IDs | Unmatched IDs |
|---|---:|---:|---:|
| Stated paper rule: more than half of four raters | 85 | 812 | 1,644 |
| Diagnostic only: at least one of four raters | 1,305 | 953 | 283 |

No complete-350-object unique matches are claimed. The second row is an explicit
forensic hypothesis, NOT a new scientific threshold. Its stronger matching does
not prove the original threshold or identify all original labels: shared profiles,
partial coverage and preprocessing/version differences still matter. The matcher
also tested minimum endorsements2 and4 without changing production settings;
those produced175 and67 unique partial candidates, respectively.

Examples under the diagnostic hypothesis are original ID7 -> "grows on a bush",
ID8 -> "grows in the woods", ID11 -> "grows in the wild", and ID12 -> "grows in
our region", each matching on the 28 available fruit identities. These are
explicitly partial-profile candidates, not verified dictionary entries.

Saved full candidates and provenance under separate directories:

- `artifacts/stage1_dictionary_matching_20261124_v1/` within the validation root:
  stated-majority comparison.
- `artifacts/stage1_dictionary_matching_20261124_anyvote_v1/`: diagnostic-only
  any-endorsement comparison.

Each has `feature_name_candidates.csv` and `summary.json`. All rows retain
`historical_id_verified=false`; source inputs and original training are untouched.

Reproduction from the repository root, with the isolated xlrd dependency:

```bash
.venv/bin/python ISC-CI_LLM_validation/audit_stage1_dictionary_matching.py \
  --dependency-dir /private/tmp/iscci_mapping_deps_20261124 \
  --output-dir ISC-CI_LLM_validation/artifacts/stage1_dictionary_matching_new
```

Add `--minimum-votes 1` only for the separately labelled forensic comparison.
Existing output directories are never overwritten. No API is called.

TDD: eight new matcher cases initially failed at the missing function; all ten
initial dictionary tests then passed. Added an all-zero safeguard and workbook
tests for actual rater count, unknown cells, duplicated objects, conflicting
feature cells, and unsupported fractional vote counts. The fractional-count test
exposed a real parser issue (1 failed / 4 passed); unsupported counts now remain
unknown. Final matcher/workbook group:16passed. Existing automatic collection
and original-training regression group:30passed in86.07s (11 shared dictionary
cases plus19 other regressions). No new production annotation policy was added.

## Why the Original Model Can Train Without a Released Text Dictionary

Follow-up checked 2026-11-24 after the investigator asked where the numbered
labels came from. Three different dictionaries must not be conflated:

| Identity | What is available | What remains missing |
| --- | --- | --- |
| 350 objects | Original names/order/category metadata | No numbering prerequisite for full-domain generation |
| 33 semantic task types | Numeric feature-to-task assignments in `.ex`; named task table recovered from the replication and numerically cross-checked | The Luna taxonomy is not thereby made historically equivalent |
| 2,541 individual semantic features | Original numeric output IDs and applicability vectors | Complete verified property descriptions corresponding to those IDs |

The original `data.py:126-135` reads existing numbers from
`data/leuven_rum_nozeroes.ex`; `make_ohe`/`make_input` then construct targets
indexed by those numbers. This code does not translate text descriptions into
numeric IDs. For example, its first training record is:

```text
name: beeC1 i: 0 351 t: 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90;
```

It identifies the object, task context and positive output positions. It does
not say what individual property 66 denotes. A network can learn the numerical
matrix without ever loading those words. A V2 feature-applicability judge
cannot: its question must contain the property description.

The paper's Model Environment section (PDF pp.29-30; printed pp.28-29) describes
human feature generation, verification, binarization, and prior grouping of
properties using the Wu-Barsalou taxonomy. It does not describe the exact
text-to-ID export algorithm. The existence of the semantic dataset implies an
association between properties and columns during preprocessing; it does not
establish that the authors saved or released that association as a standalone
lookup file. The precise mechanism assigning integers remains unverified.

### Additional Source Checks

The live GitHub API confirms exactly two original ISC commits:

- `c279160529c3ae705fb9a591153ed16efc0bca83`: Initial commit, containing only
  `README.md`.
- `4ecc76d4817fb927d2ad79dfbe1ff44ea72affc0`: Upload files, containing the
  processed numerical training input, analysis/training code and model files.

The returned branch inventory contains only `main`. Both commit trees were
checked, not merely the shallow local checkout. There is no earlier conversion
script or dictionary in these two inspected trees. A tags endpoint was rejected
by the connector, so no claim that tags were successfully audited is made.
The full current ISC-CI and public ablation data inventories were also rechecked;
they do not add an explicit original 2,541-feature text vector. A code-search
request returned no results even for the known filename, so that result is not
treated as evidence of global absence.

Reproducible source inventory evidence is saved separately in
`ISC-CI_LLM_validation/artifacts/stage1_dictionary_followup_20261124_v1/source_history.json`.
All public reads were GET-only; no repository or model source was modified.

Correction after the expanded public-source search: the earlier all-sheet
extraction mistakenly read numeric frequencies as English descriptions in the
musical-instrument participant4 sheet, which omits its English column. Of the
previously reported226discrepancies,218were this schema mismatch. Eight genuine
Dutch spelling/capitalization differences remain. Schema-aware counts are:

| Source | English strings | Dutch strings | Bilingual pairs |
| --- | ---: | ---: | ---: |
| Sum sheets only | 2,465 | 2,487 | 2,519 |
| All participant and sum sheets, actual text cells only | 2,465 | 2,487 | 2,519 |

The earlier 2,485 Dutch count described a participant-sheet extraction, not the
sum-sheet union. None of these counts alone establishes a historical inventory
or its ordering. Do not mix label variants to force a count of 2,541, treat them
as additional human feature dimensions, or number raw rows as if they were the
published model's columns.

### What Actually Unblocks V2

Original integers are not intrinsically necessary for asking V2 questions. Given
the verified complete original property inventory and its semantic task types,
we could assign stable local IDs and apply the same ordering consistently.
What must not change silently is the *feature identity and task grouping*, not
the arbitrary spelling of an index.

For a direct original-inventory comparison the decisive missing evidence is:

1. The 2,541 property descriptions in output-column order, with their task types;
   or an annotated source matrix carrying these labels.
2. Alternatively, the preprocessing/export script and inputs that produced
   `leuven_rum_nozeroes.ex`.

This is the specific source-data request to make to the ISC authors. It is not
a request for new manual feature judgments or a new classification run. The
existing Python applicability matcher remains useful supporting evidence, but
the 340 same-task/identical-column IDs demonstrate why numerical fingerprints
alone cannot resolve every text label uniquely. A separate, explicitly labeled
reconstructed-Leuven V2 inventory is possible in principle, but it must not be
presented as an exact original-2,541-feature replacement without that verification.

No V2 collection, paid requests, retraining, matrix edits or budget changes were
made during this follow-up.

### Expanded Public-Source Search

See [STAGE1_PUBLIC_SOURCE_SEARCH.md](STAGE1_PUBLIC_SOURCE_SEARCH.md) for the
subsequent author/lab repository, OSF, publisher-supplement, and reference-chain
investigation. The larger publisher ZIP contains58workbooks, all bit-identical
to those already downloaded. The new295x2059candidate and teaching293x385matrix
are not the original350x2541inventory. No complete verified dictionary was found.
New source evidence and the corrected sheet-schema audit are saved separately
under `artifacts/stage1_public_source_search_20261124_v1/` within validation;
use its `download_checks_v3` results. The existing sum-sheet matcher is unaffected.
