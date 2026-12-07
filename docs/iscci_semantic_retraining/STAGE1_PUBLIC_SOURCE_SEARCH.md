# Stage 1 Public Source Search

Date: 2026-11-24. Read-only source investigation. No paid model calls, training,
task reassignment, matrix replacement, or budget-ledger writes.

## Result

**The complete original 2,541-feature description dictionary has not been
recovered.** Additional public sources were found, downloaded, and checked.
None establishes the full correspondence to the released 350-object ISC
semantic training targets and their task assignments. This is not proof that
an unindexed, historical, or author-held dictionary does not exist.

Property descriptions are public. The remaining gap is the exact historical
inventory/preprocessing and its correspondence to ISC's outputs. The arbitrary
integers themselves are not scientifically necessary: a verified inventory can
be consistently renumbered. A different raw inventory cannot silently be called
the original inventory merely because it is assigned local IDs.

## Repository Search

Rechecked the original-release/replication provenance from
`stage1_dictionary_followup_20261124_v1/source_history.json`, then expanded to
related author/lab repositories and contributors to later feature-verification
work. Saved recursive public trees for **25 additional inspected repositories**,
including commit SHA, file counts, and relevant paths. Tree inspection does not
mean every file was read. Large unrelated models and neural recordings were not
downloaded indiscriminately.

- [Original ISC](https://github.com/tylergiallanza/IntegratedSemanticsControl):
  `data.py` consumes the preassigned integers in `leuven_rum_nozeroes.ex`.
  The two inspected public commit trees contain the README followed by uploaded
  preprocessed data/code, not the earlier text-to-ID conversion.
- [Original ISC-CI](https://github.com/tylergiallanza/IntegratedSemanticsControlContextInference):
  the smaller downstream inventory is not the original Stage 1 dictionary.
- [Published ablation](https://github.com/andrewnam/isc_ablation_cogsci/tree/b8c34e6bda31288cc092860269f0dcfacecda625):
  `tasks.tsv` names the numeric task classes, not the individual 2,541 features.
  Earlier independent checks matched its numeric tensor to literal ISC targets.
- [Other ISC ablations](https://github.com/CalculatorAddict/ISC-ablations/tree/ad3233ecb5846b19e1d124dd012f22e19bc656ac):
  numeric training patterns, not the missing text export in the inspected files.

Followed Tyler Giallanza's related repositories/archived homepage, Timothy
Rogers's public repositories, Knowledge and Concepts Lab projects, and older
repositories of the feature-verification paper's contributors. Search terms
included `leuven_rum`, `leuven350`, `leuven_nozeroes`,
`TypeIIAnimalExemplarFeatureMatrix`, `BRM2008_LeuvenConceptData`, and Leuven
feature/task/type combinations. Default-branch code search is not exhaustive;
some broad searches were irrelevant and a previous endpoint missed known files.
The evidence distinguishes inspected trees, downloaded files, and search hits.

## OSF Search

Followed the [ISC preprint](https://osf.io/preprints/psyarxiv/jq7ta) through the
actual public API rather than relying on its landing page:

- [Attached-node relationship](https://api.osf.io/v2/preprints/jq7ta_v1/relationships/node/)
  returns `data: null`.
- [Preprint file listing](https://api.osf.io/v2/preprints/jq7ta_v1/files/osfstorage/)
  returns one manuscript, `IntegratedSemanticsControl_Revised.pdf`, with no
  next page or feature dictionary.
- The inspected Tyler and Declan contributor profiles list zero public
  projects. Rogers's inspected profile lists four, concerning semantic decoding,
  representational similarity learning, neural spectral activity, and semantic
  diversity. These are not discovered ISC preprocessing projects.
- Followed [zhqgx](https://osf.io/zhqgx/), downloaded both small supplementary
  XLSX files, and inspected their XML text. These contain literature-review/study
  summaries, including Leuven references, not an individual feature-ID table.
- Followed [axseq](https://osf.io/axseq/), its wiki, analysis folder and data-folder
  listing. Its workflow concerns ECoG prediction with GrOWL/LASSO; data subfolders
  are `MovingWindow` and `OpeningWindow`. Large unrelated neural-data archives in
  another public project were not downloaded.

Raw API responses and pagination are saved under `public_osf/`. These checks
cover the named public entries, not all public/private OSF content.

## New Data Candidates

The source chain through
[Semantic Feature Verification in FLAN-T5](https://arxiv.org/abs/2304.05591)
and the later [NOVA paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13102279/)
led to lab code, contributors, and older norm files:

| Candidate | Verified contents | Limitation |
| --- | --- | --- |
| [model_response](https://github.com/Knowledge-and-Concepts-Lab/model_response/tree/e064a75c8b95d706b2854da176f4c409a15ff67d) | Example feature list: 764 lines; current-path history inspected | Animal subset, not full ISC inventory |
| [vision_robustness_using_semantic_norms](https://github.com/siddsuresh97/vision_robustness_using_semantic_norms/tree/199df61323a51a018bfeaadb40b15e5eac7cdc49) | `leuven_full.csv`: 295 objects, 2,059 columns, 54 duplicated English headers | No original 350-object inventory/task dictionary |
| [conceptual_representations_gpt](https://github.com/siddsuresh97/conceptual_representations_gpt/tree/c9d9870277e3bd957f097e520c0b02e1434374fe) | Named animal/artifact matrices; `LeuvenDataset.doc` | Documentation describes 129 animals plus 166 artifacts |
| [llm-norms-cogsci2025](https://github.com/Knowledge-and-Concepts-Lab/llm-norms-cogsci2025/tree/f79c0936fbdff695bf7d33d018b050603466b324) | New AI-enhanced norms | Different feature space, not the original human dictionary |
| [Princeton teaching data](https://github.com/PrincetonUniversity/NEU-PSY-502/blob/cc8caa2c7797c679fb709da6bf3b3d4d3799980a/data/isc_ci/features.csv) | Downloaded and verified: 293 objects, 385 named features | Downstream ISC-CI, not Stage 1 |
| [GPT-3-Property-Induction](https://github.com/S-J-HAN/GPT-3-Property-Induction/tree/e4428ca49e02a5c32812b3df6a4021a7f1c78b51) | Downloaded animal matrix: 764 feature rows plus Dutch metadata row | No full ISC inventory or task annotation |

The 295-object candidate was compared against the original corrected numeric
targets with the existing exact-profile matcher, not rejected just by its name
or dimensions. There are 269 literal normalized-name overlaps; only
underscores/whitespace/case are normalized, without guessing synonyms. Duplicate
headers retain distinct source-column identities. One count is 12 (`wire_brush`,
`used_by_men`), outside the expected four-rater range; it remains unknown in the
comparison, not a manufactured positive/negative judgment.

| Minimum votes, forensic hypothesis only | Unique partial-profile candidates | Ambiguous IDs | Unmatched IDs |
| --- | ---: | ---: | ---: |
| 1 | 78 | 357 | 2,106 |
| 2 | 65 | 375 | 2,101 |
| 3: paper's stated majority | 41 | 376 | 2,124 |
| 4 | 35 | 311 | 2,195 |

None is a verified historical ID lookup or full-350-object match. These are
forensic threshold comparisons, not scientific setting changes. This candidate
is less useful than the earlier category-specific workbook matching.

## Original Publisher Archive

An independent study's
[README](https://github.com/temuulenkh/superordinate_advantage/blob/395a2d0912f588b0007447489b6cb7264c705aaf/rawdata/README.md)
led to the publisher's original
[supplementary ZIP](https://static-content.springer.com/esm/art%3A10.3758%2FBRM.40.4.1030/MediaObjects/DeDeyne-BRM-2008b.zip).
Downloaded the actual archive and opened its nested CSV packages.

- SHA-256: `b58423a22aecda43f73672e6f67d082d1f3ea215f0942cd3b713f3ad3d63d958`.
- All **58 XLS workbooks** match our existing archive byte-for-byte by filename.
  Only 43 share the exact full ZIP path; the other 15 are identical
  pairwise-similarity workbooks under renamed directories, not additional data.
- The larger package adds documentation and nested CSV exports. All 15 Type-I
  sum-sheet CSV label sequences match the XLS after excluding empty trailing
  rows. There is no new task/feature dictionary in these inspected contents.
- The independent study's
  [preprocessing](https://github.com/temuulenkh/superordinate_advantage/blob/395a2d0912f588b0007447489b6cb7264c705aaf/preprocessing/02_prepare_features.R)
  creates local `f_...` IDs after combining different matrices. Its feature-ID
  table is not an original ISC dictionary.

Other branches: [dutch-concepts](https://github.com/mikulatomas/dutch-concepts/tree/5a519d4f63318dd8bc0322b8cc00a31c30ef5146)
provides cleaned Leuven CSV organization;
[robust](https://github.com/itchy2385/robust/tree/07dba12f0245cb516cb24554bda9278fc7d97a2a)
documents local category/attribute IDs derived from the same source;
[SemanticNorms](https://github.com/AaltoImagingLanguage/SemanticNorms/tree/d2b940472bb9e88983a5c087594022939cac8895),
found through the old `AaltoImagingLanguage/Norms` redirect, provides cross-norm
object correspondence/comparison code, not a discovered ISC export. Modern/local
IDs in these sources are not evidence of historical ISC feature identities.

## Earlier Audit Correction

Our prior all-sheet claim of 2,511 English strings, 2,737 bilingual pairs, and
226 wording discrepancies was erroneous. The musical-instrument `participant 4`
sheet omits the English-description column. Its column 1 contains numeric
generation frequencies on 218 rows; blindly calling `str(cell_value)` counted
frequencies as descriptions.

Schema-aware text extraction gives **2,465 English strings, 2,487 Dutch strings,
and 2,519 bilingual pairs** in both the all-sheet union and the sum sheets.
Eight true text differences remain: two Dutch spelling/capitalization variants,
each repeated over four participants. They add no new bilingual pairs to the
union. The earlier 2,485 Dutch count used participant1 rather than sum sheets.

The existing matcher reads `sum`, whose label columns are valid, so its earlier
results are unaffected. No training matrix or model used these erroneous
all-sheet audit counts. This corrects our record, not the authors' data.

## Remaining Requirement

The most direct source-data request to the original ISC authors is:

> Please provide the ordered descriptions and property types for semantic
> output columns 0-2540 in `leuven_rum_nozeroes.ex`, or the source matrix and
> preprocessing/export script that created it. English and/or Dutch descriptions,
> together with feature-to-task assignments, would suffice.

This request has not been sent. Existing full-human training does not require
the words; matched V2 applicability judging does. A separately labeled raw-Leuven
V2 reconstruction is possible, but is not an exact original-inventory replication
without resolving this gap. No source was silently adopted as training data.

## Evidence and Reproduction

Saved separately under
`ISC-CI_LLM_validation/artifacts/stage1_public_source_search_20261124_v1/`:
repository inventory/trees, OSF responses, search excerpts, provenance links,
download URLs/hashes, source files, and the offline audit driver.

Use **`download_checks_v3/audit.json`** and its four
`profile_candidates_votes_*.json` files. The initial `download_checks_v1`
stopped at an overly narrow 43-workbook assertion; basename matching established
58. The retained intermediate v2 precedes removal of empty CSV rows and explicit
unknown treatment of the unsupported count. Earlier attempts remain untouched.

Offline reproduction with a fresh output destination:

```bash
.venv/bin/python \
  ISC-CI_LLM_validation/artifacts/stage1_public_source_search_20261124_v1/audit_downloaded_sources.py \
  --dependency-dir /private/tmp/iscci_mapping_deps_20261124 \
  --output-directory /private/tmp/stage1_public_source_recheck_NEW
```

The temporary dependency directory supplies `xlrd==2.0.2`; training requirements
were not modified. The driver refuses overwrites, verifies hashes before/after,
uses explicit object identities, and makes no network/model calls. All audited
source hashes remained unchanged.
