# Original ISC Publication and Checkpoint Provenance

Audit date: 2026-11-22. Scope: **original ISC**, not ISC-CI. This is a
read-only provenance audit, not a training, parity, or numerical-replay report.
No scientific files, configurations, checkpoints, or existing artifacts were
changed. Only this report and a new `publication/` evidence directory were
written. No authors were contacted.

Evidence directory, relative to repository root:
`ISC-CI_LLM_validation/artifacts/isc_cleanroom_20261122_v1/publication/`.

## Standalone Conclusions

1. **The final publication is identified, but its full PDF was not obtained.**
   Giallanza, Campbell, Cohen, and Rogers, *An integrated model of semantics and
   control*, DOI **10.1037/rev0000485**, appeared Online First on **2024-07-25**
   and in *Psychological Review* **132(5), 1128-1177, October 2025**. The inspected
   125-page Princeton PDF is an OSF revised manuscript, not an independently
   inspected final journal article. Final-versus-manuscript numerical agreement
   remains **unresolved**. [P1], [P2], [P3]
2. **Version numbers have distinct meanings.** OSF exposes one preprint record,
   `jq7ta_v1`, whose primary file has three revisions. Its current file revision
   **3** is byte-identical to the Princeton PDF and the previously inspected
   local manuscript. File revisions 1 and 2 were also downloaded and inspected;
   none is a journal version of record. [V1], [V2], [V3]
3. **The released notebook has an exact identifiable code path, but not a
   uniquely authenticated historical publication pipeline.** Its default main
   family is `csc_model_0.torch` through `csc_model_9.torch`; its complement
   family is `comparison_model_0-128hidden_nobias.torch` through index 9.
   These are loader mappings, not a blanket author-confirmed mapping of every
   manuscript figure to those files. Several manuscript methods differ from
   the source. [R1], [R2], [R3], [R4]
4. **The noisy simulation recipe is present.** Notebook cell 29 evaluates one
   fitted checkpoint 71 times, using error noise **1.2** and choice noise
   **1.175**. Claims that the 71-repeat generator or noise magnitudes are absent
   are incorrect. Historical RNG state and the exact checkpoint/training-
   threshold linkage to the saved `_0200.csv` remain unresolved; **71 repeats
   must not be described as 71 independently trained models**. [R1], [R2]

## Check 1: Final Journal Article Versus Inspected Manuscript

Publication identity and dates were checked against APA's Crossref deposit and
the official NCBI PubMed XML, not inferred from a local filename. NCBI records
the electronic article date as July 25, 2024 and the issue date as October 2025.
Crossref currently labels its issue-era date as `published-online: 2025-10`;
that field must not replace the independently recorded Online First date.
The coauthor lab also lists the same DOI and issue citation under 2024. [P1], [P2], [P3]

APA's Crossref metadata explicitly supplies this version-of-record PDF URL:
<https://psycnet.apa.org/journals/rev/132/5/1128.pdf>.
It returned **HTTP 403**, not a PDF. The DOI landing page, exact APA record
`2025-06326-001`, and DOI-based supplementary-material endpoint also returned
403. The web retrieval tool could not access these full-text routes either.
Responses, headers, URLs, timestamps, and body checksums are archived. The
`.bin` response is an access-denial body and must not be cited as an article.

An APA-supplied publisher preview surfaced through ResearchGate identifies the
same article and final pagination, but the accessible web rendering is limited
to the opening material, not a verified complete article. A direct request was
also denied. No copy-request button or messaging workflow was used. [P4]

The lead author's current homepage redirects to LinkedIn. Its public source
tree contains older CVs and unrelated PDFs, not an identified ISC journal PDF.
Cohen's lab publication listing points to the DOI. The Rogers lab homepage
presented a browser-verification challenge. These checks did not yield a lawful,
accessible full journal PDF. The access failures do **not** establish that the
article is paywalled everywhere, that no supplement exists, or that its results
changed. OpenAlex's open-access label was used only for discovery, not as proof
of PDF availability. [P3], [P5], [P6]

**Consequent attribution rule:** numerical statements below are attributed to
the explicitly inspected **manuscript revision**, saved notebook output, or
released data. They are not independently verified final-journal numbers.
Publisher supplements and final article/manuscript numerical differences remain
unresolved. Appendices A-D are present inside the revised manuscript; they are
not thereby authenticated as the final publisher's supplement. [V3]

## Check 2: Independently Verified Versions

| Object | Independently observed version/date | Evidence |
| --- | --- | --- |
| OSF preprint record | `jq7ta_v1`; `version=1`, `is_latest_version=true`; published 2023-06-26 | `osf_preprint_jq7ta.json`, `osf_preprint_versions.json` |
| Primary OSF file | ID `6499a800a2a2f409264364e7`, download GUID `nhqru`; current file version 3 | `osf_primary_file.json`, `osf_file_versions.json` |
| File revision 1 | 2023-06-26; `IntegratedSemanticsControl.pdf`; 115 PDF pages | `osf_file_revision1.pdf` |
| File revision 2 | 2023-06-28; same filename; 115 PDF pages | `osf_file_revision2.pdf` |
| File revision 3 | 2024-02-21; `IntegratedSemanticsControl_Revised.pdf`; 125 PDF pages | `osf_revised_manuscript.pdf` |
| Princeton course PDF | Exact bytes of OSF file revision 3 | `princeton_revised_manuscript.pdf`, `pdf_identity.json` |
| Previously inspected local PDF | Exact bytes of OSF file revision 3 | `pdf_identity.json` |
| Public original-ISC code | `main` at `4ecc76d4817fb927d2ad79dfbe1ff44ea72affc0`, uploaded 2023-06-26 | `github_commits.json`, `github_branches.json` |
| Other public code versions | Initial README commit `c279160529c3ae705fb9a591153ed16efc0bca83`; one branch; no tags | Same commit/branch records; `github_tags.json` |
| Notebook kernel metadata | Python **3.10.10** | Archived notebook metadata |

The preprint-record version **1** and file revision **3** are not contradictory.
Neither establishes a PsyArXiv manuscript numbered `v3`, nor a final-journal
revision number. Original PyTorch/NumPy/SciPy/Numba versions, initialization seeds,
and original RNG states were not independently established. Filenames containing
an integer are not evidence of RNG seeds. [V1], [V2], [V3], [R1]

Downloaded manuscript SHA-256 values:

```text
revision 1: b7f93a7e4639dfdde15f3b62cc023761ee3707d9f1971f09d3c1e97cb2d56eda
revision 2: 9de5bf25474245f0db729ac0128119f5f095b9b2e0a2e81fe4323a4f53e224d1
revision 3: 178562dfb98e6db074eae378d24c663493110cc660c4b77d05d2eaa3925923e9
```

All **78 files** in the live commit's nontruncated tree match the local clone's
Git blob hashes, including all **60 checkpoint files**. No clone fetch, reset,
or checkout was performed. Local state dictionaries were read with
`torch.load(weights_only=True, map_location='cpu')`; no upstream model code was
imported or executed. `local_source_inventory.json` records per-file SHA-256
and local/live Git blob equality. `checkpoint_inventory.json` records tensor
shapes, tensor fingerprints, and bias summaries. [R4]

## Check 3: Exact Released Pipeline, With Manuscript Differences

The defensible **released-code reference** is the notebook and modules pinned
to the commit above, with existing checkpoints present. It is not equivalent to
an independently recovered historical invocation for every paper analysis.

| Stage | Explicit released-source behavior |
| --- | --- |
| Inputs and targets | `data.make_training_data()` uses the object order in `leuven_size.csv`, positive feature/context records in `leuven_rum_nozeroes.ex`, then size/category/name targets. Item and task inputs are one-hot. |
| Output layout | 2,541 property units; small/large at zero-based 2541/2542; **3** category outputs at 2543-2545 (animal/instrument/other); 350 name outputs starting at 2546; **2,896** outputs total. |
| Main architecture | 350 item inputs, 36 task inputs, CI hub 64, task representation 16, CD representation 128; sigmoid hidden activations; summed direct-hub and CD output projections. |
| Main training branch | `ISCModel()` defaults to `biases=True`, Adam `lr=.05`, `BCEWithLogitsLoss`, batch size 64, NumPy permutations; notebook passes 30 epochs to `load_isc_models`. Weight matrices and enabled biases initialize uniformly in [-.01,.01]. |
| Main checkpoint branch | Cell 0: `num_models=10`, training flag false; loader reads `csc_model_{0..9}.torch`. An exception silently changes the intended load-only workflow into training/saving, so this loader must not be invoked for a strict read-only audit. |
| Complement targets | 700 item inputs: original items plus size-reversed copies with otherwise identical targets. Loader creates a 64/16/128 model with `biases=False`. |
| Complement branch | Cell 15 calls `load_comparison_models(num_models)` and loads `comparison_model_{0..9}-128hidden_nobias.torch`. The function's retraining default is **30** epochs; the cell-0 variable declaring **10** is not passed. Neither value proves historical checkpoint epochs. |
| Representational analyses | Cell 1 extracts CI/CD/task representations; feature matrices use Pearson correlation; the module's cosine branch returns `cosine_similarity - 1`, not conventional positive cosine distance. Downstream correlation comparisons do not by themselves identify a plotting recipe. |
| Control adaptation | Analysis 5 cells 22/24 repeatedly initialize from **`isc_models[0]`**, not successively from all ten base networks; they create two-task models and run five one-epoch calls. Cell 28 uses a five-task behavioral model. |
| Saved-statistic analysis | Cell 31 reads the released `_0200.csv`; it does not analyze cell 29's newly constructed in-memory table. |

Source locations: [data construction, including output indices][R3];
[constructor, adaptation helper, training, and loaders][R2];
[notebook cells 0, 1, 15, 22, 24, 28, 29, 31][R1]. Cell indices here are
**zero-based notebook array indices**, not execution counts.

The inspected manuscript instead describes fixed hidden biases 0/output bias
-2, maximum absolute error below .1, and 13 category outputs (revision 3 PDF
pages 30-32 and 42). It also states 2,896 total outputs; the stated 13-category
breakdown would arithmetically total 2,906. This is an unresolved internal
description/release discrepancy, not authorization to change the data layout.
The corresponding fixed-bias/max-error and 13-category statements already occur
in file revisions 1 and 2 (PDF pages 28 and 38). [V1], [V2], [V3]

`biases=False` is not a fixed-output-bias implementation: the source initializes
the remaining `hub_to_output_weights.bias` to -2 but includes it in the
optimizer without freezing it. Both `csc_model_*-nobias` files have nonconstant
output biases, approximately [-5.017,-2.104] and [-4.715,-2.064]. The ten selected
complement checkpoints also do not have output biases fixed at -2. These files
cannot be declared exact fixed-bias manuscript models merely from their names.
[R2]; `checkpoint_inventory.json`.

The manuscript's control procedure freezes learned semantic weights. The
released `load_old_model_weights` instead sets `requires_grad` on tensors from
the supplied state dictionary, not the receiving model's live parameters.
This source-level difference is recorded here, not repaired. The manuscript
also specifies target/distractor strengths 1.0/.9 in Analysis 5, whereas the
behavioral-data constructor used by cell 28 receives 1.0/.975. A single
"canonical paper pipeline" equating all of these choices is not established.
[V3], PDF pages 62 and 65; [R2], lines 178-189; [R3], lines 328-381.

## Check 4: Results and Checkpoint-Family Linkage

**Evidence levels:** an explicit loader reference verifies the declared code
path, not that saved notebook output was generated by those exact bytes in a
clean, linear run. State dictionaries omit training histories and optimizer/RNG
state. Similar numerical results are supporting evidence, not an author-issued
figure/checkpoint crosswalk.

| Result or analysis | Explicit released linkage | What is and is not established |
| --- | --- | --- |
| Analysis 1 hierarchy | Default CI representations are available from `csc_model_{0..9}` | Exact original hierarchy plotting/NLP-vector pipeline and figure-to-checkpoint linkage are not released in executable notebook cells. The manuscript's ten-model statement does not identify filenames. |
| Experiment 1 triplets | Cell 4 reads `leuven_triplets_meanagree.csv`, then displays its head | This cell does not regenerate predictions from a checkpoint. CSV accuracy sum is **170/234**, independently counted here; manuscript is **178/234**. Exact checkpoint identity for that reported score is unresolved. |
| Analysis 2A RSA | Cells 0/1/6 use the default ten main checkpoints | Saved notebook output CI/CD **.38/.52** agrees with manuscript revision 3 PDF p.41 at displayed precision; this is not a historical training proof or a fresh replay in this audit. |
| Analysis 2B MDS | No original executable MDS/PC1 scoring block identified | A reconstruction from a default or `nobias` family must be labeled a reconstruction, not an authenticated author mapping. |
| Experiment 2 human geometry | Cell 8 reads `rt_rotated_2D_embeddings_and_metadata.csv` | Supplied human embeddings are not model checkpoints. Manuscript kind/size size correlations **.60/.95** and domain AUC **.96/.76** are not independently checked final-journal claims. |
| Analysis 3 original geometry | Cell 13 uses the default ten main checkpoints | Saved within/across **.27/.46**; manuscript **.28/.46**, p=.007. Bootstrap state is not archived. |
| Analysis 3 complement control | Cells 15/16 select ten `128hidden_nobias` comparison files | Saved **.60/.66**, p=.32695; manuscript **.60/.65**, p approximately .33. This supports the declared family but does not recover historical training epochs. |
| Analysis 4 task RSA | Cell 19 uses task representations from default ten main files | Saved **.600** and manuscript **.60** agree at displayed precision. |
| Analysis 5 adaptation | Cells 22/24 start each fit from main checkpoint **0** | These are newly adapted models, not a direct load of a named saved behavioral family. No claim that all ten semantic bases were used. |
| Experiment 3 checkpoint stage | Cell 28 explicitly loads **`isc_model-0-bhvsim.torch`** when present | The source distinguishes this filename from the older `csc_model-*-bhvsim` family. It does not prove this is the historical checkpoint used to export `_0200.csv`. |
| Experiment 3 noisy statistics | Cell 29: 71 repeats of the single `simulation_model`; cell 31: independent CSV read | Recipe/noise are documented. Historical RNG and checkpoint/threshold provenance, not the generator's existence, remain unresolved. |
| Response-set supplementary analysis | Cells 43/44/46 use released human behavioral data | No checkpoint family is required to analyze these human observations. |

Manuscript locators above refer to OSF **file revision 3**, PDF page numbers
including the title page. Sources: [R1], [R2], [R3], [R4], [V3]. Saved numeric outputs are in
`notebook_stream_outputs.json`; independent triplet counts are in
`triplet_saved_data_summary.json`. This audit did not rerun those analyses.

### Other Released Families

The complete 60-file inventory is archived. In addition to the explicitly
selected families, it contains ten unused main indices 10-19, two main
`-nobias` files, comparison variants, ten `csc_model-{0..9}-bhvsim` files, and
one `csc_model-0-bhvsim_random` file. No explicit call in the released notebook
selects these as replacements for the table's named families. [R1], [R4]

Do not infer dimensions from filenames. The five `comparison_model_*-256hidden`
files actually have CI/CD widths **64/128**; five `*-256hidden_plusbias` files
have **128/256**; the single `*-64hidden` file has **128/256**. Plain comparison
indices 0-4 have **64/128** and six bias tensors. The selected ten
`*-128hidden_nobias` models have **64/128** and only the remaining output-bias
tensor. All these facts come from tensor inspection, not inferred experimental
roles. No alternative family was selected by agreement with human outcomes.

### Noise Erratum and Exact Boundary

The released source explicitly performs this sequence:

```python
# Simulations.ipynb, cell 29; same simulation_model throughout
for i in range(71):
    errors = calc_model_error(simulation_model, train_x, train_y, noise=1.2)
    preds = simulation_model(train_x, noise=1.175)
```

`calc_model_error` takes absolute output error at size indices 2541 and 2542,
then averages across these two units. Choice uses their relative activation.
`ISCModel.forward` adds Gaussian noise **after the sigmoid**, with a separate
forward call/draw for errors and choices; it does not clip the noisy outputs.
The CSV-export line is present but commented out. Cell 31 then loads
`experiment3_simulation_data_0200.csv`, with a comment describing .200 training
error. Cell 28's visible fitting branch instead stops at mean size error at most
**.18**, and its saved stdout is `0 0.17846923 29`. [R1], [R2]

Thus the recipe is explicit and consistent with the manuscript's description
of 71 noisy simulations (revision 3 PDF p.66; revisions 1/2 p.62). The source
does not establish the historical RNG stream, the exact exporting checkpoint,
or its actual .18/.20 stopping history. An earlier claim that noise or the
71-repeat call is absent is superseded by this source inspection. No noise
parameter, name crosswalk, author mapping, or favorable checkpoint was invented
to resolve the remaining differences.

### Cross-Version Numerical Check

All three downloaded manuscript revisions report **178/234** triplets, the
human size correlations **.60/.95**, and original size-direction distances
**.28/.46**. These are independently located in `pdf_identity.json` and the
downloaded PDFs (revision 1/2 PDF pp.35,43,45; revision 3 pp.39,47,50).
The triplet disagreement therefore already exists against the June 2023
manuscript, contemporaneous with the code release. A later revised-manuscript
change is not demonstrated as its explanation. Whether the **final journal
article** changed those numbers is still unresolved. Other previously reported
reconstruction/alias gaps are not resolved merely by identifying versions.

## Evidence and Verification

- `retrieval_manifest.jsonl`: requested/effective URLs, UTC retrieval times,
  HTTP status, curl status, byte counts, SHA-256. Each response has raw headers.
- `pdf_identity.json`: PDF metadata, page counts, hashes, relevant-term page
  locators, equality to the previously inspected PDF. Four revised-manuscript
  pages were rendered and visually inspected; their PNGs are archived.
- `local_source_inventory.json`: all 78 release-tree files match local bytes.
- `checkpoint_inventory.json`: 60 files, hashes, exact tensor layouts and bias
  values, without execution of model code or training.
- `upstream_Simulations.ipynb`, `upstream_models.py`, `upstream_data.py`: fresh
  immutable-commit downloads matching the local source hashes.
- `notebook_source.txt`, `notebook_stream_outputs.json`: source/recorded stdout
  extraction; **not** newly executed cells.
- `triplet_saved_data_summary.json`: 234 saved rows; `modAcc=170`,
  `twoDAcc=172`; GloVe has only 179 nonmissing accuracy entries and is not a
  substitute full-234 result.
- `collect_evidence.py`, `inspect_local.py`: provenance-only collection and
  inspection scripts. They do not invoke upstream loaders or optimizers.
- `verification.json`, `evidence_manifest.json`: final integrity checks and
  evidence-file checksum inventory. Separate parity/replay work is outside this
  audit and is not claimed here.

## Exact Sources

[P1]: https://api.crossref.org/works/10.1037/rev0000485 "APA Crossref deposit, including version-of-record PDF URL"
[P2]: https://pubmed.ncbi.nlm.nih.gov/39052340/ "NCBI PubMed publication record; official XML archived as pubmed_39052340.xml"
[P3]: https://ncclab.princeton.edu/publications "Coauthor lab publication listing"
[P4]: https://www.researchgate.net/publication/382558544_An_Integrated_Model_of_Semantics_and_Control "APA-supplied publisher preview, not verified complete full text"
[P5]: https://tylergiallanza.github.io/ "Lead author homepage; public source tree archived separately"
[P6]: https://concepts.psych.wisc.edu/ "Rogers lab homepage; browser-verification challenge"
[V1]: https://osf.io/download/nhqru/?revision=1 "Original ISC manuscript, OSF primary-file revision 1"
[V2]: https://osf.io/download/nhqru/?revision=2 "Original ISC manuscript, OSF primary-file revision 2"
[V3]: https://osf.io/download/nhqru/?revision=3 "Original ISC revised manuscript, OSF primary-file revision 3; identical Princeton copy also archived"
[R1]: https://github.com/tylergiallanza/IntegratedSemanticsControl/blob/4ecc76d4817fb927d2ad79dfbe1ff44ea72affc0/Simulations.ipynb "Original ISC notebook, pinned commit"
[R2]: https://github.com/tylergiallanza/IntegratedSemanticsControl/blob/4ecc76d4817fb927d2ad79dfbe1ff44ea72affc0/models.py "Original ISC model implementation, pinned commit"
[R3]: https://github.com/tylergiallanza/IntegratedSemanticsControl/blob/4ecc76d4817fb927d2ad79dfbe1ff44ea72affc0/data.py "Original ISC data construction, pinned commit"
[R4]: https://api.github.com/repos/tylergiallanza/IntegratedSemanticsControl/git/trees/4ecc76d4817fb927d2ad79dfbe1ff44ea72affc0?recursive=1 "Complete nontruncated original ISC release tree"

Additional primary version APIs:
[Princeton course manuscript](https://princetonuniversity.github.io/NEU-PSY-502/_static/pdf/Class%2017/isc.pdf),
[preprint record](https://api.osf.io/v2/preprints/jq7ta/),
[preprint versions](https://api.osf.io/v2/preprints/jq7ta_v1/versions/),
[file metadata](https://api.osf.io/v2/files/6499a800a2a2f409264364e7/),
[file versions](https://api.osf.io/v2/files/6499a800a2a2f409264364e7/versions/).
All were independently retrieved and archived. Full effective download URLs and
checksums are in the retrieval manifest; no inaccessible source is represented
as having been inspected in full.
