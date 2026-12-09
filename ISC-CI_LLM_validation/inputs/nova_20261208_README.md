# NOVA Training and Comparison Results

Primary report: `../reports/nova_only_comparisons_20261208_v2/RESULTS.md`.
Primary figure: `../reports/nova_only_comparisons_20261208_v2/figures/01_behavior_overview.png`.
The report contains11 figures (PNG/PDF), all six original human task families,
four seeds,2000-draw uncertainty intervals, original ISC triplets and separate
raw-feature/semantic/ISC-CI representation diagnostics.

## Restore the Results

From the repository root:

```sh
git lfs pull --include='ISC-CI_LLM_validation/inputs/nova_20261208_outputs.tar.gz,ISC-CI_LLM_validation/reports/nova_*/**' --exclude=''
tar -xzf ISC-CI_LLM_validation/inputs/nova_20261208_outputs.tar.gz -C ISC-CI_LLM_validation
```

`nova_20261208_publication_manifest.json` records the archive SHA256 and every
included member's hash. The archive contains paths relative to the validation
directory, not absolute filesystem paths. Existing provenance records retain
the original absolute source paths and may require relocation on another
machine; do not silently replace source identities or hashes.

## Included

- Verified277-object preparation and228-object ISC-CI projection, frozen human
  evaluation subsets, semantic/context matrices, task labels, classification
  provenance and the explicit cancellation of the all-source retraining scope.
- Four NOVA ISC40 encoders, all requested semantic milestones at5/10/20/30/40
  including optimizer/RNG states, and semantic learning curves.
- Eight NOVA ISC-CI400 models (four seeds, two prevalence rules), final weights,
  training metrics and final epoch400 optimizer/RNG snapshots.
- Item/trial predictions, common named probes, membership/representation arrays
  and completed comparison configuration. Reports and figures are also committed
  directly under `reports/`.
- Separate historical preparation/label-handoff reports, clearly superseded by
  the final NOVA-only scope and completed comparison report.

## Deliberately Excluded

No credentials, `.env`, provider receipts, live spending ledger/SQLite databases,
downloaded public model weights, cancelled non-NOVA training checkpoints,
duplicate initial-comparison V1 caches, or redundant ISC-CI epoch25..375 snapshots.
These exclusions do not delete any local scientific artifacts. The cancelled
matched-domain training snapshots remain local, not additional published fits.

The public original NOVA dataset and older full-domain model archives are
reference inputs, not new NOVA models. NOVA source revision:
`f79c0936fbdff695bf7d33d018b050603466b324` in
<https://github.com/Knowledge-and-Concepts-Lab/llm-norms-cogsci2025>.
Use the original pinned inputs and prior archive instructions when rerunning
the entire preparation, not a newly substituted public dataset version.

## Reproduce the Comparison

Use Python3.11 and the existing `requirements-v6-followup.txt` pins. No paid API
collection or training is needed to inspect or regenerate the completed figures.
Once prior reference archives and pinned public inputs are restored:

```sh
.venv/bin/python -m pip install -r ISC-CI_LLM_validation/requirements-v6-followup.txt
.venv/bin/python ISC-CI_LLM_validation/run_nova_comparisons.py --stage behavior
.venv/bin/python ISC-CI_LLM_validation/run_nova_comparisons.py --stage statistics --workers 4
.venv/bin/python ISC-CI_LLM_validation/run_nova_comparisons.py --stage geometry
env PYTHONPATH=ISC-CI_LLM_validation:. .venv/bin/python -m semantic_retraining.nova_stage1_comparisons
.venv/bin/python ISC-CI_LLM_validation/run_nova_comparisons.py --stage figures
```

Do not restart the cancelled all-source training queue. NOVA-only training is
already complete. Historical models trained on350/293 objects; NOVA used277/228.
Comparisons use identical retained human items but are not matched-training-domain
causal tests. Thematic preference and human directional agreement are distinct
from item-level rating correlations; high majority agreement is not sufficient
evidence of semantic recovery.
