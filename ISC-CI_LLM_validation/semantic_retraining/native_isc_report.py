"""Saved-result reporting for ISC only; hidden coordinates are never aligned."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
import torch

from .native_isc import ROOT, SOURCE, completed, require_replication, verify_prepared
from .inventory import load_matrix, matrix_path, sha256
from .provenance import atomic_json, digest


def rdm_agreement(left, right):
    valid = np.isfinite(left) & np.isfinite(right)
    return dict(
        spearman=(
            float(spearmanr(left[valid], right[valid]).statistic)
            if valid.sum() >= 3
            else np.nan
        ),
        valid_pairs=int(valid.sum()),
        undefined_pairs=int((~valid).sum()),
    )


def report(config):
    output = ROOT / config["output_directory"]
    destination = ROOT / config["report_directory"]
    prepared = verify_prepared(output)
    gate = require_replication(output)
    coverage = json.loads((output / "label_coverage.json").read_text())
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    for condition, row in coverage["conditions"].items():
        rows.append(
            dict(
                condition=condition,
                features=row["features"],
                labeled_features=row["labeled_features"],
                complete=row["complete"],
                uncertain_descriptions=row["uncertain_descriptions"],
                human_reviewed=row["human_reviewed"],
            )
        )
    pd.DataFrame(rows).to_csv(destination / "label_coverage.csv", index=False)
    crosswalk = pd.read_csv(ROOT / config["crosswalk"])
    matched = crosswalk[crosswalk.matched]
    current = matched.current_index.astype(int).to_numpy()
    original = matched.original_index.astype(int).to_numpy()
    references = {}
    for group in ["released", "fresh"]:
        rdms = []
        for seed in range(10):
            if group == "released":
                state = torch.load(
                    SOURCE / "models" / f"csc_model_{seed}.torch",
                    map_location="cpu",
                    weights_only=True,
                )
                h = torch.sigmoid(
                    state["item_input_to_hub_weights.weight"].T
                    + state["item_input_to_hub_weights.bias"]
                ).numpy()
            else:
                with np.load(
                    output
                    / "models/original_human"
                    / f"seed_{seed}/representations.npz"
                ) as z:
                    h = z["activations"]
            rdms.append(pdist(h[original], "cosine"))
        references[group] = np.mean(rdms, axis=0)
    geometry, fitted = [], []
    for condition in config["conditions"]:
        matrix = load_matrix(matrix_path(ROOT, condition))
        feature_rdm = pdist(matrix.values[current], "cosine")
        for seed in config["seeds"]:
            directory = output / "models" / condition / f"seed_{seed}"
            path = directory / "manifest.json"
            if not path.exists():
                continue
            manifest = json.loads(path.read_text())
            expected = dict(
                condition=condition, seed=seed, prepared_sha256=digest(prepared)
            )
            if not completed(directory, expected):
                continue
            # Comparing representations across seeds uses RDMs, never unit coordinates.
            with np.load(directory / "representations.npz") as z:
                if list(z["object_ids"]) != list(matrix.index):
                    raise ValueError("Saved ISC representation object order differs")
                hub_rdm = pdist(z["activations"][current], "cosine")
            row = dict(
                condition=condition, seed=seed, common_verified_objects=len(matched)
            )
            for name, reference in references.items():
                for level, rdm in [("raw_feature", feature_rdm), ("hub", hub_rdm)]:
                    agreement = rdm_agreement(rdm, reference)
                    row[f"{level}_rdm_vs_{name}_isc"] = agreement["spearman"]
                    row[f"{level}_valid_pairs_vs_{name}"] = agreement["valid_pairs"]
                    row[f"{level}_undefined_pairs_vs_{name}"] = agreement[
                        "undefined_pairs"
                    ]
            geometry.append(row)
            fitted.append(
                dict(
                    condition=condition,
                    seed=seed,
                    **{
                        k: v
                        for k, v in manifest["result"].items()
                        if k not in {"logged_native_metrics", "metrics"}
                    },
                    **manifest["result"].get("metrics", {}),
                )
            )
    pd.DataFrame(geometry).to_csv(destination / "geometry_per_seed.csv", index=False)
    geometry_table = "No current-data representations yet."
    if geometry:
        frame = pd.DataFrame(geometry)
        metrics = [c for c in frame if "_rdm_vs_" in c]
        summary = frame.groupby("condition")[metrics].agg(["mean", "std", "count"])
        summary.columns = ["_".join(c) for c in summary.columns]
        summary.to_csv(destination / "geometry_summary.csv")
        geometry_table = (
            frame.groupby("condition")[metrics].mean().round(4).to_markdown()
        )
    pd.DataFrame(fitted).to_csv(destination / "training_summary.csv", index=False)
    table = pd.DataFrame(rows).to_markdown(index=False)
    fit_table = (
        (
            pd.DataFrame(fitted)
            .groupby("condition")[["bce", "positive_recall", "updates"]]
            .mean()
            .round(6)
            .to_markdown()
        )
        if fitted
        else "No current-data fits yet."
    )
    text = f"""# Native ISC Results

Scope: ISC only. No downstream model is trained or evaluated by this runner.

## Original-Human Replication

Ten original350-object /2,541semantic +355auxiliary-output models; original36task
IDs; native constructor, initialization and train method; Adam.05, batch64,
fixed30epochs. CPU runtime and explicit seeds differ from unrecovered historical
RNG/backend provenance. Cached native fits are reused only after hash validation.

| Original core RSA | Released ten | Fresh native ten |
| --- | ---: | ---: |
| Independent | {gate['released']['independent_r']:.6f} | {gate['fresh']['independent_r']:.6f} |
| Dependent | {gate['released']['dependent_r']:.6f} | {gate['fresh']['dependent_r']:.6f} |

Frozen absolute .05 criterion passed: **{gate['passed']}**. This is not a formal
equivalence test or replication of every original ISC experiment.

## Qwen Coverage

{table}

All enabled feature assignments present: **{coverage['all_enabled_complete']}**.
Exact descriptions in archived classification: {coverage['qwen_records']}.
Full V4 ensembles remain deferred. No new classification calls were made.
Coverage is not human verification. Uncertain/out-of-inventory flags remain
preserved; exploratory fitting requires explicit --allow-unreviewed.

## Current-Data Training

Completed current-data fits: **{len(fitted)}**. Four prespecified seeds per
requested condition. Same original ISC constructor/train method and fixed
training settings; current293objects and Qwen32+3task inputs differ from original.
Complete semantic targets retain the approved parser correction. Size/category
targets use266verified mappings only; identity/naming uses all293known object IDs.
No missing metadata or33rd-class assignments are invented. Equal epochs do not
imply equal updates across inventories. Original logged BCE has reversed
arguments and must not be treated as the optimized loss or convergence evidence.

Mean training-fit diagnostics across seeds:

{fit_table}

Several smaller V3/V3.1 spaces remain underfit on positive targets at fixed30.
No schedule was extended to improve representational or human results. Different
numbers of examples produce different update counts despite equal epochs.

`geometry_per_seed.csv` separates raw feature and semantic-hub cosine RDM
agreement with released/fresh original ISC ensembles on verified common objects.
These are representation comparisons, not human behavioral accuracy. Ensemble
references average within-model RDMs, not hidden coordinates.
`geometry_summary.csv` reports mean, sample standard deviation and count across
model seeds; these are not item/participant uncertainty intervals.
Raw-feature columns repeat one fixed matrix across model seeds, not independent
matrix replications. Undefined cosine pairs from all-zero feature rows are
counted explicitly and excluded only from that metric's finite-pair correlation;
objects, features and training inputs are not changed.

Mean representation agreements across seeds (the `human` row here is the
adapted385-feature condition, not the original350-object reference):

{geometry_table}

Training-target recovery and original-hub geometry recovery are different.
Some adapted conditions show weak or negative hub agreement despite strong
training fit. This is not evidence of recovered original representations, and
does not overturn the separate original-human core-RSA replication above.

## Original ISC Simulation Coverage

- Analysis2 core RSA: original analysis code/draws, reproduced as above.
- Experiment1 human triplets: original data present; notebook cell4 previews
  stimuli but does not supply an executed model-to-human scoring analysis.
- Experiment2 task-specific human geometry: original data present; cell8 previews
  stimuli rather than providing a completed predictive scoring implementation.
- Size orthogonality/comparison controls and task-context structure: upstream
  analysis code exists; not newly verified by this core-RSA gate.
- Blocked/interleaved learning and size-task behavior: original additional
  task-learning/control fits exist; not automatically rerun here.

Do not substitute downstream cognitive tasks for missing ISC validation or
claim full-paper replication from core RSA alone. No behavioral result changes
features, labels, thresholds or training settings.
"""
    (destination / "RESULTS.md").write_text(text)
    atomic_json(
        destination / "manifest.json",
        dict(
            scope="ISC only",
            prepared_sha256=sha256(output / "prepared.json"),
            replication_sha256=sha256(output / "replication.json"),
            fitted_models=len(fitted),
            outputs={
                p.name: sha256(p)
                for p in destination.iterdir()
                if p.is_file() and p.name != "manifest.json"
            },
        ),
    )
    return destination
