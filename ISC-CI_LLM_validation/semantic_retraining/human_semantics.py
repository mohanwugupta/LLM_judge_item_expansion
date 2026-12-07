"""Direct similarity and task-RSA probes; human observations never enter training."""

from __future__ import annotations

import numpy as np
import pandas as pd
import json
import pickle
from pathlib import Path
import torch
from scipy.spatial.distance import pdist

from iscci_validation.behavior import (
    item_table,
    cross_validated_mapping,
    safe_correlation,
)


def restrict_common(items, common_names, folds=5):
    result = items.copy()
    outside = ~(
        result["Premise 1"].isin(common_names) & result["Conclusion"].isin(common_names)
    )
    result.loc[outside, "prediction"] = np.nan
    result.loc[outside, "prediction_status"] = "outside_common_inventory"
    return cross_validated_mapping(result, folds)


def attach_trials(items, data):
    keys = ["Premise 1", "Conclusion", "Domain"]
    extra = [c for c in items if c not in data and c != "observed"]
    trials = data.merge(
        items[keys + extra], on=keys, how="left", validate="many_to_one", sort=False
    )
    if len(trials) != len(data) or not trials.source_row.equals(data.source_row):
        raise ValueError("Original similarity observations changed")
    trials["observed"] = trials["Normalized Similarity"]
    return trials


@torch.no_grad()
def task_activations(model, task_id):
    if not 0 <= task_id < model.num_tasks:
        raise ValueError("Unavailable task ID")
    objects = torch.eye(model.num_objects)
    cues = torch.zeros(model.num_objects, model.num_tasks)
    cues[:, task_id] = 1
    inputs = [objects, cues]
    return (
        model.get_context_independent_rep(inputs).numpy(),
        model.get_context_dependent_rep(inputs).numpy(),
    )


def direct(output):
    from .human_study import require_baseline, settings
    from .human_registry import ROOT, DATA, load_semantics, authoritative_embedding
    from .extract_representations import extract
    from .inventory import load_matrix, matrix_path, sha256
    from .provenance import atomic_json
    from iscci_validation.behavior import load_tasks
    from run_human_behavior_validation import simple_metrics

    require_baseline(output)
    config = settings()
    registry = json.loads((output / "model_registry.json").read_text())
    directory = output / "direct"
    directory.mkdir(parents=True, exist_ok=True)
    data = load_tasks(DATA)["similarity"]
    data.to_csv(directory / "human_observations.csv.gz", index=False)
    crosswalk_path = (
        ROOT
        / "reports/semantic_retraining_20261103_provisional_fixed30/object_crosswalk.csv"
    )
    crosswalk = pd.read_csv(crosswalk_path)
    matched = crosswalk[crosswalk.matched]
    common = set(matched.current_object)
    if len(common) != 266:
        raise ValueError("Existing crosswalk differs")
    crosswalk.to_csv(directory / "object_crosswalk.csv", index=False)
    all_items = []
    metadata = []

    def save(
        values, names, source, seed, level, provenance, views=("full", "common266")
    ):
        full = similarity_items(
            values,
            names,
            data,
            source,
            seed,
            level,
            config["analysis"]["cross_validation_folds"],
        )
        for view in views:
            label = f"{source}::{level}::{view}"
            items = (
                full.copy()
                if view == "full"
                else restrict_common(
                    full, common, config["analysis"]["cross_validation_folds"]
                )
            )
            items["condition"] = label
            items["source"] = source
            items["view"] = view
            items["semantic_seed"] = (
                seed
                if level == "semantic_hub" and source != "original_saved293"
                else np.nan
            )
            items["prediction_seed"] = seed
            destination = (
                directory / "per_model" / f"{source}_{level}_{view}_seed_{seed}"
            )
            destination.mkdir(parents=True, exist_ok=True)
            items.to_csv(destination / "items.csv", index=False)
            attach_trials(items, data).to_csv(
                destination / "trials.csv.gz", index=False
            )
            all_items.append(items)
            metadata.append(
                {
                    "condition": label,
                    "seed": seed,
                    "source": source,
                    "level": level,
                    "view": view,
                    "items": len(items),
                    "valid_items": int(items.prediction.notna().sum()),
                    "human_observations": len(data),
                    "prediction_status": items.prediction_status.value_counts().to_dict(),
                    "provenance": provenance,
                    "items_sha256": sha256(destination / "items.csv"),
                    "trials_sha256": sha256(destination / "trials.csv.gz"),
                }
            )

    for source in registry["active_conditions"]:
        matrix = load_matrix(matrix_path(ROOT, source))
        save(
            matrix.values,
            list(matrix.index),
            source,
            0,
            "raw_features",
            {
                "matrix_sha256": sha256(matrix_path(ROOT, source)),
                "fixed_matrix_not_independent_seeds": True,
            },
        )
    values, evidence = authoritative_embedding()
    save(
        values, registry["object_ids"], "original_saved293", 0, "semantic_hub", evidence
    )
    for record in registry["semantic_models"]:
        print("Direct similarity:", record["model_id"], flush=True)
        values = extract(load_semantics(record), record["object_ids"])
        if record["kind"] == "original_350_reference":
            indices = matched.original_index.astype(int).tolist()
            save(
                values[indices],
                matched.current_object.tolist(),
                record["condition"],
                record["semantic_seed"],
                "semantic_hub",
                record,
                ("common266",),
            )
        else:
            save(
                values,
                record["object_ids"],
                record["condition"],
                record["semantic_seed"],
                "semantic_hub",
                record,
            )
    predictions = pd.concat(all_items, ignore_index=True)
    predictions.to_csv(directory / "item_predictions.csv.gz", index=False)
    simple_metrics(predictions).to_csv(
        directory / "per_seed_statistics.csv", index=False
    )
    coverage = (
        predictions.groupby(["condition", "seed", "dataset"])
        .agg(items=("item_id", "size"), valid_items=("prediction", "count"))
        .reset_index()
    )
    coverage.to_csv(directory / "coverage.csv", index=False)
    atomic_json(
        directory / "manifest.json",
        {
            "complete": True,
            "registry_sha256": sha256(output / "model_registry.json"),
            "crosswalk_sha256": sha256(crosswalk_path),
            "models": metadata,
            "source_observations_sha256": sha256(
                directory / "human_observations.csv.gz"
            ),
            "items_sha256": sha256(directory / "item_predictions.csv.gz"),
            "missingness": "All 2917 human pair items retained in each view; missing predictions remain NaN. Common266 CV refitted on defined common items only.",
        },
    )
    return coverage


def task_rsa(output):
    from .human_study import require_baseline
    from .human_registry import ROOT, load_semantics
    from .inventory import load_matrix, matrix_path, sha256
    from .provenance import atomic_json

    require_baseline(output)
    registry = json.loads((output / "model_registry.json").read_text())
    directory = output / "task_rsa"
    directory.mkdir(parents=True, exist_ok=True)
    original_path = (
        ROOT / "upstream/IntegratedSemanticsControl/data/object_features_in_context.pkl"
    )
    with original_path.open("rb") as stream:
        original_features = pickle.load(stream)
    rows = []
    for record in registry["semantic_models"]:
        model = load_semantics(record)
        if record["kind"] == "new_semantic":
            checkpoint = torch.load(
                record["checkpoint"], map_location="cpu", weights_only=False
            )
            feature_tasks = np.asarray(checkpoint["feature_tasks"])
            matrix = load_matrix(matrix_path(ROOT, record["condition"]))
            if list(matrix.columns) != checkpoint["feature_ids"]:
                raise ValueError("Task feature identity mismatch")
            features = [matrix.values[:, feature_tasks == task] for task in range(32)]
            taxonomy = record["taxonomy_version"]
        else:
            features = original_features
            taxonomy = "original36_numeric_tasks"
        base_hub = None
        base_controlled = None
        for task, reference in enumerate(features):
            if record["kind"] != "new_semantic" and task == 35:
                rows.append(
                    {
                        "condition": record["condition"],
                        "seed": record["semantic_seed"],
                        "task_id": task,
                        "taxonomy": taxonomy,
                        "status": "original_naming_task_excluded",
                    }
                )
                continue
            hub, controlled = task_activations(model, task)
            if base_hub is not None and not np.array_equal(hub, base_hub):
                raise ValueError("Hub depends on task cue")
            base_hub = hub
            cue_change = (
                float(np.max(np.abs(controlled - base_controlled)))
                if base_controlled is not None
                else np.nan
            )
            if base_controlled is None:
                base_controlled = controlled.copy()
            result = rsa_correspondence(reference, hub, controlled)
            rows.append(
                {
                    "condition": record["condition"],
                    "seed": record["semantic_seed"],
                    "task_id": task,
                    "taxonomy": taxonomy,
                    "features": reference.shape[1],
                    "checkpoint_sha256": record["checkpoint_sha256"],
                    "controlled_differs_from_hub": controlled.shape != hub.shape
                    or not np.array_equal(controlled, hub),
                    "controlled_max_change_from_task0": cue_change,
                    **result,
                }
            )
    table = pd.DataFrame(rows)
    changes = table.groupby(
        ["condition", "seed"]
    ).controlled_max_change_from_task0.max()
    if not (changes > 0).all():
        raise ValueError("A trained semantic model ignores every task cue")
    table.to_csv(directory / "per_task_seed.csv", index=False)
    table.groupby(["condition", "seed", "taxonomy"])[
        ["independent_pearson", "dependent_pearson"]
    ].mean().reset_index().to_csv(
        directory / "per_seed_equal_task_mean.csv", index=False
    )
    historical_path = (
        ROOT
        / "reports/semantic_retraining_20261103_provisional_fixed30/original_reference10.json"
    )
    if historical_path.exists():
        historical = json.loads(historical_path.read_text())
        for record in registry["semantic_models"]:
            if (
                record["condition"] == "og_historical"
                and historical["checkpoint_sha256"][str(record["semantic_seed"])]
                != record["checkpoint_sha256"]
            ):
                raise ValueError(
                    "Cached original Analysis2 checkpoint provenance differs"
                )
        atomic_json(
            directory / "original_notebook_reference.json",
            {
                "source": str(historical_path),
                "source_sha256": sha256(historical_path),
                "results": historical,
                "scope": "Previously executed literal unmodified original Analysis2 estimator, including original context filter/padded-index sampling. Not re-estimated or pooled with per-task point RSA.",
            },
        )
    atomic_json(
        directory / "manifest.json",
        {
            "complete": True,
            "registry_sha256": sha256(output / "model_registry.json"),
            "per_task_sha256": sha256(directory / "per_task_seed.csv"),
            "original_feature_sha256": sha256(original_path),
            "method": "Per-task Pearson: reference feature-row correlation versus representation cosine similarity; common finite off-diagonal pairs. Point estimates, not the legacy padded-index bootstrap estimator.",
            "taxonomy": "New32 is an investigator-approved intentional omission of Associated object, not an empty class or an inferred correction. Old36 numeric tasks kept separate; old naming task35 excluded as in original Analysis2.",
            "annotation_status": "Provisional unreviewed assignments retained without changes; exploratory.",
        },
    )
    return table


def similarity_items(values, names, data, condition, seed, level, folds=5):
    if len(names) != len(set(names)) or values.shape[0] != len(names):
        raise ValueError("Invalid semantic object inventory")
    items, _ = item_table("similarity", data)
    index = {name: i for i, name in enumerate(names)}
    predictions = []
    statuses = []
    for a, b in items[["Premise 1", "Conclusion"]].itertuples(index=False, name=None):
        if a not in index or b not in index:
            predictions.append(np.nan)
            statuses.append("unmapped_object")
            continue
        left, right = values[index[a]].astype(float), values[index[b]].astype(float)
        denominator = np.linalg.norm(left) * np.linalg.norm(right)
        predictions.append(
            float(left @ right / denominator) if denominator > 0 else np.nan
        )
        statuses.append("defined" if denominator > 0 else "zero_vector")
    items["prediction"], items["prediction_status"] = predictions, statuses
    items["condition"], items["seed"], items["level"] = condition, seed, level
    return cross_validated_mapping(items, folds)


def rsa_correspondence(features, hub, controlled):
    if len(features) != len(hub) or len(hub) != len(controlled):
        raise ValueError("Task/object ordering mismatch")
    if features.shape[1] < 2:
        return {
            "independent_pearson": np.nan,
            "dependent_pearson": np.nan,
            "valid_pairs": 0,
            "status": "fewer_than_two_features",
        }
    with np.errstate(invalid="ignore", divide="ignore"):
        reference = np.corrcoef(features.astype(float))[
            np.triu_indices(len(features), 1)
        ]
    independent, dependent = -pdist(hub, "cosine"), -pdist(controlled, "cosine")
    valid = np.isfinite(reference) & np.isfinite(independent) & np.isfinite(dependent)
    return {
        "independent_pearson": safe_correlation(reference[valid], independent[valid]),
        "dependent_pearson": safe_correlation(reference[valid], dependent[valid]),
        "valid_pairs": int(valid.sum()),
        "status": "defined" if valid.sum() > 2 else "insufficient_defined_pairs",
    }
