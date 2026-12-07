"""Frozen external evaluation of the prespecified encoder ablations."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import pdist
from iscci_validation.behavior import safe_correlation

from iscci_validation.behavior import load_tasks, item_table
from iscci_validation.behavior_fidelity import item_fidelity
from run_human_behavior_validation import run_predictions, simple_metrics
from .encoder_diagnostics import (
    STUDY,
    ROOT,
    DATA,
    UPSTREAM,
    paired_trace,
    activation_statistics,
    save_manifest,
)
from .encoder_ablation import PRIMARY, CONTROLS, PROTOCOL, dataset_for
from .extract_representations import load_run, extract
from .human_study import frozen_matrix, settings
from .human_semantics import similarity_items, rsa_correspondence, task_activations
from .human_evaluation import _statistics_table, behavior_coverage
from .inventory import sha256
from .transfer_embeddings import load_context, frozen_embedding


def ablation_evaluation_job(output, condition, seed):
    torch.set_num_threads(1)
    output = Path(output)
    directory = output / "semantic_models" / condition / f"seed_{seed}"
    semantic, checkpoint, manifest = load_run(directory, allowed_protocols={PROTOCOL})
    if (
        checkpoint["signature"]["condition"] != condition
        or checkpoint["signature"]["seed"] != seed
    ):
        raise ValueError("Ablation semantic condition/seed mismatch")
    values = extract(semantic, checkpoint["object_ids"])
    matrix = frozen_matrix(STUDY, "human")
    downstream_dir = output / "downstream_models" / condition / f"seed_{seed}"
    model, _, _ = load_context(
        downstream_dir,
        matrix,
        frozen_embedding(values, checkpoint["object_ids"], list(matrix.index)),
        expected_identity={
            "semantic_source": condition,
            "context_source": "human",
            "seed": seed,
        },
    )
    tasks = load_tasks(DATA)
    checks = item_fidelity(model, tasks, list(matrix.index), UPSTREAM, 1e-5)
    if not checks.passed.all():
        raise ValueError("Ablation original scorer parity failed")
    destination = output / "evaluation"
    destination.mkdir(exist_ok=True)
    predictions = run_predictions(
        model,
        condition,
        seed,
        tasks,
        list(matrix.index),
        settings(),
        destination / "full",
        downstream_dir / "checkpoint.pt",
    )
    behavior_coverage(predictions, tasks)
    direct = similarity_items(
        values,
        list(matrix.index),
        tasks["similarity"],
        condition,
        seed,
        "semantic_hub",
        5,
    )
    direct.to_csv(destination / f"direct_{condition}_seed_{seed}.csv", index=False)
    checks.to_csv(destination / f"graph_{condition}_seed_{seed}.csv", index=False)
    current_dataset, evidence = dataset_for(condition)
    semantic_indices = np.flatnonzero(current_dataset.pairs[:, 1] < 32)
    maximum = 0.0
    positives = correct = 0
    with torch.no_grad():
        for start in range(0, len(semantic_indices), 64):
            indices = semantic_indices[start : start + 64]
            target = current_dataset.targets(indices, 0, 385)
            probabilities = semantic(current_dataset.inputs(indices))[:, :385]
            maximum = max(maximum, float((probabilities - target).abs().max()))
            positives += int(target.sum())
            correct += int(((target > 0) & (probabilities >= 0.5)).sum())
    rsa = []
    for task in range(32):
        hub, controlled = task_activations(semantic, task)
        reference = current_dataset.values[:, :385][
            :, current_dataset.feature_tasks[:385] == task
        ]
        rsa.append(
            {
                "condition": condition,
                "seed": seed,
                "task_id": task,
                **rsa_correspondence(reference, hub, controlled),
            }
        )
    pd.DataFrame(rsa).to_csv(
        destination / f"rsa_{condition}_seed_{seed}.csv", index=False
    )
    nonmono, _ = item_table("nonmonotonicity", tasks["nonmonotonicity"])
    trace = paired_trace(model, nonmono, list(matrix.index))
    trace_rows = nonmono.copy()
    trace_rows["condition"], trace_rows["seed"] = condition, seed
    for name in [
        "delta",
        "fixed_first_gate_delta",
        "fixed_second_gate_delta",
        "gate_switch_residual",
        "second_gate_residual",
    ]:
        trace_rows[name] = trace[name]
    trace_rows.to_csv(destination / f"trace_{condition}_seed_{seed}.csv", index=False)
    record = {
        "condition": condition,
        "seed": seed,
        "stage1_checkpoint_sha256": sha256(directory / "checkpoint.pt"),
        "stage2_checkpoint_sha256": sha256(downstream_dir / "checkpoint.pt"),
        "semantic_converged": checkpoint["result"]["converged"],
        "semantic_max_error": maximum,
        "semantic_positive_recall": correct / positives,
        "joint_max_error": checkpoint["result"]["metrics"]["max_absolute_error"],
        "epochs": checkpoint["result"]["epochs"],
        "updates": checkpoint["result"]["updates"],
        "semantic_patterns": len(semantic_indices),
        "auxiliary_patterns": evidence["auxiliary_patterns"],
        "semantic_pattern_presentations": len(semantic_indices)
        * checkpoint["result"]["epochs"],
        "auxiliary_pattern_presentations": evidence["auxiliary_patterns"]
        * checkpoint["result"]["epochs"],
        "outputs": semantic.num_output,
        "tasks": semantic.num_tasks,
        "biases": checkpoint["model_params"]["biases"],
        **activation_statistics(values),
        "independent_task_rsa": float(pd.DataFrame(rsa).independent_pearson.mean()),
        "dependent_task_rsa": float(pd.DataFrame(rsa).dependent_pearson.mean()),
    }
    return record


def evaluate_ablations(output, workers=4):
    output = Path(output)
    destination = output / "evaluation"
    destination.mkdir(exist_ok=True)
    records = []
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = {
            pool.submit(ablation_evaluation_job, output, c, s): (c, s)
            for c in PRIMARY + CONTROLS
            for s in range(4)
        }
        for future in as_completed(futures):
            records.append(future.result())
            print("Ablation evaluation:", futures[future], flush=True)
    pd.DataFrame(records).to_csv(
        destination / "training_representation_per_seed.csv", index=False
    )
    full = []
    direct = []
    tasks = load_tasks(DATA)
    for condition in PRIMARY + CONTROLS:
        for seed in range(4):
            directory = destination / "full/per_model" / f"{condition}_seed_{seed}"
            full.extend(
                pd.read_csv(directory / f"{task}_items.csv", low_memory=False)
                for task in tasks
            )
            direct.append(
                pd.read_csv(destination / f"direct_{condition}_seed_{seed}.csv")
            )
    for seed in range(4):
        a0 = STUDY / "behavioral_predictions/per_model" / f"human__human_seed_{seed}"
        released = STUDY / "original_baseline/per_model" / f"released_seed_{seed}"
        for label, directory in [("A0_current", a0), ("released_reference", released)]:
            for task in tasks:
                frame = pd.read_csv(directory / f"{task}_items.csv", low_memory=False)
                frame["condition"] = label
                full.append(frame)
        source = (
            STUDY
            / "direct/per_model"
            / f"human_semantic_hub_full_seed_{seed}"
            / "items.csv"
        )
        frame = pd.read_csv(source)
        frame["condition"] = "A0_current"
        direct.append(frame)
    combined = pd.concat(full, ignore_index=True)
    direct = pd.concat(direct, ignore_index=True)
    coverage = behavior_coverage(combined, tasks)
    coverage.to_csv(destination / "coverage.csv", index=False)
    combined.to_csv(destination / "full_item_predictions.csv.gz", index=False)
    direct.to_csv(destination / "direct_item_predictions.csv.gz", index=False)
    simple_metrics(combined).to_csv(destination / "behavior_per_seed.csv", index=False)
    pairs = [(c, "A0_current") for c in PRIMARY + CONTROLS] + [
        ("A2_verified_aux", "A2_shuffled_size_category"),
        ("A3_original_biases", "released_reference"),
        ("A2_verified_aux", "released_reference"),
    ]
    analysis = settings()["analysis"]
    _statistics_table(
        combined,
        destination / "behavior",
        workers,
        analysis["bootstrap_repetitions"],
        analysis["seed"],
        pairs,
    )
    _statistics_table(
        direct,
        destination / "direct",
        workers,
        analysis["bootstrap_repetitions"],
        analysis["seed"],
        [(c, "A0_current") for c in PRIMARY + CONTROLS],
    )
    save_manifest(
        destination,
        {
            "behavioral_protocol": settings(),
            "decisions_sha256": sha256(output / "training_decisions.json"),
            "new_conditions": 4,
            "new_models": 16,
            "reference_models_reused": 8,
        },
    )
    supplement_geometry(output)


def auxiliary_coverage_labels(items, known_names):
    columns = [
        c
        for c in items
        if c.startswith("Argument ") and ("Premise" in c or "Conclusion" in c)
    ]
    return np.array(
        [
            (
                "all_roles_verified"
                if all(
                    str(v) in known_names for v in row if pd.notna(v) and str(v).strip()
                )
                else "some_role_unverified"
            )
            for row in items[columns].itertuples(index=False, name=None)
        ]
    )


def metadata_coverage_sensitivity(output):
    from .encoder_report import mean_interval

    output = Path(output)
    destination = output / "evaluation"
    crosswalk = pd.read_csv(STUDY / "direct/object_crosswalk.csv")
    known = set(crosswalk[crosswalk.matched].current_object)
    data = pd.read_csv(destination / "full_item_predictions.csv.gz", low_memory=False)
    selected = data[data.task.eq("nonmonotonicity")].copy()
    selected["metadata_coverage"] = auxiliary_coverage_labels(selected, known)
    selected["indicator"] = selected.model_choice.astype(float)
    selected.to_csv(destination / "metadata_coverage_items.csv", index=False)
    rows = []
    for (condition, coverage), group in selected.groupby(
        ["condition", "metadata_coverage"]
    ):
        values = group.pivot(
            index="seed", columns="item_id", values="indicator"
        ).to_numpy()
        rows.append(
            {
                "condition": condition,
                "metadata_coverage": coverage,
                "human_item_mean": float(group.groupby("item_id").human.first().mean()),
                **mean_interval(values),
            }
        )
    pd.DataFrame(rows).to_csv(
        destination / "metadata_coverage_sensitivity.csv", index=False
    )


def supplement_geometry(output):
    from .encoder_diagnostics import geometry_contrast
    from .human_registry import SEMANTIC_ROOT, load_semantics, authoritative_embedding

    output = Path(output)
    destination = output / "evaluation"
    rows = []
    item_rows = []
    rdms = {}
    matrix = frozen_matrix(STUDY, "human")
    names = list(matrix.index)
    reference, _ = authoritative_embedding()
    categories = pd.read_csv(DATA / "leuven_dataset/leuven_categories.csv").set_index(
        "Name"
    )["Category 1"]
    crosswalk = pd.read_csv(STUDY / "direct/object_crosswalk.csv")
    known = crosswalk[crosswalk.matched]
    common = known.current_object.tolist()
    items, _ = item_table("nonmonotonicity", load_tasks(DATA)["nonmonotonicity"])
    conditions = [("released_reference", None, reference, names)]
    for condition in ["A0_current", *PRIMARY, *CONTROLS]:
        for seed in range(4):
            if condition == "A0_current":
                directory = SEMANTIC_ROOT / "isc_models/human" / f"seed_{seed}"
                allowed = {"isc-32-unreviewed-convergence-v1"}
            else:
                directory = output / "semantic_models" / condition / f"seed_{seed}"
                allowed = {PROTOCOL}
            model, checkpoint, _ = load_run(directory, allowed_protocols=allowed)
            conditions.append(
                (condition, seed, extract(model, checkpoint["object_ids"]), names)
            )
    registry = json.loads((STUDY / "model_registry.json").read_text())
    for record in registry["semantic_models"]:
        if record["kind"] == "original_350_reference":
            model = load_semantics(record)
            values = extract(model, record["object_ids"])
            conditions.append(
                (
                    record["condition"],
                    record["semantic_seed"],
                    values[known.original_index.astype(int)],
                    common,
                )
            )
    for condition, seed, values, ids in conditions:
        for scope, selected in [
            ("native_verified_inventory", ids),
            ("common266", common),
        ]:
            if ids == common and scope == "native_verified_inventory":
                continue
            current = values[[ids.index(n) for n in selected]]
            distances = pdist(current, "cosine")
            reference_current = reference[[names.index(n) for n in selected]]
            reference_distances = pdist(reference_current, "cosine")
            labels = categories.reindex(selected)
            if labels.isna().any():
                raise ValueError("Missing original category metadata")
            i, j = np.triu_indices(len(selected), 1)
            within = labels.values[i] == labels.values[j]
            rows.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "scope": scope,
                    "objects": len(selected),
                    **activation_statistics(current),
                    "cosine_mean": float(np.nanmean(1 - distances)),
                    "cosine_sd": float(np.nanstd(1 - distances)),
                    "within_category_cosine": float(np.nanmean(1 - distances[within])),
                    "between_category_cosine": float(
                        np.nanmean(1 - distances[~within])
                    ),
                    "rdm_vs_original_spearman": safe_correlation(
                        distances, reference_distances, "spearman"
                    ),
                }
            )
            rdms[f"{condition}_{seed}_{scope}"] = distances
        for _, item in items.iterrows():
            p, d, q = map(
                str,
                [
                    item["Argument 2-Premise 1"],
                    item["Argument 1-Premise 2"],
                    item["Argument 2-Conclusion"],
                ],
            )
            valid = all(n in ids for n in [p, d, q])
            item_rows.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "item_id": item.item_id,
                    "status": "defined" if valid else "unmapped_crosswalk",
                    **(geometry_contrast(values, ids, p, d, q) if valid else {}),
                }
            )
    pd.DataFrame(rows).to_csv(
        destination / "ablation_and_original_geometry.csv", index=False
    )
    pd.DataFrame(item_rows).to_csv(
        destination / "ablation_item_geometry.csv", index=False
    )
    np.savez_compressed(destination / "ablation_semantic_rdms.npz", **rdms)
    metadata_coverage_sensitivity(output)
    previous = json.loads((destination / "manifest.json").read_text())
    save_manifest(
        destination,
        {k: v for k, v in previous.items() if k not in ["complete", "outputs"]},
    )
