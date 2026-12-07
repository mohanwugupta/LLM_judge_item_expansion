"""Small, source-grounded pretraining interventions, separate from old protocols."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .encoder_diagnostics import (
    STUDY,
    ROOT,
    require_diagnostics,
    paired_trace,
    load_reference,
    CONDITIONS,
)
from .human_registry import SEMANTIC_ROOT
from .human_study import frozen_matrix, settings
from .extract_representations import train_run, load_run, extract
from .original_isc import original_dataset
from .training_adapter import TaskDataset
from .train_isc import TrainingConfig, prediction_metrics
from .provenance import atomic_json, digest
from .inventory import sha256
from .transfer_embeddings import train_context, load_context, frozen_embedding

PROTOCOL = "isc-encoder-mechanism-ablation-v1"
PRIMARY = ("A3_original_biases", "A2_verified_aux")
CONTROLS = ("A0_aux_semantic_exposure", "A2_shuffled_size_category")


def check_taxonomy_permission(mapping):
    if (
        not mapping
        or mapping.get("independent_review_complete") is not True
        or mapping.get("review_blinded_to_behavior") is not True
    ):
        raise ValueError(
            "A1 requires independent, behavior-blinded reviewed33-class assignments; none are available"
        )
    raise ValueError(
        "Use a separate reviewed33 protocol and namespace; current ablations retain frozen32 labels"
    )


def condition_settings(condition, baseline, primary_epochs=None):
    if condition not in PRIMARY + CONTROLS:
        raise ValueError("Unapproved ablation")
    values = {**baseline, "biases": condition == "A3_original_biases"}
    if condition in CONTROLS:
        if primary_epochs is None or not 1 <= primary_epochs <= baseline["max_epochs"]:
            raise ValueError(
                "Control requires completed auxiliary training-only epoch count"
            )
        values.update(max_epochs=primary_epochs, stopping="fixed_budget")
    return TrainingConfig(**values)


def auxiliary_dataset(
    matrix, assignments, crosswalk, original_auxiliary, shuffle=False
):
    known = crosswalk[crosswalk.matched].copy()
    if not known.current_index.is_unique or not known.original_index.is_unique:
        raise ValueError("Ambiguous auxiliary metadata mapping")
    indices = known.current_index.astype(int).to_numpy()
    old_indices = known.original_index.astype(int).to_numpy()
    if (
        any(i < 0 or i >= len(matrix) for i in indices)
        or list(matrix.index[indices]) != known.current_object.tolist()
    ):
        raise ValueError("Auxiliary object ordering changed")
    source = np.asarray(original_auxiliary)[old_indices].astype(np.int8)
    if (
        source.shape != (len(indices), 5)
        or not np.isin(source, [0, 1]).all()
        or not (source[:, :2].sum(axis=1) == 1).all()
        or not (source[:, 2:].sum(axis=1) == 1).all()
    ):
        raise ValueError("Invalid original size/category targets")
    permutation = np.random.default_rng(20261103).permutation(len(indices))
    labels = [
        "__aux_size_small",
        "__aux_size_large",
        "__aux_category_animal",
        "__aux_category_instrument",
        "__aux_category_other",
        *["__aux_name__" + n for n in matrix.index],
    ]
    extra = np.zeros((len(matrix), 5 + len(matrix)), dtype=np.int8)
    extra[indices, :5] = source[permutation] if shuffle else source
    extra[indices, 5 + indices] = 1
    combined = pd.DataFrame(
        np.column_stack([matrix.values, extra]),
        index=matrix.index,
        columns=[*matrix.columns, *labels],
    )
    mapping = {
        **assignments,
        **dict(zip(labels, [32, 32, 33, 33, 33] + [34] * len(matrix))),
    }
    dataset = TaskDataset(combined, mapping, 35)
    evidence = {
        "verified_objects": len(indices),
        "unverified_objects_without_auxiliary_targets": [
            n for i, n in enumerate(matrix.index) if i not in set(indices)
        ],
        "auxiliary_tasks": {
            "32": "original binary size",
            "33": "original animal/instrument/other category",
            "34": "object identity/naming for verified objects only",
        },
        "original_auxiliary_columns": [2541, 2542, 2543, 2544, 2545],
        "size_category_shuffled": shuffle,
        "permutation_seed": 20261103,
        "verified_row_permutation": permutation.tolist() if shuffle else None,
        "naming_control": "Identity targets unchanged in shuffled control; naming is identity supervision even under a class-label permutation.",
        "auxiliary_patterns": 3 * len(indices),
        "loss": "Unmodified dense BCE across all output slots, including cross-task negatives. Extra slots dilute semantic per-cell loss relative to385-output A0; matched shuffled control has identical capacity/density/patterns.",
    }
    return dataset, evidence


def dataset_for(condition):
    matrix = frozen_matrix(STUDY, "human")
    mapping_path = SEMANTIC_ROOT / "provisional_mappings/human.json"
    mapping = json.loads(mapping_path.read_text())
    if condition in ["A2_verified_aux", "A2_shuffled_size_category"]:
        crosswalk = pd.read_csv(STUDY / "direct/object_crosswalk.csv")
        original = original_dataset(
            ROOT / "upstream/IntegratedSemanticsControl", corrected=True
        )
        dataset, evidence = auxiliary_dataset(
            matrix,
            mapping["assignments"],
            crosswalk,
            original.values[:, 2541:2546],
            condition.endswith("size_category"),
        )
        if evidence["verified_objects"] != 266:
            raise ValueError("Original metadata crosswalk differs")
        evidence.update(
            crosswalk_sha256=sha256(STUDY / "direct/object_crosswalk.csv"),
            metadata_sha256=sha256(
                ROOT / "upstream/IntegratedSemanticsControl/data/leuven_size.csv"
            ),
        )
    else:
        dataset = TaskDataset(matrix, mapping["assignments"], 32)
        evidence = {"auxiliary_patterns": 0, "semantic_patterns": len(dataset)}
    evidence.update(
        classification_sha256=sha256(mapping_path),
        taxonomy_sha256=mapping["taxonomy_sha256"],
        human_reviewed=False,
    )
    return dataset, evidence


def baseline_settings():
    checkpoint = torch.load(
        SEMANTIC_ROOT / "isc_models/human/seed_0/checkpoint.pt",
        map_location="cpu",
        weights_only=False,
    )
    return checkpoint["signature"]["training"]


def freeze_decisions(output):
    output = Path(output)
    require_diagnostics(output)
    _, aux = dataset_for("A2_verified_aux")
    record = {
        "version": PROTOCOL,
        "decision_basis": "Completed no-training source/trace/context/geometry diagnostics; no ablation behavioral results available when frozen.",
        "A1": {
            "status": "blocked_independent_review_required",
            "associated_object_class": "known original class; no invented assignments or new judgments",
        },
        "primary_conditions": list(PRIMARY),
        "controls": list(CONTROLS),
        "seeds": [0, 1, 2, 3],
        "baseline": str(SEMANTIC_ROOT / "isc_models/human"),
        "semantic_settings": baseline_settings(),
        "downstream_settings": settings()["training"],
        "auxiliary_evidence": aux,
        "design": {
            "A3_original_biases": "Only original bias configuration restored (including original bias initialization); paired seeds, not identical initial parameter tensors.",
            "A2_verified_aux": "Add original-style size/category/naming for266 verified objects only, same293 semantic inventory and385 original semantic targets.",
            "A2_shuffled_size_category": "Same35-task683-output architecture, pair order/count, class marginals, naming targets and per-seed epoch budget as A2; jointly shuffle size/category labels across verified objects only. Isolates semantic alignment of those labels beyond naming/capacity/exposure, not the full auxiliary bundle.",
            "A0_aux_semantic_exposure": "Fresh A0 architecture/targets, fixed epochs equal each A2 primary training convergence epoch; matches semantic-pattern exposure but not auxiliary gradients/output capacity/total optimizer updates.",
        },
        "selection_policy": "All listed conditions and seeds evaluated regardless of human behavior; no combinations, hyperparameter tuning or best-seed selection.",
        "diagnostic_inputs": {
            phase: sha256(output / phase / "manifest.json")
            for phase in ["trace", "contexts", "geometry"]
        },
    }
    path = output / "training_decisions.json"
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError("Training decision changed; use a new versioned experiment")
    atomic_json(path, record)
    return record


def semantic_job(output, condition, seed):
    torch.set_num_threads(1)
    output = Path(output)
    decisions = json.loads((output / "training_decisions.json").read_text())
    require_diagnostics(output)
    primary_epochs = None
    if condition in CONTROLS:
        primary = json.loads(
            (
                output
                / "semantic_models/A2_verified_aux"
                / f"seed_{seed}"
                / "manifest.json"
            ).read_text()
        )
        if not primary["complete"]:
            raise ValueError(
                "Complete primary auxiliary training required for budget control"
            )
        primary_epochs = primary["result"]["epochs"]
    config = condition_settings(
        condition, decisions["semantic_settings"], primary_epochs
    )
    dataset, evidence = dataset_for(condition)
    directory = output / "semantic_models" / condition / f"seed_{seed}"
    atomic_json(output / "dataset_provenance" / f"{condition}.json", evidence)
    return train_run(
        dataset,
        condition,
        seed,
        config,
        directory,
        digest({"base": evidence["taxonomy_sha256"], "tasks": dataset.task_count}),
        digest(evidence),
        resume=True,
        protocol=PROTOCOL,
    )


def downstream_job(output, condition, seed):
    torch.set_num_threads(1)
    output = Path(output)
    directory = output / "semantic_models" / condition / f"seed_{seed}"
    model, checkpoint, manifest = load_run(directory, allowed_protocols={PROTOCOL})
    matrix = frozen_matrix(STUDY, "human")
    values = extract(model, checkpoint["object_ids"])
    return train_context(
        matrix,
        values,
        checkpoint["object_ids"],
        condition,
        "human",
        seed,
        output / "downstream_models" / condition / f"seed_{seed}",
        {
            "semantic_seed": seed,
            "downstream_seed": seed,
            "stage1_checkpoint_sha256": sha256(directory / "checkpoint.pt"),
            "decisions_sha256": sha256(output / "training_decisions.json"),
            "label_status": "provisional_unreviewed",
        },
        resume=True,
    )


def train_ablations(output, workers=4):
    freeze_decisions(output)
    for conditions in [PRIMARY, CONTROLS]:
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futures = {
                pool.submit(semantic_job, output, c, s): (c, s)
                for c in conditions
                for s in range(4)
            }
            for future in as_completed(futures):
                result = future.result()
                print(
                    "Semantic ablation:", futures[future], result["status"], flush=True
                )
                if not result["complete"]:
                    raise ValueError(
                        "Semantic ablation resource/convergence gate not met; retain failure and report"
                    )
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = {
            pool.submit(downstream_job, output, c, s): (c, s)
            for c in PRIMARY + CONTROLS
            for s in range(4)
        }
        for future in as_completed(futures):
            future.result()
            print("Downstream ablation:", futures[future], flush=True)
    atomic_json(
        Path(output) / "ablations_training_complete.json",
        {
            "complete": True,
            "conditions": list(PRIMARY + CONTROLS),
            "semantic_models": 16,
            "downstream_models": 16,
        },
    )
