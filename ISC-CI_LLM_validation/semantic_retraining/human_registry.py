"""Audited Stage 1 registry; no new semantic training or guessed object aliases."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from evaluate_validation import released_model
from iscci_validation.behavior_fidelity import original_analysis
from .extract_representations import extract, load_run
from .inventory import inventory, load_matrix, matrix_path, sha256
from .modeling import ISCModel
from .provenance import digest
from .provisional import CONVERGENCE_PROTOCOL, REFERENCE_CONDITIONS
from .run_crosses import ROOT, load_config, source_cohort
from .taxonomy import load_taxonomy, taxonomy_hash
from .transfer_embeddings import frozen_embedding

UPSTREAM = ROOT / "upstream/IntegratedSemanticsControlContextInference"
DATA = UPSTREAM / "data"
SEMANTIC_ROOT = ROOT / "artifacts/semantic_retraining_20261103_provisional_convergence"
REFERENCE_ROOT = ROOT / "artifacts/semantic_retraining_20261103_provisional_fixed30"
ACTIVE_SOURCES = (
    "human",
    "random_human",
    "v2",
    "v3_A",
    "v3_B",
    "v3_C",
    "v3_1_A",
    "v3_1_B",
    "v3_1_C",
    "v4_b_locked_v2",
    "v4_b_calibrated",
    "v4_ensemble_source_only",
)


def validate_activations(values, names, expected):
    frozen_embedding(values, names, expected)


def authoritative_embedding():
    human = load_matrix(matrix_path(ROOT, "human"))
    records, embedding = [], None
    for seed in range(4):
        path = UPSTREAM / "models" / f"1and2shot_isc-seed{seed}.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        metadata = checkpoint["dataset_params"]
        if (
            metadata["n_rater_cutoff"] != 3
            or metadata["n_obj_cutoff"] != 3
            or metadata.get("randomize_labels")
        ):
            raise ValueError("Released feature/object filtering differs")
        if (
            metadata["dataset_path"]
            != "data/leuven_dataset/leuven_combined_features_consolidated.csv"
        ):
            raise ValueError("Released dataset identity is unverified")
        current = checkpoint["state_dict"]["input_to_independent.weight"].detach().cpu()
        if (
            current.shape != (294, 64)
            or not torch.isfinite(current).all()
            or current[-1].abs().max() != 0
        ):
            raise ValueError("Released 293-object embedding/padding is invalid")
        if embedding is not None and not torch.equal(embedding, current):
            raise ValueError("Released models do not share the verified semantic table")
        embedding = current
        records.append(
            {
                "seed": seed,
                "checkpoint": str(path),
                "sha256": sha256(path),
                "epoch": checkpoint["epoch"],
                "saved_dataset_params": metadata,
            }
        )
    # Execute the released loader rather than assuming that matching dimensions imply matching order.
    with original_analysis(UPSTREAM):
        loader = sys.modules["data"].gen_cico_dataloader(
            str(DATA / "leuven_dataset/leuven_combined_features_consolidated.csv"),
            n_shot=[1, 2],
            n_obj_cutoff=3,
            n_rater_cutoff=3,
            n_train_sequences=1024,
            batch_size=128,
        )
        original = loader.dataset.df
        if (
            list(original.index) != list(human.index)
            or list(original.columns) != list(human.columns)
            or not np.array_equal(original.values, human.values)
        ):
            raise ValueError(
                "Authoritative released object/feature order differs from current human matrix"
            )
    values = embedding[:-1].numpy().copy()
    validate_activations(values, list(human.index), list(human.index))
    return values, {
        "kind": "authoritative_saved_293_object_table",
        "object_ids": list(human.index),
        "shape": list(values.shape),
        "shared_across_downstream_seeds": True,
        "semantic_seed": None,
        "reference_checkpoint_seed": 3,
        "checkpoints": records,
        "source_csv_sha256": sha256(
            DATA / "leuven_dataset/leuven_combined_features_consolidated.csv"
        ),
        "verification": "Unedited released dataset loader matches all object/feature rows; all four saved embedding tensors are bit-identical; zero padding verified.",
        "metadata_caveat": "Saved dataset_params include stale n_train_epochs=100/batch_size=1024; actual saved epoch is 400. The independently validated frozen downstream protocol remains 400 epochs/batch 128; no setting is inferred from stale metadata.",
    }


def build_registry():
    base = load_config()
    sources = inventory(ROOT)
    taxonomy = load_taxonomy(ROOT / base["taxonomy"])
    names = list(load_matrix(matrix_path(ROOT, "human")).index)
    rows = []
    for condition in ACTIVE_SOURCES:
        mapping = SEMANTIC_ROOT / "provisional_mappings" / f"{condition}.json"
        classified = json.loads(mapping.read_text())
        for seed in range(4):
            directory = SEMANTIC_ROOT / "isc_models" / condition / f"seed_{seed}"
            model, checkpoint, manifest = load_run(
                directory, allowed_protocols={CONVERGENCE_PROTOCOL}
            )
            values = extract(model, checkpoint["object_ids"])
            validate_activations(values, checkpoint["object_ids"], names)
            signature = checkpoint["signature"]
            if (
                signature["condition"] != condition
                or signature["seed"] != seed
                or not checkpoint["result"]["converged"]
            ):
                raise ValueError("Stage 1 identity/convergence mismatch")
            if signature["taxonomy_sha256"] != taxonomy_hash(taxonomy) or signature[
                "classification_sha256"
            ] != sha256(mapping):
                raise ValueError("Stage 1 taxonomy/classification provenance mismatch")
            if signature["matrix_sha256"] != sources[condition]["matrix_sha256"]:
                raise ValueError("Stage 1 matrix differs from frozen source")
            rows.append(
                {
                    "model_id": f"{condition}_seed_{seed}",
                    "kind": "new_semantic",
                    "condition": condition,
                    "semantic_seed": seed,
                    "checkpoint": str(directory / "checkpoint.pt"),
                    "checkpoint_sha256": sha256(directory / "checkpoint.pt"),
                    "directory": str(directory),
                    "protocol": CONVERGENCE_PROTOCOL,
                    "matrix_id": condition,
                    "matrix_file_sha256": sources[condition]["file_sha256"],
                    "taxonomy_version": taxonomy["version"],
                    "taxonomy_sha256": signature["taxonomy_sha256"],
                    "classification_sha256": sha256(mapping),
                    "object_ids": names,
                    "representation_shape": list(values.shape),
                    "stage1_converged": True,
                    "training_configuration": signature["training"],
                    "full_transfer_coverage": True,
                    "label_review_status": "provisional_unreviewed",
                }
            )
    original_names = pd.read_csv(
        ROOT / "upstream/IntegratedSemanticsControl/data/leuven_size.csv"
    )["name"].tolist()
    for condition, n in [
        ("released_isc350", 10),
        ("og_historical", 10),
        ("og_corrected", 4),
    ]:
        for seed in range(n):
            if condition == "released_isc350":
                path = (
                    ROOT
                    / "upstream/IntegratedSemanticsControl/models"
                    / f"csc_model_{seed}.torch"
                )
                model = ISCModel(350, 2896, 36, biases=True)
                model.load_state_dict(
                    torch.load(path, map_location="cpu", weights_only=True)
                )
                model.eval()
                configuration = {
                    "num_objects": 350,
                    "num_tasks": 36,
                    "num_output": 2896,
                    "biases": True,
                }
                converged = None
                protocol = "released-original-isc"
            else:
                directory = REFERENCE_ROOT / "isc_models" / condition / f"seed_{seed}"
                model, checkpoint, manifest = load_run(
                    directory, allowed_protocols={REFERENCE_CONDITIONS[condition]}
                )
                path = directory / "checkpoint.pt"
                configuration = checkpoint["signature"]["training"]
                converged = checkpoint["result"]["converged"]
                protocol = REFERENCE_CONDITIONS[condition]
            rows.append(
                {
                    "model_id": f"{condition}_seed_{seed}",
                    "kind": "original_350_reference",
                    "condition": condition,
                    "semantic_seed": seed,
                    "checkpoint": str(path),
                    "checkpoint_sha256": sha256(path),
                    "protocol": protocol,
                    "object_ids": original_names,
                    "representation_shape": [350, 64],
                    "stage1_converged": converged,
                    "training_configuration": configuration,
                    "full_transfer_coverage": False,
                    "mapping_policy": "Existing 266-object category-consistent crosswalk; no semantic aliases or zero-fill.",
                }
            )
    embedding, evidence = authoritative_embedding()
    return {
        "version": "isc-human-behavior-study-1",
        "semantic_models": rows,
        "object_ids": names,
        "authoritative_released_embedding": evidence,
        "active_conditions": list(ACTIVE_SOURCES),
        "deferred_conditions": ["v4_ensemble_locked_v2", "v4_ensemble_calibrated"],
        "stage1_retraining_authorized": False,
        "embedding_sha256": digest(embedding.tolist()),
    }


def load_semantics(record):
    if sha256(Path(record["checkpoint"])) != record["checkpoint_sha256"]:
        raise ValueError("Registered checkpoint hash changed")
    if record["kind"] == "new_semantic":
        mapping = SEMANTIC_ROOT / "provisional_mappings" / f"{record['condition']}.json"
        taxonomy = load_taxonomy(ROOT / load_config()["taxonomy"])
        if (
            sha256(mapping) != record["classification_sha256"]
            or taxonomy_hash(taxonomy) != record["taxonomy_sha256"]
        ):
            raise ValueError("Frozen Stage1 annotation/taxonomy provenance changed")
    if record["kind"] == "new_semantic" or record["condition"] in REFERENCE_CONDITIONS:
        return load_run(
            Path(record["checkpoint"]).parent, allowed_protocols={record["protocol"]}
        )[0]
    model = ISCModel(350, 2896, 36, biases=True)
    model.load_state_dict(
        torch.load(record["checkpoint"], map_location="cpu", weights_only=True)
    )
    return model.eval()
