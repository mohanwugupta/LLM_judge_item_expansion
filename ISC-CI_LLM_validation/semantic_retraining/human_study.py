"""Frozen-protocol behavioral validation of existing unreviewed ISC encoders."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate_validation import released_model
from run_human_behavior_validation import run_predictions, simple_metrics
from iscci_validation.behavior import load_tasks
from iscci_validation.behavior_fidelity import fidelity_gate, item_fidelity
from .gates import verify_history
from .human_registry import build_registry, authoritative_embedding, DATA, UPSTREAM
from .inventory import load_matrix, matrix_path, sha256
from .provenance import atomic_json, digest, validate_output_directory
from .run_crosses import ROOT, load_config, source_cohort
from .transfer_embeddings import train_context, load_context, frozen_embedding, SETTINGS
from .human_registry import load_semantics
from .human_registry import ACTIVE_SOURCES
from .extract_representations import extract


def planned_pairs():
    sources = ACTIVE_SOURCES
    return {
        "matched": [(s, s) for s in sources],
        "crossed": [
            ("random_human", "human"),
            ("human", "random_human"),
            ("v2", "human"),
            ("human", "v2"),
            ("v4_b_calibrated", "human"),
            ("human", "v4_b_calibrated"),
        ],
    }


def check_request(semantic_source, context_source, seed):
    if seed not in range(4):
        raise ValueError("Only paired semantic/downstream seeds 0-3 are approved")
    for group, pairs in planned_pairs().items():
        if (semantic_source, context_source) in pairs:
            return group
    raise ValueError(
        "Unplanned semantic/context cross; full factorial is not authorized"
    )


def select_jobs(
    group, condition=None, semantic_source=None, context_source=None, seed=None
):
    if group not in planned_pairs():
        raise ValueError("Unknown cohort")
    if condition and (semantic_source or context_source):
        raise ValueError("Use --condition or explicit sources, not both")
    if condition:
        semantic_source = context_source = condition
    if seed is not None and seed not in range(4):
        raise ValueError("Only seeds 0-3")
    pairs = [
        (a, b)
        for a, b in planned_pairs()[group]
        if (semantic_source is None or a == semantic_source)
        and (context_source is None or b == context_source)
    ]
    if not pairs:
        raise ValueError("No approved pairing matches request")
    return [
        (a, b, s) for a, b in pairs for s in ([seed] if seed is not None else range(4))
    ]


def semantic_input(output, source, seed):
    registry = json.loads((Path(output) / "model_registry.json").read_text())
    records = [
        r
        for r in registry["semantic_models"]
        if r["kind"] == "new_semantic"
        and r["condition"] == source
        and r["semantic_seed"] == seed
    ]
    if len(records) != 1:
        raise ValueError("Missing or ambiguous Stage 1 semantic identity")
    record = records[0]
    frozen_matrix(output, source)
    model = load_semantics(record)
    values = extract(model, record["object_ids"])
    return values, record


def frozen_matrix(output, source):
    registry = json.loads((Path(output) / "model_registry.json").read_text())
    hashes = {
        r["matrix_file_sha256"]
        for r in registry["semantic_models"]
        if r["kind"] == "new_semantic" and r["condition"] == source
    }
    path = matrix_path(ROOT, source)
    if len(hashes) != 1 or sha256(path) not in hashes:
        raise ValueError(f"Frozen context/source matrix changed: {source}")
    return load_matrix(path)


def downstream_directory(output, a, b, seed, diagnostic=False):
    group = check_request(a, b, seed)
    return (
        Path(output)
        / (
            "smoke/transfers"
            if diagnostic
            else ("matched_conditions" if group == "matched" else "crossed_controls")
        )
        / f"{a}__{b}"
        / f"seed_{seed}"
    )


def transfer_job(output, a, b, seed, resume=False, diagnostic=False):
    torch.set_num_threads(1)
    require_baseline(Path(output))
    check_request(a, b, seed)
    values, record = semantic_input(output, a, seed)
    matrix = frozen_matrix(output, b)
    destination = downstream_directory(output, a, b, seed, diagnostic)
    provenance = {
        "study": "isc-human-behavior-study-1",
        "semantic_seed": seed,
        "downstream_seed": seed,
        "stage1_checkpoint": record["checkpoint"],
        "stage1_checkpoint_sha256": record["checkpoint_sha256"],
        "stage1_matrix_sha256": record["matrix_file_sha256"],
        "taxonomy_sha256": record["taxonomy_sha256"],
        "taxonomy_version": record["taxonomy_version"],
        "classification_sha256": record["classification_sha256"],
        "context_matrix_file_sha256": sha256(matrix_path(ROOT, b)),
        "label_review_status": "provisional_unreviewed",
        "baseline_gate_sha256": sha256(
            Path(output) / "original_baseline/fidelity_gate.json"
        ),
    }
    return train_context(
        matrix,
        values,
        record["object_ids"],
        a,
        b,
        seed,
        destination,
        provenance,
        diagnostic,
        resume,
    )


def require_transfer_gate(output):
    output = Path(output)
    require_baseline(output)
    gate = json.loads((output / "smoke/transfer_gate.json").read_text())
    if not gate.get("passed"):
        raise ValueError("Short transfer/evaluation smoke has not passed")
    expected = {
        name: sha256(output / name)
        for name in [
            "model_registry.json",
            "direct/manifest.json",
            "task_rsa/manifest.json",
        ]
    }
    if gate.get("inputs") != expected:
        raise ValueError("Transfer smoke evidence is stale")
    for path, expected in gate["outputs"].items():
        if sha256(Path(path)) != expected:
            raise ValueError("Transfer smoke outputs changed")
    return gate


def smoke(output):
    require_baseline(output)
    for name in ["direct/manifest.json", "task_rsa/manifest.json"]:
        record = json.loads((output / name).read_text())
        if not record.get("complete") or record["registry_sha256"] != sha256(
            output / "model_registry.json"
        ):
            raise ValueError("Direct/RSA evidence missing or stale")
    tasks = load_tasks(DATA)
    config = settings()
    checks = []
    outputs = {}
    for a, b in [
        ("human", "human"),
        ("v3_1_B", "v3_1_B"),
        ("v4_ensemble_source_only", "v4_ensemble_source_only"),
        ("human", "random_human"),
    ]:
        result = transfer_job(output, a, b, 0, resume=True, diagnostic=True)
        if result["status"] != "diagnostic_complete":
            raise ValueError("Short transfer failed")
        values, record = semantic_input(output, a, 0)
        matrix = load_matrix(matrix_path(ROOT, b))
        directory = downstream_directory(output, a, b, 0, True)
        model, checkpoint, _ = load_context(
            directory,
            matrix,
            frozen_embedding(values, record["object_ids"], list(matrix.index)),
            expected_identity={"semantic_source": a, "context_source": b, "seed": 0},
        )
        if (
            model.input_to_independent.weight.requires_grad
            or model.input_to_independent.weight[-1].abs().max() != 0
        ):
            raise ValueError("Frozen/padding transfer failed")
        probes = item_fidelity(
            model,
            tasks,
            list(matrix.index),
            UPSTREAM,
            config["fidelity"]["item_absolute_tolerance"],
        )
        if not probes.passed.all():
            raise ValueError("Original scorer parity failed")
        probes["condition"] = f"{a}__{b}"
        checks.append(probes)
        items = run_predictions(
            model,
            f"{a}__{b}",
            0,
            tasks,
            list(matrix.index),
            config,
            output / "smoke/behavior",
            directory / "checkpoint.pt",
        )
        if not np.isfinite(items.prediction).all():
            raise ValueError("Smoke behavioral predictions incomplete")
        outputs[str(directory / "checkpoint.pt")] = sha256(directory / "checkpoint.pt")
    pd.concat(checks).to_csv(output / "smoke/original_graph_checks.csv", index=False)
    outputs[str(output / "smoke/original_graph_checks.csv")] = sha256(
        output / "smoke/original_graph_checks.csv"
    )
    gate = {
        "passed": True,
        "diagnostic_only": True,
        "inputs": {
            name: sha256(output / name)
            for name in [
                "model_registry.json",
                "direct/manifest.json",
                "task_rsa/manifest.json",
            ]
        },
        "outputs": outputs,
    }
    atomic_json(output / "smoke/transfer_gate.json", gate)
    return gate


def train_cohort(output, group, workers=4, resume=False, jobs=None):
    require_transfer_gate(output)
    approved = select_jobs(group)
    jobs = jobs or approved
    if any(job not in approved for job in jobs):
        raise ValueError("Unapproved cohort job")
    if group == "crossed":
        # Crosses start only after the full matched cohort is successfully restored.
        for a, b, s in select_jobs("matched"):
            values, record = semantic_input(output, a, s)
            matrix = load_matrix(matrix_path(ROOT, b))
            load_context(
                downstream_directory(output, a, b, s),
                matrix,
                frozen_embedding(values, record["object_ids"], list(matrix.index)),
                expected_identity={
                    "semantic_source": a,
                    "context_source": b,
                    "seed": s,
                },
            )
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = {
            pool.submit(transfer_job, output, a, b, s, resume): (a, b, s)
            for a, b, s in jobs
        }
        for future in as_completed(futures):
            result = future.result()
            print(
                "Downstream complete:",
                futures[future],
                "reused:",
                result.get("reused", False),
                flush=True,
            )
    atomic_json(
        output / f"{group}_last_invocation.json",
        {"complete": True, "jobs": jobs, "settings": SETTINGS},
    )


def require_baseline(output):
    gate = json.loads(
        (Path(output) / "original_baseline/fidelity_gate.json").read_text()
    )
    if gate.get("passed") is not True:
        raise ValueError(
            "Original reconstructed behavioral baseline has not passed; no LLM behavioral interpretation or cohort training"
        )
    expected = {
        "registry_sha256": sha256(Path(output) / "model_registry.json"),
        "protocol_sha256": digest(settings()),
    }
    if gate.get("study_signature") != expected:
        raise ValueError("Original baseline provenance changed")
    for name, expected in gate["output_sha256"].items():
        if sha256(Path(output) / "original_baseline" / name) != expected:
            raise ValueError("Original baseline evidence changed")
    return gate


def settings():
    return json.loads((ROOT / "configs/v4_human_behavior_validation.json").read_text())


def audit(output):
    validate_output_directory(output)
    before = verify_history(ROOT, load_config())
    registry = build_registry()
    if verify_history(ROOT, load_config()) != before:
        raise ValueError("Historical files changed during audit")
    signature = digest(registry)
    path = output / "model_registry.json"
    if path.exists() and digest(json.loads(path.read_text())) != signature:
        raise ValueError("Model registry changed; use a new output namespace")
    atomic_json(path, registry)
    atomic_json(output / "preservation.json", before)
    return registry


def baseline_train_job(seed, output, diagnostic=False):
    torch.set_num_threads(1)
    matrix = load_matrix(matrix_path(ROOT, "human"))
    values, evidence = authoritative_embedding()
    destination = (
        Path(output)
        / ("smoke/original" if diagnostic else "original_baseline/models")
        / f"seed_{seed}"
    )
    return train_context(
        matrix,
        values,
        list(matrix.index),
        "original_semantic",
        "human",
        seed,
        destination,
        {
            "semantic_seed": None,
            "downstream_seed": seed,
            "source_embedding": evidence,
            "study": "frozen-human-protocol-1.1.0",
        },
        diagnostic=diagnostic,
        resume=True,
    )


def baseline(output, workers=4, evaluate_only=False):
    if not (output / "model_registry.json").exists():
        raise ValueError("Run audit before baseline training")
    if (output / "original_baseline/fidelity_gate.json").exists():
        return require_baseline(output)
    config = settings()
    tasks = load_tasks(DATA)
    names = list(load_matrix(matrix_path(ROOT, "human")).index)
    directory = output / "original_baseline"
    directory.mkdir(parents=True, exist_ok=True)
    if not evaluate_only:
        short_run = baseline_train_job(0, output, True)
        if short_run["status"] != "diagnostic_complete":
            raise ValueError("Short original transfer smoke failed")
    if not evaluate_only:
        with ProcessPoolExecutor(
            max_workers=min(workers, 4), mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futures = [pool.submit(baseline_train_job, s, output) for s in range(4)]
            for future in as_completed(futures):
                future.result()
    values, _ = authoritative_embedding()
    embedding = frozen_embedding(values, names, names)
    all_items = []
    checks = []
    saved_checks = []
    historical = ROOT / "artifacts/human_behavior_validation_v4_20261002/per_model"
    matrix = load_matrix(matrix_path(ROOT, "human"))
    for condition in ["released", "human"]:
        for seed in range(4):
            if condition == "released":
                path = UPSTREAM / "models" / f"1and2shot_isc-seed{seed}.pt"
                model = released_model(path)
            else:
                model_path = directory / "models" / f"seed_{seed}"
                model, _, _ = load_context(model_path, matrix, embedding)
                path = model_path / "checkpoint.pt"
            print(f"Original fidelity: {condition} seed {seed}", flush=True)
            probe = item_fidelity(
                model,
                tasks,
                names,
                UPSTREAM,
                config["fidelity"]["item_absolute_tolerance"],
            )
            probe["condition"], probe["seed"] = condition, seed
            checks.append(probe)
            items = run_predictions(
                model, condition, seed, tasks, names, config, directory, path
            )
            all_items.append(items)
            if condition == "released":
                for task in tasks:
                    old_path = (
                        historical / f"released_seed_{seed}" / f"{task}_items.csv"
                    )
                    if not old_path.exists():
                        continue
                    old = pd.read_csv(old_path)
                    current = items[items.task == task]
                    merged = old[["item_id", "prediction"]].merge(
                        current[["item_id", "prediction"]],
                        on="item_id",
                        suffixes=("_old", "_new"),
                        validate="one_to_one",
                    )
                    error = float(
                        np.max(np.abs(merged.prediction_old - merged.prediction_new))
                    )
                    saved_checks.append(
                        {
                            "task": task,
                            "seed": seed,
                            "items": len(merged),
                            "max_absolute_error": error,
                            "required": task != "context",
                            "passed": len(merged) == len(old) == len(current)
                            and error <= 1e-5,
                        }
                    )
    predictions = pd.concat(all_items, ignore_index=True)
    metrics = simple_metrics(predictions)
    probes = pd.concat(checks)
    table, gate = fidelity_gate(UPSTREAM, metrics, probes, config["fidelity"])
    if saved_checks:
        gate["saved_deterministic_predictions_match"] = all(
            r["passed"] for r in saved_checks if r["required"]
        )
        gate["passed"] = (
            gate["passed"] and gate["saved_deterministic_predictions_match"]
        )
    predictions.to_csv(directory / "item_predictions.csv", index=False)
    metrics.to_csv(directory / "per_seed_statistics.csv", index=False)
    probes.to_csv(directory / "original_graph_checks.csv", index=False)
    table.to_csv(directory / "fidelity_statistic_checks.csv", index=False)
    pd.DataFrame(saved_checks).to_csv(
        directory / "saved_prediction_checks.csv", index=False
    )
    gate["study_signature"] = {
        "registry_sha256": sha256(output / "model_registry.json"),
        "protocol_sha256": digest(config),
    }
    gate["output_sha256"] = {
        name: sha256(directory / name)
        for name in [
            "per_seed_statistics.csv",
            "original_graph_checks.csv",
            "fidelity_statistic_checks.csv",
            "saved_prediction_checks.csv",
        ]
    }
    atomic_json(directory / "fidelity_gate.json", gate)
    return gate
