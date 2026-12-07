"""Geometry-motivated secondary reference; reuse existing fixed30 encoders."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import pdist

from .encoder_diagnostics import (
    ROOT,
    STUDY,
    DATA,
    UPSTREAM,
    activation_statistics,
    require_diagnostics,
    save_manifest,
)
from .human_registry import SEMANTIC_ROOT
from .human_study import frozen_matrix, settings
from .extract_representations import load_run, extract
from .transfer_embeddings import train_context, load_context, frozen_embedding
from .inventory import sha256
from .provenance import atomic_json
from .human_evaluation import _statistics_table
from .human_semantics import similarity_items
from iscci_validation.behavior import load_tasks
from iscci_validation.behavior_fidelity import item_fidelity
from run_human_behavior_validation import run_predictions, simple_metrics

CONDITION = "A4_existing_fixed30"
SOURCE = (
    ROOT / "artifacts/semantic_retraining_20261103_provisional_fixed30/isc_models/human"
)
PROTOCOL = "isc-32-unreviewed-fixed-budget-v1"


def validate_schedule_equivalence(checkpoint, current):
    for key in [
        "matrix_sha256",
        "feature_tasks_sha256",
        "pairs_sha256",
        "taxonomy_sha256",
        "classification_sha256",
    ]:
        if checkpoint["signature"][key] != current["signature"][key]:
            raise ValueError(
                f"Existing schedule reference changes more than optimization: {key}"
            )
    if (
        checkpoint["model_params"] != current["model_params"]
        or checkpoint["object_ids"] != current["object_ids"]
    ):
        raise ValueError(
            "Existing schedule reference architecture/object ordering differs"
        )


def prepare(output):
    output = Path(output)
    require_diagnostics(output)
    records = []
    for seed in range(4):
        model, checkpoint, _ = load_run(
            SOURCE / f"seed_{seed}", allowed_protocols={PROTOCOL}
        )
        current = torch.load(
            SEMANTIC_ROOT / "isc_models/human" / f"seed_{seed}" / "checkpoint.pt",
            map_location="cpu",
            weights_only=False,
        )
        validate_schedule_equivalence(checkpoint, current)
        values = extract(model, checkpoint["object_ids"])
        records.append(
            {
                "seed": seed,
                "checkpoint": str(SOURCE / f"seed_{seed}" / "checkpoint.pt"),
                "sha256": sha256(SOURCE / f"seed_{seed}" / "checkpoint.pt"),
                "stage1_converged": checkpoint["result"]["converged"],
                "training": checkpoint["signature"]["training"],
                **activation_statistics(values),
                "cosine_mean": float(np.nanmean(1 - pdist(values, "cosine"))),
            }
        )
    record = {
        "condition": CONDITION,
        "status": "secondary_geometry_motivated_exploratory_reference",
        "rationale": "Existing fixed30 human encoders have original-like low activation/cosine distribution. Test the remaining optimization-solution explanation, not a hyperparameter search or highest behavioral correlation.",
        "stage1_retraining": False,
        "behavior_of_this_secondary_condition_available_when_selected": False,
        "source_equivalence": "Verified identical matrix, feature-task assignments, positive pairs, taxonomy/classification hashes, object inventory and architecture; only the pre-existing learning-rate/budget/stopping bundle differs.",
        "confound": "Learning rate .05 plus fixed30 epochs versus .01 plus convergence; does not separate those optimization factors. Fixed30 checkpoints did not meet the strict .1 feature-error criterion and are not promoted to production.",
        "records": records,
        "downstream_settings": settings()["training"],
        "selection": "All four existing seeds, no seed selection, no new semantic fit and no combinations.",
    }
    path = output / "schedule_probe_decision.json"
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError("Secondary schedule-reference decision changed")
    if not path.exists() and (output / "schedule_probe").exists():
        raise ValueError("Secondary decision must precede its training")
    atomic_json(path, record)
    return record


def job(output, seed, evaluate_only=False):
    torch.set_num_threads(1)
    output = Path(output)
    semantic, checkpoint, _ = load_run(
        SOURCE / f"seed_{seed}", allowed_protocols={PROTOCOL}
    )
    matrix = frozen_matrix(STUDY, "human")
    values = extract(semantic, checkpoint["object_ids"])
    directory = output / "schedule_probe/models" / f"seed_{seed}"
    if not evaluate_only:
        train_context(
            matrix,
            values,
            checkpoint["object_ids"],
            CONDITION,
            "human",
            seed,
            directory,
            {
                "secondary_decision_sha256": sha256(
                    output / "schedule_probe_decision.json"
                ),
                "stage1_checkpoint_sha256": sha256(
                    SOURCE / f"seed_{seed}" / "checkpoint.pt"
                ),
                "semantic_converged": False,
                "exploratory": True,
            },
            resume=True,
        )
    model, _, _ = load_context(
        directory,
        matrix,
        frozen_embedding(values, checkpoint["object_ids"], list(matrix.index)),
        expected_identity={
            "semantic_source": CONDITION,
            "context_source": "human",
            "seed": seed,
        },
    )
    tasks = load_tasks(DATA)
    checks = item_fidelity(model, tasks, list(matrix.index), UPSTREAM, 1e-5)
    if not checks.passed.all():
        raise ValueError("Secondary original scorer parity failed")
    destination = output / "schedule_probe/evaluation"
    run_predictions(
        model,
        CONDITION,
        seed,
        tasks,
        list(matrix.index),
        settings(),
        destination,
        directory / "checkpoint.pt",
    )
    direct = similarity_items(
        values,
        list(matrix.index),
        tasks["similarity"],
        CONDITION,
        seed,
        "semantic_hub",
        5,
    )
    direct.to_csv(destination / f"direct_seed_{seed}.csv", index=False)
    return json.loads((directory / "manifest.json").read_text())["complete"]


def run(output, workers=4, evaluate_only=False):
    output = Path(output)
    prepare(output)
    with ProcessPoolExecutor(
        max_workers=min(workers, 4), mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [pool.submit(job, output, s, evaluate_only) for s in range(4)]
        for future in as_completed(futures):
            if not future.result():
                raise ValueError("Incomplete secondary downstream reference")
    destination = output / "schedule_probe/evaluation"
    tasks = load_tasks(DATA)
    items = pd.concat(
        [
            pd.read_csv(
                destination / "per_model" / f"{CONDITION}_seed_{s}" / f"{t}_items.csv",
                low_memory=False,
            )
            for s in range(4)
            for t in tasks
        ],
        ignore_index=True,
    )
    items.to_csv(destination / "all_items.csv.gz", index=False)
    simple_metrics(items).to_csv(destination / "per_seed_statistics.csv", index=False)
    direct = pd.concat(
        [pd.read_csv(destination / f"direct_seed_{s}.csv") for s in range(4)]
    )
    original = pd.read_csv(
        output / "evaluation/full_item_predictions.csv.gz", low_memory=False
    )
    compare = pd.concat(
        [
            original[original.condition.isin(["A0_current", "released_reference"])],
            items,
        ],
        ignore_index=True,
    )
    analysis = settings()["analysis"]
    _statistics_table(
        compare,
        destination / "statistics",
        workers,
        2000,
        analysis["seed"],
        [(CONDITION, "A0_current"), (CONDITION, "released_reference")],
    )
    _statistics_table(
        direct, destination / "direct", workers, 2000, analysis["seed"], []
    )
    save_manifest(
        destination,
        {
            "secondary_decision_sha256": sha256(
                output / "schedule_probe_decision.json"
            ),
            "new_semantic_fits": 0,
            "new_downstream_fits": 4,
        },
    )
