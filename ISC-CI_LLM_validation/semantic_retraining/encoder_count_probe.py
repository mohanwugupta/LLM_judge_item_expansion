"""Independent frozen-probe support-count bias, never a new behavioral scorer."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from .encoder_diagnostics import (
    STUDY,
    CONDITIONS,
    load_reference,
    verify_original_sources,
    save_manifest,
)
from .encoder_ablation import PRIMARY, CONTROLS, PROTOCOL
from .encoder_schedule_probe import CONDITION, SOURCE, PROTOCOL as SCHEDULE_PROTOCOL
from .extract_representations import load_run, extract
from .transfer_embeddings import load_context, frozen_embedding
from .human_study import frozen_matrix
from .provenance import atomic_json
from .inventory import sha256


def count_baseline(logits, contexts, padding):
    logits = np.asarray(logits)
    contexts = np.asarray(contexts)
    if (
        logits.shape != (len(contexts), padding)
        or contexts.ndim != 2
        or contexts.shape[1] != 2
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Frozen-probe shape mismatch")
    queries = np.arange(padding)
    outside = (queries[None, :] != contexts[:, 0, None]) & (
        queries[None, :] != contexts[:, 1, None]
    )
    single = (contexts != padding).sum(axis=1) == 1
    pair = (contexts != padding).sum(axis=1) == 2
    if not single.any() or not pair.any():
        raise ValueError("Both original support sizes required")
    a = logits[single][outside[single]].astype(float)
    b = logits[pair][outside[pair]].astype(float)
    return {
        "single_mean": float(a.mean()),
        "pair_mean": float(b.mean()),
        "single_minus_pair_bias": float(a.mean() - b.mean()),
        "single_query_cells": len(a),
        "pair_query_cells": len(b),
    }


@torch.no_grad()
def probe_logits(model, contexts, queries):
    rows = []
    for start in range(0, len(contexts), 32):
        support = torch.from_numpy(contexts[start : start + 32]).long()
        context = model.get_context_rep(support)
        query = torch.from_numpy(queries).long().unsqueeze(0).repeat(len(support), 1)
        rows.append(model.get_ft_output(query, context).squeeze(-1).numpy())
    return np.concatenate(rows)


def run(output):
    output = Path(output)
    verify_original_sources()
    probe_file = STUDY / "representations/evaluation_queries.npz"
    rule = {
        "basis": "Original frozen representation-probe supports and query objects, not human ratings or the80 nonmonotonicity outcomes.",
        "probe_sha256": sha256(probe_file),
        "query_exclusion": "Exclude queries contained in either support slot; padding is not an object.",
        "estimator": "Global mean singleton logit minus global mean pair logit, averaging all out-of-support query cells separately within support size.",
        "sensitivity": "Subtract that fixed within-model count baseline from each native one-minus-two argument margin. Diagnostic only; primary logits, choices, model weights and human data remain unchanged.",
        "warning": "Support-size-specific centering is not common scaling/offset invariance and is not a calibrated human choice probability or recovered original benchmark.",
    }
    path = output / "count_probe_rule.json"
    if path.exists() and json.loads(path.read_text()) != rule:
        raise ValueError("Support-count diagnostic rule changed")
    atomic_json(path, rule)
    directory = output / "count_probe"
    directory.mkdir(exist_ok=True)
    with np.load(probe_file) as saved:
        contexts = saved["contexts"]
        queries = saved["query_objects"]
    if not np.array_equal(queries, np.arange(len(queries))):
        raise ValueError("Original query ordering changed")
    matrix = frozen_matrix(STUDY, "human")
    rows = []
    all_items = []
    labels = [*CONDITIONS, *PRIMARY, *CONTROLS]
    if (output / "schedule_probe/evaluation/manifest.json").exists():
        labels.append(CONDITION)
    for condition in labels:
        for seed in range(4):
            if condition in CONDITIONS:
                model, names, checkpoint_path = load_reference(condition, seed)
                items = pd.read_csv(output / "trace" / f"{condition}_seed_{seed}.csv")
            else:
                is_schedule = condition == CONDITION
                source = (
                    SOURCE / f"seed_{seed}"
                    if is_schedule
                    else output / "semantic_models" / condition / f"seed_{seed}"
                )
                semantic, checkpoint, _ = load_run(
                    source,
                    allowed_protocols={SCHEDULE_PROTOCOL if is_schedule else PROTOCOL},
                )
                values = extract(semantic, checkpoint["object_ids"])
                destination = (
                    output / "schedule_probe/models" / f"seed_{seed}"
                    if is_schedule
                    else output / "downstream_models" / condition / f"seed_{seed}"
                )
                model, _, _ = load_context(
                    destination,
                    matrix,
                    frozen_embedding(
                        values, checkpoint["object_ids"], list(matrix.index)
                    ),
                    expected_identity={
                        "semantic_source": condition,
                        "context_source": "human",
                        "seed": seed,
                    },
                )
                checkpoint_path = destination / "checkpoint.pt"
                names = list(matrix.index)
                folder = (
                    output / "schedule_probe/evaluation/per_model"
                    if is_schedule
                    else output / "evaluation/full/per_model"
                )
                items = pd.read_csv(
                    folder / f"{condition}_seed_{seed}" / "nonmonotonicity_items.csv"
                )
            result = count_baseline(
                probe_logits(model, contexts, queries), contexts, len(names)
            )
            centered = items.prediction - result["single_minus_pair_bias"]
            frame = items.copy()
            frame["condition"], frame["seed"] = condition, seed
            frame["count_centered_diagnostic_margin"] = centered
            frame["count_centered_diagnostic_choice"] = centered > 0
            all_items.append(frame)
            rows.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "checkpoint_sha256": sha256(checkpoint_path),
                    **result,
                    "native_mean_nonmonotonicity_margin": float(
                        items.prediction.mean()
                    ),
                    "native_preference": float((items.prediction > 0).mean()),
                    "count_centered_diagnostic_preference": float(
                        (centered > 0).mean()
                    ),
                }
            )
    pd.DataFrame(rows).to_csv(directory / "per_seed.csv", index=False)
    pd.concat(all_items, ignore_index=True).to_csv(
        directory / "diagnostic_items.csv", index=False
    )
    save_manifest(
        directory, {"rule_sha256": sha256(path), "primary_behavior_changed": False}
    )
