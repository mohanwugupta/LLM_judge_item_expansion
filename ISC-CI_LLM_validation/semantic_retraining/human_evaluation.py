"""Original human tasks and uncertainty, adapted only for the frozen encoder registry."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
import torch

from evaluate_validation import released_model
from run_human_behavior_validation import (
    run_predictions,
    simple_metrics,
    input_geometry,
)
from iscci_validation.behavior import (
    load_tasks,
    summarize_behavior,
    paired_condition_contrasts,
    reliability_tables,
    observed_paper_choices,
    phenomenon_statistics,
    safe_correlation,
    cross_validated_mapping,
    item_table,
)
from iscci_validation.behavior_fidelity import item_fidelity
from iscci_validation.evaluation import (
    make_evaluation_contexts,
    evaluate_model,
    compare_evaluations,
)
from .human_registry import DATA, UPSTREAM
from .human_study import (
    settings,
    require_transfer_gate,
    require_baseline,
    select_jobs,
    semantic_input,
    downstream_directory,
    ROOT,
    frozen_matrix,
)
from .inventory import load_matrix, matrix_path, sha256
from .provenance import atomic_json, digest
from .transfer_embeddings import frozen_embedding, load_context


def prediction_identity(items, a, b, seed, stage1_hash, stage2_hash):
    result = items.copy()
    result["semantic_source"], result["context_source"] = a, b
    result["semantic_seed"], result["downstream_seed"] = seed, seed
    result["stage1_checkpoint_sha256"], result["stage2_checkpoint_sha256"] = (
        stage1_hash,
        stage2_hash,
    )
    return result


def check_prediction_copy(left, right):
    keys = ["condition", "seed", "task", "item_id"]
    a = left.sort_values(keys).reset_index(drop=True)
    b = right.sort_values(keys).reset_index(drop=True)
    if (
        a.duplicated(keys).any()
        or b.duplicated(keys).any()
        or not a[keys].equals(b[keys])
    ):
        raise ValueError("Original human item identities/coverage changed")
    checks = []
    for column in ["prediction", "human", "cv_prediction"]:
        tolerance = (
            settings()["fidelity"]["item_absolute_tolerance"]
            if column == "prediction"
            else 1e-12
        )
        x = a[column].to_numpy(float)
        y = b[column].to_numpy(float)
        if not np.allclose(x, y, rtol=0, atol=tolerance, equal_nan=True):
            raise ValueError(f"Saved human predictions changed: {column}")
        finite = np.isfinite(x) & np.isfinite(y)
        checks.append(
            {
                "column": column,
                "maximum_absolute_error": (
                    float(np.max(np.abs(x[finite] - y[finite])))
                    if finite.any()
                    else None
                ),
                "tolerance": tolerance,
            }
        )
    return checks


def verified_baseline_items(output):
    require_baseline(output)
    frames = []
    manifests = {}
    for condition in ["released", "human"]:
        for seed in range(4):
            directory = (
                output / "original_baseline/per_model" / f"{condition}_seed_{seed}"
            )
            path = directory / "manifest.json"
            manifest = json.loads(path.read_text())
            checkpoint = (
                UPSTREAM / "models" / f"1and2shot_isc-seed{seed}.pt"
                if condition == "released"
                else output
                / "original_baseline/models"
                / f"seed_{seed}"
                / "checkpoint.pt"
            )
            if (
                manifest["signature"]["checkpoint_sha256"] != sha256(checkpoint)
                or manifest["signature"]["protocol"] != settings()
            ):
                raise ValueError("Baseline item/checkpoint protocol changed")
            for name, expected in manifest["output_sha256"].items():
                if sha256(directory / name) != expected:
                    raise ValueError("Baseline original prediction file changed")
            manifests[str(path)] = sha256(path)
            frames.extend(
                pd.read_csv(directory / f"{task}_items.csv")
                for task in load_tasks(DATA)
            )
    items = pd.read_csv(output / "original_baseline/item_predictions.csv")
    checks = check_prediction_copy(items, pd.concat(frames, ignore_index=True))
    atomic_json(
        output / "original_baseline/prediction_integrity.json",
        {
            "passed": True,
            "combined_items_sha256": sha256(
                output / "original_baseline/item_predictions.csv"
            ),
            "per_model_manifests": manifests,
            "column_checks": checks,
            "policy": "Combined baseline items match original per-model predictions within unchanged protocol1e-5 item tolerance. Original per-task float32 CSV text versus concatenated float64 serialization differs up to2.34e-7; human/CV values remain checked at1e-12. All original item/trial hashes and checkpoint/protocol signatures verified; original gate not rewritten.",
        },
    )
    return items


def summary_job(predictions, repetitions, seed):
    return summarize_behavior(predictions, repetitions, seed)


def behavior_coverage(predictions, tasks):
    expected = pd.concat(
        [item_table(task, data)[0] for task, data in tasks.items()], ignore_index=True
    )
    expected_counts = expected.groupby(["task", "dataset"]).size().sort_index()
    rows = []
    if predictions.duplicated(["condition", "seed", "task", "item_id"]).any():
        raise ValueError("Duplicate human item prediction")
    for (condition, seed), group in predictions.groupby(["condition", "seed"]):
        actual = group.groupby(["task", "dataset"]).size().sort_index()
        if not actual.equals(expected_counts):
            raise ValueError("Missing original human items/datasets")
        reference = (
            expected[["task", "item_id", "human"]]
            .sort_values(["task", "item_id"])
            .reset_index(drop=True)
        )
        observed = (
            group[["task", "item_id", "human"]]
            .sort_values(["task", "item_id"])
            .reset_index(drop=True)
        )
        if not reference[["task", "item_id"]].equals(
            observed[["task", "item_id"]]
        ) or not np.allclose(
            reference.human, observed.human, atol=1e-12, rtol=0, equal_nan=True
        ):
            raise ValueError("Human observations or stimulus identities changed")
        if not np.isfinite(group.prediction).all():
            raise ValueError("Incomplete full-model predictions")
        for (task, dataset), subset in group.groupby(["task", "dataset"]):
            column = {
                "similarity": "Domain",
                "induction": "Dataset",
                "phenomena": "Phenomenon",
            }.get(task)
            observation_count = (
                int((tasks[task][column] == dataset).sum())
                if column
                else len(tasks[task])
            )
            rows.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "task": task,
                    "dataset": dataset,
                    "original_items": len(subset),
                    "predicted_items": int(subset.prediction.notna().sum()),
                    "paper_selected_items": int(subset.paper_selected.sum()),
                    "original_observations": observation_count,
                    "observed_human_judgments_available": task != "phenomena",
                }
            )
    return pd.DataFrame(rows)


def contrast_job(predictions, pair, repetitions, seed):
    return paired_condition_contrasts(predictions, [pair], repetitions, seed)


def common_defined_pair(predictions, pair, folds=5):
    frames = []
    if set(predictions.condition) != set(pair):
        raise ValueError("Expected exactly two paired conditions")
    for seed, group in predictions.groupby("seed"):
        a = group[group.condition == pair[0]].sort_values("item_id").copy()
        b = group[group.condition == pair[1]].sort_values("item_id").copy()
        if not a.item_id.reset_index(drop=True).equals(
            b.item_id.reset_index(drop=True)
        ):
            raise ValueError("Common-item contrast requires identical item identities")
        valid = np.isfinite(a.prediction.values) & np.isfinite(b.prediction.values)
        for frame in [a, b]:
            frame.loc[~valid, "prediction"] = np.nan
            frame.loc[~valid, "prediction_status"] = "outside_common_defined_pair"
            frames.append(cross_validated_mapping(frame.reset_index(drop=True), folds))
    return pd.concat(frames, ignore_index=True)


def common_contrast_job(predictions, pair, repetitions, seed, folds, directory=None):
    common = common_defined_pair(predictions, pair, folds)
    if directory is not None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        item_path = directory / f"{digest(list(pair))}.csv.gz"
        common.to_csv(item_path, index=False)
    frame = contrast_job(common, pair, repetitions, seed)
    if directory is not None:
        frame["item_predictions"] = str(item_path)
        frame["item_predictions_sha256"] = sha256(item_path)
    frame["comparison_coverage"] = (
        "Both predictions finite for the same item within each paired seed; CV refit using those items only"
    )
    return frame


def probes(config, names):
    e = config["evaluation"]
    return make_evaluation_contexts(
        len(names),
        e["pair_contexts"],
        e["rdm_contexts"],
        e["context_dependent_rdm_contexts"],
        e["seed"],
    )


def evaluation_job(output, a, b, seed):
    torch.set_num_threads(1)
    output = Path(output)
    config = settings()
    tasks = load_tasks(DATA)
    values, record = semantic_input(output, a, seed)
    matrix = frozen_matrix(output, b)
    directory = downstream_directory(output, a, b, seed)
    model, _, manifest = load_context(
        directory,
        matrix,
        frozen_embedding(values, record["object_ids"], list(matrix.index)),
        expected_identity={"semantic_source": a, "context_source": b, "seed": seed},
    )
    if manifest["complete"] is not True or manifest["settings"]["epochs"] != 400:
        raise ValueError("Incomplete full-protocol model")
    checkpoint = directory / "checkpoint.pt"
    label = f"{a}__{b}"
    destination = output / "behavioral_predictions"
    destination.mkdir(exist_ok=True)
    checks = item_fidelity(
        model,
        tasks,
        list(matrix.index),
        UPSTREAM,
        config["fidelity"]["item_absolute_tolerance"],
    )
    if not checks.passed.all():
        raise ValueError("Original human scorer diverged")
    items = run_predictions(
        model, label, seed, tasks, list(matrix.index), config, destination, checkpoint
    )
    items = prediction_identity(
        items, a, b, seed, record["checkpoint_sha256"], sha256(checkpoint)
    )
    per_model = destination / "per_model" / f"{label}_seed_{seed}"
    items.to_csv(per_model / "identity_items.csv.gz", index=False)
    checks.to_csv(per_model / "original_graph_checks.csv", index=False)
    probe_path = per_model / "representation_probes.npz"
    probe_manifest = per_model / "representation_manifest.json"
    signature = {"checkpoint": sha256(checkpoint), "config": digest(config)}
    previous = json.loads(probe_manifest.read_text()) if probe_manifest.exists() else {}
    if (
        previous.get("signature") != signature
        or not probe_path.exists()
        or previous.get("sha256") != sha256(probe_path)
    ):
        np.savez_compressed(
            probe_path, **evaluate_model(model, probes(config, list(matrix.index)))
        )
        atomic_json(
            probe_manifest, {"signature": signature, "sha256": sha256(probe_path)}
        )
    return {
        "condition": label,
        "semantic_source": a,
        "context_source": b,
        "semantic_seed": seed,
        "downstream_seed": seed,
        "stage1_checkpoint_sha256": record["checkpoint_sha256"],
        "stage2_checkpoint_sha256": sha256(checkpoint),
        "items": str(per_model / "identity_items.csv.gz"),
        "items_sha256": sha256(per_model / "identity_items.csv.gz"),
        "probes": str(probe_path),
        "probes_sha256": sha256(probe_path),
    }


def evaluate(output, workers=4, jobs=None):
    require_transfer_gate(output)
    approved = select_jobs("matched") + select_jobs("crossed")
    jobs = jobs or approved
    if any(j not in approved for j in jobs):
        raise ValueError("Unplanned evaluation model")
    destination = output / "behavioral_predictions"
    destination.mkdir(exist_ok=True)
    records = []
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = {
            pool.submit(evaluation_job, output, a, b, s): (a, b, s) for a, b, s in jobs
        }
        for future in as_completed(futures):
            records.append(future.result())
            print("Behavior complete:", futures[future], flush=True)
    records.sort(key=lambda r: (r["condition"], r["downstream_seed"]))
    # Keep per-model records usable for explicitly selected subsets without claiming a full study.
    for record in records:
        atomic_json(
            destination
            / "model_records"
            / f"{record['condition']}_seed_{record['downstream_seed']}.json",
            record,
        )
    if len(jobs) != 72:
        return {"complete": False, "evaluated_models": len(jobs), "expected_models": 72}
    predictions = [pd.read_csv(r["items"], low_memory=False) for r in records]
    baseline = verified_baseline_items(output)
    for old, label in [
        ("released", "released_reference"),
        ("human", "original_reconstructed"),
    ]:
        subset = baseline[baseline.condition == old].copy()
        subset["condition"] = label
        subset["semantic_source"] = "original_saved293"
        subset["context_source"] = "human"
        subset["semantic_seed"] = np.nan
        subset["downstream_seed"] = subset.seed
        subset["model_id"] = subset.seed.map(lambda s: f"{label}_seed_{s}")
        subset["semantic_embedding_sha256"] = json.loads(
            (output / "model_registry.json").read_text()
        )["embedding_sha256"]
        subset["stage2_checkpoint_sha256"] = subset.seed.map(
            lambda s: (
                sha256(UPSTREAM / "models" / f"1and2shot_isc-seed{s}.pt")
                if old == "released"
                else sha256(
                    output / "original_baseline/models" / f"seed_{s}" / "checkpoint.pt"
                )
            )
        )
        predictions.append(subset)
    combined = pd.concat(predictions, ignore_index=True)
    tasks = load_tasks(DATA)
    behavior_coverage(combined, tasks).to_csv(destination / "coverage.csv", index=False)
    combined.to_csv(destination / "all_item_predictions.csv.gz", index=False)
    simple_metrics(combined).to_csv(
        destination / "per_seed_statistics.csv", index=False
    )
    reliability, participant_reliability = reliability_tables(
        tasks,
        settings()["analysis"]["reliability_repetitions"],
        settings()["analysis"]["seed"],
    )
    reliability.to_csv(destination / "human_reliability.csv", index=False)
    participant_reliability.to_csv(
        destination / "participant_reliability.csv", index=False
    )
    participants, choices = observed_paper_choices(tasks)
    participants.to_csv(destination / "human_participant_choices.csv", index=False)
    choices.to_csv(destination / "human_paper_choices.csv", index=False)
    phenomena = []
    for (condition, seed), group in combined[combined.task == "phenomena"].groupby(
        ["condition", "seed"]
    ):
        frame = phenomenon_statistics(group)
        frame["condition"], frame["seed"] = condition, seed
        phenomena.append(frame)
    pd.concat(phenomena).to_csv(destination / "synthetic_phenomena.csv", index=False)
    atomic_json(
        destination / "manifest.json",
        {
            "complete": True,
            "models": sorted(
                records, key=lambda r: (r["condition"], r["downstream_seed"])
            ),
            "baseline_models": 8,
            "new_models": 72,
            "protocol": settings(),
            "registry_sha256": sha256(output / "model_registry.json"),
            "items_sha256": sha256(destination / "all_item_predictions.csv.gz"),
            "scoring_policy": "Unmodified original human tasks, original scorer parity for each checkpoint; no behavioral tuning. Synthetic phenomena are not observed human data.",
        },
    )
    return {"complete": True, "new_models": 72, "baseline_models": 8}


def primary_contrasts():
    pairs = [
        ("human__human", "random_human__random_human"),
        ("human__human", "original_reconstructed"),
    ]
    from .human_study import planned_pairs

    for a, b in planned_pairs()["matched"]:
        if a not in ("human", "random_human"):
            pairs.append((f"{a}__{b}", "human__human"))
    for other in ["v3_1_B", "v2", "v4_ensemble_source_only", "v4_b_locked_v2"]:
        pairs.append(("v4_b_calibrated__v4_b_calibrated", f"{other}__{other}"))
    for a, b in planned_pairs()["crossed"]:
        pairs.extend([(f"{a}__{b}", f"{a}__{a}"), (f"{a}__{b}", f"{b}__{b}")])
    return list(dict.fromkeys(pairs))


def _statistics_table(predictions, directory, workers, repetitions, seed, pairs):
    directory.mkdir(parents=True, exist_ok=True)
    summaries = []
    per_seed = []
    contrasts = []
    # Each condition/pair uses the frozen analysis seed. This makes reruns independent
    # of scheduling while retaining the unchanged crossed item/seed resampling code.
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = {}
        for label, group in predictions.groupby("condition", sort=True):
            path = directory / "cached_summaries" / f"{label.replace('::','_')}.csv"
            signature = digest(group.to_csv(index=False)) + f"_{repetitions}_{seed}"
            marker = path.with_suffix(".json")
            if marker.exists():
                old = json.loads(marker.read_text())
                if (
                    old.get("signature") == signature
                    and path.exists()
                    and old.get("sha256") == sha256(path)
                ):
                    summaries.append(pd.read_csv(path))
                    continue
            futures[pool.submit(summary_job, group, repetitions, seed)] = (
                path,
                marker,
                signature,
            )
        for future in as_completed(futures):
            p, s = future.result()
            path, marker, signature = futures[future]
            path.parent.mkdir(parents=True, exist_ok=True)
            s.to_csv(path, index=False)
            atomic_json(marker, {"signature": signature, "sha256": sha256(path)})
            per_seed.append(p)
            summaries.append(s)
            print("Uncertainty complete:", path.stem, flush=True)
        # Reconstruct per-seed values from the original scorer even when summary caches were reused.
        simple_metrics(predictions).to_csv(
            directory / "per_seed_statistics.csv", index=False
        )
        pending_contrasts = {}
        for pair in pairs:
            selected = predictions[predictions.condition.isin(pair)]
            if selected.condition.nunique() != 2:
                continue
            path = directory / "cached_contrasts" / f"{digest(list(pair))}.csv"
            signature = digest(selected.to_csv(index=False)) + f"_{repetitions}_{seed}"
            marker = path.with_suffix(".json")
            previous = json.loads(marker.read_text()) if marker.exists() else {}
            if (
                previous.get("signature") == signature
                and path.exists()
                and previous.get("sha256") == sha256(path)
            ):
                contrasts.append(pd.read_csv(path))
                continue
            pending_contrasts[
                pool.submit(contrast_job, selected, pair, repetitions, seed)
            ] = (path, marker, signature, pair)
        for future in as_completed(pending_contrasts):
            result = future.result()
            path, marker, signature, pair = pending_contrasts[future]
            path.parent.mkdir(parents=True, exist_ok=True)
            result.to_csv(path, index=False)
            atomic_json(marker, {"signature": signature, "sha256": sha256(path)})
            contrasts.append(result)
            print("Paired contrast complete:", pair, flush=True)
    pd.concat(summaries).to_csv(directory / "summary.csv", index=False)
    if contrasts:
        pd.concat(contrasts).to_csv(directory / "paired_contrasts.csv", index=False)


def statistics(output, workers=4, include_behavior=True):
    require_baseline(output)
    analysis = settings()["analysis"]
    direct = pd.read_csv(output / "direct/item_predictions.csv.gz", low_memory=False)
    sources = json.loads((output / "model_registry.json").read_text())[
        "active_conditions"
    ]
    pairs = []
    for view in ["full", "common266"]:
        human = f"human::semantic_hub::{view}"
        pairs.extend(
            (f"{s}::semantic_hub::{view}", human) for s in sources if s != "human"
        )
    _statistics_table(
        direct,
        output / "statistics/direct",
        workers,
        analysis["bootstrap_repetitions"],
        analysis["seed"],
        pairs,
    )
    # Fixed raw matrices and the shared released293 table have one realization.
    # Broadcast only for paired contrasts, never for their own uncertainty summaries.
    paired = []
    comparison_pairs = []
    for view in ["full", "common266"]:
        for source in sources:
            label = f"{source}::raw_features::{view}"
            fixed = direct[direct.condition == label]
            paired.extend(fixed.assign(seed=s) for s in range(4))
            comparison_pairs.append((f"{source}::semantic_hub::{view}", label))
        ref = direct[direct.condition == f"original_saved293::semantic_hub::{view}"]
        paired.extend(ref.assign(seed=s) for s in range(4))
        comparison_pairs.append(
            (f"human::semantic_hub::{view}", f"original_saved293::semantic_hub::{view}")
        )
    fixed_comparisons = pd.concat(
        [direct[direct.level == "semantic_hub"], *paired], ignore_index=True
    )
    # Remove the original shared seed0 reference; its four broadcasts are the same fixed predictor.
    fixed_comparisons = fixed_comparisons.drop_duplicates(
        ["condition", "seed", "item_id"], keep="last"
    )
    extra = []
    fixed_path = output / "statistics/direct/fixed_reference_paired_contrasts.csv"
    fixed_marker = fixed_path.with_suffix(".json")
    signature = {
        "items_sha256": sha256(output / "direct/item_predictions.csv.gz"),
        "analysis": analysis,
    }
    previous = json.loads(fixed_marker.read_text()) if fixed_marker.exists() else {}
    if (
        previous.get("signature") != signature
        or not fixed_path.exists()
        or previous.get("sha256") != sha256(fixed_path)
    ):
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futures = [
                pool.submit(
                    contrast_job,
                    fixed_comparisons[fixed_comparisons.condition.isin(pair)],
                    pair,
                    analysis["bootstrap_repetitions"],
                    analysis["seed"],
                )
                for pair in comparison_pairs
            ]
            for future in as_completed(futures):
                frame = future.result()
                frame["fixed_reference_broadcast_for_pairing_only"] = True
                extra.append(frame)
        pd.concat(extra).to_csv(fixed_path, index=False)
        atomic_json(
            fixed_marker, {"signature": signature, "sha256": sha256(fixed_path)}
        )
    if include_behavior:
        behavior = pd.read_csv(
            output / "behavioral_predictions/all_item_predictions.csv.gz",
            low_memory=False,
        )
        _statistics_table(
            behavior,
            output / "statistics/behavior",
            workers,
            analysis["bootstrap_repetitions"],
            analysis["seed"],
            primary_contrasts(),
        )
    common_path = (
        output / "statistics/direct/fixed_reference_common_defined_contrasts.csv"
    )
    common_marker = common_path.with_suffix(".json")
    previous = json.loads(common_marker.read_text()) if common_marker.exists() else {}
    if (
        previous.get("signature") != signature
        or not common_path.exists()
        or previous.get("sha256") != sha256(common_path)
    ):
        common_frames = []
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futures = [
                pool.submit(
                    common_contrast_job,
                    fixed_comparisons[fixed_comparisons.condition.isin(pair)],
                    pair,
                    analysis["bootstrap_repetitions"],
                    analysis["seed"],
                    analysis["cross_validation_folds"],
                    output / "statistics/direct/common_defined_items",
                )
                for pair in comparison_pairs
            ]
            for future in as_completed(futures):
                common_frames.append(future.result())
        pd.concat(common_frames).to_csv(common_path, index=False)
        atomic_json(
            common_marker, {"signature": signature, "sha256": sha256(common_path)}
        )
    atomic_json(
        output / "statistics/manifest.json",
        {
            "complete": include_behavior,
            "bootstrap_repetitions": analysis["bootstrap_repetitions"],
            "analysis_seed": analysis["seed"],
            "rng_policy": "Same frozen seed per condition/contrast, independent of parallel schedule; original bootstrap code unchanged.",
            "fixed_reference_policy": "Raw and shared original embedding summaries have one realization. Copies across paired seeds are only for conditional contrasts, not independent semantic replicates.",
            "CV_policy": "Original grouped five-fold mapping; predictions fixed inside bootstrap as specified by frozen protocol.",
            "outputs": {
                str(p.relative_to(output / "statistics")): sha256(p)
                for sub in [
                    output / "statistics/direct",
                    output / "statistics/behavior",
                ]
                for p in sub.glob("*.csv")
            },
        },
    )


def representation_agreement(output):
    require_transfer_gate(output)
    registry = json.loads((output / "model_registry.json").read_text())
    records = json.loads((output / "behavioral_predictions/manifest.json").read_text())[
        "models"
    ]
    destination = output / "representations"
    destination.mkdir(exist_ok=True)
    human = load_matrix(matrix_path(ROOT, "human"))
    names = list(human.index)
    config = settings()
    evaluation = probes(config, names)
    np.savez(destination / "evaluation_queries.npz", **evaluation)
    references = {}
    for s in range(4):
        r = next(
            r
            for r in records
            if r["condition"] == "human__human" and r["downstream_seed"] == s
        )
        with np.load(r["probes"]) as saved:
            references[s] = {k: saved[k] for k in saved.files}
    from .human_registry import authoritative_embedding

    original, _ = authoritative_embedding()
    original_rdm = pdist(original, "cosine")
    human_hubs = {
        s: pdist(semantic_input(output, "human", s)[0], "cosine") for s in range(4)
    }
    rows = []
    semantic_rows = []
    for source in registry["active_conditions"]:
        matrix = load_matrix(matrix_path(ROOT, source))
        geometry = input_geometry(matrix, human)
        for s in range(4):
            values, _ = semantic_input(output, source, s)
            rdm = pdist(values, "cosine")
            refs = [
                safe_correlation(rdm, human_hubs[t], "spearman")
                for t in range(4)
                if source != "human" or t != s
            ]
            semantic_rows.append(
                {
                    "condition": source,
                    "seed": s,
                    **geometry,
                    "semantic_rdm_vs_leuven": safe_correlation(
                        rdm, pdist(human.values, "cosine"), "spearman"
                    ),
                    "semantic_activation_agreement": float(np.mean(refs)),
                    "semantic_rdm_vs_original_saved293": safe_correlation(
                        rdm, original_rdm, "spearman"
                    ),
                    "features": matrix.shape[1],
                }
            )
    for record in records:
        with np.load(record["probes"]) as saved:
            current = {k: saved[k] for k in saved.files}
        comparisons = [
            compare_evaluations(current, reference)
            for s, reference in references.items()
            if record["condition"] != "human__human" or s != record["downstream_seed"]
        ]
        rows.append(
            {
                "condition": record["condition"],
                "seed": record["downstream_seed"],
                "semantic_source": record["semantic_source"],
                "context_source": record["context_source"],
                **{
                    k: float(np.mean([c[k] for c in comparisons]))
                    for k in comparisons[0]
                },
            }
        )
    for label in ["released_reference", "original_reconstructed"]:
        for seed in range(4):
            if label == "released_reference":
                model = released_model(
                    UPSTREAM / "models" / f"1and2shot_isc-seed{seed}.pt"
                )
            else:
                model, _, _ = load_context(
                    output / "original_baseline/models" / f"seed_{seed}",
                    human,
                    frozen_embedding(original, names, names),
                )
            current = evaluate_model(model, evaluation)
            comparisons = [
                compare_evaluations(current, reference)
                for reference in references.values()
            ]
            rows.append(
                {
                    "condition": label,
                    "seed": seed,
                    "semantic_source": "original_saved293",
                    "context_source": "human",
                    **{
                        k: float(np.mean([c[k] for c in comparisons]))
                        for k in comparisons[0]
                    },
                }
            )
    semantic_rows.append(
        {
            "condition": "original_saved293",
            "seed": np.nan,
            "input_object_rdm_spearman": np.nan,
            "input_object_rdm_defined_pairs_spearman": np.nan,
            "semantic_rdm_vs_leuven": safe_correlation(
                original_rdm, pdist(human.values, "cosine"), "spearman"
            ),
            "semantic_activation_agreement": float(
                np.mean(
                    [
                        safe_correlation(original_rdm, r, "spearman")
                        for r in human_hubs.values()
                    ]
                )
            ),
            "semantic_rdm_vs_original_saved293": 1.0,
            "features": np.nan,
            "input_provenance_note": "Authoritative saved table verified; original Stage1 seed/matrix identity not inferred from downstream human context matrix.",
        }
    )
    pd.DataFrame(rows).to_csv(destination / "iscci_per_seed.csv", index=False)
    pd.DataFrame(semantic_rows).to_csv(
        destination / "semantic_per_seed.csv", index=False
    )
    atomic_json(
        destination / "manifest.json",
        {
            "complete": True,
            "reference": "All four newly human-trained matched models; human baseline comparisons leave same seed out. Unmodified frozen original evaluation queries/code.",
            "items": "Object geometry excludes undefined cosine pairs in sensitivity estimate; original undefined->zero primary statistic also retained.",
            "query_sha256": sha256(destination / "evaluation_queries.npz"),
            "outputs": {
                name: sha256(destination / name)
                for name in ["iscci_per_seed.csv", "semantic_per_seed.csv"]
            },
        },
    )
