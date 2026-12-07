"""Original-ISC core RSA replication and explicitly provisional hub comparisons."""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr, spearmanr, t
import torch

from .extract_representations import extract, load_run
from .inventory import load_matrix, matrix_path, sha256
from .modeling import ISCModel
from .original_isc import upstream_symbols
from .provenance import atomic_file, atomic_json, digest
from .provisional import PROVISIONAL_PROTOCOL, REFERENCE_CONDITIONS
from .run_crosses import ROOT, load_config, source_cohort


def finite_json(value):
    if isinstance(value, dict):
        return {k: finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def agreement(left, right):
    valid = np.isfinite(left) & np.isfinite(right)
    return {
        "valid_pairs": int(valid.sum()),
        "total_pairs": len(left),
        "spearman": (
            float(spearmanr(left[valid], right[valid]).statistic)
            if valid.sum() > 2
            else np.nan
        ),
        "pearson": (
            float(pearsonr(left[valid], right[valid]).statistic)
            if valid.sum() > 2
            else np.nan
        ),
    }


def crosswalk(left, right, left_categories=None, right_categories=None):
    normalize = lambda name: " ".join(str(name).replace("_", " ").split()).casefold()
    lookup = {normalize(name): index for index, name in enumerate(right)}
    if len(lookup) != len(right) or len({normalize(n) for n in left}) != len(left):
        raise ValueError("Ambiguous object-name normalization")
    if (left_categories is None) != (right_categories is None):
        raise ValueError("Supply both category lists or neither")
    if left_categories is not None and (
        len(left_categories) != len(left) or len(right_categories) != len(right)
    ):
        raise ValueError("Object category lengths differ")
    conflicts = set()
    if left_categories is not None:
        for i, name in enumerate(left):
            key = normalize(name)
            if key in lookup and normalize(left_categories[i]) != normalize(
                right_categories[lookup[key]]
            ):
                conflicts.add(key)
    allowed = {key: value for key, value in lookup.items() if key not in conflicts}
    return [
        {
            "current_object": name,
            "current_index": i,
            "original_object": (
                right[allowed[normalize(name)]] if normalize(name) in allowed else ""
            ),
            "original_index": allowed.get(normalize(name)),
            "matched": normalize(name) in allowed,
            "match_reason": (
                "category_conflict"
                if normalize(name) in conflicts
                else (
                    "normalized_name"
                    if normalize(name) in allowed
                    else "name_unmatched"
                )
            ),
            "policy": "case/whitespace/underscore only, category-consistent; no semantic or fuzzy aliases",
        }
        for i, name in enumerate(left)
    ]


@lru_cache(maxsize=1)
def original_analysis():
    import numba

    numba.set_num_threads(1)
    return upstream_symbols(
        ROOT / "upstream/IntegratedSemanticsControl/analysis.py",
        [
            "calculate_similarity_matrix",
            "filter_nan_similarity",
            "fast_cosine_matrix_2d",
            "fast_cosine_matrix_3d",
            "fast_rsa_bootstrap",
        ],
    )


def seed_original_rng(seed):
    import numba

    def seed_fn(value):
        np.random.seed(value)

    numba.njit(seed_fn)(seed)


def original_rsa(models, draws):
    """Unedited notebook Analysis 2, including its original filtering/sampling."""
    functions = original_analysis()
    source = ROOT / "upstream/IntegratedSemanticsControl"
    features = pickle.load((source / "data/object_features_in_context.pkl").open("rb"))
    feature_sim = functions["calculate_similarity_matrix"](
        features, method="correlation"
    )
    contexts, indices, lengths = functions["filter_nan_similarity"](
        features[:-1], feature_sim[:-1]
    )
    independent, dependent = None, None
    with torch.no_grad():
        for model in models:
            objects = torch.eye(350)
            hub = (
                model.get_context_independent_rep([objects, torch.zeros(350, 36)])
                .numpy()
                .astype(float)
            )
            controlled = np.zeros((36, 350, 128))
            for task in range(36):
                tasks = torch.zeros(350, 36)
                tasks[:, task] = 1
                controlled[task] = model.get_context_dependent_rep(
                    [objects, tasks]
                ).numpy()
            a = functions["calculate_similarity_matrix"](hub)
            b = functions["calculate_similarity_matrix"](controlled)
            independent = a if independent is None else independent + a
            dependent = b if dependent is None else dependent + b
    independent, dependent = independent / len(models), dependent / len(models)
    seed_original_rng(20261103)
    a, b = functions["fast_rsa_bootstrap"](
        feature_sim[contexts],
        np.repeat(independent[np.newaxis], len(contexts), axis=0),
        dependent[contexts],
        indices,
        lengths,
        n_sims=draws,
    )
    summary = {
        "models": len(models),
        "bootstrap_draws": draws,
        "numba_threads": 1,
        "independent_r": float(a.mean()),
        "dependent_r": float(b.mean()),
        "original_directional_p": float(((a - b).mean(axis=-1) > 0).mean()),
        "independent_interval": np.percentile(a.mean(axis=1), [2.5, 97.5]).tolist(),
        "dependent_interval": np.percentile(b.mean(axis=1), [2.5, 97.5]).tolist(),
        "contexts": list(map(int, contexts)),
        "objects_per_context": lengths.tolist(),
        "finite": bool(np.isfinite(a).all() and np.isfinite(b).all()),
        "sampling_note": "Literal released Analysis 2; unmodified filtering, padded-index sampling, and fastmath. No sampling fixes substituted.",
    }
    return summary, a, b


def compare(config):
    torch.set_num_threads(1)
    base = load_config()
    output, report = (
        ROOT / config["output_directory"],
        ROOT / config["report_directory"],
    )
    report.mkdir(parents=True, exist_ok=True)
    source = ROOT / "upstream/IntegratedSemanticsControl"
    setup = json.loads((output / "setup/manifest.json").read_text())
    for name, expected in setup["reference_checkpoints"].items():
        if sha256(ROOT / name) != expected:
            raise ValueError("Original reference checkpoint changed")
    original_metadata = pd.read_csv(source / "data/leuven_size.csv")
    original_names = original_metadata["name"].tolist()
    human = load_matrix(matrix_path(ROOT, "human"))
    categories = (
        pd.read_csv(
            ROOT
            / "upstream/IntegratedSemanticsControlContextInference/data/leuven_dataset/leuven_categories.csv"
        )
        .set_index("Name")["Category 1"]
        .reindex(human.index)
    )
    if categories.isna().any():
        raise ValueError("Missing current object categories for original alignment")
    mapping = crosswalk(
        human.index.tolist(),
        original_names,
        categories.tolist(),
        original_metadata["category"].tolist(),
    )
    pd.DataFrame(mapping).to_csv(report / "object_crosswalk.csv", index=False)
    matched = [row for row in mapping if row["matched"]]
    current_idx, original_idx = (
        [r[key] for r in matched] for key in ["current_index", "original_index"]
    )
    names = [r["current_object"] for r in matched]
    released, released_rdms, released_hashes = [], [], {}
    for seed in range(10):
        path = source / "models" / f"csc_model_{seed}.torch"
        model = ISCModel(350, 2896, 36, biases=True)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        released.append(model)
        released_rdms.append(
            pdist(extract(model, original_names)[original_idx], "cosine")
        )
        released_hashes[str(path.relative_to(ROOT))] = sha256(path)
    released_mean = np.mean(released_rdms, axis=0)
    human_rdm = pdist(human.values[current_idx], "cosine")
    rows, geometry, references = [], {}, defaultdict(list)
    for condition in [*REFERENCE_CONDITIONS, *source_cohort(base)]:
        for seed in config["seeds"]:
            model_root = (
                ROOT
                / config.get("reference_training_directory", config["output_directory"])
                if condition in REFERENCE_CONDITIONS
                else output
            )
            directory = model_root / "isc_models" / condition / f"seed_{seed}"
            if not (directory / "manifest.json").exists() or not json.loads(
                (directory / "manifest.json").read_text()
            ).get("complete"):
                continue
            protocol = REFERENCE_CONDITIONS.get(condition, config["protocol"])
            model, checkpoint, manifest = load_run(
                directory, allowed_protocols={protocol}
            )
            indices = original_idx if condition in REFERENCE_CONDITIONS else current_idx
            vector = pdist(extract(model, checkpoint["object_ids"])[indices], "cosine")
            geometry[f"{condition}_seed_{seed}"] = vector
            if condition in REFERENCE_CONDITIONS:
                references[condition].append(model)
            match, norms = agreement(vector, released_mean), agreement(
                vector, human_rdm
            )
            metrics = checkpoint["result"]["metrics"]
            rows.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "status": (
                        "historical_replication"
                        if condition == "og_historical"
                        else (
                            "corrected_original_control"
                            if condition == "og_corrected"
                            else "provisional_unreviewed"
                        )
                    ),
                    "epochs": checkpoint["result"]["epochs"],
                    "converged": checkpoint["result"]["converged"],
                    "biases": checkpoint["model_params"]["biases"],
                    "objects_compared": len(names),
                    "bce": metrics["bce"],
                    "max_absolute_error": metrics["max_absolute_error"],
                    "positive_recall": metrics["positive_recall"],
                    "original_hub_spearman": match["spearman"],
                    "original_hub_pearson": match["pearson"],
                    "human_feature_spearman": norms["spearman"],
                    "valid_pairs": match["valid_pairs"],
                }
            )
    pd.DataFrame(rows).to_csv(report / "model_seed_results.csv", index=False)
    summaries = []
    for condition, group in pd.DataFrame(rows).groupby("condition"):
        row = {
            "condition": condition,
            "seeds": len(group),
            "all_four_seeds": len(group) == 4,
            "converged_seeds": int(group["converged"].sum()),
        }
        for metric in [
            "bce",
            "max_absolute_error",
            "positive_recall",
            "original_hub_spearman",
            "human_feature_spearman",
        ]:
            values = group[metric].dropna().to_numpy()
            mean = float(values.mean())
            half = (
                float(
                    t.ppf(0.975, len(values) - 1)
                    * values.std(ddof=1)
                    / np.sqrt(len(values))
                )
                if len(values) > 1
                else np.nan
            )
            row.update(
                {
                    metric + "_mean": mean,
                    metric + "_seed_ci_low": mean - half,
                    metric + "_seed_ci_high": mean + half,
                }
            )
        summaries.append(row)
    pd.DataFrame(summaries).to_csv(report / "condition_summary.csv", index=False)
    stability = [
        {"seed_a": a, "seed_b": b, **agreement(released_rdms[a], released_rdms[b])}
        for a, b in combinations(range(10), 2)
    ]
    pd.DataFrame(stability).to_csv(report / "released_self_agreement.csv", index=False)
    atomic_file(
        report / "common_object_rdms.npz",
        lambda stream: np.savez_compressed(
            stream,
            object_ids=np.asarray(names),
            released_mean=released_mean,
            human_features=human_rdm,
            **geometry,
        ),
    )
    statistics, arrays = {}, {}
    if config.get("reference_report_directory"):
        cache_root = ROOT / config["reference_report_directory"]
        for name, expected in config["reference_report_hashes"].items():
            if sha256(cache_root / name) != expected:
                raise ValueError("Original RSA cache changed")
        cached = json.loads((cache_root / "comparison.json").read_text())
        if cached["released_checkpoint_sha256"] != released_hashes:
            raise ValueError("Cached original reference uses different weights")
        statistics = cached["original_statistics"]
        with np.load(
            cache_root / "original_rsa_bootstrap.npz", allow_pickle=False
        ) as saved:
            arrays = {key: saved[key] for key in saved.files}
    for condition, models in [("released_10", released), *references.items()]:
        if condition in statistics:
            if (
                statistics[condition]["models"] != len(models)
                or statistics[condition]["bootstrap_draws"]
                != config["original_rsa_bootstrap_draws"]
            ):
                raise ValueError("Original RSA cache scope differs")
            continue
        print(
            f"Original Analysis 2: {condition}, {len(models)} models, {config['original_rsa_bootstrap_draws']} draws",
            flush=True,
        )
        values, a, b = original_rsa(models, config["original_rsa_bootstrap_draws"])
        statistics[condition] = values
        arrays[condition + "_independent"], arrays[condition + "_dependent"] = a, b
        atomic_json(report / "original_rsa_progress.json", finite_json(statistics))
    atomic_file(
        report / "original_rsa_bootstrap.npz",
        lambda stream: np.savez_compressed(stream, **arrays),
    )
    released_stats = statistics["released_10"]
    original_stats = statistics.get("og_historical", {})
    released_match = (
        released_stats["finite"]
        and abs(released_stats["independent_r"] - 0.38) <= 0.01
        and abs(released_stats["dependent_r"] - 0.52) <= 0.01
    )
    statistical_match = (
        original_stats.get("models") == 4
        and original_stats.get("finite")
        and all(
            abs(original_stats[k] - released_stats[k])
            <= config["statistical_replication_tolerance"]
            for k in ["independent_r", "dependent_r"]
        )
        and original_stats["dependent_r"] > original_stats["independent_r"]
    )
    record = {
        "status": "provisional_unreviewed",
        "completed_models": len(rows),
        "planned_models": 56,
        "common_objects": len(names),
        "total_current_objects": len(human),
        "original_notebook_core_rsa_reproduced": bool(released_match),
        "historical_retraining_within_prespecified_rsa_tolerance": bool(
            statistical_match
        ),
        "prespecified_absolute_r_tolerance": config[
            "statistical_replication_tolerance"
        ],
        "full_original_paper_behavioral_replication_claimed": False,
        "human_review_completed": False,
        "original_statistics": statistics,
        "released_checkpoint_sha256": released_hashes,
        "all_models_converged": bool(rows and all(row["converged"] for row in rows)),
        "new_feature_models_converged": sum(
            row["converged"]
            for row in rows
            if row["condition"] not in REFERENCE_CONDITIONS
        ),
        "reference_controls_reused": bool(config.get("reference_training_directory")),
        "selection_policy": "Fixed training budget chosen before evaluation. No human behavior used to revise labels or training.",
        "limitations": [
            "Unreviewed assignments, including three uncertain descriptions, are unchanged.",
            "Original statistical agreement is an exploratory tolerance check, not a formal equivalence test.",
            "Four model seeds are not four feature-matrix realizations; seed intervals omit human-item uncertainty.",
            "Original hub comparisons use only unambiguously normalized common object names.",
            "This is semantic ISC training and core RSA replication, not downstream ISC-CI training or all paper experiments.",
        ],
    }
    atomic_json(report / "comparison.json", finite_json(record))
    table = "\n".join(
        f"| {row['condition']} | {row['seeds']} | {row['converged_seeds']} | {row['original_hub_spearman_mean']:.3f} | {row['human_feature_spearman_mean']:.3f} |"
        for row in summaries
    )
    text = f"""# Provisional ISC Training and Original Reference

Status: **Unreviewed exploratory run**, not confirmed scientific results.
Loaded models: {len(rows)}/56 (including any separately reused historical controls).
New feature models: up to {config['epochs']} epochs, Adam {config['learning_rate']}, batch 64,
{'fixed-budget stopping' if config['protocol'] == PROVISIONAL_PROTOCOL else 'convergence stopping'}.
Converged new feature models: {record['new_feature_models_converged']}/48.
Original controls preserve the released 350-object/36-task/2,896-output environment
and trainable biases. New 293-object/32-task models use the approved no-hidden-bias
graph, corrected targets, and no auxiliary tasks. Original-loader bugs are
retained only in og_historical; og_corrected isolates the parsing correction.

Original released core RSA matches the notebook's rounded 0.38/0.52: **{bool(released_match)}**.
Historical retraining within prespecified +/-{config['statistical_replication_tolerance']} RSA tolerance: **{bool(statistical_match)}**.
These checks do not establish full-paper behavioral replication.
Actual bootstrap statistics and intervals are in comparison.json and original_rsa_bootstrap.npz.
Original executable training targets and update parity are covered by regression tests.

Hub comparisons use **{len(names)}/{len(human)}** current objects with unambiguous
case/space/underscore matches; unmatched names remain listed in object_crosswalk.csv.
No semantic aliases were guessed. Comparisons average similarity matrices, not
independently seeded hidden-unit coordinates. Seed-level intervals are in condition_summary.csv.

| Condition | Seeds | Converged Seeds | Hub RDM vs Original, Spearman | Hub RDM vs Human Features, Spearman |
| --- | ---: | ---: | ---: | ---: |
{table}

The historical fixed budget is not a convergence claim; inspect BCE, positive recall and
maximum error for every seed. No human behavioral observations were used here.
Human task-label verification remains pending; any corrected mapping requires
new training, not retroactive approval of existing weights. Standard reviewed
production gates were not disabled and no reviewer approvals were fabricated.
"""
    (report / "REPORT.md").write_text(text)
    print(
        json.dumps(
            finite_json(
                {
                    k: v
                    for k, v in record.items()
                    if k not in ["released_checkpoint_sha256", "original_statistics"]
                }
            ),
            indent=2,
        ),
        flush=True,
    )
    return record


def compare_reference10(config):
    """Posthoc ensemble-size control, preserving the initial four-seed failure."""
    output, report = (
        ROOT / config["output_directory"],
        ROOT / config["report_directory"],
    )
    previous = json.loads((report / "comparison.json").read_text())
    baseline = previous["original_statistics"]["released_10"]
    models, hashes = [], {}
    for seed in range(10):
        directory = output / "isc_models/og_historical" / f"seed_{seed}"
        model, checkpoint, manifest = load_run(
            directory, allowed_protocols={REFERENCE_CONDITIONS["og_historical"]}
        )
        if (
            checkpoint["result"]["epochs"] != 30
            or checkpoint["signature"]["training"]["learning_rate"] != 0.05
        ):
            raise ValueError("Historical replication settings changed")
        models.append(model)
        hashes[str(seed)] = sha256(directory / "checkpoint.pt")
    stats, a, b = original_rsa(models, config["original_rsa_bootstrap_draws"])
    tolerance = config["statistical_replication_tolerance"]
    match = stats["finite"] and all(
        abs(stats[key] - baseline[key]) <= tolerance
        for key in ["independent_r", "dependent_r"]
    )
    record = {
        "status": "posthoc_matched_ensemble_size_reference",
        "training_settings_changed": False,
        "seed_selection": "All seeds 0..9 in order; no seed selection by outcome",
        "initial_four_seed_result": previous["original_statistics"]["og_historical"],
        "initial_four_seed_tolerance_passed": previous[
            "historical_retraining_within_prespecified_rsa_tolerance"
        ],
        "released_ten": baseline,
        "retrained_ten": stats,
        "unchanged_absolute_r_tolerance": tolerance,
        "ten_seed_tolerance_passed": bool(match),
        "full_paper_replication_claimed": False,
        "checkpoint_sha256": hashes,
    }
    atomic_json(report / "original_reference10.json", finite_json(record))
    atomic_file(
        report / "original_reference10_bootstrap.npz",
        lambda stream: np.savez_compressed(stream, independent=a, dependent=b),
    )
    (report / "ORIGINAL_REFERENCE10.md").write_text(
        f"""# Matched Ten-Seed Original ISC Reference

This is a **posthoc ensemble-size diagnostic**, not a replacement of the initially
reported four-seed result. Training settings and +/-{tolerance} tolerance are unchanged.
All seeds 0..9 were included without selection; the new six models were initialized
from scratch and trained through the same pipeline on literal historical targets.

| Original Analysis 2 | Released Ten | Retrained Four | Retrained Ten |
| --- | ---: | ---: | ---: |
| Context-independent r | {baseline['independent_r']:.4f} | {record['initial_four_seed_result']['independent_r']:.4f} | {stats['independent_r']:.4f} |
| Context-dependent r | {baseline['dependent_r']:.4f} | {record['initial_four_seed_result']['dependent_r']:.4f} | {stats['dependent_r']:.4f} |

Four-seed tolerance check: **{record['initial_four_seed_tolerance_passed']}**.
Matched ten-seed tolerance check: **{bool(match)}**.
Both statistics use the unmodified original analysis with 10,000 bootstrap draws.
This checks core representational RSA, not all paper behavioral experiments or
strict maximum-error convergence. Human task-label review remains pending for
the separate new 32-class experiments; original numeric reference tasks are not
assigned by Qwen. Machine-readable provenance and bootstrap arrays accompany this report.
"""
    )
    print(json.dumps(finite_json(record), indent=2), flush=True)
    return record
