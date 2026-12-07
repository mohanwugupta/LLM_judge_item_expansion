"""Read-only verification and geometry summary of the completed primary ISC cohort."""

import argparse
from contextlib import chdir
import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

import isc_training as pipeline


def independent_patterns(features, feature_tasks, auxiliary):
    n = len(features)
    values = np.column_stack([features, auxiliary, np.eye(n, dtype=np.int8)])
    tasks = np.r_[feature_tasks, [32, 32, 33, 33, 33], np.repeat(34, n)]
    pairs = []
    for obj in range(n):
        for task in range(35):
            if np.any(values[obj, tasks == task]):
                pairs.append((obj, task))
    return values, tasks, np.asarray(pairs, dtype=np.int64)


def logits(state, item, task):
    def linear(x, name):
        return F.linear(x, state[name + ".weight"], state.get(name + ".bias"))

    hub = torch.sigmoid(linear(item, "item_input_to_hub_weights"))
    context = torch.sigmoid(linear(task, "context_input_to_task_context_rep_weights"))
    dependent = torch.sigmoid(
        linear(hub, "hub_to_context_dependent_rep_weights")
        + linear(context, "task_context_rep_to_context_dependent_rep_weights")
    )
    return linear(hub, "hub_to_output_weights") + linear(
        dependent, "context_dependent_rep_to_output_weights"
    )


def hub(state):
    n = state["item_input_to_hub_weights.weight"].shape[1]
    return torch.sigmoid(
        F.linear(
            torch.eye(n),
            state["item_input_to_hub_weights.weight"],
            state.get("item_input_to_hub_weights.bias"),
        )
    ).numpy()


def rank_agreement(left, right):
    mask = np.isfinite(left) & np.isfinite(right)
    return dict(
        rho=(
            float(spearmanr(left[mask], right[mask]).statistic)
            if mask.sum() > 2
            else np.nan
        ),
        valid_pairs=int(mask.sum()),
        undefined_pairs=int((~mask).sum()),
    )


def measure(state, x, y, features):
    loss = 0.0
    maximum = 0.0
    counts = np.zeros((2, 3), dtype=np.int64)
    for start in range(0, len(y), 64):
        target = y[start : start + 64]
        pred = logits(state, x[0][start : start + 64], x[1][start : start + 64])
        loss += float(F.binary_cross_entropy_with_logits(pred, target, reduction="sum"))
        maximum = max(maximum, float((pred.sigmoid() - target).abs().max()))
        for j, end in enumerate([y.shape[1], features]):
            truth = target[:, :end] > 0.5
            choice = pred[:, :end] > 0
            counts[j] += [
                int((truth & choice).sum()),
                int(truth.sum()),
                int(choice.sum()),
            ]
    result = dict(bce=loss / y.numel(), max_absolute_error=maximum)
    for label, (tp, positives, choices) in zip(["overall", "semantic"], counts):
        result[label + "_recall"] = tp / positives if positives else np.nan
        result[label + "_precision"] = tp / choices if choices else np.nan
        result[label + "_f1"] = (
            2 * tp / (positives + choices) if positives + choices else np.nan
        )
    return result


def run(destination):
    torch.set_num_threads(1)
    if (destination / "verification.json").exists():
        raise ValueError("Completed summary is immutable; use a new --output-dir")
    cfg = pipeline.load_config()
    root = pipeline.ROOT
    output = root / cfg["output_directory"]
    gate = pipeline.require_reference(output)
    pipeline.prepared(output)
    source = pipeline.original_modules()
    metadata = pd.read_csv(pipeline.SOURCE / "data/leuven_size.csv")
    cross = pd.read_csv(root / cfg["crosswalk"])
    known = cross[cross.matched].sort_values("current_index")
    current = known.current_index.astype(int).to_numpy()
    original = known.original_index.astype(int).to_numpy()
    assert known.original_object.tolist() == metadata.iloc[original]["name"].tolist()
    n = 293
    source_aux = np.zeros((350, 5), dtype=np.int8)
    source_aux[
        np.arange(350), metadata.size_for_animal_instrument_dataset.astype(int)
    ] = 1
    category = metadata.category.map(
        lambda c: (
            0
            if c in {"bird", "fish", "mammal", "reptile"}
            else 1 if c == "instrument" else 2
        )
    ).to_numpy()
    source_aux[np.arange(350), 2 + category] = 1
    assert np.array_equal(
        source_aux, pipeline.original_dataset(pipeline.SOURCE).values[:, 2541:2546]
    )
    auxiliary = np.zeros((n, 5), dtype=np.int8)
    auxiliary[current] = source_aux[original]
    with tarfile.open(root / cfg["label_archive"]) as archive:
        labels = json.load(
            archive.extractfile("classification/classified_descriptions.json")
        )
    catalog = json.loads((output / "catalog.json").read_text())
    old = root / "artifacts/semantic_retraining_isc_native_20261122_v2/models"
    sources = {str(Path(__file__)): pipeline.sha(Path(__file__))}
    rows = []
    input_audits = []
    all_hubs = {}
    raw = {}
    weight_parity = []
    released = []
    for seed in range(10):
        path = pipeline.SOURCE / f"models/csc_model_{seed}.torch"
        state = torch.load(path, map_location="cpu", weights_only=True)
        released.append(pdist(hub(state)[original], "cosine"))
        sources[str(path)] = pipeline.sha(path)
    reference = np.mean(released, axis=0)
    with chdir(pipeline.SOURCE):
        original_x, original_y = source.data.make_training_data(device="cpu")
    for condition, seeds in [
        ("original_human", range(10)),
        *[(c, range(4)) for c in cfg["conditions"]],
    ]:
        if condition == "original_human":
            x, y = original_x, original_y
            objects = metadata["name"].tolist()
            features = 2541
        else:
            matrix = pd.read_csv(pipeline.matrix_path(root, condition), index_col=0)
            objects = list(matrix.index)
            features = matrix.shape[1]
            assert objects == cross.current_object.tolist()
            assert np.isin(matrix.values, [0, 1]).all()
            assignment = {
                f: labels[catalog[condition][f]]["task_id"] for f in matrix.columns
            }
            values, tasks, pairs = independent_patterns(
                matrix.values,
                np.array([assignment[f] for f in matrix.columns]),
                auxiliary,
            )
            actual = pipeline.adapted_patterns(matrix, assignment, cross, source_aux)
            assert np.array_equal(actual.pairs, pairs), (
                condition,
                "pattern order differs",
            )
            x = [torch.eye(n)[pairs[:, 0]], torch.eye(35)[pairs[:, 1]]]
            ax = actual.inputs(np.arange(len(pairs)))
            assert all(torch.equal(a, b) for a, b in zip(x, ax)), (
                condition,
                "one-hot input differs",
            )
            y = torch.tensor(
                values[pairs[:, 0]] * (tasks[None, :] == pairs[:, 1, None]),
                dtype=torch.float32,
            )
            for start in range(0, len(pairs), 64):
                assert torch.equal(
                    actual.targets(np.arange(start, min(start + 64, len(pairs)))),
                    y[start : start + 64],
                ), (condition, "target differs")
            raw[condition] = pdist(matrix.values, "cosine")
            input_audits.append(
                dict(
                    condition=condition,
                    objects=n,
                    features=features,
                    tasks=35,
                    rows=len(pairs),
                    targets=int(y.numel()),
                    positive_targets=int(y.sum()),
                    independently_constructed_inputs_and_targets_exact=True,
                    verified_auxiliary_objects=len(known),
                )
            )
        group = []
        for seed in seeds:
            folder = output / f"models/{condition}/seed_{seed}"
            manifest = json.loads((folder / "manifest.json").read_text())
            assert pipeline.completed(folder, manifest["signature"]), (
                condition,
                seed,
                "incomplete",
            )
            expected_protocol = (
                pipeline.prepared_reference(output)
                if condition == "original_human"
                else pipeline.prepared(output)
            )
            assert manifest["signature"] == pipeline.digest(
                dict(
                    condition=condition,
                    seed=seed,
                    protocol=pipeline.digest(expected_protocol),
                )
            )
            assert manifest["object_ids"] == objects
            state = torch.load(
                folder / "checkpoint.pt", map_location="cpu", weights_only=True
            )
            assert all(torch.isfinite(v).all() for v in state.values())
            assert state["item_input_to_hub_weights.weight"].shape == (64, len(objects))
            assert state["context_input_to_task_context_rep_weights.weight"].shape == (
                16,
                36 if condition == "original_human" else 35,
            )
            assert state["hub_to_context_dependent_rep_weights.weight"].shape == (
                128,
                64,
            )
            assert state["hub_to_output_weights.weight"].shape == (y.shape[1], 64)
            metrics = measure(state, x, y, features)
            for metric, original_metric in [
                ("bce", "bce"),
                ("max_absolute_error", "max_absolute_error"),
                ("overall_recall", "positive_recall"),
            ]:
                assert (
                    abs(
                        metrics[metric]
                        - manifest["result"]["training_fit"][original_metric]
                    )
                    < 1e-8
                ), (condition, seed, metric)
            saved = torch.load(
                old / f"{condition}/seed_{seed}/checkpoint.pt",
                map_location="cpu",
                weights_only=False,
            )["state_dict"]
            equal = state.keys() == saved.keys() and all(
                torch.equal(v, saved[k]) for k, v in state.items()
            )
            assert equal, (condition, seed, "differs from earlier native run")
            weight_parity.append(dict(condition=condition, seed=seed, exact=True))
            h = hub(state)
            with np.load(folder / "representations.npz") as z:
                assert list(z["object_ids"]) == objects and np.array_equal(
                    h, z["activations"]
                )
            group.append(h)
            common = h[original] if condition == "original_human" else h[current]
            rows.append(
                dict(
                    condition=condition,
                    seed=seed,
                    features=features,
                    objects=len(objects),
                    rows=len(y),
                    hub_vs_released_266=rank_agreement(
                        pdist(common, "cosine"), reference
                    )["rho"],
                    **metrics,
                )
            )
            for p in [
                folder / "checkpoint.pt",
                folder / "representations.npz",
                folder / "manifest.json",
            ]:
                sources[str(p)] = pipeline.sha(p)
            print(f"Verified {condition} seed{seed}", flush=True)
        all_hubs[condition] = group
    original_reference = np.mean(
        [pdist(h[original], "cosine") for h in all_hubs["original_human"]], axis=0
    )
    reduced = [pdist(h, "cosine") for h in all_hubs["human"]]
    reduced_reference = np.mean(reduced, axis=0)
    geometry = []
    for condition, hubs in all_hubs.items():
        if condition == "original_human":
            continue
        vectors = [pdist(h, "cosine") for h in hubs]
        raw_human = rank_agreement(raw[condition], raw["human"])
        for seed, (h, vec) in enumerate(zip(hubs, vectors)):
            other_human = (
                np.mean([r for i, r in enumerate(reduced) if i != seed], axis=0)
                if condition == "human"
                else reduced_reference
            )
            geometry.append(
                dict(
                    condition=condition,
                    seed=seed,
                    raw_vs_human_293=raw_human["rho"],
                    raw_valid_pairs=raw_human["valid_pairs"],
                    raw_undefined_pairs=raw_human["undefined_pairs"],
                    hub_vs_fresh_original_266=rank_agreement(
                        pdist(h[current], "cosine"), original_reference
                    )["rho"],
                    hub_vs_reduced_human_293=rank_agreement(vec, other_human)["rho"],
                    hub_self_consistency_293=rank_agreement(
                        vec,
                        np.mean(
                            [v for i, v in enumerate(vectors) if i != seed], axis=0
                        ),
                    )["rho"],
                )
            )
    frame = pd.DataFrame(rows)
    geo = pd.DataFrame(geometry)
    frame = frame.merge(geo, on=["condition", "seed"], how="left")
    destination.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination / "per_seed.csv", index=False)
    numeric = [c for c in frame if c not in ["condition", "seed"]]
    table = frame.groupby("condition")[numeric].agg(["mean", "std", "count"])
    table.columns = ["_".join(c) for c in table.columns]
    table.to_csv(destination / "condition_summary.csv")
    pd.DataFrame(input_audits).to_csv(
        destination / "independent_input_audit.csv", index=False
    )
    verification = dict(
        passed=True,
        checkpoints_verified=len(rows),
        feature_models=48,
        original_references=10,
        independent_input_conditions=len(input_audits),
        checkpoint_and_saved_hub_parity=weight_parity,
        metrics_independently_recomputed=True,
        reference_gate=gate,
        source_hashes=sources,
        scope="Training implementation and representational geometry, not human-behavior prediction",
        no_training_or_label_changes=True,
        original_error_correction="Earlier missing-cell29-noise-generator claim was false; corrected in clean-room audit",
    )
    pipeline.atomic_json(destination / "verification.json", verification)
    display = table.loc[
        pipeline.load_config()["conditions"],
        [
            "features_mean",
            "semantic_recall_mean",
            "raw_vs_human_293_mean",
            "hub_vs_released_266_mean",
            "hub_vs_released_266_std",
            "hub_vs_reduced_human_293_mean",
        ],
    ]
    print(display.round(4).to_string())
    return frame, table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=pipeline.ROOT / "reports/isc_training_completed_20261122_v1",
    )
    args = parser.parse_args()
    with torch.no_grad():
        run(args.output_dir)
