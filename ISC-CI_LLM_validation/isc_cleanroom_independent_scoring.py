"""Read-only checkpoint audit. No upstream models or evaluation helpers are imported.

Torch supplies deserialization and direct float32 affine/sigmoid operations only;
NumPy supplies cosine geometry. A separate scipy-expit float64 path checks rounding.
Ensembles average similarity matrices, never unaligned hidden coordinates.
"""

import argparse
import csv
import glob
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import pickle
import platform
import re
import sys

import numpy as np
import scipy
from scipy.special import expit
import torch


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
SOURCE = ROOT / "upstream/IntegratedSemanticsControl"
REMEDIATION = ARTIFACTS / "semantic_retraining_isc_remediation_v2_20261122"
PAPER = ARTIFACTS / "semantic_retraining_isc_paper_20261122"
NATIVE = ARTIFACTS / "semantic_retraining_isc_native_20261122_v2"
OUTPUT = ARTIFACTS / "isc_cleanroom_20261122_v1/independent_scoring"
LAYERS = (
    "item_input_to_hub_weights",
    "context_input_to_task_context_rep_weights",
    "task_context_rep_to_context_dependent_rep_weights",
    "hub_to_context_dependent_rep_weights",
    "context_dependent_rep_to_output_weights",
    "hub_to_output_weights",
)


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_csv(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_checkpoint(path, object_names):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    wrapped = "state_dict" in saved
    state = saved["state_dict"] if wrapped else saved
    valid = {f"{name}.{suffix}" for name in LAYERS for suffix in ["weight", "bias"]}
    if set(state) - valid or any(f"{name}.weight" not in state for name in LAYERS):
        raise ValueError(f"Unexpected checkpoint architecture: {path}")
    if any(
        not isinstance(x, torch.Tensor)
        or x.dtype != torch.float32
        or not torch.isfinite(x).all()
        for x in state.values()
    ):
        raise ValueError(f"Expected finite float32 state: {path}")
    try:
        hub, objects = state[LAYERS[0] + ".weight"].shape
        task, contexts = state[LAYERS[1] + ".weight"].shape
        dependent, _ = state[LAYERS[2] + ".weight"].shape
        outputs, _ = state[LAYERS[4] + ".weight"].shape
        shapes = [
            (hub, objects),
            (task, contexts),
            (dependent, task),
            (dependent, hub),
            (outputs, dependent),
            (outputs, hub),
        ]
        for name, shape in zip(LAYERS, shapes):
            if tuple(state[name + ".weight"].shape) != shape:
                raise ValueError("inconsistent weight")
            if (
                name + ".bias" in state
                and tuple(state[name + ".bias"].shape) != shape[:1]
            ):
                raise ValueError("inconsistent bias")
    except (ValueError, IndexError) as error:
        raise ValueError(f"Inconsistent checkpoint architecture: {path}") from error
    if objects != len(object_names) or len(set(object_names)) != objects:
        raise ValueError(f"Invalid external object order: {path}")
    has_ids = wrapped and "object_ids" in saved
    if has_ids and list(saved["object_ids"]) != list(object_names):
        raise ValueError(f"Checkpoint object order differs from source: {path}")
    dimensions = dict(
        objects=objects,
        hub=hub,
        contexts=contexts,
        task=task,
        dependent=dependent,
        outputs=outputs,
    )
    if wrapped and "model_params" in saved:
        for key, value in [
            ("num_objects", objects),
            ("num_output", outputs),
            ("num_tasks", contexts),
        ]:
            if saved["model_params"].get(key, value) != value:
                raise ValueError(f"Wrapper architecture mismatch: {key}")
        if "biases" in saved["model_params"]:
            flags = [name + ".bias" in state for name in LAYERS[:-1]]
            if any(flag != saved["model_params"]["biases"] for flag in flags):
                raise ValueError("Wrapper biases mismatch")
    biases = {
        k: dict(
            min=float(v.min()),
            max=float(v.max()),
            all_minus_two=bool(torch.all(v == -2)),
        )
        for k, v in state.items()
        if k.endswith(".bias")
    }
    return state, dict(
        path=str(Path(path).resolve()),
        sha256=sha256(path),
        wrapped_state_dict=wrapped,
        dimensions=dimensions,
        state_shapes={k: list(v.shape) for k, v in state.items()},
        bias_keys=list(biases),
        bias_statistics=biases,
        object_order_basis=(
            "checkpoint_exact" if has_ids else "external_source_order_assumed"
        ),
    )


def activations(state, contexts=(33, 34), backend="torch32"):
    if backend not in {"torch32", "numpy64"}:
        raise ValueError("Unknown backend")

    def array(value):
        return (
            value.detach().numpy().astype(np.float64) if backend == "numpy64" else value
        )

    def affine(x, name):
        return x @ array(state[name + ".weight"]).T + (
            array(state[name + ".bias"]) if name + ".bias" in state else 0
        )

    sigmoid = expit if backend == "numpy64" else torch.sigmoid
    n_objects = state[LAYERS[0] + ".weight"].shape[1]
    n_tasks = state[LAYERS[1] + ".weight"].shape[1]
    if any(c < 0 or c >= n_tasks for c in contexts):
        raise ValueError("Context index outside checkpoint")
    eye = np.eye if backend == "numpy64" else torch.eye
    with torch.no_grad():
        hub = sigmoid(affine(eye(n_objects), LAYERS[0]))
        task = sigmoid(affine(eye(n_tasks), LAYERS[1]))
        controlled = [
            sigmoid(affine(task[c : c + 1], LAYERS[2]) + affine(hub, LAYERS[3]))
            for c in contexts
        ]
    if backend == "torch32":
        return hub.numpy(), task.numpy(), np.stack([x.numpy() for x in controlled])
    return hub, task, np.stack(controlled)


def cosine_matrix(x):
    x = np.asarray(x, dtype=np.float64)
    norms = np.sqrt(np.sum(x * x, axis=1))
    if not np.isfinite(x).all() or np.any(norms == 0):
        raise ValueError("Nonfinite or zero cosine input")
    normalized = x / norms[:, None]
    result = np.clip(normalized @ normalized.T, -1, 1)
    np.fill_diagonal(result, 1)
    return result


def mean_similarity(matrices):
    return np.mean(np.stack(matrices), axis=0)


def correlation(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    left, right = left - left.mean(), right - right.mean()
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    if not denominator or not np.isfinite(denominator):
        raise ValueError("Undefined RSA correlation")
    return float(left @ right / denominator)


def core_task_rsa(features, task_similarity):
    # The historical source uses a strict NaN fraction < .5 for context coverage.
    feature_correlations = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for values in features:
            feature_correlations.append(np.corrcoef(values))
    contexts = [
        i
        for i, matrix in enumerate(feature_correlations)
        if np.isnan(matrix).mean() < 0.5
    ]
    objects = {i: np.flatnonzero(np.max(features[i], axis=1) > 0) for i in contexts}
    reference = []
    for offset, i in enumerate(contexts):
        for j in contexts[offset + 1 :]:
            common = np.intersect1d(objects[i], objects[j])
            upper = np.triu_indices(len(common), 1)
            left = feature_correlations[i][np.ix_(common, common)][upper]
            right = feature_correlations[j][np.ix_(common, common)][upper]
            reference.append(correlation(left, right))
    predicted = task_similarity[np.ix_(contexts, contexts)][
        np.triu_indices(len(contexts), 1)
    ]
    return contexts, np.array(reference), predicted


def audit_mappings(variants, trials, names):
    requested = {r[k] for r in trials for k in ["head", "O1", "O2"]}
    results = []
    for variant, saved in variants.items():
        mapping = saved["indices"]
        if set(mapping) != requested or any(
            type(i) is not int or i < 0 or i >= len(names) for i in mapping.values()
        ):
            raise ValueError(f"Invalid mapping coverage/indices: {variant}")
        reverse = defaultdict(list)
        for name, index in mapping.items():
            reverse[index].append(name)
        collisions = [
            dict(index=i, target=names[i], names=sorted(v))
            for i, v in reverse.items()
            if len(v) > 1
        ]
        results.append(
            dict(
                variant=int(variant),
                label=saved["label"],
                one_to_one=not collisions,
                colliding_names=collisions,
                requested_names=len(mapping),
                unique_targets=len(reverse),
                collapsed_trials=sum(
                    len({mapping[r[k]] for k in ["head", "O1", "O2"]}) < 3
                    for r in trials
                ),
            )
        )
    return results


def score_trials(similarity, trials, variants, group, seed):
    rows = []
    for variant, saved in variants.items():
        mapping = saved["indices"]
        for trial in trials:
            a, b, c = [mapping[trial[k]] for k in ["head", "O1", "O2"]]
            margin = float(similarity[a, b] - similarity[a, c])
            prediction = trial["O1"] if margin > 0 else trial["O2"]
            rows.append(
                dict(
                    group=group,
                    seed=seed,
                    variant=int(variant),
                    mapping_label=saved["label"],
                    item=trial["tname"],
                    type=trial["ttype"],
                    head=trial["head"],
                    O1=trial["O1"],
                    O2=trial["O2"],
                    observed_O1=float(trial["pChoseO1"]),
                    majority=trial["Winner"],
                    margin=margin,
                    prediction=prediction,
                    correct=int(prediction == trial["Winner"]),
                )
            )
    return rows


def compare_traces(rows, prior):
    def index(frame):
        result = {}
        for row in frame:
            key = (row["group"], int(row["seed"]), int(row["variant"]), row["item"])
            if key in result:
                raise ValueError(f"Trace duplicate key: {key}")
            result[key] = row
        return result

    left, right = index(rows), index(prior)
    if left.keys() != right.keys():
        raise ValueError(
            f"Trace keys differ: new_only={len(left.keys() - right.keys())}, "
            f"prior_only={len(right.keys() - left.keys())}"
        )
    differences, disagreement, correct_disagreement, metadata_disagreement = (
        [],
        [],
        [],
        [],
    )
    for key, row in left.items():
        other = right[key]
        if not np.isfinite([float(row["margin"]), float(other["margin"])]).all():
            raise ValueError(f"Trace margin must be finite: {key}")
        differences.append(abs(float(row["margin"]) - float(other["margin"])))
        if row["prediction"] != other["prediction"]:
            disagreement.append(key)
        if int(row["correct"]) != int(other["correct"]):
            correct_disagreement.append(key)
        if any(
            str(row[k]) != str(other[k])
            for k in ["mapping_label", "type", "head", "O1", "O2", "majority"]
        ):
            metadata_disagreement.append(key)
    return dict(
        rows=len(left),
        max_abs_margin_difference=max(differences, default=0),
        bitwise_equal_margins=sum(x == 0 for x in differences),
        binary_disagreements=len(disagreement),
        correctness_disagreements=len(correct_disagreement),
        metadata_disagreements=len(metadata_disagreement),
        disagreement_keys=disagreement,
    )


def saved_csv_agreement(rows):
    actual = [int(row["ircosPred"] == row["Winner"]) for row in rows]
    return dict(
        items=len(rows),
        correct=sum(actual),
        agreement=sum(actual) / len(rows),
        saved_modAcc_disagreements=sum(
            int(float(r["modAcc"])) != value for r, value in zip(rows, actual)
        ),
    )


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["group"], row["seed"], row["variant"])].append(row)
    return [
        dict(
            group=g,
            seed=s,
            variant=v,
            items=len(items),
            correct=sum(r["correct"] for r in items),
            agreement=sum(r["correct"] for r in items) / len(items),
            zero_margins=sum(r["margin"] == 0 for r in items),
        )
        for (g, s, v), items in groups.items()
    ]


def archive_choice_comparison(predictions, trials):
    lookup = {r["tname"]: r["ircosPred"] for r in trials}
    if len(lookup) != len(trials):
        raise ValueError("Archive item coverage is not unique")
    grouped = defaultdict(list)
    for row in predictions:
        grouped[(row["group"], row["seed"], row["variant"])].append(row)
    result = []
    for (group, seed, variant), rows in grouped.items():
        if len(rows) != len(lookup) or {r["item"] for r in rows} != lookup.keys():
            raise ValueError("Archive prediction comparison coverage differs")
        differences = sum(r["prediction"] != lookup[r["item"]] for r in rows)
        result.append(
            dict(
                group=group,
                seed=seed,
                variant=variant,
                items=len(rows),
                archive_prediction_matches=len(rows) - differences,
                archive_prediction_agreement=(len(rows) - differences) / len(rows),
                archive_predictions_exact_match=differences == 0,
                prediction_disagreements_with_saved_csv=differences,
            )
        )
    return result


def checkpoint_seed(path):
    match = re.fullmatch(
        r"(?:csc|comparison)_model_(\d+)(?:-nobias)?\.torch", path.name
    )
    if not match and path.name == "checkpoint.pt":
        match = re.fullmatch(r"seed_(\d+)", path.parent.name)
    if not match:
        raise ValueError(f"Cannot identify checkpoint seed: {path}")
    return int(match[1])


def check_source_order(path, names):
    pairs = {}
    for line in path.read_text().splitlines():
        match = re.match(r"name: (.+)C\d+ i: (\d+) ", line)
        if match:
            name, index = match[1], int(match[2])
            if index in pairs and pairs[index] != name:
                raise ValueError("Conflicting source object index")
            pairs[index] = name
    retained = [pairs[i] for i in sorted(pairs) if pairs[i] in set(names)]
    if retained != names:
        raise ValueError("Retained source pattern/metadata object order mismatch")
    return dict(
        objects=len(names),
        historical_pattern_objects=len(pairs),
        excluded_pattern_names=[
            pairs[i] for i in sorted(pairs) if pairs[i] not in set(names)
        ],
        historical_indices_match_metadata=pairs == dict(enumerate(names)),
        retained_pattern_sequence_matches_metadata=True,
        model_input_order="Metadata row order; historical loader rebuilds one-hot inputs from names, not .ex i indices.",
        released_checkpoint_limitation="Raw states contain no names; training provenance cannot be inferred from tensors alone.",
    )


def run(args):
    torch.set_num_threads(1)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata = args.source / "data/leuven_size.csv"
    trial_path = args.source / "data/leuven_triplets_meanagree.csv"
    pattern_path = args.source / "data/leuven_rum_nozeroes.ex"
    names = [r["name"] for r in read_csv(metadata)]
    trials = read_csv(trial_path)
    if len(trials) != 234 or len({r["tname"] for r in trials}) != 234:
        raise ValueError("Expected all 234 unique original trials")
    if any(r["Winner"] not in {r["O1"], r["O2"]} for r in trials):
        raise ValueError("Winner outside choices")
    variants = json.loads(args.mappings.read_text())
    if set(variants) != {"0", "1", "2", "3"}:
        raise ValueError("Expected all four saved variants")
    mapping_audit = audit_mappings(variants, trials, names)
    source_order = check_source_order(pattern_path, names)
    groups = {
        "released": [
            (s, args.source / f"models/csc_model_{s}.torch") for s in range(10)
        ],
        "fresh": [(s, args.fresh / f"seed_{s}/checkpoint.pt") for s in range(10)],
        "released_nobias_diagnostic": [
            (s, args.source / f"models/csc_model_{s}-nobias.torch") for s in range(2)
        ],
    }
    for specification in args.extra_group:
        label, pattern = specification.split("=", 1)
        paths = sorted(Path(p) for p in glob.glob(pattern))
        if not re.fullmatch(r"[A-Za-z0-9_-]+", label) or label in groups or not paths:
            raise ValueError(f"Invalid extra checkpoint group: {specification}")
        if (
            args.expected_extra_count is not None
            and len(paths) != args.expected_extra_count
        ):
            raise ValueError(
                f"Extra group {label}: expected {args.expected_extra_count} checkpoints, found {len(paths)}"
            )
        seeds = [(checkpoint_seed(path), path) for path in paths]
        if len({s for s, _ in seeds}) != len(seeds):
            raise ValueError("Duplicate extra group seeds")
        groups[label] = sorted(seeds)
    inputs = [
        metadata,
        trial_path,
        pattern_path,
        args.mappings,
        args.prior_trace,
        Path(__file__),
    ]
    predictions, precision_rows, checkpoints, geometries = [], [], [], {}
    for group, paths in groups.items():
        matrices = defaultdict(list)
        for seed, path in paths:
            state, info = load_checkpoint(path, names)
            info.update(group=group, seed=seed)
            checkpoints.append(info)
            inputs.append(path)
            layers = activations(state)
            float64_layers = activations(state, backend="numpy64")
            for name, left, right in zip(
                ["hub", "task", "controlled"], layers, float64_layers
            ):
                precision_rows.append(
                    dict(
                        group=group,
                        seed=seed,
                        check="numpy64_vs_torch32_" + name,
                        max_abs_difference=float(np.max(np.abs(left - right))),
                    )
                )
            hub, task, controlled = layers
            for key, array in [
                ("hub", hub),
                ("task", task),
                ("size_rdm", controlled[0]),
                ("category_rdm", controlled[1]),
            ]:
                cosine = cosine_matrix(array)
                matrix = 1 - cosine if key.endswith("rdm") else cosine - 1
                matrices[key].append(matrix)
            rows = score_trials(matrices["hub"][-1], trials, variants, group, seed)
            predictions.extend(rows)
            float64_rows = score_trials(
                cosine_matrix(float64_layers[0]) - 1, trials, variants, group, seed
            )
            rounding = compare_traces(rows, float64_rows)
            precision_rows.append(
                dict(
                    group=group,
                    seed=seed,
                    check="numpy64_vs_torch32_triplet_margin",
                    max_abs_difference=rounding["max_abs_margin_difference"],
                )
            )
            info["numpy64_binary_disagreements"] = rounding["binary_disagreements"]
            saved_rep = path.parent / "representations.npz"
            if (
                group != "released"
                and group != "released_nobias_diagnostic"
                and saved_rep.exists()
            ):
                inputs.append(saved_rep)
                with np.load(saved_rep, allow_pickle=False) as saved:
                    if saved["object_ids"].tolist() != names:
                        raise ValueError("Saved representation object order mismatch")
                    difference = float(np.max(np.abs(saved["activations"] - hub)))
                    precision_rows.append(
                        dict(
                            group=group,
                            seed=seed,
                            check="saved_native_hub_vs_raw",
                            max_abs_difference=difference,
                        )
                    )
            np.savez_compressed(
                output / f"layers_{group}_{seed}.npz",
                object_ids=np.array(names),
                hub=hub,
                task=task,
                size=controlled[0],
                category=controlled[1],
            )
        geometry = {key: mean_similarity(value) for key, value in matrices.items()}
        geometries[group] = geometry
        predictions.extend(score_trials(geometry["hub"], trials, variants, group, -1))
        np.savez_compressed(output / f"geometry_{group}.npz", **geometry)
    primary = [r for r in predictions if r["group"] in {"released", "fresh"}]
    prior = read_csv(args.prior_trace)
    parity = compare_traces(primary, prior)
    parity["margin_tolerance"] = 1e-12
    parity["passed"] = (
        parity["max_abs_margin_difference"] <= parity["margin_tolerance"]
        and parity["binary_disagreements"] == 0
        and parity["correctness_disagreements"] == 0
        and parity["metadata_disagreements"] == 0
    )
    parity_by_group = {
        g: compare_traces(
            [r for r in primary if r["group"] == g],
            [r for r in prior if r["group"] == g],
        )
        for g in ["released", "fresh"]
    }
    geometry_parity, rsa_parity = [], []
    feature_path = args.source / "data/object_features_in_context.pkl"
    inputs.append(feature_path)
    # This is a trusted, released local data pickle, not executable model code.
    with feature_path.open("rb") as handle:
        features = pickle.load(handle)
    for group in ["released", "fresh"]:
        path = args.paper / f"ensemble_geometry_{group}.npz"
        if path.exists():
            inputs.append(path)
            with np.load(path) as saved:
                for key, value in geometries[group].items():
                    geometry_parity.append(
                        dict(
                            group=group,
                            matrix=key,
                            max_abs_difference=float(
                                np.max(np.abs(saved[key] - value))
                            ),
                        )
                    )
        contexts, reference, predicted = core_task_rsa(
            features[:-1], geometries[group]["task"]
        )
        path = args.paper / f"task_rsa_{group}.npz"
        if path.exists():
            inputs.append(path)
            with np.load(path) as saved:
                rsa_parity.append(
                    dict(
                        group=group,
                        contexts=contexts,
                        pairs=len(reference),
                        reference_max_abs_difference=float(
                            np.max(np.abs(reference - saved["reference"]))
                        ),
                        predicted_max_abs_difference=float(
                            np.max(np.abs(predicted - saved["predicted"]))
                        ),
                        correlation=correlation(reference, predicted),
                        saved_correlation=correlation(
                            saved["reference"], saved["predicted"]
                        ),
                    )
                )
        np.savez_compressed(
            output / f"task_rsa_{group}.npz",
            contexts=contexts,
            reference=reference,
            predicted=predicted,
        )
    summary = summarize(predictions)
    saved_csv = saved_csv_agreement(trials)
    # These are descriptive provenance checks, not a rule for choosing a checkpoint.
    diagnostic = [r for r in summary if r["group"] == "released_nobias_diagnostic"]
    saved_comparison = archive_choice_comparison(predictions, trials)
    report = dict(
        policy="No training, noise, behavioral fitting, mapping/model selection, or hidden-coordinate averaging.",
        command=[sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
        versions=dict(
            python=platform.python_version(),
            torch=torch.__version__,
            numpy=np.__version__,
            scipy=scipy.__version__,
        ),
        activation_equations="hub=sigmoid(I W_item.T+b_item); task=sigmoid(I W_task.T+b_task); controlled=sigmoid(task W_tc.T+b_tc + hub W_hc.T+b_hc)",
        scoring="float64 normalized row dot products; margin=cos(head,O1)-cos(head,O2); >0 chooses O1, else O2; seed=-1 averages similarity matrices",
        source_order=source_order,
        mappings=mapping_audit,
        checkpoints=checkpoints,
        trace_parity=parity,
        trace_parity_by_group=parity_by_group,
        saved_csv=saved_csv,
        geometry_parity=geometry_parity,
        core_task_rsa_parity=rsa_parity,
        archive_predictor_choice_comparison=saved_comparison,
        nobias_diagnostic=dict(
            replaces_primary_reference=False,
            models=2,
            summaries=diagnostic,
            interpretation="Five bias vectors absent; hub_to_output bias retained. All available named no-bias states scored, without selecting on human agreement.",
        ),
        supplementary_scope="Hub/task cosine matrices, size/category RDMs, and deterministic core task-RSA reference/predicted vectors compared to saved native analyses. No bootstrap/null replay or noisy behavior claims.",
        input_sha256={str(p.resolve()): sha256(p) for p in dict.fromkeys(inputs)},
    )
    write_csv(output / "item_predictions.csv", predictions)
    write_csv(output / "triplet_summary.csv", summary)
    write_csv(output / "precision_checks.csv", precision_rows)
    write_csv(output / "saved_csv_prediction_comparison.csv", saved_comparison)
    (output / "audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    manifest = {
        p.name: sha256(p)
        for p in sorted(output.iterdir())
        if p.is_file() and p.name != "manifest.json"
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                output=str(output),
                trace_parity=parity,
                saved_csv=saved_csv,
                ensemble_summaries=[r for r in summary if r["seed"] == -1],
            ),
            indent=2,
        )
    )
    if not parity["passed"]:
        raise SystemExit("Independent scorer parity failed; see audit.json")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--fresh", type=Path, default=NATIVE / "models/original_human")
    parser.add_argument(
        "--mappings", type=Path, default=REMEDIATION / "mapping_variants.json"
    )
    parser.add_argument(
        "--prior-trace",
        type=Path,
        default=REMEDIATION / "triplet_item_predictions.csv.gz",
    )
    parser.add_argument("--paper", type=Path, default=PAPER)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--extra-group",
        action="append",
        default=[],
        metavar="LABEL=GLOB",
        help="Add native seed_*/checkpoint.pt or raw csc_model_N.torch files; retain primary groups",
    )
    parser.add_argument(
        "--expected-extra-count",
        type=int,
        help="Require this many checkpoints in each extra group; reject partial training output",
    )
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
