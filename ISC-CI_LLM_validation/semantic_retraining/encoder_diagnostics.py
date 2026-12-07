"""Read-only mechanism diagnostics for the frozen ISC-CI human experiment."""

from __future__ import annotations

import inspect
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.special import softmax
import torch

from evaluate_validation import released_model
from iscci_validation.behavior import (
    load_tasks,
    item_table,
    predict_task,
    safe_correlation,
)
from iscci_validation.simulations import (
    _paired_arguments,
    score_arguments,
    _lca_choice_probabilities,
    _stable_seed,
    model_similarity_context_predictions,
)
from iscci_validation.behavior_fidelity import item_fidelity
from .human_registry import DATA, UPSTREAM, authoritative_embedding, load_semantics
from .human_study import (
    ROOT,
    settings,
    require_baseline,
    require_transfer_gate,
    semantic_input,
    frozen_matrix,
    downstream_directory,
)
from .inventory import sha256
from .provenance import atomic_json, digest, validate_output_directory
from .transfer_embeddings import frozen_embedding, load_context

STUDY = ROOT / "artifacts/semantic_retraining_human_behavior_20261103"
CONDITIONS = (
    "released_reference",
    "original_reconstructed",
    "human__human",
    "v2__human",
    "v4_b_calibrated__human",
    "random_human__human",
)


def choice_from_scores(first, second):
    first, second = np.asarray(first), np.asarray(second)
    if (
        first.shape != second.shape
        or not np.isfinite(first).all()
        or not np.isfinite(second).all()
    ):
        raise ValueError("Invalid argument scores")
    return second > first


@torch.no_grad()
def trace_arguments(model, arguments, names, context_override=None):
    lookup = {name: i for i, name in enumerate(names)}
    if len(lookup) != len(names):
        raise ValueError("Duplicate object identity")
    supports = []
    queries = []
    for _, row in arguments.iterrows():
        premises = [
            row.get(c)
            for c in ["Premise 1", "Premise 2", "Premise 3"]
            if pd.notna(row.get(c)) and str(row.get(c)).strip()
        ]
        if not 1 <= len(premises) <= 2:
            raise ValueError(
                "This diagnostic requires original one/two-premise arguments"
            )
        try:
            ids = [lookup[str(p)] for p in premises]
            queries.append(lookup[str(row["Conclusion"])])
        except KeyError as error:
            raise ValueError(f"Unknown diagnostic object: {error}") from error
        supports.append(ids + [len(names)] if len(ids) == 1 else ids)
    support = torch.tensor(supports, dtype=torch.long)
    query = torch.tensor(queries, dtype=torch.long)
    model.eval()
    support_hub = model.get_independent_rep(support)
    query_hub = model.get_independent_rep(query)
    inferred = model.get_context_rep(support)
    context = (
        inferred
        if context_override is None
        else torch.as_tensor(context_override, dtype=inferred.dtype)
    )
    if context.shape == (1, inferred.shape[1]):
        context = context.repeat(len(arguments), 1)
    if context.shape != inferred.shape or not torch.isfinite(context).all():
        raise ValueError("Invalid context intervention shape")
    query_projection = model.independent_to_dependent(query_hub)
    context_projection = model.context_to_dependent(context)
    preactivation = query_projection + context_projection
    dependent = model.get_context_dependent_rep(query[:, None], context).squeeze(1)
    logits = model.get_ft_output(query[:, None], context).reshape(-1)
    if not torch.allclose(
        model.nonlinearity(preactivation), dependent, atol=1e-6, rtol=0
    ):
        raise ValueError("Integration graph mismatch")
    return {
        key: value.detach().cpu().numpy()
        for key, value in {
            "supports": support,
            "queries": query,
            "support_hub": support_hub,
            "query_hub": query_hub,
            "inferred_context": inferred,
            "context": context,
            "query_projection": query_projection,
            "context_projection": context_projection,
            "preactivation": preactivation,
            "dependent": dependent,
            "logits": logits,
        }.items()
    }


def paired_trace(model, items, names, mode="original", constant_context=None):
    first_args, second_args = _paired_arguments(items)
    first = trace_arguments(model, first_args, names)
    second = trace_arguments(model, second_args, names)
    if mode in ("swapped", "alternative"):
        first_context, second_context = second["context"], first["context"]
    elif mode == "constant":
        if constant_context is None:
            raise ValueError("Constant context must be explicitly specified")
        first_context = second_context = constant_context
    elif mode == "original":
        first_context = second_context = None
    else:
        raise ValueError("Unknown context diagnostic")
    if first_context is not None:
        first = trace_arguments(model, first_args, names, first_context)
        second = trace_arguments(model, second_args, names, second_context)
    weights = model.dependent_to_ft_output.weight.detach().cpu().numpy().reshape(-1)
    contributions = (second["dependent"] - first["dependent"]) * weights
    linear = (
        (first["preactivation"] > 0)
        * (second["preactivation"] - first["preactivation"])
        * weights
    )
    linear_second = (
        (second["preactivation"] > 0)
        * (second["preactivation"] - first["preactivation"])
        * weights
    )
    delta = second["logits"] - first["logits"]
    if not np.allclose(contributions.sum(axis=1), delta, atol=1e-5, rtol=0):
        raise ValueError("Readout decomposition failed")
    return {
        "first": first,
        "second": second,
        "delta": delta,
        "choice": choice_from_scores(first["logits"], second["logits"]),
        "unit_contributions": contributions,
        "fixed_first_gate_delta": linear.sum(axis=1),
        "gate_switch_residual": delta - linear.sum(axis=1),
        "fixed_second_gate_delta": linear_second.sum(axis=1),
        "second_gate_residual": delta - linear_second.sum(axis=1),
    }


def compare_rankings(reference, candidate):
    reference, candidate = np.asarray(reference), np.asarray(candidate)
    if reference.shape != candidate.shape:
        raise ValueError("Unmatched original stimuli")
    disagrees = (reference > 0) != (candidate > 0)
    return {
        "items": len(reference),
        "rank_disagreements": int(disagrees.sum()),
        "rank_disagreement_fraction": float(disagrees.mean()),
        "pre_choice_fraction_of_disagreements": 1.0 if disagrees.any() else None,
        "post_choice_only_disagreements": 0,
        "reference_ties": int((reference == 0).sum()),
        "candidate_ties": int((candidate == 0).sum()),
        "lca_applicable": False,
        "native_rule": "argument2_logit > argument1_logit; ties choose False, not 0.5",
    }


def lca_rank_categories(reference_pre, candidate_pre, reference_post, candidate_post):
    arrays = [
        np.asarray(x)
        for x in [reference_pre, candidate_pre, reference_post, candidate_post]
    ]
    if any(x.shape != arrays[0].shape for x in arrays):
        raise ValueError("Unmatched actual LCA trials")
    pre = np.sign(arrays[0]) != np.sign(arrays[1])
    post = np.sign(arrays[2]) != np.sign(arrays[3])
    return {
        "trials": int(pre.size),
        "pre_lca_rank_changes": int(pre.sum()),
        "post_lca_only_rank_changes": int((post & ~pre).sum()),
        "post_lca_changes_with_preexisting_difference": int((post & pre).sum()),
    }


def activation_statistics(values):
    values = np.asarray(values, float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Invalid semantic activations")
    flat = np.sort(values.ravel())
    return {
        "activation_mean": float(flat.mean()),
        "activation_variance": float(flat.var()),
        "fraction_below_0_01": float((flat < 0.01).mean()),
        "fraction_above_0_99": float((flat > 0.99).mean()),
        "minimum": float(flat[0]),
        "maximum": float(flat[-1]),
    }


def geometry_contrast(values, names, primary, added, query):
    lookup = {name: i for i, name in enumerate(names)}
    if len(lookup) != len(names) or any(
        n not in lookup for n in [primary, added, query]
    ):
        raise ValueError("Unmapped contextual semantic object")
    selected = np.asarray(values)[
        [lookup[primary], lookup[added], lookup[query]]
    ].astype(float)
    distances = pdist(selected, "cosine")
    return {
        "primary_added_cosine": 1 - distances[0],
        "primary_query_cosine": 1 - distances[1],
        "added_query_cosine": 1 - distances[2],
        "query_relevance_contrast": float(distances[2] - distances[1]),
    }


def load_reference(condition, seed):
    matrix = frozen_matrix(STUDY, "human")
    names = list(matrix.index)
    if condition == "released_reference":
        path = UPSTREAM / "models" / f"1and2shot_isc-seed{seed}.pt"
        model = released_model(path)
    elif condition == "original_reconstructed":
        values, _ = authoritative_embedding()
        directory = STUDY / "original_baseline/models" / f"seed_{seed}"
        model, _, _ = load_context(
            directory, matrix, frozen_embedding(values, names, names)
        )
        path = directory / "checkpoint.pt"
    else:
        a, b = condition.split("__")
        values, record = semantic_input(STUDY, a, seed)
        directory = downstream_directory(STUDY, a, b, seed)
        model, _, _ = load_context(
            directory,
            matrix,
            frozen_embedding(values, record["object_ids"], names),
            expected_identity={"semantic_source": a, "context_source": b, "seed": seed},
        )
        path = directory / "checkpoint.pt"
    return model, names, path


def preservation_snapshot():
    roots = [
        STUDY,
        *sorted(
            (ROOT / "artifacts").glob("semantic_retraining_20261103_provisional_*")
        ),
        ROOT / "reports/semantic_retraining_human_behavior_20261103",
    ]
    return {
        str(path): sha256(path)
        for root in roots
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != ".run.lock"
    }


def check_source_hashes(root, expected):
    for name, h in expected.items():
        if sha256(Path(root) / name) != h:
            raise ValueError(f"Frozen scientific source changed: {name}")


def verify_original_sources():
    from iscci_validation.behavior import TASK_FILES

    frozen = json.loads(
        (
            STUDY / "behavioral_predictions/per_model/human__human_seed_0/manifest.json"
        ).read_text()
    )["signature"]
    check_source_hashes(
        DATA, {TASK_FILES[task]: h for task, h in frozen["data_sha256"].items()}
    )
    check_source_hashes(
        DATA,
        {
            "leuven_dataset/leuven_singular_to_plural.csv": frozen[
                "plural_mapping_sha256"
            ]
        },
    )
    if frozen["protocol"] != settings():
        raise ValueError("Frozen human evaluation protocol changed")
    registry = json.loads((STUDY / "model_registry.json").read_text())
    check_source_hashes(
        Path("/"),
        {
            record["checkpoint"]: record["sha256"]
            for record in registry["authoritative_released_embedding"]["checkpoints"]
        },
    )
    setup = json.loads(
        (
            ROOT
            / "artifacts/semantic_retraining_20261103_provisional_fixed30/setup/manifest.json"
        ).read_text()
    )
    check_source_hashes(ROOT, setup["signature"]["original_inputs"])


def audit(output):
    output = Path(output)
    validate_output_directory(output)
    require_transfer_gate(STUDY)
    require_baseline(STUDY)
    verify_original_sources()
    old = json.loads((STUDY / "manifest.json").read_text())
    if not old["complete"]:
        raise ValueError("Completed original behavioral study required")
    path = output / "preservation_initial.json"
    before = preservation_snapshot()
    if path.exists() and json.loads(path.read_text()) != before:
        raise ValueError("Previously frozen experiments changed")
    atomic_json(path, before)
    tasks = load_tasks(DATA)
    records = []
    for condition in CONDITIONS:
        for seed in range(4):
            model, names, path = load_reference(condition, seed)
            checks = item_fidelity(model, tasks, names, UPSTREAM, 1e-5)
            if not checks.passed.all():
                raise ValueError("Original graph/scorer fidelity failed")
            records.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "checkpoint": str(path),
                    "sha256": sha256(path),
                    "object_ids": names,
                }
            )
    source = {
        "version": "encoder-mechanism-diagnostics-1",
        "source_study": str(STUDY),
        "source_study_manifest_sha256": sha256(STUDY / "manifest.json"),
        "models": records,
        "nonmonotonicity_items": 80,
        "human_nonmonotonicity_observations": len(tasks["nonmonotonicity"]),
        "choice_path": "Original nonmonotonicity uses deterministic raw-logit ranking, not LCA. LCA applies only to contextual similarity in this protocol.",
        "scale_diagnostic": "Common positive scaling and common additive offsets cannot change deterministic nonmonotonicity rankings; no fitted scaling or choice probabilities invented.",
        "semantic_caveat": "New encoders use32 provisional unreviewed tasks; original full33 restoration requires independent labels.",
        "sources": {
            str(p): sha256(p)
            for p in [
                ROOT / "iscci_validation/behavior.py",
                ROOT / "iscci_validation/simulations.py",
                UPSTREAM / "analysis.py",
                UPSTREAM / "1. Part 1 Inductive Inference.ipynb",
            ]
        },
    }
    atomic_json(output / "audit.json", source)
    return source


def require_diagnostics(output):
    for phase in ["trace", "contexts", "geometry"]:
        record = json.loads((Path(output) / phase / "manifest.json").read_text())
        if not record.get("complete"):
            raise ValueError(
                f"Complete read-only {phase} diagnostics required before retraining"
            )
        for name, h in record["outputs"].items():
            if sha256(Path(output) / phase / name) != h:
                raise ValueError("Read-only diagnostic evidence changed")


def save_manifest(directory, extra=None):
    atomic_json(
        directory / "manifest.json",
        {
            "complete": True,
            "outputs": {
                p.name: sha256(p)
                for p in directory.iterdir()
                if p.is_file() and p.name != "manifest.json"
            },
            **(extra or {}),
        },
    )


def run_trace(output):
    directory = Path(output) / "trace"
    directory.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(DATA)
    items, _ = item_table("nonmonotonicity", tasks["nonmonotonicity"])
    tasks["nonmonotonicity"].to_csv(directory / "human_observations.csv", index=False)
    all_rows = []
    comparisons = []
    for seed in range(4):
        by_condition = {}
        for condition in CONDITIONS:
            model, names, path = load_reference(condition, seed)
            result = paired_trace(model, items, names)
            a, b = _paired_arguments(items)
            for key, args in [("first", a), ("second", b)]:
                if not np.allclose(
                    result[key]["logits"],
                    score_arguments(model, args, names),
                    atol=1e-5,
                    rtol=0,
                ):
                    raise ValueError("Trace/scorer parity failed")
            row = items.copy()
            row["condition"], row["seed"] = condition, seed
            row["argument1_logit"], row["argument2_logit"] = (
                result["first"]["logits"],
                result["second"]["logits"],
            )
            row["prediction"], row["model_choice"] = result["delta"], result["choice"]
            row["native_choice_indicator"] = result["choice"].astype(int)
            row["lca_applicable"] = False
            row["choice_probability_status"] = (
                "not_available_native_rule_is_deterministic"
            )
            row["fixed_first_gate_delta"] = result["fixed_first_gate_delta"]
            row["gate_switch_residual"] = result["gate_switch_residual"]
            row["fixed_second_gate_delta"] = result["fixed_second_gate_delta"]
            row["second_gate_residual"] = result["second_gate_residual"]
            row["context_delta_norm"] = np.linalg.norm(
                result["second"]["context"] - result["first"]["context"], axis=1
            )
            row["dependent_delta_norm"] = np.linalg.norm(
                result["second"]["dependent"] - result["first"]["dependent"], axis=1
            )
            row["gate_switch_fraction"] = np.mean(
                (result["first"]["preactivation"] > 0)
                != (result["second"]["preactivation"] > 0),
                axis=1,
            )
            row["checkpoint_sha256"] = sha256(path)
            old_path = (
                STUDY
                / "original_baseline/per_model"
                / f"{'released' if condition=='released_reference' else 'human'}_seed_{seed}"
                / "nonmonotonicity_items.csv"
                if condition in ["released_reference", "original_reconstructed"]
                else STUDY
                / "behavioral_predictions/per_model"
                / f"{condition}_seed_{seed}"
                / "nonmonotonicity_items.csv"
            )
            old = pd.read_csv(old_path).set_index("item_id").reindex(row.item_id)
            if not np.allclose(
                old.prediction, row.prediction, atol=1e-5, rtol=0
            ) or not np.array_equal(old.model_choice, row.model_choice):
                raise ValueError("Saved original choices do not match trace")
            arrays = {
                f"{arm}_{key}": value
                for arm in ["first", "second"]
                for key, value in result[arm].items()
            }
            arrays.update(
                unit_contributions=result["unit_contributions"],
                item_ids=items.item_id.to_numpy(str),
            )
            np.savez_compressed(directory / f"{condition}_seed_{seed}.npz", **arrays)
            row.to_csv(directory / f"{condition}_seed_{seed}.csv", index=False)
            all_rows.append(row)
            by_condition[condition] = row
        reference = by_condition["released_reference"]
        for condition, row in by_condition.items():
            comparison = compare_rankings(
                reference.prediction.values, row.prediction.values
            )
            comparisons.append({"condition": condition, "seed": seed, **comparison})
    table = pd.concat(all_rows, ignore_index=True)
    table.to_csv(directory / "all_items.csv", index=False)
    pd.DataFrame(comparisons).to_csv(
        directory / "pre_post_choice_comparisons.csv", index=False
    )
    table.groupby(["condition", "seed"]).agg(
        argument2_preference=("model_choice", "mean"),
        mean_logit_difference=("prediction", "mean"),
        mean_context_change=("context_delta_norm", "mean"),
        mean_dependent_change=("dependent_delta_norm", "mean"),
        mean_gate_switch_fraction=("gate_switch_fraction", "mean"),
    ).reset_index().to_csv(directory / "per_seed_summary.csv", index=False)
    save_manifest(
        directory,
        {
            "lca_nonmonotonicity": "not_applicable; no post-LCA inversion can explain these saved choices"
        },
    )
    return table


def context_mean(model):
    with np.load(STUDY / "representations/evaluation_queries.npz") as saved:
        contexts = torch.from_numpy(saved["contexts"]).long()
    with torch.no_grad():
        return model.get_context_rep(contexts).mean(dim=0, keepdim=True)


@torch.no_grad()
def context_choice_trace(
    row, model, names, seed, mode="original", constant_context=None
):
    lookup = {name: i for i, name in enumerate(names)}
    premise = lookup[str(row["Premise 1"])]
    output = {}
    arrays = {}
    if mode not in ("original", "swapped", "constant"):
        raise ValueError("Unknown contextual-similarity intervention")
    for distractor in ["Distractor 1", "Distractor 2"]:
        options = [
            lookup[str(row[k])] for k in ["Conclusion 1", "Conclusion 2", distractor]
        ]
        other = "Distractor 2" if distractor == "Distractor 1" else "Distractor 1"
        queries = torch.tensor(options, dtype=torch.long).unsqueeze(1)
        drift = []
        contexts = []
        dependents = []
        logit_rows = []
        supports = []
        for j, option in enumerate(options):
            source = lookup[str(row[other])] if mode == "swapped" and j == 2 else option
            support = torch.tensor([[premise, source]], dtype=torch.long)
            context = model.get_context_rep(support)
            if mode == "constant":
                if constant_context is None:
                    raise ValueError("Explicit constant reference required")
                context = constant_context
            repeated = context.repeat(3, 1)
            logits = model.get_ft_output(queries, repeated).squeeze().numpy()
            dependent = (
                model.get_context_dependent_rep(queries, repeated).squeeze(1).numpy()
            )
            drift.append(softmax(0.5 * logits))
            contexts.append(context.numpy()[0])
            dependents.append(dependent)
            logit_rows.append(logits)
            supports.append([premise, source])
        drift = np.stack(drift)
        rng = np.random.default_rng(_stable_seed(seed, str(row.name), distractor))
        choices = _lca_choice_probabilities(drift, rng)
        output[f"c1-{distractor}"], output[f"c2-{distractor}"] = float(
            choices[0]
        ), float(choices[1])
        for key, value in {
            "supports": np.asarray(supports),
            "contexts": np.stack(contexts),
            "dependent": np.stack(dependents),
            "logits": np.stack(logit_rows),
            "drift_rates": drift,
            "choices": choices,
        }.items():
            arrays[distractor + "_" + key] = value
    output["model_effect"] = (
        output["c1-Distractor 1"]
        - output["c1-Distractor 2"]
        + output["c2-Distractor 2"]
        - output["c2-Distractor 1"]
    )
    return output, arrays


def context_intervention_job(output, condition, seed):
    torch.set_num_threads(1)
    model, names, _ = load_reference(condition, seed)
    constant = context_mean(model)
    items, _ = item_table("context", load_tasks(DATA)["context"])
    rows = []
    saved = {}
    old_path = (
        STUDY
        / "original_baseline/per_model"
        / f"{'released' if condition=='released_reference' else 'human'}_seed_{seed}"
        / "context_items.csv"
        if condition in ["released_reference", "original_reconstructed"]
        else STUDY
        / "behavioral_predictions/per_model"
        / f"{condition}_seed_{seed}"
        / "context_items.csv"
    )
    old = pd.read_csv(old_path).set_index("item_id")
    for mode in ["original", "swapped", "constant"]:
        for index, row in items.iterrows():
            result, arrays = context_choice_trace(
                row, model, names, settings()["evaluation"]["seed"], mode, constant
            )
            if (
                mode == "original"
                and abs(result["model_effect"] - old.loc[row.item_id, "prediction"])
                > 1e-12
            ):
                raise ValueError("Original LCA replay changed")
            rows.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "item_id": row.item_id,
                    "cluster_id": row.cluster_id,
                    "mode": mode,
                    "human": row.human,
                    "paper_selected": row.paper_selected,
                    **result,
                }
            )
            saved.update(
                {
                    f"{mode}_{index}_{key.replace(' ','_')}": value
                    for key, value in arrays.items()
                }
            )
    directory = Path(output) / "contexts"
    np.savez_compressed(directory / f"lca_{condition}_seed_{seed}.npz", **saved)
    return pd.DataFrame(rows)


def run_contexts(output, workers=4):
    directory = Path(output) / "contexts"
    directory.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(DATA)
    items, _ = item_table("nonmonotonicity", tasks["nonmonotonicity"])
    rows = []
    for condition in CONDITIONS:
        for seed in range(4):
            model, names, _ = load_reference(condition, seed)
            constant = context_mean(model)
            native = paired_trace(model, items, names)
            for mode in ["original", "swapped", "constant"]:
                result = paired_trace(model, items, names, mode, constant)
                frame = items.copy()
                frame["condition"], frame["seed"], frame["mode"] = condition, seed, mode
                frame["prediction"] = result["delta"]
                frame["model_choice"] = result["choice"]
                frame["tie"] = result["delta"] == 0
                for arm in ["first", "second"]:
                    frame[arm + "_logit_change"] = (
                        result[arm]["logits"] - native[arm]["logits"]
                    )
                    for name in ["context", "dependent"]:
                        frame[arm + "_" + name + "_change_norm"] = np.linalg.norm(
                            result[arm][name] - native[arm][name], axis=1
                        )
                rows.append(frame)
                if mode == "swapped" and not np.allclose(
                    result["delta"], -native["delta"], atol=1e-5, rtol=0
                ):
                    raise ValueError(
                        "Context swap did not reverse equal-query score difference"
                    )
                if mode == "constant" and not np.array_equal(
                    result["delta"], np.zeros(len(items))
                ):
                    raise ValueError("Constant equal-query scores must tie")
    table = pd.concat(rows, ignore_index=True)
    table.to_csv(directory / "nonmonotonicity_interventions.csv", index=False)
    table.groupby(["condition", "seed", "mode"]).agg(
        argument2_preference=("model_choice", "mean"),
        tie_rate=("tie", "mean"),
        mean_logit_difference=("prediction", "mean"),
        absolute_first_logit_change=(
            "first_logit_change",
            lambda x: float(abs(x).mean()),
        ),
    ).reset_index().to_csv(directory / "per_seed_summary.csv", index=False)
    lca = []
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = {
            pool.submit(context_intervention_job, output, c, s): (c, s)
            for c in CONDITIONS
            for s in range(4)
        }
        for future in as_completed(futures):
            lca.append(future.result())
            print("Context interventions:", futures[future], flush=True)
    pd.concat(lca, ignore_index=True).to_csv(
        directory / "contextual_similarity_interventions.csv", index=False
    )
    save_manifest(
        directory,
        {
            "constant_reference": "Within-model mean over same frozen1317 original representation-probe supports; OOD diagnostic, not a human behavioral condition.",
            "alternative_meaningful_context": "The other original argument support set; equals swapped context for the80 equal-query original pairs.",
            "ties": "Constant context forces equal logits when query is equal. Native > rule records False on ties, not evidence of reverse preference.",
        },
    )
    return table


def run_geometry(output):
    directory = Path(output) / "geometry"
    directory.mkdir(parents=True, exist_ok=True)
    tasks = load_tasks(DATA)
    items, _ = item_table("nonmonotonicity", tasks["nonmonotonicity"])
    category = pd.read_csv(DATA / "leuven_dataset/leuven_categories.csv").set_index(
        "Name"
    )["Category 1"]
    global_rows = []
    item_rows = []
    rdms = {}
    reference, note = authoritative_embedding()
    crosswalk = pd.read_csv(STUDY / "direct/object_crosswalk.csv")
    matched = crosswalk[crosswalk.matched]
    common = matched.current_object.tolist()
    baseline_names = json.loads((STUDY / "model_registry.json").read_text())[
        "object_ids"
    ]
    conditions = [("original_saved293", 0, reference, baseline_names, True)]
    for source in ["human", "v2", "v4_b_calibrated", "random_human"]:
        for seed in range(4):
            values, record = semantic_input(STUDY, source, seed)
            conditions.append((source, seed, values, record["object_ids"], False))
    registry = json.loads((STUDY / "model_registry.json").read_text())
    from .extract_representations import extract

    for record in registry["semantic_models"]:
        if record["condition"] == "released_isc350":
            original = extract(load_semantics(record), record["object_ids"])
            values = original[matched.original_index.astype(int).values]
            conditions.append(
                (
                    "released_isc350_common266",
                    record["semantic_seed"],
                    values,
                    common,
                    False,
                )
            )
    for source, seed, values, names, fixed in conditions:
        scopes = [("native_inventory", values, names)]
        if source != "released_isc350_common266":
            indices = [names.index(n) for n in common]
            scopes.append(("common266", values[indices], common))
        for scope, current, ids in scopes:
            distances = pdist(current, "cosine")
            categories = category.reindex(ids).values
            i, j = np.triu_indices(len(ids), 1)
            within = categories[i] == categories[j]
            valid = np.isfinite(distances)
            ref_idx = [baseline_names.index(n) for n in ids]
            reference_rdm = pdist(reference[ref_idx], "cosine")
            global_rows.append(
                {
                    "source": source,
                    "seed": seed,
                    "semantic_seed": None if fixed else seed,
                    "fixed_shared_reference": fixed,
                    "scope": scope,
                    "objects": len(ids),
                    **activation_statistics(current),
                    "cosine_mean": float(np.nanmean(1 - distances)),
                    "cosine_sd": float(np.nanstd(1 - distances)),
                    "within_category_cosine": float(
                        np.nanmean(1 - distances[within & valid])
                    ),
                    "between_category_cosine": float(
                        np.nanmean(1 - distances[~within & valid])
                    ),
                    "rdm_vs_original_saved_spearman": safe_correlation(
                        distances, reference_rdm, "spearman"
                    ),
                    "defined_pairs": int(valid.sum()),
                }
            )
            rdms[f"{source}_{seed}_{scope}"] = distances
        for _, item in items.iterrows():
            p = str(item["Argument 2-Premise 1"])
            d = str(item["Argument 1-Premise 2"])
            q = str(item["Argument 2-Conclusion"])
            status = (
                "defined"
                if all(n in names for n in [p, d, q])
                else "unmapped_original_crosswalk"
            )
            result = (
                geometry_contrast(values, names, p, d, q) if status == "defined" else {}
            )
            item_rows.append(
                {
                    "source": source,
                    "seed": seed,
                    "item_id": item.item_id,
                    "primary": p,
                    "added": d,
                    "query": q,
                    "human": item.human,
                    "status": status,
                    **result,
                }
            )
    pd.DataFrame(global_rows).to_csv(directory / "activation_geometry.csv", index=False)
    item_table_geo = pd.DataFrame(item_rows)
    item_table_geo.to_csv(directory / "item_semantic_geometry.csv", index=False)
    np.savez_compressed(directory / "semantic_rdms.npz", **rdms)
    trace = pd.read_csv(Path(output) / "trace/all_items.csv")
    associations = []
    for source, condition in [
        ("original_saved293", "released_reference"),
        ("human", "human__human"),
        ("v2", "v2__human"),
        ("v4_b_calibrated", "v4_b_calibrated__human"),
        ("random_human", "random_human__human"),
    ]:
        for seed in range(4):
            geo = item_table_geo[
                (item_table_geo.source == source)
                & (
                    item_table_geo.seed
                    == (0 if source == "original_saved293" else seed)
                )
            ]
            scores = trace[(trace.condition == condition) & (trace.seed == seed)]
            joined = geo.merge(
                scores[["item_id", "prediction"]], on="item_id", validate="one_to_one"
            )
            associations.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "items": int(joined.query_relevance_contrast.notna().sum()),
                    "geometry_vs_score_pearson": safe_correlation(
                        joined.query_relevance_contrast, joined.prediction
                    ),
                    "geometry_vs_human_pearson": safe_correlation(
                        joined.query_relevance_contrast, joined.human
                    ),
                    "interpretation": "Exploratory matched-item association; does not align hidden coordinates or identify causal effects.",
                }
            )
    pd.DataFrame(associations).to_csv(
        directory / "item_geometry_associations.csv", index=False
    )
    old_rsa = STUDY / "task_rsa/per_seed_equal_task_mean.csv"
    pd.read_csv(old_rsa).to_csv(directory / "existing_task_rsa.csv", index=False)
    save_manifest(
        directory,
        {
            "original293_reference": note,
            "crosswalk_sha256": sha256(STUDY / "direct/object_crosswalk.csv"),
            "existing_rsa_sha256": sha256(old_rsa),
        },
    )
    return pd.DataFrame(global_rows)
