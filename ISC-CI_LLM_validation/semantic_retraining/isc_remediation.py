"""Versioned repairs and practical ISC readiness; historical source replays stay intact."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import chdir
import itertools
import json
import multiprocessing
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
import torch

from .isc_paper import (
    ROOT,
    SOURCE,
    OUTPUT as PAPER,
    BASE,
    source_modules,
    load_base,
    seed_all,
    verify,
)
from .native_isc import training_fit_metrics
from .original_isc import upstream_symbols
from .inventory import sha256
from .provenance import atomic_json, digest, run_lock

CONFIG = ROOT / "configs/isc_remediation_v2.json"


def load_config():
    return json.loads(CONFIG.read_text())


def output():
    return ROOT / load_config()["output_directory"]


def mapping_variants(metadata, requested):
    normalize = lambda s: re.sub(r"[\s_\-]+", "", str(s).casefold())
    lookup = {}
    for i, name in enumerate(metadata.name):
        lookup.setdefault(normalize(name), []).append(i)
    aliases = json.loads((ROOT / load_config()["aliases"]).read_text())["aliases"]
    index = {name: i for i, name in enumerate(metadata.name)}
    choices = {}
    for name in sorted(requested):
        automatic = lookup.get(normalize(name), [])
        if len(automatic) == 1:
            choices[name] = automatic
            continue
        if name not in aliases:
            raise ValueError(f"Unresolved stimulus identity: {name}")
        row = aliases[name]
        targets = row["targets"]
        if (
            not targets
            or len(set(targets)) != len(targets)
            or any(t not in index for t in targets)
        ):
            raise ValueError(f"Invalid curated identity candidates: {name}")
        if any(metadata.iloc[index[t]].category != row["category"] for t in targets):
            raise ValueError(f"Curated category mismatch: {name}")
        choices[name] = [index[t] for t in targets]
    ambiguous = [name for name, values in choices.items() if len(values) > 1]
    if np.prod([len(choices[n]) for n in ambiguous]) > 16:
        raise ValueError(
            "Mapping ambiguity exceeds the declared exhaustive sensitivity scope"
        )
    result = []
    for combination in itertools.product(*(choices[n] for n in ambiguous)):
        mapping = {name: values[0] for name, values in choices.items()}
        mapping.update(dict(zip(ambiguous, combination)))
        label = "; ".join(
            f"{name}={metadata.iloc[mapping[name]]['name']}" for name in ambiguous
        )
        result.append((label, mapping))
    return result


def task_only_model(base, tasks, learning_rate=0.05):
    """One 16D control representation per cue; pretrained parameters stay fixed."""
    _, _, models = source_modules()
    biases = base.item_input_to_hub_weights.bias is not None
    model = models.ISCModel(
        device="cpu",
        num_objects=base.num_objects,
        num_output=base.hub_to_output_weights.out_features,
        num_tasks=tasks,
        num_hub_hidden_units=base.item_input_to_hub_weights.out_features,
        num_task_context_units=base.context_input_to_task_context_rep_weights.out_features,
        num_context_dependent_hidden_units=base.num_context_dependent_hidden_units,
        biases=biases,
        lr=learning_rate,
    )
    with torch.no_grad():
        for name, value in base.state_dict().items():
            if name != "context_input_to_task_context_rep_weights.weight":
                model.state_dict()[name].copy_(value)
        model.context_input_to_task_context_rep_weights.weight.copy_(
            base.context_input_to_task_context_rep_weights.weight[:, 33:34].repeat(
                1, tasks
            )
        )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.context_input_to_task_context_rep_weights.weight.requires_grad_(True)
    model.optimizer = torch.optim.Adam(
        [model.context_input_to_task_context_rep_weights.weight], lr=learning_rate
    )
    return model


def control_parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def frozen_state(model):
    return {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if not p.requires_grad
    }


def same_state(left, right):
    return left.keys() == right.keys() and all(
        torch.equal(value, right[name]) for name, value in left.items()
    )


def prepare():
    verify()
    cfg = load_config()
    folder = output()
    folder.mkdir(parents=True, exist_ok=True)
    sources = [
        CONFIG,
        Path(__file__),
        ROOT / cfg["aliases"],
        ROOT / "semantic_retraining/native_isc.py",
        PAPER / "protocol.json",
    ]
    record = dict(
        config=cfg,
        sources={str(p): sha256(p) for p in sources},
        judgment_basis="Investigator authorized practical post-replication judgment; not preregistration",
        no_new_behavioral_thresholds_for_training=True,
    )
    path = folder / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError("Remediation sources changed; use a new version")
    atomic_json(path, record)
    return record


def verify_inputs():
    verify()
    record = json.loads((output() / "protocol.json").read_text())
    for name, h in record["sources"].items():
        if sha256(Path(name)) != h:
            raise ValueError(f"Remediation source changed: {name}")
    return record


def triplets():
    verify_inputs()
    trials = pd.read_csv(SOURCE / "data/leuven_triplets_meanagree.csv")
    meta = pd.read_csv(SOURCE / "data/leuven_size.csv")
    variants = mapping_variants(
        meta, set(trials[["head", "O1", "O2"]].values.flatten())
    )
    atomic_json(
        output() / "mapping_variants.json",
        {
            str(i): dict(label=label, indices=mapping)
            for i, (label, mapping) in enumerate(variants)
        },
    )
    rows = []
    for group in ["released", "fresh"]:
        similarities = []
        for seed in range(10):
            with torch.no_grad():
                h = load_base(group, seed).get_context_independent_reps()
            similarities.append(-squareform(pdist(h, "cosine")))
        for seed, similarity in [
            *enumerate(similarities),
            (-1, np.mean(similarities, axis=0)),
        ]:
            for variant, (label, mapping) in enumerate(variants):
                for _, trial in trials.iterrows():
                    a, b, c = [mapping[trial[k]] for k in ["head", "O1", "O2"]]
                    margin = float(similarity[a, b] - similarity[a, c])
                    prediction = trial.O1 if margin > 0 else trial.O2
                    rows.append(
                        dict(
                            group=group,
                            seed=seed,
                            variant=variant,
                            mapping_label=label,
                            item=trial.tname,
                            type=trial.ttype,
                            head=trial["head"],
                            O1=trial.O1,
                            O2=trial.O2,
                            observed_O1=trial.pChoseO1,
                            majority=trial.Winner,
                            margin=margin,
                            prediction=prediction,
                            correct=int(prediction == trial.Winner),
                        )
                    )
    frame = pd.DataFrame(rows)
    frame.to_csv(output() / "triplet_item_predictions.csv.gz", index=False)
    summary = (
        frame.groupby(["group", "seed", "variant"])
        .agg(items=("item", "size"), agreement=("correct", "mean"))
        .reset_index()
    )
    if not (summary["items"] == 234).all():
        raise ValueError("Incomplete original trials")
    summary.to_csv(output() / "triplet_summary.csv", index=False)
    return summary


def isolated_size_metric(model, indices, seed):
    analysis, _, _ = source_modules()
    saved = np.random.get_state()
    try:
        np.random.seed(seed)
        with torch.no_grad():
            reps = model.get_context_dependent_reps()[1]
        a, b = analysis.cosine_splithalf(*(reps[i] for i in indices), n_sims=1000)
    finally:
        np.random.set_state(saved)
    return dict(within=float(a.mean()), across=float(b.mean()))


def fit_job(job):
    kind, group, seed = job
    verify_inputs()
    cfg = load_config()
    seed_all(cfg["seed_offset"] + seed)
    analysis, data, models = source_modules()
    folder = output() / "models" / kind / group / f"seed_{seed}"
    with run_lock(folder):
        done = folder / "complete.json"
        if done.exists():
            r = json.loads(done.read_text())
            for name, h in r["outputs"].items():
                if sha256(folder / name) != h:
                    raise ValueError("Changed remediation output")
            return r
        if kind == "comparison":
            f = upstream_symbols(
                SOURCE / "data.py",
                [
                    "load_leuven",
                    "make_ohe",
                    "make_input_comparison",
                    "make_training_data_comparison",
                ],
            )
            with chdir(SOURCE):
                x, y = f["make_training_data_comparison"](device="cpu")
            model = models.ISCModel(
                device="cpu",
                num_objects=700,
                biases=cfg["comparison"]["biases"],
                lr=cfg["comparison"]["learning_rate"],
            )
            model.train(
                x,
                y,
                epochs=cfg["comparison"]["epochs"],
                batch_size=cfg["comparison"]["batch_size"],
            )
            with chdir(SOURCE):
                idx = [
                    data.get_item_indices_by_category_and_size(c, s)
                    for c in [["bird", "fish", "mammal", "reptile"], ["instrument"]]
                    for s in ["small", "large"]
                ]
            with torch.no_grad():
                rep = model.get_context_dependent_reps()[33]
            a, b = analysis.cosine_splithalf_paired(
                *(rep[i] for i in idx), *(rep[i + 350] for i in idx), n_sims=10000
            )
            np.savez_compressed(folder / "angles.npz", within=a, across=b)
            result = dict(
                kind=kind,
                group=group,
                seed=seed,
                epochs=cfg["comparison"]["epochs"],
                biases=cfg["comparison"]["biases"],
                within=float(a.mean()),
                across=float(b.mean()),
                directional_p=float((a > b).mean()),
            )
        else:
            base = load_base(group, 0)
            tasks = 5 if kind == "behavior" else 2
            model = task_only_model(base, tasks, cfg["task_control"]["learning_rate"])
            protected = frozen_state(model)
            with torch.no_grad():
                original = base.get_task_context_rep(
                    [torch.zeros(tasks, 350), torch.eye(36)[[33] * tasks]]
                )
                transferred = model.get_task_context_rep(
                    [torch.zeros(tasks, 350), torch.eye(tasks)]
                )
            initialization_error = float((original - transferred).abs().max())
            if initialization_error > 1e-6:
                raise ValueError("Size context initialization mismatch")
            with chdir(SOURCE):
                if kind == "behavior":
                    x, y, sizes, categories, random, blocks = (
                        data.make_behavioral_experiment_training_data(
                            distractor_strength=0.975
                        )
                    )
                else:
                    x, y, *_ = data.make_full_distractor_training_data()
                    if kind == "interleaved":
                        x[1][:, 0] = 0
                        x[1][:, 1] = 1
                    idx = [
                        data.get_item_indices_by_category_and_size(c, s)
                        for c in [["bird", "fish", "mammal", "reptile"], ["instrument"]]
                        for s in ["small", "large"]
                    ]
            curves = []
            if kind != "behavior":
                curves.append(
                    dict(
                        epoch=0,
                        **isolated_size_metric(model, idx, cfg["seed_offset"] + seed),
                    )
                )
            max_epochs = (
                cfg["task_control"]["behavior_max_epochs"]
                if kind == "behavior"
                else cfg["task_control"]["analysis5_epochs"]
            )
            best = float("inf")
            stale = 0
            criterion = False
            for epoch in range(1, max_epochs + 1):
                model.train(x, y, epochs=1, batch_size=64)
                if not same_state(protected, frozen_state(model)):
                    raise ValueError("Pretrained parameters changed")
                if kind != "behavior":
                    curves.append(
                        dict(
                            epoch=epoch,
                            **isolated_size_metric(
                                model, idx, cfg["seed_offset"] + seed + epoch
                            ),
                        )
                    )
                else:
                    with torch.no_grad():
                        probabilities = model(x)
                        error = (probabilities - y)[:, [2541, 2542]].abs().mean(-1)
                    mae = float(error.mean())
                    curves.append(dict(epoch=epoch, size_mae=mae))
                    criterion = mae <= cfg["task_control"]["behavior_target_mae"]
                    if best - mae > cfg["task_control"]["plateau_min_improvement"]:
                        best = mae
                        stale = 0
                    else:
                        stale += 1
                    if criterion or stale >= cfg["task_control"]["plateau_patience"]:
                        break
            pd.DataFrame(curves).to_csv(folder / "learning_curve.csv", index=False)
            result = dict(
                kind=kind,
                group=group,
                seed=seed,
                epochs=epoch,
                trainable_parameters=control_parameter_count(model),
                size_initialization_error=initialization_error,
                frozen_parameters_unchanged=same_state(protected, frozen_state(model)),
                metric_rng_isolated=True,
            )
            if kind == "behavior":
                with torch.no_grad():
                    correct = (
                        (
                            (probabilities[:, 2541] > probabilities[:, 2542])
                            == y[:, 2541]
                        )
                        .float()
                        .numpy()
                    )
                pd.DataFrame(
                    dict(
                        item=np.arange(len(y)),
                        size_mae=error.numpy(),
                        error=1 - correct,
                        small_probability=probabilities[:, 2541].numpy(),
                        large_probability=probabilities[:, 2542].numpy(),
                        size_condition=sizes,
                        cat_condition=categories,
                        rand_condition=random,
                        block_type=blocks,
                    )
                ).to_csv(folder / "item_predictions.csv", index=False)
                result.update(
                    size_mae=mae,
                    criterion_reached=criterion,
                    stop_reason=(
                        "source training MAE"
                        if criterion
                        else (
                            "training-only plateau"
                            if stale >= cfg["task_control"]["plateau_patience"]
                            else "safety cap"
                        )
                    ),
                )
            else:
                result.update(
                    {
                        f"{k}_{position}": curves[index][k]
                        for k in ["within", "across"]
                        for position, index in [("start", 0), ("end", -1)]
                    }
                )
        result["training_fit"] = training_fit_metrics(model, x, y)
        torch.save(model.state_dict(), folder / "checkpoint.pt")
        result["outputs"] = {
            p.name: sha256(p)
            for p in folder.iterdir()
            if p.is_file() and p.name not in [".run.lock", "complete.json"]
        }
        atomic_json(done, result)
        print(f"Remediation {kind} {group} seed{seed} complete", flush=True)
        return result


def train(workers=4):
    seeds = load_config()["seeds"]
    jobs = [("comparison", "matched_bias", s) for s in seeds]
    jobs += [
        (k, g, s)
        for k in ["blocked", "interleaved"]
        for g in ["released", "fresh"]
        for s in seeds
    ]
    jobs += [("behavior", g, s) for g in ["released", "fresh"] for s in seeds]
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        records = list(pool.map(fit_job, jobs))
    atomic_json(output() / "model_summary.json", records)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=["prepare", "triplets", "train", "all"], default="all"
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("Positive workers required")
    if args.stage in ["prepare", "all"]:
        prepare()
    if args.stage in ["triplets", "all"]:
        triplets()
    if args.stage in ["train", "all"]:
        train(args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
