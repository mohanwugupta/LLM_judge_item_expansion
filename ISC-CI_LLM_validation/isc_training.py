"""Primary ISC workflow: original trainer, original reference, explicit new-data adapter."""

import argparse
from contextlib import chdir
from functools import lru_cache
import importlib
import json
from pathlib import Path
import platform
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from semantic_retraining.inventory import (
    CONDITIONS,
    load_matrix,
    matrix_path,
    sha256 as sha,
)
from semantic_retraining.classify_features import retained_labels
from semantic_retraining.native_isc import (
    adapted_patterns,
    classified_records,
    label_coverage,
    training_fit_metrics,
)
from semantic_retraining.original_isc import original_dataset
from semantic_retraining.provenance import atomic_json, digest, run_lock

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "upstream/IntegratedSemanticsControl"
CONFIG = ROOT / "configs/isc_training.json"
RECIPE = dict(
    epochs=30,
    batch_size=64,
    learning_rate=0.05,
    biases=True,
    hub=64,
    task=16,
    dependent=128,
)
DEFERRED = {"v4_ensemble_locked_v2", "v4_ensemble_calibrated"}


def load_config():
    config = json.loads(CONFIG.read_text())
    if (
        config["version"] != "isc-original-engine-1"
        or config["reference_seeds"] != list(range(10))
        or config["seeds"] != list(range(4))
        or set(config["conditions"]) != set(CONDITIONS) - DEFERRED
    ):
        raise ValueError("Frozen primary cohort changed; create a new protocol version")
    return config


def verify_hashes(values):
    for name, expected in values.items():
        if sha(Path(name)) != expected:
            raise ValueError(f"ISC input or result changed: {name}")


@lru_cache(None)
def original_modules():
    config = load_config()
    verify_hashes(
        {str(SOURCE / name): value for name, value in config["upstream_sha256"].items()}
    )
    # Ordinary original imports, never extracted definitions or replacement models.
    sys.path.insert(0, str(SOURCE))
    modules = {}
    for name in ["utils", "data", "analysis", "models"]:
        existing = sys.modules.get(name)
        if (
            existing is not None
            and Path(existing.__file__).resolve() != SOURCE / f"{name}.py"
        ):
            raise ValueError(
                f"Module {name} is shadowed; run this CLI in a fresh process"
            )
        module = importlib.import_module(name)
        if Path(module.__file__).resolve() != SOURCE / f"{name}.py":
            raise ValueError(f"Wrong original module: {name}")
        modules[name] = module
    return SimpleNamespace(**modules)


def fit(x, y, seed, epochs=30):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = original_modules().models.ISCModel(
        device="cpu",
        num_objects=x[0].shape[1],
        num_output=y.shape[1],
        num_tasks=x[1].shape[1],
        num_hub_hidden_units=64,
        num_task_context_units=16,
        num_context_dependent_hidden_units=128,
        biases=True,
        lr=0.05,
    )
    model.train(x, y, epochs=epochs, batch_size=64)
    return model


def freeze(path, record):
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError(f"Protocol changed at {path}; use a new --output-dir")
    atomic_json(path, record)
    return record


def prepare_reference(output):
    config = load_config()
    original_modules()
    paths = [SOURCE / name for name in config["upstream_sha256"]]
    paths += [SOURCE / f"models/csc_model_{s}.torch" for s in range(10)]
    paths += [Path(__file__), CONFIG]
    record = dict(
        version=config["version"],
        recipe=RECIPE,
        condition="original_human",
        reference_seeds=config["reference_seeds"],
        seed_policy="Independent explicitly recorded Torch/NumPy seeds; historical seeds unavailable",
        targets="Literal original loader, including historical final-ID omission",
        sources={str(p): sha(p) for p in paths},
    )
    return freeze(output / "reference_protocol.json", record)


def prepared_reference(output):
    record = json.loads((output / "reference_protocol.json").read_text())
    verify_hashes(record["sources"])
    return record


def prepare(output):
    reference = prepare_reference(output)
    config = load_config()
    records, classification = classified_records(config)
    matrices, catalog = {}, {}
    order = None
    for condition in config["conditions"]:
        path = matrix_path(ROOT, condition)
        matrix = load_matrix(path, order)
        order = list(matrix.index)
        if matrix.shape != (293, CONDITIONS[condition]):
            raise ValueError(f"Changed matrix dimensions: {condition}")
        matrices[condition] = dict(path=str(path), sha256=sha(path))
        catalog[condition] = retained_labels(ROOT, condition, list(matrix.columns))
    inputs = [
        ROOT / config["crosswalk"],
        ROOT / config["label_archive"],
        ROOT / config["taxonomy"],
    ]
    inputs += [
        ROOT / "semantic_retraining" / name
        for name in [
            "native_isc.py",
            "training_adapter.py",
            "original_isc.py",
            "classify_features.py",
            "classification_r2.py",
        ]
    ]
    signature = dict(
        reference=digest(reference),
        classification=digest(classification),
        matrices=matrices,
        catalog=digest(catalog),
        sources={str(p): sha(p) for p in inputs},
    )
    freeze(output / "inputs_protocol.json", signature)
    freeze(output / "catalog.json", catalog)
    coverage = label_coverage(catalog, records)
    freeze(output / "label_coverage.json", coverage)
    return signature


def prepared(output):
    reference = prepared_reference(output)
    record = json.loads((output / "inputs_protocol.json").read_text())
    verify_hashes(record["sources"])
    verify_hashes({r["path"]: r["sha256"] for r in record["matrices"].values()})
    if record["reference"] != digest(reference) or record["catalog"] != digest(
        json.loads((output / "catalog.json").read_text())
    ):
        raise ValueError("ISC prepared inputs changed")
    return record


def completed(folder, signature):
    path = folder / "manifest.json"
    if not path.exists():
        return False
    record = json.loads(path.read_text())
    if record["signature"] != signature:
        raise ValueError("ISC run signature differs")
    if not record.get("complete"):
        return False
    verify_hashes({str(folder / name): h for name, h in record["outputs"].items()})
    return True


def train_one(output, condition, seed):
    ref = condition == "original_human"
    protocol = prepared_reference(output) if ref else prepared(output)
    signature = digest(dict(condition=condition, seed=seed, protocol=digest(protocol)))
    folder = output / "models" / condition / f"seed_{seed}"
    with run_lock(folder):
        if completed(folder, signature):
            print(f"Verified existing {condition} seed {seed}", flush=True)
            return
        atomic_json(folder / "manifest.json", dict(complete=False, signature=signature))
        if ref:
            with chdir(SOURCE):
                x, y = original_modules().data.make_training_data(device="cpu")
            if y.shape != (7057, 2896):
                raise ValueError("Original human patterns changed")
            objects = pd.read_csv(SOURCE / "data/leuven_size.csv").name.tolist()
            features = list(map(str, range(2896)))
        else:
            require_reference(output)
            config = load_config()
            records, _ = classified_records(config)
            labels = json.loads((output / "catalog.json").read_text())[condition]
            coverage = label_coverage({condition: labels}, records)[condition]
            if not coverage["complete"]:
                raise ValueError(f"Missing Qwen labels: {condition}")
            matrix = load_matrix(matrix_path(ROOT, condition))
            dataset = adapted_patterns(
                matrix,
                {f: records[t]["task_id"] for f, t in labels.items()},
                pd.read_csv(ROOT / config["crosswalk"]),
                original_dataset(SOURCE).values[:, 2541:2546],
            )
            indices = np.arange(len(dataset))
            x, y = dataset.inputs(indices), dataset.targets(indices)
            objects, features = dataset.object_ids, dataset.feature_ids
        model = fit(x, y, seed)
        torch.save(model.state_dict(), folder / "checkpoint.pt")
        np.savez_compressed(
            folder / "representations.npz",
            object_ids=np.array(objects),
            activations=model.get_context_independent_reps(),
        )
        result = dict(
            condition=condition,
            seed=seed,
            examples=len(y),
            updates=30 * ((len(y) + 63) // 64),
            objects=len(objects),
            outputs=len(features),
            tasks=model.num_tasks,
            recipe=RECIPE,
            training_fit=training_fit_metrics(model, x, y),
            original_class_file=str(SOURCE / "models.py"),
        )
        atomic_json(
            folder / "manifest.json",
            dict(
                complete=True,
                signature=signature,
                result=result,
                object_ids=objects,
                feature_ids=features,
                outputs={
                    name: sha(folder / name)
                    for name in ["checkpoint.pt", "representations.npz"]
                },
            ),
        )
        print(f"Trained {condition} seed {seed}: {len(y)} rows, 30 epochs", flush=True)


def load_model(path):
    model = original_modules().models.ISCModel(device="cpu")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


def replicate(output):
    prepared_reference(output)
    modules = original_modules()
    import numba

    numba.set_num_threads(1)

    @numba.njit
    def seed_bootstrap(seed):
        np.random.seed(seed)

    with chdir(SOURCE):
        features = modules.data.load_feature_reps()
    feature_sim = modules.analysis.calculate_similarity_matrix(
        features, method="correlation"
    )
    contexts, objects, lengths = modules.analysis.filter_nan_similarity(
        features[:-1], feature_sim[:-1]
    )
    summaries, draws, sources = {}, {}, {}
    for group in ["released", "fresh"]:
        paths = [
            (
                SOURCE / f"models/csc_model_{s}.torch"
                if group == "released"
                else output / f"models/original_human/seed_{s}/checkpoint.pt"
            )
            for s in range(10)
        ]
        independent, dependent = [], []
        for path in paths:
            sources[str(path)] = sha(path)
            model = load_model(path)
            independent.append(
                modules.analysis.calculate_similarity_matrix(
                    model.get_context_independent_reps()
                )
            )
            dependent.append(
                modules.analysis.calculate_similarity_matrix(
                    model.get_context_dependent_reps()
                )
            )
        seed_bootstrap(20261122)
        a, b = modules.analysis.fast_rsa_bootstrap(
            feature_sim[contexts],
            np.repeat(np.mean(independent, axis=0)[None, :], len(contexts), axis=0),
            np.mean(dependent, axis=0)[contexts],
            objects,
            lengths,
            n_sims=10000,
        )
        summaries[group] = dict(
            independent_r=float(a.mean()), dependent_r=float(b.mean())
        )
        draws[group + "_independent"], draws[group + "_dependent"] = a, b
    np.savez_compressed(output / "reference_rsa_draws.npz", **draws)
    sources[str(output / "reference_rsa_draws.npz")] = sha(
        output / "reference_rsa_draws.npz"
    )
    sources[str(output / "reference_protocol.json")] = sha(
        output / "reference_protocol.json"
    )
    passed = all(
        np.isfinite(summaries[g][m]) for g in summaries for m in summaries[g]
    ) and all(
        abs(summaries["fresh"][m] - summaries["released"][m]) <= 0.05
        for m in summaries["fresh"]
    )
    gate = dict(
        passed=passed,
        scope="original ISC core RSA",
        tolerance=0.05,
        **summaries,
        sources=sources,
        caveat="Not full-paper behavioral equivalence; see ISC_CLEANROOM_AUDIT.md",
    )
    atomic_json(output / "reference_replication.json", gate)
    return gate


def require_reference(output):
    prepared_reference(output)
    gate = json.loads((output / "reference_replication.json").read_text())
    if not gate.get("passed") or gate.get("scope") != "original ISC core RSA":
        raise ValueError("Run and verify the original-human reference first")
    verify_hashes(gate["sources"])
    return gate


def report(output):
    gate = require_reference(output)
    rows = []
    for path in (output / "models").glob("*/seed_*/manifest.json"):
        row = json.loads(path.read_text())
        if not completed(path.parent, row["signature"]):
            continue
        result = row["result"]
        rows.append(
            {
                k: result[k]
                for k in [
                    "condition",
                    "seed",
                    "examples",
                    "updates",
                    "objects",
                    "outputs",
                    "tasks",
                ]
            }
            | result["training_fit"]
        )
    pd.DataFrame(rows).to_csv(output / "training_summary.csv", index=False)
    summary = (
        pd.DataFrame(rows)
        .groupby("condition")[["bce", "positive_recall", "max_absolute_error"]]
        .agg(["mean", "std", "count"])
    )
    summary.to_csv(output / "training_summary_by_condition.csv")
    atomic_json(
        output / "status.json",
        dict(
            reference=gate,
            models=len(rows),
            recipe=RECIPE,
            deferred=sorted(DEFERRED),
            downstream_training=False,
            environment=dict(
                python=platform.python_version(),
                torch=torch.__version__,
                numpy=np.__version__,
                pandas=pd.__version__,
            ),
        ),
    )
    print(f"ISC-only report: {len(rows)} model records in {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=[
            "plan",
            "prepare",
            "reference",
            "replicate",
            "train",
            "report",
            "smoke",
            "all",
        ],
        default="plan",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--allow-unreviewed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config = load_config()
    output = (args.output_dir or ROOT / config["output_directory"]).resolve()
    if ROOT in output.parents and not (
        ROOT / "artifacts" in output.parents and output.name.startswith("isc_training_")
    ):
        parser.error(
            "Use a new artifacts/isc_training_* directory, not a historical run"
        )
    conditions = args.conditions or config["conditions"]
    if set(conditions) - set(config["conditions"]):
        parser.error("Unknown/deferred condition")
    seeds = config["reference_seeds"] if args.stage == "reference" else config["seeds"]
    if args.seed is not None and args.seed not in seeds:
        parser.error("Seed outside the frozen cohort")
    if args.seed is not None:
        seeds = [args.seed]
    if args.stage == "plan" or args.dry_run:
        print(
            json.dumps(
                dict(
                    recipe=RECIPE,
                    reference_seeds=config["reference_seeds"],
                    seeds=seeds,
                    conditions=conditions,
                    deferred=sorted(DEFERRED),
                    output=str(output),
                    engine=str(SOURCE / "models.py"),
                    training_executed=False,
                    downstream_training=False,
                ),
                indent=2,
            )
        )
        return 0
    if args.stage in ["train", "all"] and not args.allow_unreviewed:
        parser.error(
            "Qwen annotations remain unreviewed; pass --allow-unreviewed explicitly"
        )
    if args.stage == "smoke":
        fit([torch.eye(2), torch.eye(2)], torch.eye(2), 0, epochs=1)
        print(
            json.dumps(
                dict(
                    passed=True, diagnostic_only=True, production_models_modified=False
                )
            )
        )
        return 0
    if args.stage in ["reference", "all"]:
        prepare_reference(output)
        for seed in (config["reference_seeds"] if args.stage == "all" else seeds):
            train_one(output, "original_human", seed)
        if args.stage == "all" or args.seed is None:
            gate = replicate(output)
            if not gate["passed"]:
                raise ValueError("Original ISC core RSA did not pass")
    if args.stage in ["prepare", "all"]:
        prepare(output)
    if args.stage == "replicate":
        if not replicate(output)["passed"]:
            return 2
    if args.stage in ["train", "all"]:
        require_reference(output)
        if not (output / "inputs_protocol.json").exists():
            prepare(output)
        for condition in conditions:
            for seed in seeds:
                train_one(output, condition, seed)
    if args.stage in ["report", "all"]:
        report(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
