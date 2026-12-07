"""ISC only: original training engine, explicit data adapter, no downstream stage."""

import argparse
from contextlib import chdir
import json
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .classify_features import retained_labels
from .inventory import CONDITIONS, load_matrix, matrix_path, sha256
from .original_isc import original_dataset, upstream_symbols
from .provenance import atomic_json, digest, run_lock, validate_output_directory
from .taxonomy import load_taxonomy, taxonomy_hash
from .training_adapter import TaskDataset

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "upstream/IntegratedSemanticsControl"
CONFIG = ROOT / "configs/isc_native.json"
DEFERRED = ("v4_ensemble_locked_v2", "v4_ensemble_calibrated")
VERSION = "isc-native-only-1"


def load_config(path=CONFIG):
    config = json.loads(Path(path).read_text())
    if (
        config["version"] != VERSION
        or config["reference_seeds"] != list(range(10))
        or config["seeds"] != list(range(4))
        or config["conditions"] != [c for c in CONDITIONS if c not in DEFERRED]
    ):
        raise ValueError("Frozen ISC-only cohort changed; use a new version")
    validate_output_directory(ROOT / config["output_directory"])
    return config


def original_patterns():
    symbols = upstream_symbols(
        SOURCE / "data.py",
        ["load_leuven", "make_ohe", "make_input", "make_training_data"],
    )
    with chdir(SOURCE):
        x, y = symbols["make_training_data"](device="cpu")
    return x, y, pd.read_csv(SOURCE / "data/leuven_size.csv").name.tolist()


def fit_native(x, y, seed, epochs=30):
    """Execute the unmodified original constructor and training method."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    symbols = upstream_symbols(
        SOURCE / "models.py", ["BCEMetric", "TPRMetric", "ISCModel"]
    )
    model = symbols["ISCModel"](
        num_objects=x[0].shape[1],
        num_output=y.shape[1],
        num_tasks=x[1].shape[1],
        device="cpu",
        biases=True,
        lr=0.05,
    )
    model.train(x, y, epochs=epochs, batch_size=64)
    return model


@torch.no_grad()
def training_fit_metrics(model, x, y):
    total_loss, max_error, recovered, positives = 0.0, 0.0, 0, int(y.sum())
    for start in range(0, len(y), 64):
        target = y[start : start + 64]
        logits = model([v[start : start + 64] for v in x], take_sigmoid=False)
        total_loss += float(
            torch.nn.functional.binary_cross_entropy_with_logits(
                logits, target, reduction="sum"
            )
        )
        max_error = max(max_error, float((logits.sigmoid() - target).abs().max()))
        recovered += int(((logits > 0) & target.bool()).sum())
    return dict(
        bce=total_loss / y.numel(),
        max_absolute_error=max_error,
        positive_recall=recovered / positives if positives else None,
    )


def adapted_patterns(matrix, assignments, crosswalk, original_auxiliary):
    """Complete semantic targets plus original-style, verified-only auxiliaries."""
    known = crosswalk[crosswalk.matched].copy()
    if not known.current_index.is_unique or not known.original_index.is_unique:
        raise ValueError("Ambiguous auxiliary metadata mapping")
    current = known.current_index.astype(int).to_numpy()
    original = known.original_index.astype(int).to_numpy()
    if (
        any(i < 0 or i >= len(matrix) for i in current)
        or list(matrix.index[current]) != known.current_object.tolist()
    ):
        raise ValueError("Auxiliary metadata object order changed")
    source = np.asarray(original_auxiliary)[original]
    if (
        source.shape != (len(current), 5)
        or not np.isin(source, [0, 1]).all()
        or not (source[:, :2].sum(1) == 1).all()
        or not (source[:, 2:].sum(1) == 1).all()
    ):
        raise ValueError("Invalid original auxiliary targets")
    extra = np.zeros((len(matrix), 5 + len(matrix)), dtype=np.int8)
    extra[current, :5] = source
    # Identity is known from the matrix itself; only size/category need crosswalk metadata.
    extra[np.arange(len(matrix)), 5 + np.arange(len(matrix))] = 1
    labels = [
        "__aux_size_small",
        "__aux_size_large",
        "__aux_animal",
        "__aux_instrument",
        "__aux_other",
        *["__aux_name__" + str(n) for n in matrix.index],
    ]
    combined = pd.DataFrame(
        np.column_stack([matrix.values, extra]),
        index=matrix.index,
        columns=[*matrix.columns, *labels],
    )
    mapping = {
        **assignments,
        **dict(zip(labels, [32, 32, 33, 33, 33] + [34] * len(matrix))),
    }
    return TaskDataset(combined, mapping, 35)


def label_coverage(catalog, records):
    result = {}
    for condition, labels in catalog.items():
        texts = set(labels.values())
        present = texts & records.keys()
        for text in present:
            row = records[text]
            if type(row.get("task_id")) is not int or not 0 <= row["task_id"] < 32:
                raise ValueError(f"Invalid task label for {text!r}")
            if (
                row.get("description") != text
                or type(row.get("uncertain")) is not bool
                or type(row.get("out_of_inventory")) is not bool
                or not isinstance(row.get("explanation"), str)
                or not row["explanation"].strip()
                or (row["out_of_inventory"] and not row["uncertain"])
            ):
                raise ValueError(f"Invalid classification evidence for {text!r}")
        missing = sorted(texts - records.keys())
        result[condition] = dict(
            features=len(labels),
            unique_descriptions=len(texts),
            labeled_features=sum(t in records for t in labels.values()),
            missing_descriptions=missing,
            complete=not missing,
            uncertain_descriptions=sum(records[t]["uncertain"] for t in present),
            out_of_inventory=sum(records[t]["out_of_inventory"] for t in present),
            human_reviewed=False,
        )
    return result


def classified_records(config):
    path = ROOT / config["label_archive"]
    if sha256(path) != config["label_archive_sha256"]:
        raise ValueError("Qwen label archive hash changed")
    with tarfile.open(path) as archive:

        def read(name):
            members = [m for m in archive.getmembers() if m.name == name]
            if len(members) != 1 or not members[0].isfile():
                raise ValueError(f"Missing/duplicate archive evidence: {name}")
            return json.load(archive.extractfile(members[0]))

        protocol = read("classification/protocol.json")
        records = read("classification/classified_descriptions.json")
    taxonomy = load_taxonomy(ROOT / config["taxonomy"])
    from .classification_r2 import instruction

    if (
        protocol["taxonomy_sha256"] != taxonomy_hash(taxonomy)
        or protocol["initial_instruction"] != instruction()
        or not protocol["classifier"].get("revision")
    ):
        raise ValueError("Classification taxonomy/prompt/model provenance differs")
    return records, protocol


def prepare_reference(config):
    """Original-human replication has no classification/current-matrix prerequisite."""
    output = ROOT / config["output_directory"]
    originals = [
        SOURCE / p
        for p in [
            "models.py",
            "data.py",
            "utils.py",
            "analysis.py",
            "Simulations.ipynb",
            "data/leuven_size.csv",
            "data/leuven_rum_nozeroes.ex",
            "data/object_features_in_context.pkl",
        ]
    ]
    originals += [SOURCE / "models" / f"csc_model_{s}.torch" for s in range(10)]
    signature = dict(
        version=VERSION,
        original_seeds=config["reference_seeds"],
        sources={
            str(p): sha256(p)
            for p in [
                *originals,
                Path(__file__),
                Path(__file__).with_name("original_isc.py"),
            ]
        },
    )
    path = output / "reference_prepared.json"
    if path.exists() and json.loads(path.read_text()) != signature:
        raise ValueError("Original ISC code/data changed; use a new output namespace")
    atomic_json(path, signature)
    return signature


def prepare(config):
    output = ROOT / config["output_directory"]
    reference = prepare_reference(config)
    records, protocol = classified_records(config)
    catalog, matrices = {}, {}
    order = None
    for condition in config["conditions"]:
        path = matrix_path(ROOT, condition)
        matrix = load_matrix(path, order)
        order = list(matrix.index)
        if matrix.shape != (293, CONDITIONS[condition]):
            raise ValueError(f"Frozen matrix shape changed: {condition}")
        catalog[condition] = retained_labels(ROOT, condition, list(matrix.columns))
        matrices[condition] = dict(
            path=str(path), sha256=sha256(path), shape=list(matrix.shape)
        )
    coverage = label_coverage(catalog, records)
    signature = dict(
        version=VERSION,
        config=config,
        matrices=matrices,
        classification_protocol_sha256=digest(protocol),
        catalog_sha256=digest(catalog),
        reference=reference,
        sources={
            str(p): sha256(p)
            for p in [
                ROOT / config["crosswalk"],
                Path(__file__).with_name("training_adapter.py"),
            ]
        },
    )
    path = output / "prepared.json"
    if path.exists() and json.loads(path.read_text()) != signature:
        raise ValueError("ISC inputs/code changed; use a new output namespace")
    atomic_json(path, signature)
    atomic_json(
        output / "label_coverage.json",
        dict(
            conditions=coverage,
            deferred=list(DEFERRED),
            all_enabled_complete=all(r["complete"] for r in coverage.values()),
            qwen_records=len(records),
            original_reference_requires_qwen_labels=False,
            classification_is_not_human_verification=True,
        ),
    )
    atomic_json(output / "catalog.json", catalog)
    return signature


def verify_prepared(output):
    signature = json.loads((output / "prepared.json").read_text())
    verify_hashes(signature["sources"])
    verify_hashes(signature["reference"]["sources"])
    verify_hashes({r["path"]: r["sha256"] for r in signature["matrices"].values()})
    if (
        digest(json.loads((output / "catalog.json").read_text()))
        != signature["catalog_sha256"]
    ):
        raise ValueError("Prepared feature descriptions changed")
    return signature


def verify_hashes(hashes):
    for name, expected in hashes.items():
        if sha256(Path(name)) != expected:
            raise ValueError(f"ISC evidence changed: {name}")


def completed(directory, signature):
    path = directory / "manifest.json"
    if not path.exists():
        return False
    record = json.loads(path.read_text())
    if record["signature"] != signature:
        raise ValueError("ISC run signature changed")
    if record.get("complete"):
        verify_hashes({str(directory / n): h for n, h in record["outputs"].items()})
        return True
    return False


def save_fit(directory, model, names, features, signature, result):
    torch.save(
        dict(
            state_dict=model.state_dict(),
            object_ids=names,
            feature_ids=features,
            model_params=dict(
                num_objects=len(names),
                num_output=len(features),
                num_tasks=model.num_tasks,
                biases=True,
            ),
            signature=signature,
            result=result,
        ),
        directory / "checkpoint.pt",
    )
    np.savez_compressed(
        directory / "representations.npz",
        object_ids=np.array(names),
        activations=model.get_context_independent_reps(),
    )
    atomic_json(
        directory / "manifest.json",
        dict(
            complete=True,
            signature=signature,
            result=result,
            outputs={
                n: sha256(directory / n)
                for n in ["checkpoint.pt", "representations.npz"]
            },
        ),
    )


def train_one(config, condition, seed):
    output = ROOT / config["output_directory"]
    if condition == "original_human":
        prepared = json.loads((output / "reference_prepared.json").read_text())
        verify_hashes(prepared["sources"])
    else:
        prepared = verify_prepared(output)
    signature = dict(condition=condition, seed=seed, prepared_sha256=digest(prepared))
    directory = output / "models" / condition / f"seed_{seed}"
    with run_lock(directory):
        if completed(directory, signature):
            return
        atomic_json(
            directory / "manifest.json", dict(complete=False, signature=signature)
        )
        if condition == "original_human":
            cache = ROOT / config["reference_cache"]
            cached = cache / "semantic_models/original_native" / f"seed_{seed}"
            if cached.exists():
                if (
                    sha256(cache / "protocol.json")
                    != config["reference_cache_protocol_sha256"]
                ):
                    raise ValueError("Native reference cache provenance changed")
                cached_protocol = json.loads((cache / "protocol.json").read_text())
                for path, expected in cached_protocol["sources"].items():
                    marker = "/upstream/IntegratedSemanticsControl/"
                    if marker in path:
                        verify_hashes(
                            {str(SOURCE / path.split(marker, 1)[1]): expected}
                        )
                old = json.loads((cached / "manifest.json").read_text())
                verify_hashes({str(cached / n): h for n, h in old["outputs"].items()})
                if not old["complete"] or old["signature"]["seed"] != seed:
                    raise ValueError("Native reference cache incomplete/wrong seed")
                training = old["signature"]["training"]
                if (
                    training["max_epochs"] != 30
                    or training["learning_rate"] != 0.05
                    or training["batch_size"] != 64
                    or training["biases"] is not True
                    or old["result"]["updates"] != 3330
                ):
                    raise ValueError("Cached original training procedure differs")
                for name in ["checkpoint.pt", "representations.npz"]:
                    shutil.copy2(cached / name, directory / name)
                atomic_json(
                    directory / "manifest.json",
                    dict(
                        complete=True,
                        signature=signature,
                        result=old["result"],
                        adopted_from=str(cached),
                        source_manifest_sha256=sha256(cached / "manifest.json"),
                        outputs={
                            n: sha256(directory / n)
                            for n in ["checkpoint.pt", "representations.npz"]
                        },
                    ),
                )
                return
            x, y, names = original_patterns()
            features = list(map(str, range(y.shape[1])))
        else:
            require_replication(output)
            records, _ = classified_records(config)
            labels = json.loads((output / "catalog.json").read_text())[condition]
            coverage = label_coverage({condition: labels}, records)[condition]
            if not coverage["complete"]:
                raise ValueError(f"Missing Qwen labels: {condition}")
            matrix = load_matrix(matrix_path(ROOT, condition))
            data = adapted_patterns(
                matrix,
                {f: records[t]["task_id"] for f, t in labels.items()},
                pd.read_csv(ROOT / config["crosswalk"]),
                original_dataset(SOURCE).values[:, 2541:2546],
            )
            rows = np.arange(len(data))
            x, y, names, features = (
                data.inputs(rows),
                data.targets(rows),
                data.object_ids,
                data.feature_ids,
            )
        model = fit_native(x, y, seed)
        result = dict(
            epochs=30,
            updates=30 * ((len(y) + 63) // 64),
            examples=len(y),
            fixed_budget_not_convergence=True,
            optimizer="Adam",
            learning_rate=0.05,
            batch_size=64,
            biases=True,
            task_count=model.num_tasks,
            logged_native_metrics={
                m.name: list(map(float, m.values)) for m in model.metrics
            },
            metric_caveat="Original logged BCE reverses arguments; not the optimized loss",
            metrics=training_fit_metrics(model, x, y),
        )
        save_fit(directory, model, names, features, signature, result)


def require_replication(output):
    gate = json.loads((Path(output) / "replication.json").read_text())
    if not gate.get("passed") or gate.get("scope") != "original ISC core RSA":
        raise ValueError("Original ISC replication failed; adaptation blocked")
    verify_hashes(gate["checkpoint_hashes"])
    verify_hashes(gate["sources"])
    return gate


def replicate(config):
    output = ROOT / config["output_directory"]
    prepared = json.loads((output / "reference_prepared.json").read_text())
    verify_hashes(prepared["sources"])
    files = [
        output / "models/original_human" / f"seed_{s}/checkpoint.pt" for s in range(10)
    ]
    hashes = {str(p): sha256(p) for p in files}
    cache = ROOT / config["reference_cache"]
    cached_gate = cache / "gates/rsa.json"
    if cached_gate.exists():
        original = json.loads(cached_gate.read_text())
        if sha256(cache / "protocol.json") != config["reference_cache_protocol_sha256"]:
            raise ValueError("Cached original replication protocol differs")
        if any(
            original["checkpoint_sha256"].get(
                str(
                    cache
                    / "semantic_models/original_native"
                    / f"seed_{s}/checkpoint.pt"
                )
            )
            != hashes[str(files[s])]
            for s in range(10)
        ):
            raise ValueError("Cached ISC RSA does not describe these ten checkpoints")
        with np.load(cache / "gates/rsa_draws.npz") as draws:
            for prefix, key in [("released", "released"), ("native", "fresh")]:
                for metric in ["independent", "dependent"]:
                    a = draws[f"{prefix}_{metric}"]
                    if (
                        a.shape != (10000, 12)
                        or abs(float(a.mean()) - original[key][f"{metric}_r"]) > 1e-12
                    ):
                        raise ValueError("Cached original RSA draws disagree")
        released, fresh = original["released"], original["fresh"]
        evidence = {
            str(cached_gate): sha256(cached_gate),
            str(cache / "gates/rsa_draws.npz"): sha256(cache / "gates/rsa_draws.npz"),
        }
    else:
        from .provisional_comparison import original_rsa

        symbols = upstream_symbols(
            SOURCE / "models.py", ["BCEMetric", "TPRMetric", "ISCModel"]
        )
        groups = []
        for paths in [
            [SOURCE / "models" / f"csc_model_{s}.torch" for s in range(10)],
            files,
        ]:
            models = []
            for path in paths:
                saved = torch.load(path, map_location="cpu", weights_only=False)
                model = symbols["ISCModel"](device="cpu")
                model.load_state_dict(saved.get("state_dict", saved))
                models.append(model)
            groups.append(original_rsa(models, 10000))
        released, fresh = groups[0][0], groups[1][0]
        np.savez_compressed(
            output / "rsa_draws.npz",
            released_independent=groups[0][1],
            released_dependent=groups[0][2],
            native_independent=groups[1][1],
            native_dependent=groups[1][2],
        )
        evidence = {str(output / "rsa_draws.npz"): sha256(output / "rsa_draws.npz")}
    gate = dict(
        passed=all(
            abs(fresh[k] - released[k]) <= 0.05
            for k in ["independent_r", "dependent_r"]
        ),
        scope="original ISC core RSA",
        released=released,
        fresh=fresh,
        tolerance=0.05,
        checkpoint_hashes=hashes,
        sources={**evidence, **prepared["sources"]},
        caveat="Core RSA only; not every original ISC control/behavioral simulation",
    )
    atomic_json(output / "replication.json", gate)
    return gate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument(
        "--stage",
        choices=["plan", "prepare", "reference", "replicate", "train", "report"],
        default="plan",
    )
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--allow-unreviewed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    output = ROOT / config["output_directory"]
    conditions = args.conditions or config["conditions"]
    if set(conditions) - set(config["conditions"]):
        parser.error("Unknown/deferred condition; full V4 ensembles remain deferred")
    if args.stage == "plan" or args.dry_run:
        print(
            json.dumps(
                dict(
                    version=VERSION,
                    scope="ISC only",
                    conditions=conditions,
                    deferred=list(DEFERRED),
                    original_objects=350,
                    original_semantic_features=2541,
                    original_auxiliary_outputs=355,
                    original_tasks=36,
                    adapted_tasks=35,
                    reference_seeds=config["reference_seeds"],
                    seeds=config["seeds"],
                    epochs=30,
                    batch_size=64,
                    learning_rate=0.05,
                    biases=True,
                    output=str(output),
                    downstream_training=False,
                    training_executed=False,
                ),
                indent=2,
            )
        )
        return 0
    if args.stage == "prepare":
        prepare(config)
    elif args.stage == "reference":
        prepare_reference(config)
        for seed in config["reference_seeds"]:
            train_one(config, "original_human", seed)
    elif args.stage == "replicate":
        gate = replicate(config)
        print(json.dumps(gate, indent=2))
        return 0 if gate["passed"] else 2
    elif args.stage == "train":
        if not args.allow_unreviewed:
            parser.error(
                "Qwen labels are provisional; explicitly pass --allow-unreviewed"
            )
        require_replication(output)
        verify_prepared(output)
        coverage = json.loads((output / "label_coverage.json").read_text())[
            "conditions"
        ]
        if any(not coverage[c]["complete"] for c in conditions):
            parser.error(
                "Missing Qwen labels in the requested cohort; no training started"
            )
        for condition in conditions:
            for seed in config["seeds"]:
                train_one(config, condition, seed)
    elif args.stage == "report":
        from .native_isc_report import report

        report(config)
    print(
        json.dumps(
            dict(stage=args.stage, complete=True, scope="ISC only", output=str(output))
        )
    )
    return 0
