"""Original ISC replication first, then a separately labeled new-data adaptation."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import chdir
from dataclasses import asdict
import json
import multiprocessing
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import torch

from .original_isc import upstream_symbols, original_dataset
from .modeling import ISCModel
from .training_adapter import TaskDataset
from .train_isc import TrainingConfig, prediction_metrics
from .extract_representations import extract, train_run, load_run
from .provenance import atomic_json, code_hashes, digest, validate_output_directory
from .inventory import sha256, load_matrix, matrix_path
from .encoder_ablation import auxiliary_dataset
from .encoder_diagnostics import ROOT, STUDY, verify_original_sources
from .mean_neutral_padding import (
    frozen_snapshot as previous_snapshot,
    DEFAULT_OUTPUT as MEAN_OUTPUT,
    DEFAULT_REPORT as MEAN_REPORT,
)
from .human_registry import (
    DATA,
    UPSTREAM,
    SEMANTIC_ROOT,
    ACTIVE_SOURCES,
    authoritative_embedding,
)
from .human_study import settings
from .transfer_embeddings import train_context, load_context, frozen_embedding

SOURCE = ROOT / "upstream/IntegratedSemanticsControl"
CONFIG = ROOT / "configs/upstream_faithful.json"
VERSION = "isc-upstream-faithful-2"
NATIVE = "original_native"
ADAPTED_PROTOCOL = "isc-upstream-faithful-adapted32-1"


def source_signature(paths):
    return {str(Path(p).resolve()): sha256(Path(p)) for p in paths}


def original_symbols():
    return upstream_symbols(
        SOURCE / "models.py", ["BCEMetric", "TPRMetric", "ISCModel"]
    )


def original_tensors():
    functions = upstream_symbols(
        SOURCE / "data.py",
        ["load_leuven", "make_ohe", "make_input", "make_training_data"],
    )
    with chdir(SOURCE):
        x, y = functions["make_training_data"](device="cpu")
    return x, y, pd.read_csv(SOURCE / "data/leuven_size.csv").name.tolist()


def recover_transfer_indices(original, released):
    original, released = np.asarray(original), np.asarray(released)
    if (
        original.ndim != 2
        or released.ndim != 2
        or original.shape[1] != released.shape[1]
    ):
        raise ValueError("Hub table shape mismatch")
    errors = np.abs(released[:, None, :] - original[None, :, :]).max(axis=2)
    valid = errors <= 1e-6
    if not np.isfinite(errors).all() or not (valid.sum(axis=1) == 1).all():
        raise ValueError(
            "Every released row requires one numerically verified original source row"
        )
    indices = errors.argmin(axis=1)
    return indices, errors[np.arange(len(released)), indices]


def faithful_settings():
    return TrainingConfig(
        max_epochs=30,
        batch_size=64,
        learning_rate=0.05,
        biases=True,
        stopping="fixed_budget",
        max_seconds=3600,
        device="cpu",
    )


def adapted_dataset(matrix, assignments, crosswalk, original_auxiliary):
    return auxiliary_dataset(
        matrix, assignments, crosswalk, original_auxiliary, shuffle=False
    )


def snapshot():
    values = previous_snapshot()
    for root in [
        MEAN_OUTPUT,
        MEAN_REPORT,
        ROOT / "artifacts/semantic_retraining_upstream_faithful_20261122",
    ]:
        values.update(
            {
                str(p): sha256(p)
                for p in root.rglob("*")
                if p.is_file() and p.name != ".run.lock"
            }
        )
    return values


def load_config(path=CONFIG):
    c = json.loads(Path(path).read_text())
    if (
        c["version"] != VERSION
        or c.get("reference_semantic_seed") != 0
        or c["original_seeds"] != list(range(10))
        or c["downstream_seeds"] != list(range(4))
        or c["semantic_training"]
        != {"epochs": 30, "batch_size": 64, "learning_rate": 0.05, "biases": True}
        or c["rsa_bootstrap_draws"] != 10000
        or c["rsa_absolute_tolerance"] != 0.05
    ):
        raise ValueError(
            "Frozen upstream-faithful reference design changed; use a new version"
        )
    return c


def check_sources(output):
    record = json.loads((Path(output) / "protocol.json").read_text())
    for path, h in record["sources"].items():
        if sha256(Path(path)) != h:
            raise ValueError(f"Frozen source changed: {path}")
    return record


def imported_native_source(config):
    """Adopt completed native-only fits; preserve their actual execution source."""
    if not config.get("native_fit_source"):
        return None
    root = ROOT / config["native_fit_source"]
    protocol = json.loads((root / "protocol.json").read_text())
    if (
        protocol["version"] != "isc-upstream-faithful-1"
        or protocol["config"]["semantic_training"] != config["semantic_training"]
    ):
        raise ValueError(
            "Native source is not the identical frozen original training design"
        )
    replacements = {
        str(Path(__file__)): root / "execution_source/upstream_faithful.py",
        str(CONFIG): root / "execution_source/upstream_faithful.json",
    }
    for p, h in protocol["sources"].items():
        candidate = replacements.get(p, Path(p))
        if sha256(candidate) != h:
            raise ValueError(f"Native execution source changed: {candidate}")
    return root


def prepare(config):
    output = ROOT / config["output_directory"]
    validate_output_directory(output)
    if (
        output.exists()
        and any(output.iterdir())
        and not (output / "protocol.json").exists()
    ):
        raise ValueError("Use a new versioned output namespace")
    verify_original_sources()
    from .human_study import require_baseline

    require_baseline(STUDY)
    imported = imported_native_source(config)
    sources = source_signature(
        [
            Path(__file__),
            CONFIG,
            *[
                SOURCE / n
                for n in [
                    "models.py",
                    "data.py",
                    "analysis.py",
                    "Simulations.ipynb",
                    "data/leuven_size.csv",
                    "data/leuven_rum_nozeroes.ex",
                    "data/object_features_in_context.pkl",
                ]
            ],
            *[SOURCE / "models" / f"csc_model_{s}.torch" for s in range(10)],
            *[UPSTREAM / "models" / f"1and2shot_isc-seed{s}.pt" for s in range(4)],
            *[
                ROOT / "iscci_validation" / n
                for n in [
                    "modeling.py",
                    "training.py",
                    "dataio.py",
                    "behavior.py",
                    "simulations.py",
                ]
            ],
            *[
                SEMANTIC_ROOT / "provisional_mappings" / f"{c}.json"
                for c in ACTIVE_SOURCES
            ],
            *[matrix_path(ROOT, c) for c in ACTIVE_SOURCES],
        ]
    )
    record = dict(
        version=VERSION,
        config=config,
        sources=sources,
        scope="Ten fresh native ISC fixed30 fits; all four downstream seeds share fresh semantic0, as in the released pipeline; adapted sources only after reference gates pass.",
        deviations=[
            "CPU device and explicit RNG seeds; historical RNG seed unknown",
            "Native ISC definitions executed unchanged without optional plotting imports",
            "Original ISC-CI launcher absent; frozen reconstructed training loop has source graph/loss/update parity",
            "Adapted matrices remain293/currentfeatures/Qwen32; auxiliary metadata only verified266; parser correction retained there",
        ],
        source_rsa_implementation="Unedited original notebook Analysis2 functions; no metric/filtering/sampling fixes",
    )
    path = output / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError("Protocol/source changed; do not overwrite prior experiments")
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(path, record)
    if imported is not None:
        atomic_json(
            output / "native_source_provenance.json",
            dict(
                source=str(imported),
                protocol_sha256=sha256(imported / "protocol.json"),
                explanation="The same completed original fixed30 fits and Analysis2 are adopted without retraining; downstream seed binding corrected BEFORE downstream fitting or behavioral results.",
                execution_archive=source_signature(
                    [
                        imported / "execution_source/upstream_faithful.py",
                        imported / "execution_source/upstream_faithful.json",
                    ]
                ),
            ),
        )
    before = snapshot()
    p = output / "preservation_initial.json"
    if p.exists() and json.loads(p.read_text()) != before:
        raise ValueError("Earlier scientific artifacts changed")
    atomic_json(p, before)
    x, y, names = original_tensors()
    adapter = original_dataset(SOURCE, corrected=False)
    for start in range(0, len(adapter), 256):
        ix = np.arange(start, min(start + 256, len(adapter)))
        for a, b in zip(adapter.inputs(ix), x):
            if not torch.equal(a, b[ix]):
                raise ValueError("Original loader inputs differ")
        if not torch.equal(adapter.targets(ix), y[ix]):
            raise ValueError("Original loader targets differ")
    model = ISCModel(350, 2896, 36, biases=True)
    model.load_state_dict(
        torch.load(
            SOURCE / "models/csc_model_0.torch", map_location="cpu", weights_only=True
        )
    )
    original = extract(model, names)
    released, note = authoritative_embedding()
    indices, errors = recover_transfer_indices(original, released)
    human = load_matrix(matrix_path(ROOT, "human"))
    crosswalk = pd.read_csv(STUDY / "direct/object_crosswalk.csv")
    known = crosswalk[crosswalk.matched]
    if not np.array_equal(
        indices[known.current_index.astype(int)], known.original_index.astype(int)
    ):
        raise ValueError("Tensor mapping contradicts verified266 metadata crosswalk")
    mapping = pd.DataFrame(
        dict(
            current_object=human.index,
            current_index=np.arange(293),
            original_object=np.array(names)[indices],
            original_index=indices,
            max_absolute_error=errors,
        )
    )
    mapping.to_csv(output / "original_transfer_mapping.csv", index=False)
    atomic_json(
        output / "data_audit.json",
        dict(
            original_rows=len(y),
            objects=350,
            tasks=36,
            outputs=2896,
            zero_target_rows=int((y.sum(1) == 0).sum()),
            adapter_matches_every_original_row=True,
            transfer_rows=len(indices),
            unique_source_rows=len(np.unique(indices)),
            policy="Original numeric tensor provenance only; does NOT approve semantic aliases or extend auxiliary metadata",
        ),
    )
    return output


def _verify_manifest(directory):
    m = json.loads((Path(directory) / "manifest.json").read_text())
    if not m.get("complete"):
        raise ValueError(f"Incomplete fit: {directory}")
    for n, h in m["outputs"].items():
        if sha256(Path(directory) / n) != h:
            raise ValueError(f"Changed fit: {directory}/{n}")
    return m


def native_job(output, seed):
    torch.set_num_threads(1)
    output = Path(output)
    protocol = check_sources(output)
    directory = output / "semantic_models" / NATIVE / f"seed_{seed}"
    signature = dict(
        condition=NATIVE,
        seed=seed,
        protocol_sha256=sha256(output / "protocol.json"),
        training=faithful_settings().__dict__,
    )
    if (directory / "manifest.json").exists():
        old = _verify_manifest(directory)
        if old["signature"] != signature:
            raise ValueError("Native resume signature changed")
        return
    imported = imported_native_source(protocol["config"])
    if imported is not None:
        source = imported / "semantic_models" / NATIVE / f"seed_{seed}"
        previous = _verify_manifest(source)
        if (
            previous["signature"]["condition"] != NATIVE
            or previous["signature"]["seed"] != seed
            or previous["signature"]["training"] != signature["training"]
        ):
            raise ValueError("Adopted native seed/settings mismatch")
        directory.mkdir(parents=True, exist_ok=True)
        for name in previous["outputs"]:
            shutil.copy2(source / name, directory / name)
        atomic_json(
            directory / "manifest.json",
            dict(
                complete=True,
                signature=signature,
                result=previous["result"],
                outputs=previous["outputs"],
                adopted_from=str(source),
                source_manifest_sha256=sha256(source / "manifest.json"),
                fit_protocol_sha256=previous["signature"]["protocol_sha256"],
                retrained_during_adoption=False,
            ),
        )
        return
    x, y, names = original_tensors()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = original_symbols()["ISCModel"](device="cpu")
    started = time.monotonic()
    model.train(x, y, epochs=30, batch_size=64)
    restored = ISCModel(350, 2896, 36, biases=True)
    restored.load_state_dict(model.state_dict())
    restored.eval()
    adapter = original_dataset(SOURCE, corrected=False)
    metrics = prediction_metrics(restored, adapter, 64)
    result = dict(
        complete=True,
        converged=metrics["max_absolute_error"] < 0.1,
        epochs=30,
        updates=3330,
        elapsed_seconds=time.monotonic() - started,
        metrics=metrics,
        note="Completion is original fixed30, not convergence. Original reversed-argument BCE logging retained but not interpreted as training loss.",
    )
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            state_dict=model.state_dict(),
            object_ids=names,
            model_params=dict(
                num_objects=350, num_output=2896, num_tasks=36, biases=True
            ),
            result=result,
            signature=signature,
        ),
        directory / "checkpoint.pt",
    )
    np.savez_compressed(
        directory / "representations.npz",
        object_ids=np.array(names),
        activations=extract(restored, names),
    )
    atomic_json(
        directory / "native_metrics.json",
        {m.name: [float(v) for v in m.values] for m in model.metrics},
    )
    atomic_json(
        directory / "manifest.json",
        dict(
            complete=True,
            signature=signature,
            result=result,
            outputs={
                n: sha256(directory / n)
                for n in ["checkpoint.pt", "representations.npz", "native_metrics.json"]
            },
        ),
    )
    print(
        f'Original native ISC seed {seed} complete ({result["elapsed_seconds"]:.1f}s)',
        flush=True,
    )


def load_native(output, seed):
    directory = Path(output) / "semantic_models" / NATIVE / f"seed_{seed}"
    _verify_manifest(directory)
    c = torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=False)
    model = ISCModel(**c["model_params"])
    model.load_state_dict(c["state_dict"])
    model.eval()
    return model, c


def reference_semantics(output, downstream_seed):
    if downstream_seed not in range(4):
        raise ValueError("Downstream seed must be0-3")
    return load_native(output, 0)


def pool_jobs(function, jobs, workers):
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [pool.submit(function, *job) for job in jobs]
        for f in futures:
            f.result()


def train_original(output, workers=4):
    check_sources(output)
    pool_jobs(native_job, [(output, s) for s in range(10)], workers)


def rsa_gate(output):
    output = Path(output)
    check_sources(output)
    path = output / "gates/rsa.json"
    if path.exists():
        gate = json.loads(path.read_text())
        for name, h in gate["checkpoint_sha256"].items():
            if sha256(Path(name)) != h:
                raise ValueError("RSA source checkpoint changed")
        return gate
    imported = imported_native_source(check_sources(output)["config"])
    if imported is not None:
        source = imported / "gates/rsa.json"
        draws = imported / "gates/rsa_draws.npz"
        if not source.exists() or not draws.exists():
            raise ValueError(
                "Original native Analysis2 still running; rerun rsa/reference after its outputs finish"
            )
        gate = json.loads(source.read_text())
        for s in range(10):
            old = imported / "semantic_models" / NATIVE / f"seed_{s}" / "checkpoint.pt"
            new = output / "semantic_models" / NATIVE / f"seed_{s}" / "checkpoint.pt"
            if gate["checkpoint_sha256"][str(old)] != sha256(new):
                raise ValueError("RSA adoption changed native weights")
        with np.load(draws) as saved:
            for prefix, key in [("released", "released"), ("native", "fresh")]:
                for metric in ["independent", "dependent"]:
                    a = saved[f"{prefix}_{metric}"]
                    if (
                        a.shape[0] != 10000
                        or not np.isfinite(a).all()
                        or abs(float(a.mean()) - gate[key][f"{metric}_r"]) > 1e-12
                    ):
                        raise ValueError(
                            "Original RSA draws disagree with the reported statistic"
                        )
        gate.update(
            checkpoint_sha256=source_signature(
                [
                    output / "semantic_models" / NATIVE / f"seed_{s}" / "checkpoint.pt"
                    for s in range(10)
                ]
            ),
            adopted_rsa_source=source_signature([source, draws]),
            downstream_semantic_seed_binding=0,
        )
        atomic_json(path, gate)
        shutil.copy2(draws, output / "gates/rsa_draws.npz")
        return gate
    from .provisional_comparison import original_rsa

    released = []
    for seed in range(10):
        m = ISCModel(350, 2896, 36, biases=True)
        m.load_state_dict(
            torch.load(
                SOURCE / "models" / f"csc_model_{seed}.torch",
                map_location="cpu",
                weights_only=True,
            )
        )
        m.eval()
        released.append(m)
    fresh = [load_native(output, s)[0] for s in range(10)]
    r, ra, rb = original_rsa(released, 10000)
    n, na, nb = original_rsa(fresh, 10000)
    differences = {k: abs(n[k] - r[k]) for k in ["independent_r", "dependent_r"]}
    gate = dict(
        passed=all(v <= 0.05 for v in differences.values()),
        released=r,
        fresh=n,
        differences=differences,
        tolerance=0.05,
        checkpoint_sha256=source_signature(
            [
                output / "semantic_models" / NATIVE / f"seed_{s}" / "checkpoint.pt"
                for s in range(10)
            ]
        ),
        scope="Core ISC Analysis2 replication, not proof of full paper equivalence or maximum-error convergence",
    )
    atomic_json(path, gate)
    np.savez_compressed(
        output / "gates/rsa_draws.npz",
        released_independent=ra,
        released_dependent=rb,
        native_independent=na,
        native_dependent=nb,
    )
    return gate


def original_context_job(output, seed):
    torch.set_num_threads(1)
    output = Path(output)
    check_sources(output)
    gate = json.loads((output / "gates/rsa.json").read_text())
    if not gate["passed"]:
        raise ValueError("ISC RSA gate failed; no downstream reconstruction")
    model, c = reference_semantics(output, seed)
    mapping = pd.read_csv(output / "original_transfer_mapping.csv")
    matrix = load_matrix(matrix_path(ROOT, "human"))
    values = extract(model, c["object_ids"])[mapping.original_index.to_numpy(int)]
    directory = output / "downstream_models" / NATIVE / f"seed_{seed}"
    return train_context(
        matrix,
        values,
        list(matrix.index),
        NATIVE,
        "human",
        seed,
        directory,
        dict(
            stage1_checkpoint_sha256=sha256(
                output / "semantic_models" / NATIVE / "seed_0" / "checkpoint.pt"
            ),
            numeric_mapping_sha256=sha256(output / "original_transfer_mapping.csv"),
            source="fresh native ISC, no released hub initialization",
            semantic_seed=0,
            downstream_seed=seed,
            reference_only=True,
        ),
        resume=True,
    )


def _evaluate_one(output, label, seed, directory, model, names, path):
    from iscci_validation.behavior import load_tasks
    from iscci_validation.behavior_fidelity import item_fidelity
    from run_human_behavior_validation import run_predictions

    tasks = load_tasks(DATA)
    checks = item_fidelity(model, tasks, names, UPSTREAM, 1e-5)
    if not checks.passed.all():
        raise ValueError("Original scorer parity failed")
    directory.mkdir(parents=True, exist_ok=True)
    checks["condition"], checks["seed"] = label, seed
    checks.to_csv(directory / f"scorer_parity_{label}_seed_{seed}.csv", index=False)
    run_predictions(model, label, seed, tasks, names, settings(), directory, path)
    return pd.concat(
        [
            pd.read_csv(
                directory / "per_model" / f"{label}_seed_{seed}" / f"{t}_items.csv",
                low_memory=False,
            )
            for t in tasks
        ],
        ignore_index=True,
    )


def reference_evaluation(output, workers=4):
    output = Path(output)
    check_sources(output)
    from evaluate_validation import released_model
    from run_human_behavior_validation import simple_metrics
    from iscci_validation.behavior_fidelity import fidelity_gate
    from .human_evaluation import _statistics_table, behavior_coverage
    from iscci_validation.behavior import load_tasks

    frames = []
    matrix = load_matrix(matrix_path(ROOT, "human"))
    mapping = pd.read_csv(output / "original_transfer_mapping.csv")
    destination = output / "reference_evaluation"
    destination.mkdir(parents=True, exist_ok=True)
    for seed in range(4):
        path = UPSTREAM / "models" / f"1and2shot_isc-seed{seed}.pt"
        frames.append(
            _evaluate_one(
                output,
                "released",
                seed,
                destination,
                released_model(path),
                list(matrix.index),
                path,
            )
        )
        semantic, c = reference_semantics(output, seed)
        values = extract(semantic, c["object_ids"])[
            mapping.original_index.to_numpy(int)
        ]
        directory = output / "downstream_models" / NATIVE / f"seed_{seed}"
        model, _, _ = load_context(
            directory,
            matrix,
            frozen_embedding(values, list(matrix.index), list(matrix.index)),
            expected_identity=dict(
                semantic_source=NATIVE, context_source="human", seed=seed
            ),
        )
        frames.append(
            _evaluate_one(
                output,
                "human",
                seed,
                destination,
                model,
                list(matrix.index),
                directory / "checkpoint.pt",
            )
        )
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(destination / "item_predictions.csv.gz", index=False)
    behavior_coverage(combined, load_tasks(DATA)).to_csv(
        destination / "coverage.csv", index=False
    )
    metrics = simple_metrics(combined)
    metrics.to_csv(destination / "per_seed_statistics.csv", index=False)
    graph = pd.concat(
        [
            pd.read_csv(destination / f"scorer_parity_{label}_seed_{seed}.csv")
            for label in ["released", "human"]
            for seed in range(4)
        ],
        ignore_index=True,
    )
    graph.to_csv(destination / "original_graph_checks.csv", index=False)
    table, gate = fidelity_gate(UPSTREAM, metrics, graph, settings()["fidelity"])
    table.to_csv(destination / "fidelity_checks.csv", index=False)
    gate.update(
        version=VERSION,
        source="freshly retrained native350 ISC -> freshly trained ISC-CI",
        rsa_gate_sha256=sha256(output / "gates/rsa.json"),
        evidence=source_signature(
            [
                destination / "fidelity_checks.csv",
                destination / "per_seed_statistics.csv",
                destination / "coverage.csv",
                destination / "original_graph_checks.csv",
                output / "protocol.json",
                output / "original_transfer_mapping.csv",
            ]
        ),
    )
    atomic_json(output / "gates/reference.json", gate)
    _statistics_table(
        combined,
        destination / "statistics",
        workers,
        2000,
        settings()["analysis"]["seed"],
        [("human", "released")],
    )
    return gate


def require_reference(output):
    output = Path(output)
    gate = json.loads((output / "gates/reference.json").read_text())
    if not gate.get("passed") or gate.get("version") != VERSION:
        raise ValueError(
            "Fresh original end-to-end replication gate failed; adapted training blocked"
        )
    check_sources(output)
    if sha256(output / "gates/rsa.json") != gate["rsa_gate_sha256"]:
        raise ValueError("Original RSA gate changed")
    for path, h in gate["evidence"].items():
        if sha256(Path(path)) != h:
            raise ValueError("Original replication evidence changed")
    return gate


def adapted_semantic_job(output, condition, seed):
    torch.set_num_threads(1)
    output = Path(output)
    require_reference(output)
    matrix = load_matrix(matrix_path(ROOT, condition))
    mapping_path = SEMANTIC_ROOT / "provisional_mappings" / f"{condition}.json"
    mapping = json.loads(mapping_path.read_text())
    if (
        mapping["human_reviewed"] is not False
        or mapping["status"] != "provisional_unreviewed"
    ):
        raise ValueError("Use the frozen Qwen mapping, not invented reviewed status")
    crosswalk = pd.read_csv(STUDY / "direct/object_crosswalk.csv")
    dataset, evidence = adapted_dataset(
        matrix,
        mapping["assignments"],
        crosswalk,
        original_dataset(SOURCE, corrected=True).values[:, 2541:2546],
    )
    directory = output / "semantic_models" / condition / f"seed_{seed}"
    atomic_json(
        output / "adaptation_provenance" / f"{condition}.json",
        dict(
            **evidence,
            human_reviewed=False,
            policy="Original training settings and auxiliary tasks; current frozen293/matrix/full-target/Qwen32 differences explicit",
            reference_gate_sha256=sha256(output / "gates/reference.json"),
        ),
    )
    return train_run(
        dataset,
        condition,
        seed,
        faithful_settings(),
        directory,
        mapping["taxonomy_sha256"],
        sha256(mapping_path),
        resume=True,
        protocol=ADAPTED_PROTOCOL,
    )


def adapted_context_job(output, condition, seed):
    torch.set_num_threads(1)
    output = Path(output)
    require_reference(output)
    directory = output / "semantic_models" / condition / f"seed_{seed}"
    model, c, _ = load_run(directory, allowed_protocols={ADAPTED_PROTOCOL})
    matrix = load_matrix(matrix_path(ROOT, condition))
    return train_context(
        matrix,
        extract(model, c["object_ids"]),
        c["object_ids"],
        f"faithful_{condition}",
        condition,
        seed,
        output / "downstream_models" / condition / f"seed_{seed}",
        dict(
            stage1_checkpoint_sha256=sha256(directory / "checkpoint.pt"),
            label_review_status="provisional_unreviewed",
            profile=VERSION,
        ),
        resume=True,
    )


def adapted_evaluation(output, conditions, workers):
    output = Path(output)
    require_reference(output)
    from .human_evaluation import _statistics_table, behavior_coverage
    from iscci_validation.behavior import load_tasks

    frames = []
    destination = output / "adapted_evaluation"
    destination.mkdir(exist_ok=True)
    for condition in conditions:
        for seed in range(4):
            semantic, c, _ = load_run(
                output / "semantic_models" / condition / f"seed_{seed}",
                allowed_protocols={ADAPTED_PROTOCOL},
            )
            matrix = load_matrix(matrix_path(ROOT, condition))
            values = extract(semantic, c["object_ids"])
            directory = output / "downstream_models" / condition / f"seed_{seed}"
            model, _, _ = load_context(
                directory,
                matrix,
                frozen_embedding(values, c["object_ids"], list(matrix.index)),
                expected_identity=dict(
                    semantic_source=f"faithful_{condition}",
                    context_source=condition,
                    seed=seed,
                ),
            )
            frames.append(
                _evaluate_one(
                    output,
                    f"faithful_{condition}",
                    seed,
                    destination,
                    model,
                    list(matrix.index),
                    directory / "checkpoint.pt",
                )
            )
    original = pd.read_csv(
        output / "reference_evaluation/item_predictions.csv.gz", low_memory=False
    )
    original["condition"] = original.condition.replace(
        {"human": "fresh_original", "released": "released_reference"}
    )
    combined = pd.concat([original, *frames], ignore_index=True)
    combined.to_csv(destination / "item_predictions.csv.gz", index=False)
    behavior_coverage(combined, load_tasks(DATA)).to_csv(
        destination / "coverage.csv", index=False
    )
    pairs = [(f"faithful_{c}", "fresh_original") for c in conditions] + [
        (f"faithful_{c}", "released_reference") for c in conditions
    ]
    _statistics_table(
        combined,
        destination / "statistics",
        workers,
        2000,
        settings()["analysis"]["seed"],
        pairs,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument(
        "--stage",
        choices=["prepare", "original", "rsa", "reference", "adapted", "report", "all"],
        default="all",
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--conditions", nargs="+", choices=ACTIVE_SOURCES, default=["human"])
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if args.workers < 1:
        p.error("Positive worker count required")
    config = load_config(args.config)
    output = ROOT / config["output_directory"]
    if args.dry_run:
        print(
            json.dumps(
                dict(
                    profile=VERSION,
                    original_semantic_fits=10,
                    fresh_original_downstream=4,
                    adapted_conditions=args.conditions,
                    adapted_semantic_fits=4 * len(args.conditions),
                    adapted_downstream_fits=4 * len(args.conditions),
                    training_executed=False,
                    original_reference_required_before_adaptation=True,
                )
            )
        )
        return 0
    if args.stage in ["prepare", "all"]:
        prepare(config)
    if args.stage in ["original", "all"]:
        train_original(output, args.workers)
    if args.stage in ["rsa", "all"]:
        gate = rsa_gate(output)
        if not gate["passed"]:
            from .upstream_faithful_report import report

            report(config)
            raise ValueError(
                "Original ISC core RSA did not replicate within frozen tolerance; no adapted training"
            )
    if args.stage in ["reference", "all"]:
        pool_jobs(original_context_job, [(output, s) for s in range(4)], args.workers)
        gate = reference_evaluation(output, args.workers)
        if not gate["passed"]:
            from .upstream_faithful_report import report

            report(config)
            raise ValueError(
                "Fresh original end-to-end replication failed; adapted conditions blocked without tuning"
            )
    if args.stage in ["adapted", "all"]:
        require_reference(output)
        jobs = [(output, c, s) for c in args.conditions for s in range(4)]
        pool_jobs(adapted_semantic_job, jobs, args.workers)
        pool_jobs(adapted_context_job, jobs, args.workers)
        adapted_evaluation(output, args.conditions, args.workers)
    if args.stage in ["report", "all"]:
        from .upstream_faithful_report import report

        report(config)
    return 0
