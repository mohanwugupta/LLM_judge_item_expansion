"""Explicit unreviewed exploratory arm; does not create reviewed training gates."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
import multiprocessing
from pathlib import Path
import signal

import torch

from audit_semantic_classification_r2 import inspect_archive, read_archive
from .classification_workflow import prepare as prepare_inventory
from .classify_features import retained_labels
from .extract_representations import train_run
from .gates import preflight, verify_gate, gate_signature, verify_history
from .inventory import inventory, sha256, load_matrix
from .original_isc import original_dataset, ORIGINAL_PROTOCOL, CORRECTED_PROTOCOL
from .provenance import atomic_json, digest, run_lock, validate_output_directory
from .run_crosses import ROOT, load_config, source_cohort
from .taxonomy import load_taxonomy, taxonomy_hash
from .train_isc import TrainingConfig
from .training_adapter import TaskDataset

PROVISIONAL_PROTOCOL = "isc-32-unreviewed-fixed-budget-v1"
PILOT_PROTOCOL = "isc-32-unreviewed-convergence-pilot-v1"
CONVERGENCE_PROTOCOL = "isc-32-unreviewed-convergence-v1"
REFERENCE_CONDITIONS = {
    "og_historical": ORIGINAL_PROTOCOL,
    "og_corrected": CORRECTED_PROTOCOL,
}


def validate_config(config):
    if (
        config.get("protocol")
        not in {PROVISIONAL_PROTOCOL, PILOT_PROTOCOL, CONVERGENCE_PROTOCOL}
        or config.get("allow_unreviewed") is not True
    ):
        raise ValueError("An explicit unreviewed provisional protocol is required")
    if config.get("seeds") != [0, 1, 2, 3]:
        raise ValueError("Use four prespecified seeds")
    if len(config.get("archive_sha256", "")) != 64:
        raise ValueError("Pin the classified archive SHA-256")
    validate_output_directory(ROOT / config["output_directory"])
    return TrainingConfig(
        max_epochs=config["epochs"],
        batch_size=config["batch_size"],
        learning_rate=config["learning_rate"],
        max_seconds=config["max_seconds_per_model"],
        stopping=(
            "fixed_budget"
            if config["protocol"] == PROVISIONAL_PROTOCOL
            else "convergence"
        ),
        device=config.get("device", "cpu"),
    )


def prepare(config, base):
    training = validate_config(config)
    output = ROOT / config["output_directory"]
    taxonomy = load_taxonomy(ROOT / base["taxonomy"])
    source = ROOT / "upstream/IntegratedSemanticsControl"
    archive = ROOT / config["archive"]
    sources = inventory(ROOT)
    catalog = {
        c: retained_labels(ROOT, c, r["feature_ids"]) for c, r in sources.items()
    }
    audit = inspect_archive(
        archive,
        taxonomy,
        source_cohort(base),
        config["archive_sha256"],
        sources,
        catalog,
    )
    if (
        not audit["summary"]["technical_integrity_passed"]
        or not audit["summary"]["classification_complete"]
    ):
        raise ValueError(
            "Provisional permission does not waive source/schema/completeness checks"
        )
    files, _ = read_archive(archive)
    records = json.loads(files["classification/classified_descriptions.json"])
    signature = {
        "config": config,
        "sources": {c: d["file_sha256"] for c, d in sources.items()},
        "taxonomy_sha256": taxonomy_hash(taxonomy),
        "records_sha256": digest(records),
        "original_inputs": {
            str(p.relative_to(ROOT)): sha256(p)
            for p in [
                source / "data/leuven_size.csv",
                source / "data/leuven_rum_nozeroes.ex",
                source / "data/object_features_in_context.pkl",
                source / "models.py",
                source / "data.py",
                source / "analysis.py",
                source / "Simulations.ipynb",
            ]
        },
        "training": asdict(training),
    }
    with run_lock(output / "setup"):
        manifest = output / "setup/manifest.json"
        previous = json.loads(manifest.read_text()) if manifest.exists() else None
        if (
            manifest.exists()
            and json.loads(manifest.read_text())["signature"] != signature
        ):
            raise ValueError("Provisional source/config changed; use a new namespace")
        prepare_inventory(ROOT, output, taxonomy)
        mapping_outputs = {}
        for condition in source_cohort(base):
            labels = catalog[condition]
            row = {
                "condition": condition,
                "assignments": {f: records[t]["task_id"] for f, t in labels.items()},
                "status": "provisional_unreviewed",
                "human_reviewed": False,
                "taxonomy_sha256": taxonomy_hash(taxonomy),
                "matrix_file_sha256": sources[condition]["file_sha256"],
                "archive_sha256": config["archive_sha256"],
                "uncertain_descriptions": [
                    t for t in sorted(set(labels.values())) if records[t]["uncertain"]
                ],
                "policy": "Use the existing classifier task ID without resolving or hiding uncertainty; not a reviewed mapping",
            }
            path = output / "provisional_mappings" / f"{condition}.json"
            if path.exists() and json.loads(path.read_text()) != row:
                raise ValueError("Provisional mapping changed")
            atomic_json(path, row)
            mapping_outputs[str(path.relative_to(output))] = sha256(path)
        reference_checkpoints = {
            str(path.relative_to(ROOT)): sha256(path)
            for path in [
                source / "models" / f"csc_model_{seed}.torch" for seed in range(10)
            ]
        }
        if previous:
            for key, value in [
                ("mapping_outputs", mapping_outputs),
                ("reference_checkpoints", reference_checkpoints),
            ]:
                if key in previous and previous[key] != value:
                    raise ValueError("Prepared provisional/reference artifacts changed")
                if key not in previous and (output / "isc_models").exists():
                    raise ValueError("Cannot upgrade provenance after training started")
        atomic_json(output / "setup/classification_audit.json", audit)
        atomic_json(
            manifest,
            {
                "complete": True,
                "signature": signature,
                "mapping_outputs": mapping_outputs,
                "reference_checkpoints": reference_checkpoints,
                "review_status": config["review_status"],
                "production_training_authorized": False,
                "exploratory_training_authorized": True,
            },
        )
    return output


def train_one(job, config):
    torch.set_num_threads(1)

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}; checkpointing exploratory training")

    signal.signal(signal.SIGTERM, interrupted)
    base = load_config()
    output = ROOT / config["output_directory"]
    settings = validate_config(config)
    taxonomy = load_taxonomy(ROOT / base["taxonomy"])
    condition, seed = job
    if condition in REFERENCE_CONDITIONS:
        dataset = original_dataset(
            ROOT / "upstream/IntegratedSemanticsControl",
            corrected=condition == "og_corrected",
        )
        settings = TrainingConfig(**{**asdict(settings), "biases": True})
        classification_hash = digest(dataset.exposure())
        tax_hash = digest(
            {"original_numeric_tasks": list(range(36)), "auxiliary": [33, 34, 35]}
        )
        protocol = REFERENCE_CONDITIONS[condition]
    else:
        path = output / "provisional_mappings" / f"{condition}.json"
        mapping = json.loads(path.read_text())
        if (
            mapping["status"] != "provisional_unreviewed"
            or mapping["human_reviewed"] is not False
        ):
            raise ValueError("Unexpected assignment provenance")
        matrix_path = Path(
            json.loads((output / "inventory/sources.json").read_text())[condition][
                "path"
            ]
        )
        if sha256(matrix_path) != mapping["matrix_file_sha256"]:
            raise ValueError("Provisional matrix hash mismatch")
        dataset = TaskDataset(load_matrix(matrix_path), mapping["assignments"], 32)
        classification_hash, tax_hash = sha256(path), taxonomy_hash(taxonomy)
        protocol = config["protocol"]
    result = train_run(
        dataset,
        condition,
        seed,
        settings,
        output / "isc_models" / condition / f"seed_{seed}",
        tax_hash,
        classification_hash,
        resume=True,
        protocol=protocol,
    )
    return {
        "condition": condition,
        "seed": seed,
        "complete": result["complete"],
        "converged": result.get("result", {}).get("converged", False),
        "metrics": result.get("result", {}).get("metrics"),
        "status": result["status"],
    }


def train(
    config, base, conditions=None, seeds=None, workers=4, reference_extension=False
):
    output = ROOT / config["output_directory"]
    taxonomy = load_taxonomy(ROOT / base["taxonomy"])
    verify_gate(output / "gates/preflight.json", gate_signature(output, taxonomy))
    before = verify_history(ROOT, base)
    setup = json.loads((output / "setup/manifest.json").read_text())
    if setup["signature"]["config"] != config:
        raise ValueError("Prepared provisional config changed")
    for name, expected in setup["mapping_outputs"].items():
        if sha256(output / name) != expected:
            raise ValueError("Provisional task mapping changed; use a new namespace")
    for name, expected in {
        **setup["signature"]["original_inputs"],
        **setup["reference_checkpoints"],
    }.items():
        if sha256(ROOT / name) != expected:
            raise ValueError("Original replication input changed")
    conditions = conditions or (
        [*REFERENCE_CONDITIONS, *source_cohort(base)]
        if config["protocol"] == PROVISIONAL_PROTOCOL
        else source_cohort(base)
    )
    if config["protocol"] != PROVISIONAL_PROTOCOL and set(conditions).intersection(
        REFERENCE_CONDITIONS
    ):
        raise ValueError("Original references stay in their separate fixed-budget arm")
    if set(conditions) - set(REFERENCE_CONDITIONS) - set(source_cohort(base)):
        raise ValueError("Unknown or deferred condition")
    seeds = config["seeds"] if seeds is None else seeds
    if reference_extension and (
        conditions != ["og_historical"] or seeds != list(range(4, 10))
    ):
        raise ValueError(
            "The separately recorded reference extension is historical seeds 4..9 only"
        )
    if not reference_extension and not set(seeds).issubset(config["seeds"]):
        raise ValueError("Unknown seed")
    jobs = [(c, s) for c in conditions for s in seeds]
    results = []
    ledger = output / (
        "original_reference_extension_progress.json"
        if reference_extension
        else "training_progress.json"
    )
    with run_lock(output / "training"):
        atomic_json(
            ledger,
            {
                "complete": False,
                "requested_jobs": jobs,
                "finished": [],
                "review_status": "unreviewed",
            },
        )
        if workers == 1:
            for job in jobs:
                results.append(train_one(job, config))
                atomic_json(
                    ledger,
                    {
                        "complete": False,
                        "requested_jobs": jobs,
                        "finished": results,
                        "review_status": "unreviewed",
                    },
                )
        else:
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                futures = {pool.submit(train_one, job, config): job for job in jobs}
                for future in as_completed(futures):
                    result = future.result()
                    results.append(result)
                    print(json.dumps(result), flush=True)
                    atomic_json(
                        ledger,
                        {
                            "complete": False,
                            "requested_jobs": jobs,
                            "finished": results,
                            "review_status": "unreviewed",
                        },
                    )
        if verify_history(ROOT, base) != before:
            raise ValueError("Historical inputs changed during provisional run")
        summary = {
            "complete": all(r["complete"] for r in results),
            "requested_jobs": jobs,
            "finished": results,
            "review_status": "unreviewed",
            "not_a_convergence_claim": validate_config(config).stopping
            == "fixed_budget",
            "preserved_files": len(before),
            "production_training_authorized": False,
        }
        atomic_json(ledger, summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/provisional_isc_fixed30.json"
    )
    parser.add_argument(
        "--stage",
        choices=[
            "plan",
            "prepare",
            "preflight",
            "train",
            "compare",
            "all",
            "reference10",
        ],
        default="plan",
    )
    parser.add_argument("--allow-unreviewed", action="store_true")
    parser.add_argument("--condition", action="append")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    settings = validate_config(config)
    base = load_config()
    output = ROOT / config["output_directory"]
    pilot = config["protocol"] == PILOT_PROTOCOL
    if pilot:
        if args.condition not in (None, ["human"]) or args.seed not in (None, [0]):
            parser.error("Convergence pilot is human seed 0 only")
        if args.stage in {"compare", "reference10"}:
            parser.error("The convergence pilot uses training diagnostics only")
        args.condition, args.seed = ["human"], [0]
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.stage == "plan":
        print(
            json.dumps(
                {
                    "protocol": config["protocol"],
                    "review_status": "unreviewed",
                    "conditions": (
                        ["human"]
                        if pilot
                        else (
                            [*REFERENCE_CONDITIONS, *source_cohort(base)]
                            if config["protocol"] == PROVISIONAL_PROTOCOL
                            else source_cohort(base)
                        )
                    ),
                    "seeds": [0] if pilot else config["seeds"],
                    "models": (
                        1
                        if pilot
                        else 56 if config["protocol"] == PROVISIONAL_PROTOCOL else 48
                    ),
                    "settings": asdict(settings),
                    "original_biases": True,
                    "experimental_biases": False,
                    "output": str(output),
                    "writes": False,
                },
                indent=2,
            )
        )
        return 0
    if not args.allow_unreviewed:
        parser.error(
            "Explicit --allow-unreviewed is required; standard review gates remain unchanged"
        )
    if args.stage == "reference10":
        if config["protocol"] != PROVISIONAL_PROTOCOL:
            parser.error(
                "The ten-seed reference belongs to the historical fixed-budget arm"
            )
        result = train(
            config,
            base,
            ["og_historical"],
            list(range(4, 10)),
            args.workers,
            reference_extension=True,
        )
        if not result["complete"]:
            return 2
        from .provisional_comparison import compare_reference10

        compare_reference10(config)
        return 0
    if args.stage in {"prepare", "all"}:
        prepare(config, base)
    if args.stage in {"preflight", "all"}:
        preflight(ROOT, output, load_taxonomy(ROOT / base["taxonomy"]), base)
    if args.stage in {"train", "all"}:
        result = train(config, base, args.condition, args.seed, args.workers)
        print(json.dumps(result, indent=2))
        if not result["complete"]:
            return 2
    if args.stage in {"compare", "all"} and not pilot:
        from .provisional_comparison import compare

        compare(config)
    return 0
