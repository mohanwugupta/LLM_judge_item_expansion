"""Original 350 objects -> automatic Luna annotation/QC -> original ISC handoff."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sqlite3

from . import luna_collection as hosted
from . import stage1_collection as task
from .feature_prompts import prompt_hash
from .generate_features import _response_id
from .hosted_support.clients import build_payload
from .hosted_support.io import canonical
from .hosted_support.journal import Journal, amend_cap, SCALE

ROOT = task.ROOT
CONFIG = ROOT / "configs/stage1_luna_automated.json"
PROMPTS = ROOT / "configs/luna_automated"


def config():
    cfg = json.loads(CONFIG.read_text())
    if (
        cfg["budget_cap_usd"] != 50
        or cfg["authorization"]["total_usd"] != 50
        or cfg["manual_review_required"]
    ):
        raise ValueError(
            "Frozen user-authorized total $50 and automatic scientific review required"
        )
    if cfg["v2_full_collection_enabled"] or cfg["model_id"] != "gpt-6-luna":
        raise ValueError("V2 collection/model substitution not authorized")
    return cfg


def canonical_objects():
    rows = task.read_csv(task.ASSETS / "objects_template.csv")
    objects = [
        {
            k: r[k]
            for k in ("object_id", "object_index", "original_name", "category", "size")
        }
        for r in rows
    ]
    if (
        len(objects) != 350
        or len({r["object_id"] for r in objects}) != 350
        or len({r["original_name"] for r in objects}) != 350
    ):
        raise ValueError("Original 350-object identities required")
    if [int(r["object_index"]) for r in objects] != list(range(350)):
        raise ValueError("Original row ordering changed")
    return objects


def prepare(output):
    output = Path(output)
    task.freeze(output / "automation_config.json", config())
    task.freeze(output / "task_specification.json", task.config())
    expected = canonical_objects()
    path = output / "inputs/original_objects.csv"
    if path.exists() and task.read_csv(path) != expected:
        raise ValueError("Canonical original metadata changed")
    if not path.exists():
        task.write_csv(path, expected)
    task.freeze(
        output / "source_manifest.json",
        json.loads((task.ASSETS / "source_manifest.json").read_text()),
    )
    return output


def resolve_record(obj, suggestion, error=None):
    base = obj["original_name"].replace("_", " ")
    fallback = suggestion is None
    if suggestion is not None:
        if suggestion.get("object_id") != obj["object_id"]:
            raise ValueError("Resolver may not substitute object IDs")
        score = suggestion.get("confidence")
        if (
            type(score) not in (int, float)
            or not math.isfinite(score)
            or not 0 <= score <= 1
        ):
            raise ValueError("Invalid confidence")
        if type(suggestion.get("uncertain")) is not bool:
            raise ValueError("Explicit resolver uncertainty required")
    else:
        suggestion = dict(
            object_id=obj["object_id"],
            inferred_meaning=base + "; source category " + obj["category"],
            proposed_label=base,
            confidence=0.0,
            uncertain=True,
            evidence=[],
            alternatives=[],
        )
    lexical = task.normalize_word(suggestion["proposed_label"]) != task.normalize_word(
        base
    )
    uncertain = suggestion["uncertain"] or suggestion["confidence"] < 0.8 or lexical
    context = bool(
        uncertain or lexical or any(c.isdigit() for c in base) or "(" in base
    )
    target = base + (" (" + obj["category"] + ")" if context else "")
    return dict(
        obj,
        display_name=base,
        generation_target=target,
        context_added=context,
        inferred_meaning=suggestion["inferred_meaning"],
        proposed_label=suggestion["proposed_label"],
        confidence=suggestion["confidence"],
        uncertain=uncertain,
        lexical_change_proposed=lexical,
        source_evidence=dict(
            original_name=obj["original_name"], category=obj["category"]
        ),
        model_evidence=suggestion["evidence"],
        alternatives=suggestion["alternatives"],
        resolution_method=(
            "source_metadata_fallback"
            if fallback
            else "automated_metadata_interpretation"
        ),
        resolution_error=error,
        human_validated=False,
        automated=True,
    )


def resolve_one(unit, client):
    import jsonschema

    obj = unit["object"]
    properties = dict(
        object_id=dict(type="string", enum=[obj["object_id"]]),
        inferred_meaning=dict(type="string", minLength=1, maxLength=180),
        proposed_label=dict(type="string", minLength=1, maxLength=100),
        confidence=dict(type="number", minimum=0, maximum=1),
        uncertain=dict(type="boolean"),
        evidence=dict(type="array", items=dict(type="string")),
        alternatives=dict(type="array", items=dict(type="string")),
    )
    schema = dict(
        type="object",
        additionalProperties=False,
        required=list(properties),
        properties=properties,
    )
    raw, meta = client.generate(
        (PROMPTS / "object_resolver_prompt.txt").read_text(),
        json.dumps({k: obj[k] for k in ("object_id", "original_name", "category")}),
        response_format=dict(json_schema=dict(schema=schema)),
    )
    if meta.get("finish_reason") != "stop":
        raise ValueError("Incomplete resolution")
    value = json.loads(raw)
    jsonschema.validate(value, schema)
    return resolve_record(obj, value)


def generation_units(objects):
    by_id = {o["object_id"]: o for o in objects}
    model_id = config()["model_id"]
    for unit in hosted.generation_units(objects, responses=20):
        obj = by_id[unit["object_id"]]
        if obj["context_added"]:
            context = dict(
                original_source_name=obj["original_name"],
                source_category=obj["category"],
                automated_interpretation=obj["inferred_meaning"],
                interpretation_uncertain=obj["uncertain"],
            )
            unit["user_message"] += (
                "\n\nSource metadata for disambiguation only (not verified feature labels):\n"
                + json.dumps(context)
            )
            unit["prompt_hash"] = prompt_hash(
                unit["system_prompt"], unit["user_message"]
            )
            unit["response_id"] = _response_id(
                unit["word_normalized"],
                unit["prompt_variant"],
                unit["replicate_id"],
                model_id,
                unit["sampling_seed"],
                unit["prompt_hash"],
            )
        yield dict(
            unit,
            original_source_name=obj["original_name"],
            source_category=obj["category"],
            object_uncertain=obj["uncertain"],
            context_added=obj["context_added"],
        )


def combine_labels(initial, second=None, error=None):
    final = second or initial
    return dict(
        initial,
        task_id=final["task_id"],
        explanation=final["explanation"],
        initial_task_id=initial["task_id"],
        adjudicated_task_id=second["task_id"] if second else None,
        uncertain=bool(
            initial["uncertain"]
            or initial["out_of_inventory"]
            or (
                second
                and (
                    second["uncertain"]
                    or second["out_of_inventory"]
                    or second["task_id"] != initial["task_id"]
                )
            )
            or error
        ),
        out_of_inventory=initial["out_of_inventory"]
        or bool(second and second["out_of_inventory"]),
        adjudication_performed=second is not None,
        adjudication_error=error,
        initial_explanation=initial["explanation"],
        adjudication_explanation=second["explanation"] if second else None,
        automated=True,
        human_validated=False,
        original_numeric_correspondence=False,
    )


def adjudicate_one(unit, client):
    class ContextClient:
        def generate(self, system, user, **kwargs):
            text = (
                system
                + "\n"
                + (PROMPTS / "classification_adjudication.txt").read_text()
            )
            payload = json.loads(user)
            payload["initial_labels"] = unit["initial_labels"]
            return client.generate(text, json.dumps(payload), **kwargs)

    return hosted.classify_one(unit, ContextClient())


def protocol(output, stage):
    output = Path(output)
    paths = [
        CONFIG,
        Path(__file__),
        Path(hosted.__file__),
        Path(task.__file__),
        output / "inputs/original_objects.csv",
    ]
    paths += list(PROMPTS.glob("*.txt")) + list(
        (ROOT / "leuven_expansion/hosted_support").glob("*.py")
    )
    paths += [task.CONFIG, *task.ASSETS.glob("*")]
    paths += [
        ROOT / "leuven_expansion" / n
        for n in (
            "generate_features.py",
            "feature_prompts.py",
            "feature_schema.py",
            "normalize.py",
        )
    ]
    paths += list((ROOT / "leuven_expansion/schemas").glob("*.json"))
    paths += list(
        (ROOT / "leuven_expansion/prompts").glob("feature_generation_prompt_*v3*.txt")
    )
    paths += [ROOT / "ISC-CI_LLM_validation/semantic_retraining/classification_r2.py"]
    if stage in {"generate", "classify_initial", "adjudicate"}:
        paths.append(output / "resolved_objects.json")
    if stage in {"classify_initial", "adjudicate"}:
        paths.append(output / "finalized/generate/candidate_features.csv")
    if stage == "adjudicate":
        paths.append(output / "classification_initial.json")
    return dict(
        protocol=config()["protocol"],
        stage=stage,
        config=config(),
        human_review_required=False,
        inputs={
            (
                str(p.relative_to(output))
                if p.is_relative_to(output)
                else str(p.relative_to(ROOT))
            ): task.sha(p)
            for p in paths
            if p.is_file()
        },
    )


def complete_rows(output, stage):
    output = Path(output)
    folder = output / "production" / stage / "0000"
    expected = protocol(output, stage)
    if json.loads((folder / "protocol.json").read_text()) != expected:
        raise ValueError("Automatic protocol changed")
    status = json.loads((folder / "status.json").read_text())
    if (
        not status["complete"]
        or task.sha(folder / "responses.sqlite3") != status["database_sha256"]
    ):
        raise ValueError("Incomplete or modified stage")
    with sqlite3.connect(f"file:{folder/'responses.sqlite3'}?mode=ro", uri=True) as db:
        for p, r, state in db.execute(
            "SELECT payload,result,status FROM units ORDER BY key"
        ):
            if state != "done":
                raise ValueError("Missing response")
            yield json.loads(p), json.loads(r)


def collect(output, stage, units, worker, role, backend, fallback=None):
    cfg = config()

    def run(unit):
        for attempt in range(cfg["max_attempts_per_unit"]):
            try:
                return worker(
                    unit,
                    backend.scope(
                        f"automated:{stage}:{unit['key']}:attempt{attempt}", role
                    ),
                )
            except (ValueError, KeyError, TypeError) as exc:
                error = type(exc).__name__
        if fallback:
            return fallback(unit, error)
        raise ValueError("Known invalid responses after bounded attempts: " + error)

    signature = protocol(output, stage)
    task.freeze(Path(output) / "protocols" / (stage + ".json"), signature)
    return task.run_units(
        Path(output) / "production" / stage / "0000",
        stage,
        signature,
        units,
        run,
        workers=cfg["workers"],
    )


def run_pipeline(output, backend):
    output = Path(output)
    objects = canonical_objects()
    status = collect(
        output,
        "resolve",
        [dict(key=o["object_id"], object=o) for o in objects],
        resolve_one,
        "resolution",
        backend,
        fallback=lambda u, e: resolve_record(u["object"], None, error=e),
    )
    if not status["complete"]:
        return quality_control(output)
    resolved = [r for _, r in complete_rows(output, "resolve")]
    resolved.sort(key=lambda o: int(o["object_index"]))
    task.freeze(output / "resolved_objects.json", resolved)
    status = collect(
        output,
        "generate",
        generation_units(resolved),
        hosted.generate_one,
        "generation",
        backend,
    )
    if not status["complete"]:
        return quality_control(output)
    hosted.finalize(
        output,
        "generate",
        object_rows=objects,
        rows_source=complete_rows,
        protocol_source=protocol,
        automated=True,
    )
    catalog = task.read_csv(output / "finalized/generate/candidate_features.csv")
    status = collect(
        output,
        "classify_initial",
        task.classification_units(catalog, 8),
        hosted.classify_one,
        "classification",
        backend,
    )
    if not status["complete"]:
        return quality_control(output)
    initial = {
        r["feature_id"]: r
        for _, result in complete_rows(output, "classify_initial")
        for r in result["labels"]
    }
    task.freeze(output / "classification_initial.json", initial)
    flagged = [
        dict(feature_id=f, description=r["description"])
        for f, r in initial.items()
        if r["uncertain"] or r["out_of_inventory"]
    ]
    jobs = []
    for job in task.classification_units(flagged, 8):
        jobs.append(
            dict(
                job, initial_labels=[initial[f["feature_id"]] for f in job["features"]]
            )
        )
    status = collect(
        output,
        "adjudicate",
        jobs,
        adjudicate_one,
        "adjudication",
        backend,
        fallback=lambda u, e: dict(
            labels=[],
            adjudication_error=e,
            feature_ids=[f["feature_id"] for f in u["features"]],
        ),
    )
    if not status["complete"]:
        return quality_control(output)
    second = {}
    errors = {}
    for _, result in complete_rows(output, "adjudicate"):
        second.update({r["feature_id"]: r for r in result["labels"]})
        for f in result.get("feature_ids", []):
            errors[f] = result["adjudication_error"]
    final = [
        combine_labels(initial[f], second.get(f), errors.get(f))
        for f in sorted(initial)
    ]
    path = output / "finalized/classify/task_labels.csv"
    if not path.exists():
        task.write_csv(path, [dict(r, explanation=r["explanation"]) for r in final])
    task.freeze(
        output / "finalized/classify/manifest.json",
        dict(
            complete=True,
            features=len(final),
            automated=True,
            human_validated=False,
            human_review_required=False,
            files={"task_labels.csv": task.sha(path)},
        ),
    )
    qc = quality_control(output)
    if qc["training_ready"]:
        publish(output, qc)
    return qc


def _profile():
    folder = ROOT / "artifacts/isc_stage1_luna_collection_20261123_v1/receipts"
    groups = {}
    for path in folder.glob("*.json"):
        r = json.loads(path.read_text())
        role = r["request"]["unit"].split(":")[1]
        m = r.get("metadata", {})
        if type(m.get("input_tokens")) is int and type(m.get("output_tokens")) is int:
            groups.setdefault(role, []).append((m["input_tokens"], m["output_tokens"]))
    return {
        k: dict(
            input_tokens=sum(x[0] for x in v) / len(v),
            output_tokens=sum(x[1] for x in v) / len(v),
            observations=len(v),
        )
        for k, v in groups.items()
    }


def forecast(output):
    cfg = config()
    p = cfg["prices"]
    profile = _profile()

    def price(n, o):
        return (
            n * p["accounted_input_upper_rate_per_million"]
            + o * p["output_per_million"]
        ) / 1e6

    g = profile.get("generate", dict(input_tokens=1000, output_tokens=250))
    c = profile.get("classify", dict(input_tokens=3500, output_tokens=350))
    batches = math.ceil(cfg["expected_unique_features"] / 8)
    adjud = math.ceil(
        cfg["expected_unique_features"] * cfg["expected_uncertain_fraction"] / 8
    )
    expected = dict(
        resolution=350 * price(300, 180),
        generation=42000 * price(g["input_tokens"], g["output_tokens"]),
        classification=batches * price(c["input_tokens"] + 256, c["output_tokens"] * 4),
        adjudication=adjud * price(c["input_tokens"] + 1024, c["output_tokens"] * 4),
    )
    expected["retries"] = (
        sum(expected.values()) * cfg["expected_invalid_retry_fraction"]
    )
    expected["total_usd"] = sum(expected.values())
    limits = cfg["max_output_tokens"]
    worst = dict(
        resolution=350 * price(16000, limits["resolution"]),
        generation=42000 * price(16000, limits["generation"]),
        classification=math.ceil(420000 / 8) * price(16000, limits["classification"]),
        adjudication=math.ceil(420000 / 8) * price(16000, limits["adjudication"]),
    )
    worst["retries"] = sum(worst.values()) * (cfg["max_attempts_per_unit"] - 1)
    worst["total_usd"] = sum(worst.values())
    report = dict(
        expected=expected,
        worst_case=worst,
        paid_calls_made=0,
        budget_total_usd=50,
        observed_smoke_profile=profile,
        assumptions=dict(
            expected_unique_features=cfg["expected_unique_features"],
            expected_uncertain_fraction=cfg["expected_uncertain_fraction"],
            expected_invalid_retry_fraction=cfg["expected_invalid_retry_fraction"],
            max_unique_features=420000,
        ),
        caveat="Expected is a planning scenario extrapolated from tiny smoke; worst case is not fully funded. Scientific settings are not reduced to fit the cap.",
    )
    task.atomic_json(Path(output) / "cost_forecast.json", report)
    return report


def preflight(output, check_budget=True):
    output = Path(output)
    objects = canonical_objects()
    blockers = []
    if task.read_csv(output / "inputs/original_objects.csv") != objects:
        blockers.append("Original metadata changed")
    if json.loads((output / "automation_config.json").read_text()) != config():
        blockers.append("Automation config changed; use a new version")
    if json.loads((output / "task_specification.json").read_text()) != task.config():
        blockers.append("Original collection design changed; use a new version")
    task.collection_taxonomy()
    report = forecast(output)
    budget = None
    path = ROOT / config()["budget_ledger"]
    if check_budget:
        try:
            if not path.exists():
                raise ValueError(
                    "Existing shared ledger missing; never initialize a replacement"
                )
            budget = Journal(path, cap=50).report()
            if (path.parent / "HALT.json").exists():
                blockers.append("Shared provider/accounting safety halt remains active")
            if any(budget["states"].get(k, 0) for k in ("sent", "unknown", "overrun")):
                blockers.append("Unresolved provider liability")
            if report["expected"]["total_usd"] > budget["remaining"]:
                blockers.append(
                    "Expected forecast exceeds remaining budget; partial results preserved, no scientific downsampling"
                )
        except ValueError as exc:
            blockers.append(str(exc))
    result = dict(
        ready=not blockers,
        blockers=blockers,
        objects=350,
        generation_responses=42000,
        human_review_required=False,
        expected_cost_usd=report["expected"]["total_usd"],
        worst_case_usd=report["worst_case"]["total_usd"],
        worst_case_funded=bool(
            budget and report["worst_case"]["total_usd"] <= budget["remaining"]
        ),
        budget=budget,
        paid_calls_made=0,
        v2_full_collection_enabled=False,
        training_recipe=config()["training_recipe"],
    )
    task.atomic_json(output / "preflight.json", result)
    return result


def quality_control(output):
    output = Path(output)
    objects = canonical_objects()
    by_id = {o["object_id"]: o for o in objects}
    n = 0
    coverage = Counter()
    invalid = 0
    counts = Counter()
    seen = set()
    source_features = set()
    errors = []
    dbpath = output / "production/generate/0000/responses.sqlite3"
    if dbpath.exists():
        with sqlite3.connect(f"file:{dbpath}?mode=ro", uri=True) as db:
            for p, r, state in db.execute("SELECT payload,result,status FROM units"):
                if state != "done":
                    invalid += 1
                    continue
                u = json.loads(p)
                result = json.loads(r)
                parsed, error = hosted.validate_generation_output(
                    result["raw_json"], u["word_normalized"]
                )
                oid = u.get("object_id")
                version, variant, replicate = (
                    u.get("version"),
                    u.get("prompt_variant"),
                    u.get("replicate_id"),
                )
                key = (oid, version, variant, replicate)
                if (
                    error
                    or oid not in by_id
                    or version not in {"v3", "v3.1"}
                    or variant not in {"A", "B", "C"}
                    or type(replicate) is not int
                    or not 0 <= replicate < 20
                    or key in seen
                    or u.get("key") != f"{oid}:{version}:{variant}:{replicate}"
                    or u["word_normalized"]
                    != task.normalize_word(
                        by_id[oid]["original_name"].replace("_", " ")
                    )
                    or result["features"] != parsed["features"]
                ):
                    invalid += 1
                    continue
                seen.add(key)
                n += 1
                coverage[u["object_id"], u["version"], u["prompt_variant"]] += 1
                features = {
                    "F"
                    + hashlib.sha256(
                        task.normalize_generated_feature(f).encode()
                    ).hexdigest()
                    for f in parsed["features"]
                }
                source_features.update(features)
                for fid in features:
                    counts[version, variant, oid, fid] += 1
        status_path = dbpath.parent / "status.json"
        if status_path.exists():
            status = json.loads(status_path.read_text())
            if not status["complete"] or status["database_sha256"] != task.sha(dbpath):
                errors.append("Generation stage incomplete or modified")
            if json.loads((dbpath.parent / "protocol.json").read_text()) != protocol(
                output, "generate"
            ):
                errors.append("Generation protocol changed")
        else:
            errors.append("Generation stage lacks completion record")
    labels_path = output / "finalized/classify/task_labels.csv"
    labels = task.read_csv(labels_path) if labels_path.exists() else []
    catalog_path = output / "finalized/generate/candidate_features.csv"
    catalog = task.read_csv(catalog_path) if catalog_path.exists() else []
    wanted = {r["feature_id"] for r in catalog}
    present = {r["feature_id"] for r in labels}
    if (
        wanted != source_features
        or len(wanted) != len(catalog)
        or any(
            r["feature_id"]
            != "F"
            + hashlib.sha256(
                task.normalize_generated_feature(r["description"]).encode()
            ).hexdigest()
            or r["normalized_text"]
            != task.normalize_generated_feature(r["description"])
            for r in catalog
        )
    ):
        errors.append("Feature catalog differs from saved generation responses")
    matrix_errors = []
    matrices = []
    for stage in ("generate", "classify"):
        manifest_path = output / f"finalized/{stage}/manifest.json"
        if not manifest_path.exists():
            errors.append(stage + " finalized manifest missing")
            continue
        manifest = json.loads(manifest_path.read_text())
        for name, h in manifest["files"].items():
            path = manifest_path.parent / name
            if not path.exists() or task.sha(path) != h:
                errors.append("Finalized artifact changed: " + str(path))
    for version in ("v3", "v3_1"):
        for variant in ("A", "B", "C"):
            path = output / f"finalized/generate/{version}_{variant}_source_only.csv"
            if not path.exists():
                matrix_errors.append(str(path))
                continue
            original_version = version.replace("_", ".")
            expected_fields = {
                k[3] for k in counts if k[:2] == (original_version, variant)
            }
            zero_rows = 0
            fields = set()
            for kind in ("source_only", "counts"):
                candidate = path.parent / f"{version}_{variant}_{kind}.csv"
                if not candidate.exists():
                    matrix_errors.append(str(candidate))
                    continue
                ids = []
                with candidate.open(newline="") as file:
                    reader = csv.DictReader(file)
                    headers = reader.fieldnames or []
                    fields = set(headers) - {"object_id"}
                    if (
                        len(headers) != len(set(headers))
                        or not fields
                        or fields != expected_fields
                        or not fields <= present
                        or not headers
                        or headers[0] != "object_id"
                    ):
                        matrix_errors.append(str(candidate) + ":feature inventory")
                    mismatch = False
                    for row in reader:
                        oid = row["object_id"]
                        ids.append(oid)
                        if kind == "source_only" and not any(
                            row[f] == "1" for f in fields
                        ):
                            zero_rows += 1
                        for fid in fields:
                            actual = counts[original_version, variant, oid, fid]
                            expected = (
                                int(actual > 0) if kind == "source_only" else actual
                            )
                            if row[fid] != str(expected):
                                mismatch = True
                    if mismatch:
                        matrix_errors.append(
                            str(candidate) + ":values differ from saved responses"
                        )
                if ids != list(by_id):
                    matrix_errors.append(str(candidate) + ":object identities/order")
            matrices.append(
                dict(
                    condition=f"{version}_{variant}",
                    features=len(fields),
                    objects=len(ids),
                    zero_feature_objects=zero_rows,
                    sha256=task.sha(path),
                )
            )
    uncertain = sum(str(r.get("uncertain")).lower() == "true" for r in labels)
    bad_labels = sum(
        (
            not str(r.get("task_id", "")).isdigit()
            or not 0 <= int(r["task_id"]) < 33
            or r.get("automated", "").lower() != "true"
            or r.get("human_validated", "").lower() != "false"
            or r.get("uncertain", "").lower() not in {"true", "false"}
        )
        for r in labels
    )
    resolved_path = output / "resolved_objects.json"
    resolved = json.loads(resolved_path.read_text()) if resolved_path.exists() else []
    if labels:
        try:
            initial = {
                r["feature_id"]: r
                for _, value in complete_rows(output, "classify_initial")
                for r in value["labels"]
            }
            second, failures = {}, {}
            for _, value in complete_rows(output, "adjudicate"):
                second.update({r["feature_id"]: r for r in value["labels"]})
                failures.update(
                    {
                        f: value["adjudication_error"]
                        for f in value.get("feature_ids", [])
                    }
                )
            for row in labels:
                fid = row["feature_id"]
                expected = combine_labels(
                    initial[fid], second.get(fid), failures.get(fid)
                )
                if any(
                    row.get(k) != ("" if v is None else str(v))
                    for k, v in expected.items()
                ):
                    errors.append(
                        "Task assignment differs from saved classification: " + fid
                    )
        except (ValueError, OSError, KeyError) as exc:
            errors.append("Classification provenance: " + str(exc))
    valid_resolution = (
        len(resolved) == 350
        and [r["object_id"] for r in resolved] == list(by_id)
        and all(
            all(r[k] == by_id[r["object_id"]][k] for k in by_id[r["object_id"]])
            and r["automated"]
            and not r["human_validated"]
            for r in resolved
        )
    )
    complete = (
        n == 42000
        and len(coverage) == 2100
        and all(v == 20 for v in coverage.values())
        and invalid == 0
        and not errors
    )
    ready = (
        complete
        and bool(wanted)
        and wanted == present
        and len(present) == len(labels)
        and bad_labels == 0
        and not matrix_errors
        and valid_resolution
    )
    result = dict(
        training_ready=ready,
        human_review_required=False,
        human_validated=False,
        automated_classification=True,
        generation=dict(
            valid_units=n,
            missing_units=42000 - n,
            invalid_units=invalid,
            complete=complete,
        ),
        objects=dict(
            canonical_count=350,
            resolved_count=len(resolved),
            uncertain=sum(r["uncertain"] for r in resolved),
            context_added=sum(r["context_added"] for r in resolved),
        ),
        labels=dict(
            features=len(wanted),
            present=len(present),
            missing=len(wanted - present),
            uncertain=uncertain,
            invalid=bad_labels,
            out_of_inventory=sum(
                r.get("out_of_inventory", "").lower() == "true" for r in labels
            ),
            adjudicated=sum(
                r.get("adjudication_performed", "").lower() == "true" for r in labels
            ),
            adjudication_failed=sum(bool(r.get("adjudication_error")) for r in labels),
        ),
        feature_consistency=dict(
            normalization="casefold, whitespace and terminal full-stop only; no semantic merging",
            exact_feature_inventory_matches_saved_responses=wanted == source_features,
            object_feature_cells=len(counts),
            associations_observed_once=sum(v == 1 for v in counts.values()),
            semantic_contradictions="not adjudicated; no feature edits from this diagnostic",
        ),
        matrices=matrices,
        matrix_errors=matrix_errors,
        provenance_errors=errors,
        missing_is_not_negative=True,
    )
    task.atomic_json(output / "quality_control.json", result)
    return result


def publish(output, qc=None):
    output = Path(output)
    qc = quality_control(output) if qc is None else qc
    if not qc["training_ready"]:
        raise ValueError(
            "Complete validated matrices and automated task coverage required"
        )
    files = {
        str(p.relative_to(output)): task.sha(p)
        for p in (output / "finalized").rglob("*.csv")
    }
    files["inputs/original_objects.csv"] = task.sha(
        output / "inputs/original_objects.csv"
    )
    result = dict(
        complete=True,
        automated=True,
        human_validated=False,
        human_review_required=False,
        files=files,
        conditions=[m["condition"] for m in qc["matrices"]],
        training_recipe=config()["training_recipe"],
    )
    task.freeze(output / "semantic_matrices_manifest.json", result)
    return result


def audit_v2_dictionary(output):
    from .luna_dictionary_audit import inspect_sources

    slots = task.read_csv(task.ASSETS / "v2_features_template.csv")
    files, candidates = inspect_sources(
        ROOT / config()["original_isc_source"], config()["original_isc_sha256"], task
    )
    report = dict(
        original_feature_slots=len(slots),
        numeric_task_assignments_recovered=len(slots),
        source_files_examined=files,
        candidate_description_mappings=candidates,
        verified_feature_descriptions_recovered=0,
        recovery_rule="Require explicit original feature_id-to-text evidence; never map the 1995 downstream descriptions by position or guess text using a model",
        recovery_status="Original release sources supply numeric IDs; no complete explicit description dictionary found by the existing audit",
        judgments_dispatched=0,
        full_v2_authorized=False,
    )
    task.atomic_json(Path(output) / "v2_dictionary_audit.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        required=True,
        choices=[
            "prepare",
            "amend-budget",
            "preflight",
            "forecast",
            "run",
            "qc",
            "audit-v2",
            "train",
            "status",
        ],
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / config()["output_directory"]
    )
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args(argv)
    if not args.output_dir.name.startswith("isc_stage1_luna_automated_"):
        parser.error("Use a new isc_stage1_luna_automated_<version> namespace")
    try:
        if args.stage == "prepare":
            prepare(args.output_dir)
            result = preflight(args.output_dir, check_budget=False)
        elif args.stage == "amend-budget":
            cfg = config()
            result = amend_cap(
                ROOT / cfg["budget_ledger"],
                old_cap=25,
                new_cap=50,
                authorization=cfg["authorization"],
                amendment_id=cfg["amendment_id"],
            )
        elif args.stage == "forecast":
            result = forecast(args.output_dir)
        elif args.stage == "preflight":
            result = preflight(args.output_dir)
        elif args.stage == "qc":
            result = quality_control(args.output_dir)
        elif args.stage == "audit-v2":
            result = audit_v2_dictionary(args.output_dir)
        elif args.stage == "status":
            result = dict(
                quality=quality_control(args.output_dir),
                budget=Journal(ROOT / config()["budget_ledger"], cap=50).report(),
            )
        elif args.stage == "train":
            from .luna_automated_training import train_all

            result = train_all(args.output_dir)
        else:
            if not args.live:
                raise ValueError(
                    "Explicit --live required; no paid collection from offline commands"
                )
            readiness = preflight(args.output_dir)
            if not readiness["ready"]:
                raise ValueError(
                    "Preflight failed: " + "; ".join(readiness["blockers"])
                )
            hosted.load_credentials(args.env_file)
            hosted.identity(args.output_dir)
            backend = hosted.PaidBackend(
                args.output_dir, ROOT / config()["budget_ledger"], config()
            )
            try:
                result = run_pipeline(args.output_dir, backend)
            finally:
                task.atomic_json(
                    args.output_dir / "budget_report.json", backend.journal.report()
                )
                quality_control(args.output_dir)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result.get("ready", result.get("training_ready", True)) else 2
    except (hosted.RunHalted, ValueError, OSError, KeyError) as exc:
        quality_control(args.output_dir)
        print(
            json.dumps(
                dict(
                    error=type(exc).__name__ + ": " + str(exc),
                    paid_production_not_automatically_restarted=True,
                )
            )
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
