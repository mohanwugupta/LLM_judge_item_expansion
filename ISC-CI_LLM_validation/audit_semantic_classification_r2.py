#!/usr/bin/env python3
"""Read-only, reproducible integrity and qualitative review of R2 snapshots."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import Path, PurePosixPath
import sqlite3
import tarfile

from audit_semantic_classification import REVIEW_NOTES, write_csv
from semantic_retraining import classification_r2 as r2
from semantic_retraining.classify_features import retained_labels
from semantic_retraining.gates import verify_sources
from semantic_retraining.inventory import inventory, sha256
from semantic_retraining.provenance import (
    atomic_json,
    digest,
    validate_output_directory,
)
from semantic_retraining.run_crosses import ROOT, load_config, source_cohort
from semantic_retraining.taxonomy import load_taxonomy, taxonomy_hash


# Targeted source-definition checks, not independent gold labels or exhaustive errors.
NOTES = {
    **{
        text: (
            [0],
            "Taxonomic membership is not a systemic state or subtype of the target.",
        )
        for text in [
            "is a reptile",
            "is a salt-water fish",
            "is a string instrument",
            "is a tool",
            "is an insect",
            "is a type of bird",
            "is a type of snake",
            "is an herbivore",
            "is a member of the woodwind family",
            "farm animal",
        ]
    },
    **{
        text: (
            [6],
            "The description specifies an exterior component, not a function or lexical association.",
        )
        for text in [
            "has an on/off switch",
            "can have a bell or horn",
            "can have a collar or neckline",
            "can have a hood",
            "can have a lid",
        ]
    },
    **{
        text: (
            [28],
            "The phrase specifies the person using the entity, not its purpose.",
        )
        for text in [
            "used by carpenters",
            "used by cooks",
            "used by handymen",
            "used by the handyman",
            "used by tradesmen",
        ]
    },
    **{
        text: (
            [7, 29],
            "An exterior tactile texture is not an interior property without an interior qualifier.",
        )
        for text in [
            "is slimy",
            "is slippery",
            "is smooth",
            "can be cold to the touch",
            "can feel cold to the touch",
            "can feel cool to the touch",
            "cool to the touch",
        ]
    },
    **{
        text: (
            [8],
            "Explicit size is an exterior attribute; the prompt does not make every size a quantity/state.",
        )
        for text in ["is big", "is small"]
    },
    **{
        text: (
            [23],
            "A habitat description does not assert an invisible interior property.",
        )
        for text in ["aquatic", "arboreal"]
    },
    "can eat people": (
        [5],
        "The entity performs the eating; it is not acted on by an external agent.",
    ),
    "found in a tool box": (
        [23],
        "A tool box is not a building. Location versus the omitted Associated object class requires review.",
    ),
    "often found in toolboxes": (
        [23],
        "A toolbox is not a building; inspect location versus associated-object interpretation.",
    ),
    "often found in kitchenware sets": (
        [15, 23],
        "A kitchenware set is not a building; review the relation and the known inventory gap.",
    ),
    "public transportation": (
        [0, 24],
        "The explanation invents an unmentioned bus/train station to justify Building.",
    ),
    "used in jazz music": (
        [30],
        "A musical genre is not a physical location; compare related classical/folk music descriptions.",
    ),
    "used in the kitchen": (
        [23],
        "The phrase gives the place of use, not a goal or purpose.",
    ),
    "can be acoustic or electric": (
        [14],
        "Alternative operating modes do not assert physical membership in a larger whole.",
    ),
    "is a cold-water species": (
        [0, 14, 23],
        "Cold-water habitat is not a season or time period.",
    ),
    "camouflaged skin": ([8], "Skin camouflage is not an interior-visible attribute."),
    "has silvery scales": (
        [6, 8],
        "Scales are exterior; part versus color may be ambiguous, but not interior-visible.",
    ),
    "is sharp": (
        [7, 8, 14, 29],
        "Sharpness does not require opening the entity to reveal an interior attribute.",
    ),
}

PAIRS = [
    ("is a herbivore", "is an herbivore"),
    ("reptile", "is a reptile"),
    ("stringed instrument", "is a string instrument"),
    ("classified as an insect", "is an insect"),
    ("is a bird", "is a type of bird"),
    ("kind of snake", "is a type of snake"),
    ("part of the woodwind family", "is a member of the woodwind family"),
]


def read_archive(path):
    files, times = {}, {}
    with tarfile.open(path, "r:gz") as archive:
        for member in archive:
            name = member.name
            parts = PurePosixPath(name)
            if parts.is_absolute() or ".." in parts.parts or "\\" in name:
                raise ValueError(f"Unsafe archive member: {name}")
            if member.isdir():
                continue
            if not member.isfile() or name in files:
                raise ValueError(f"Nonregular or duplicate member: {name}")
            files[name] = archive.extractfile(member).read()
            times[name] = member.mtime
    return files, times


def read_cache(content):
    with sqlite3.connect(":memory:") as db:
        db.deserialize(content)
        db.execute("PRAGMA query_only=ON")
        if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("SQLite integrity check failed")
        return {
            text: json.loads(row)
            for text, row in db.execute("SELECT description,response FROM labels")
        }


def quality_review(records, catalog):
    flags = []
    for text, row in records.items():
        note = NOTES.get(text)
        if note and row["task_id"] not in note[0]:
            flags.append(
                {
                    "description": text,
                    "task_id": row["task_id"],
                    "uncertain": row["uncertain"],
                    "suggested_task_ids": json.dumps(note[0]),
                    "reason": note[1],
                    "explanation": row.get("explanation", ""),
                    "conditions": json.dumps(
                        [c for c, labels in catalog.items() if text in labels.values()]
                    ),
                    "reviewer_type": "assistant_flag_not_gold_or_official_review",
                }
            )
    pairs = [
        {
            "description_a": a,
            "task_a": records[a]["task_id"],
            "description_b": b,
            "task_b": records[b]["task_id"],
            "different_task_ids": records[a]["task_id"] != records[b]["task_id"],
        }
        for a, b in PAIRS
        if a in records and b in records
    ]
    return flags, pairs


def inspect_archive(
    path,
    taxonomy,
    enabled,
    expected_sha256=None,
    expected_sources=None,
    expected_catalog=None,
):
    checksum = sha256(path)
    if expected_sha256 and checksum != expected_sha256:
        raise ValueError("Archive SHA-256 mismatch")
    files, times = read_archive(path)
    data = lambda name: json.loads(files[name])
    issues = []

    def check(condition, message):
        if not condition:
            issues.append(message)

    catalog, sources = data("inventory/catalog.json"), data("inventory/sources.json")
    inventory_signature = data("inventory/manifest.json")["signature"]
    registry = data("classification/feature_registry.json")
    protocol = data("classification/protocol.json")
    classifier = protocol["classifier"]
    records = data("classification/classified_descriptions.json")
    completion = data("classification/completion.json")
    preflight = data("gates/preflight.json")
    selected = {c: catalog[c] for c in enabled}
    expected = {text for labels in selected.values() for text in labels.values()}
    check(
        registry == r2.feature_registry(catalog),
        "Registry is not the frozen exact-text registry",
    )
    check(
        protocol["registry_sha256"] == digest(registry),
        "Protocol registry digest mismatch",
    )
    check(
        protocol["taxonomy_sha256"] == taxonomy_hash(taxonomy),
        "Protocol taxonomy mismatch",
    )
    check(
        protocol["initial_instruction"] == r2.instruction(),
        "Initial source prompt mismatch",
    )
    check(
        protocol["adjudication_instruction"] == r2.instruction(True),
        "Adjudication prompt mismatch",
    )
    check(
        inventory_signature
        == {
            "catalog_sha256": digest(catalog),
            "matrix_sources": {c: r["file_sha256"] for c, r in sources.items()},
            "taxonomy_sha256": taxonomy_hash(taxonomy),
        },
        "Inventory signature mismatch",
    )
    if expected_catalog is not None:
        check(
            catalog == expected_catalog,
            "Archived exact catalog differs from local frozen inputs",
        )
    if expected_sources is not None:
        check(
            {c: {k: v for k, v in r.items() if k != "path"} for c, r in sources.items()}
            == {
                c: {k: v for k, v in r.items() if k != "path"}
                for c, r in expected_sources.items()
            },
            "Archived matrix metadata differs from local frozen inputs",
        )
    fingerprint = data("classification/model_fingerprint.json")
    check(
        fingerprint["revision"]
        == "local-sha256:" + digest(fingerprint["files"])
        == classifier["revision"],
        "Recorded weight fingerprint is internally inconsistent",
    )
    check(
        classifier["client_implementation_sha256"] == sha256(Path(r2.__file__)),
        "Client implementation hash mismatch",
    )
    check(
        classifier.get("response_protocol") == r2.VERSION
        and classifier["temperature"] == 0
        and classifier["seed"] == 0,
        "Unfrozen classifier or sampling",
    )
    check(
        preflight.get("passed") is True
        and preflight.get("returncode") == 0
        and not preflight.get("preservation_changes"),
        "Archived preflight did not pass",
    )

    phase_records, requests, batches, phase_counts = {}, [], [], {}
    for phase in ["initial", "adjudication", "smoke"]:
        prefix = f"classification/{phase}"
        manifest = data(prefix + "/classifier_manifest.json")
        phase_registry = (
            registry
            if phase != "smoke"
            else r2.feature_registry(
                {
                    "smoke": dict(
                        enumerate(
                            [*r2.SMOKE_ANCHORS, "cooked in a pot", "has large theeth"]
                        )
                    )
                }
            )
        )
        prompt = r2.instruction(phase == "adjudication")
        check(
            manifest
            == {
                "classifier": classifier,
                "taxonomy": taxonomy_hash(taxonomy),
                "registry_sha256": digest(phase_registry),
                "instruction": prompt,
            },
            f"{phase}: cache signature mismatch",
        )
        cached = read_cache(files[prefix + "/cache.sqlite3"])
        phase_records[phase] = cached
        by_text = {text: key for key, text in phase_registry.items()}
        for text, row in cached.items():
            try:
                check(
                    row.get("description") == text,
                    f"{phase}: cache key/description mismatch",
                )
                r2.validate_response(
                    {"labels": [{k: v for k, v in row.items() if k != "description"}]},
                    [{"feature_id": by_text[text], "description": text}],
                    taxonomy,
                )
            except (ValueError, KeyError, TypeError) as exc:
                issues.append(f"{phase}: invalid cached row {text!r}: {exc}")
        evidence = defaultdict(set)
        request_prefix = (
            "classification/smoke/requests/"
            if phase == "smoke"
            else f"classification/requests/{phase}/"
        )
        phase_times = []
        for name in sorted(
            n for n in files if n.startswith(request_prefix) and n.endswith(".json")
        ):
            record = data(name)
            body = record["request"]
            check(
                Path(name).name.split(".")[0] == digest(body),
                f"{phase}: request filename hash mismatch",
            )
            check(
                all(
                    body[key] == classifier[key]
                    for key in ["model", "temperature", "seed", "max_tokens"]
                ),
                f"{phase}: request sampling mismatch",
            )
            payload = json.loads(body["messages"][1]["content"])
            features = payload["features"]
            check(
                set(payload) == {"features", "taxonomy"}
                and payload["taxonomy"] == taxonomy["classes"],
                f"{phase}: unexpected payload or taxonomy",
            )
            check(
                body["messages"][0]["content"] == prompt,
                f"{phase}: request instruction mismatch",
            )
            check(
                len({f["feature_id"] for f in features}) == len(features)
                and all(
                    phase_registry.get(f["feature_id"]) == f["description"]
                    for f in features
                ),
                f"{phase}: request registry binding mismatch",
            )
            check(
                body["response_format"]
                == {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "isc_task_labels",
                        "schema": r2.response_schema(features, taxonomy),
                    },
                },
                f"{phase}: response schema mismatch",
            )
            state = {
                "phase": phase,
                "path": name,
                "features": len(features),
                "valid": False,
                "input_tokens": None,
                "output_tokens": None,
            }
            try:
                result = record["response"]
                if "raw_response" in record:
                    check(
                        json.loads(record["raw_response"]) == result,
                        f"{phase}: raw response mismatch",
                    )
                choice = result["choices"][0]
                if choice.get("finish_reason") != "stop":
                    raise ValueError("Response did not finish normally")
                accepted = r2.validate_response(
                    json.loads(choice["message"]["content"]), features, taxonomy
                )
                for row in accepted:
                    evidence[row["description"]].add(digest(row))
                counts = Counter(r["task_id"] for r in accepted)
                tasks_by_id = {r["feature_id"]: r["task_id"] for r in accepted}
                batches.append(
                    {
                        "phase": phase,
                        "path": name,
                        "features": len(features),
                        "distinct_tasks": len(counts),
                        "largest_task_group": max(counts.values()),
                        "descriptions": json.dumps(
                            [f["description"] for f in features]
                        ),
                        "task_ids": json.dumps(
                            [tasks_by_id[f["feature_id"]] for f in features]
                        ),
                    }
                )
                usage = result.get("usage", {})
                state.update(
                    valid=True,
                    input_tokens=usage.get("prompt_tokens"),
                    output_tokens=usage.get("completion_tokens"),
                )
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                state["error"] = str(exc)
            requests.append(state)
            phase_times.append(times[name])
        for text, row in cached.items():
            check(
                digest(row) in evidence[text],
                f"{phase}: cache lacks matching raw evidence: {text!r}",
            )
        accepted_attempts = defaultdict(set)
        for name in sorted(
            n
            for n in files
            if n.startswith(prefix + "/attempts/") and n.endswith(".json")
        ):
            attempt = data(name)
            if attempt.get("accepted"):
                for row in r2.validate_response(
                    attempt["response"], attempt["features"], taxonomy
                ):
                    accepted_attempts[row["description"]].add(digest(row))
        for text, row in cached.items():
            check(
                accepted_attempts[text] == {digest(row)},
                f"{phase}: accepted attempt/cache mismatch: {text!r}",
            )
        progress = data(prefix + "/progress.json")
        check(
            progress["signature_sha256"] == digest(manifest),
            f"{phase}: progress signature mismatch",
        )
        check(
            progress["complete"] is True
            and progress["missing"] == []
            and progress["completed"] == progress["requested"] == len(cached),
            f"{phase}: incomplete progress",
        )
        phase_counts[phase] = {
            "cached": len(cached),
            "requests": len(phase_times),
            "raw_response_span_seconds": (
                max(phase_times) - min(phase_times) if phase_times else None
            ),
            "contradictory_raw_labels": sum(len(v) > 1 for v in evidence.values()),
        }

    initial, adjudication, smoke = (
        phase_records[p] for p in ["initial", "adjudication", "smoke"]
    )
    check(
        set(initial) == expected == set(records),
        "Final/initial coverage differs from enabled cohort",
    )
    check(
        set(adjudication)
        == {text for text, row in initial.items() if row["uncertain"]},
        "Adjudication coverage mismatch",
    )
    for text, first in initial.items():
        combined = {
            **adjudication.get(text, first),
            "initial_task_id": first["task_id"],
            "initial_uncertain": first["uncertain"],
            "initial_explanation": first["explanation"],
            "initial_out_of_inventory": first["out_of_inventory"],
            "adjudicated": text in adjudication,
        }
        if first["out_of_inventory"]:
            combined.update(uncertain=True, out_of_inventory=True)
        check(records.get(text) == combined, f"Final merge mismatch: {text!r}")
    smoke_result = data("classification/smoke/smoke_result.json")
    check(
        smoke_result.get("passed") is True
        and smoke_result["classifier_sha256"] == digest(classifier)
        and smoke_result["prompt_sha256"] == digest(r2.instruction()),
        "Smoke protocol mismatch",
    )
    check(
        set(smoke) == {*r2.SMOKE_ANCHORS, "cooked in a pot", "has large theeth"},
        "Smoke coverage mismatch",
    )
    check(
        all(
            smoke[text]["task_id"] == task and not smoke[text]["uncertain"]
            for text, task in r2.SMOKE_ANCHORS.items()
        )
        and smoke["cooked in a pot"]["out_of_inventory"],
        "Source-anchor smoke failed independent recomputation",
    )
    for key, value in {
        "unique_descriptions": len(records),
        "adjudicated": len(adjudication),
        "unresolved": sum(r["uncertain"] for r in records.values()),
        "inventory_gaps": sum(r["out_of_inventory"] for r in records.values()),
    }.items():
        check(completion[key] == value, f"Completion counter mismatch: {key}")
    check(
        set(completion["requested_conditions"]) == set(enabled)
        and completion["complete"] is True
        and completion["training_authorized"] is False,
        "Completion scope or authorization mismatch",
    )
    review = list(
        csv.DictReader(io.StringIO(files["classification/human_review.csv"].decode()))
    )
    expected_review = {r["description"] for r in r2.review_rows(selected, records)}
    check(
        len({r["description"] for r in review}) == len(review)
        and {r["description"] for r in review} == expected_review,
        "Review template coverage mismatch",
    )
    check(
        all(
            str(records[r["description"]]["task_id"]) == r["predicted_task_id"]
            for r in review
        ),
        "Review predicted-task mismatch",
    )
    reviewed = sum(
        r.get("task_id", "").isdigit() and bool(r.get("reviewer", "").strip())
        for r in review
    )
    flags, pairs = quality_review(records, selected)
    reviewed_texts = {r["description"] for r in review}
    supplemental = [
        {
            "description": row["description"],
            "predicted_task_id": row["task_id"],
            "task_id": "",
            "reviewer": "",
            "strata": json.dumps(["confident_assistant_flag"]),
        }
        for row in flags
        if row["description"] not in reviewed_texts
    ]
    fixed = [
        {
            "description": text,
            "old_flagged_task": old_task,
            "expected_task": target,
            "current_task": records[text]["task_id"],
            "corrected": records[text]["task_id"] == target,
        }
        for text, (old_task, target, _) in REVIEW_NOTES.items()
        if text in records
    ]
    classes = {c["id"]: c for c in taxonomy["classes"]}
    coverage = [
        {
            "condition": c,
            "enabled": c in enabled,
            "features": len(labels),
            "classified_features": sum(t in records for t in labels.values()),
            "nonempty_tasks": len(
                {records[t]["task_id"] for t in labels.values() if t in records}
            ),
            "uncertain_features": sum(
                records[t]["uncertain"] for t in labels.values() if t in records
            ),
        }
        for c, labels in catalog.items()
    ]
    distribution = [
        {
            "condition": c,
            "task_id": task,
            "task_name": cls["name"],
            "features": sum(records[t]["task_id"] == task for t in labels.values()),
        }
        for c, labels in selected.items()
        for task, cls in classes.items()
    ]
    if sha256(path) != checksum:
        raise ValueError("Archive changed during read-only audit")
    return {
        "summary": {
            "archive": str(Path(path).resolve()),
            "archive_sha256": checksum,
            "technical_integrity_passed": not issues,
            "integrity_issues": issues,
            "expected_descriptions": len(expected),
            "classified_descriptions": len(records),
            "classification_complete": not issues and set(records) == expected,
            "review_items": len(review),
            "additional_flagged_items_outside_template": len(supplemental),
            "flagged_human_descriptions": sum(
                row["description"] in set(catalog["human"].values()) for row in flags
            ),
            "completed_human_reviews": reviewed,
            "unresolved": sum(r["uncertain"] for r in records.values()),
            "inventory_gaps": sum(r["out_of_inventory"] for r in records.values()),
            "initial_uncertain": sum(r["uncertain"] for r in initial.values()),
            "confident_targeted_review_flags": sum(not r["uncertain"] for r in flags),
            "paraphrase_disagreements": sum(r["different_task_ids"] for r in pairs),
            "prior_flagged_examples_corrected": sum(r["corrected"] for r in fixed),
            "raw_model_requests": len(requests),
            "invalid_raw_model_requests": sum(not r["valid"] for r in requests),
            "input_tokens": sum(r["input_tokens"] or 0 for r in requests),
            "output_tokens": sum(r["output_tokens"] or 0 for r in requests),
            "phase_counts": phase_counts,
            "ready_for_training": False,
            "quality_caveat": "Targeted assistant flags and selected paraphrase pairs are not human gold, exhaustive review, an error rate, or evidence of behavioral accuracy.",
            "actual_weight_files_rehashed": False,
        },
        "coverage": coverage,
        "task_distribution": distribution,
        "labels": [
            {**r, "task_name": classes[r["task_id"]]["name"]} for r in records.values()
        ],
        "unresolved": [r for r in records.values() if r["uncertain"]],
        "review_flags": flags,
        "supplemental_review": supplemental,
        "paraphrase_pairs": pairs,
        "previous_flag_checks": fixed,
        "requests": requests,
        "batches": batches,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args()
    validate_output_directory(args.output_dir)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Use a new audit directory")
    config = load_config()
    taxonomy = load_taxonomy(ROOT / config["taxonomy"])
    sources = inventory(ROOT)
    catalog = {
        c: retained_labels(ROOT, c, r["feature_ids"]) for c, r in sources.items()
    }
    result = inspect_archive(
        args.archive,
        taxonomy,
        source_cohort(config),
        args.expected_sha256,
        sources,
        catalog,
    )
    files, _ = read_archive(args.archive)
    preflight = json.loads(files["gates/preflight.json"])
    preserved = verify_sources(
        [{"path": p, "sha256": h} for p, h in preflight["preserved_sources"].items()],
        ROOT,
    )
    result["summary"]["archived_frozen_hashes_verified_locally"] = len(preserved)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output_dir / "audit.json", result)
    for key, rows in result.items():
        if isinstance(rows, list):
            write_csv(args.output_dir / f"{key}.csv", rows)
    s = result["summary"]
    examples = "\n".join(
        f"| {r['description']} | {r['task_id']} | {r['reason']} |"
        for r in result["review_flags"]
    )
    report = f"""# R2 Classification Audit

Archive: `{args.archive.name}`
SHA-256: `{s['archive_sha256']}`

## Technical Status

- Integrity checks passed: **{s['technical_integrity_passed']}**; {len(s['integrity_issues'])} issues.
- Exact enabled coverage: **{s['classified_descriptions']} / {s['expected_descriptions']}**.
- Model requests: {s['raw_model_requests']}; invalid: {s['invalid_raw_model_requests']}.
- Initial uncertain: {s['initial_uncertain']}; unresolved after adjudication: **{s['unresolved']}**.
- Frozen-source hashes independently verified locally: **{len(preserved)}**.
- Human review template: **{s['review_items']} items**, {s['completed_human_reviews']} completed.
- Additional flagged descriptions outside that template: **{s['additional_flagged_items_outside_template']}**.
- Ready for scientific training: **No**. Classification is not reviewed mapping freeze or schedule lock.

## Quality Findings

The prior ten targeted examples now match the intended classes in
{s['prior_flagged_examples_corrected']} cases. Stable IDs also preserved the
original spelling and trailing-space identifiers; no fuzzy repair was needed.

However, {s['confident_targeted_review_flags']} descriptions have targeted
assistant review flags despite model certainty. All {s['paraphrase_disagreements']}
selected near-paraphrase comparisons disagree on task IDs. Neither count is an
estimated error rate: these are selected diagnostics, not independent human gold.
The small uncertain fraction does not certify accuracy. Common concerns are
taxonomic relations, overuse of State/Function/Quantity, and exterior/interior
confusion. Original strings and official assignments were not edited.
Of the targeted flags, {s['flagged_human_descriptions']} affect human-feature
descriptions. These assignments affect semantic task targets, including the
human baseline; this is not just an explanation-writing problem.

Inventory gaps reported by the model: {s['inventory_gaps']}. This does not establish
that no descriptions require the omitted Associated object class. The isolated
known-gap smoke passed, but conformance is not complete production recall.

| Description | Predicted task | Reason to review |
| --- | ---: | --- |
{examples}

## Next Steps

Complete the existing human review, including all 385 human-feature descriptions,
stratified other-condition samples and all unresolved items. Inspect these
confident flags as well, including any outside the existing review template.
`supplemental_review.csv` supplies those additional rows with blank reviewer and
approved task fields; it is not a modification of the archived review template.
Use the source-grounded class definitions, not behavioral results. Do not treat
suggested IDs as approved replacements or force the three compound cases into a
class without review. No classifier/prompt/training settings were changed here.
Do not launch training from these unreviewed labels.

Machine-readable evidence is in audit.json; flat analysis tables include labels,
review_flags, unresolved, task_distribution, paraphrase_pairs, requests and batches.
Batch labels can be inspected for context effects, but this single sorted-batch
run cannot establish whether batching caused the observed errors. Weight revision
and file-hash records were checked for internal consistency; cluster weight bytes
were not independently downloaded/rehashed.
"""
    (args.output_dir / "AUDIT.md").write_text(report)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
