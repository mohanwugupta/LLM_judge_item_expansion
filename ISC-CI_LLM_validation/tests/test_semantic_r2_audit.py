import io
import json
import sqlite3
import tarfile

from audit_semantic_classification_r2 import (
    read_archive,
    read_cache,
    quality_review,
    inspect_archive,
)


def test_snapshot_and_sqlite_are_read_only_and_unsafe_members_rejected(tmp_path):
    db = sqlite3.connect(":memory:")
    db.execute(
        "CREATE TABLE labels(description TEXT PRIMARY KEY,response TEXT NOT NULL)"
    )
    row = {"description": "has a tail", "task_id": 6}
    db.execute("INSERT INTO labels VALUES (?,?)", (row["description"], json.dumps(row)))
    db.commit()
    content = db.serialize()
    db.close()
    path = tmp_path / "run.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        member = tarfile.TarInfo("classification/initial/cache.sqlite3")
        member.size = len(content)
        archive.addfile(member, io.BytesIO(content))
    before = path.read_bytes()
    files, _ = read_archive(path)
    assert read_cache(files["classification/initial/cache.sqlite3"]) == {
        "has a tail": row
    }
    assert path.read_bytes() == before
    with tarfile.open(path, "w:gz") as archive:
        member = tarfile.TarInfo("../escape")
        member.size = 1
        archive.addfile(member, io.BytesIO(b"x"))
    import pytest

    with pytest.raises(ValueError, match="Unsafe"):
        read_archive(path)


def test_confident_errors_and_paraphrase_disagreements_are_flags_not_relabels():
    records = {
        "has an on/off switch": {"task_id": 24, "uncertain": False},
        "is a herbivore": {"task_id": 0, "uncertain": False},
        "is an herbivore": {"task_id": 2, "uncertain": False},
        "has a tail": {"task_id": 6, "uncertain": False},
    }
    catalog = {"human": {"h1": "has an on/off switch"}, "v2": {"v1": "is an herbivore"}}
    before = json.dumps(records, sort_keys=True)
    flags, pairs = quality_review(records, catalog)
    assert any(row["description"] == "has an on/off switch" for row in flags)
    assert len(pairs) == 1 and pairs[0]["different_task_ids"]
    assert not any(row["description"] == "has a tail" for row in flags)
    assert json.dumps(records, sort_keys=True) == before
    assert all(
        row["reviewer_type"] == "assistant_flag_not_gold_or_official_review"
        for row in flags
    )


def complete_snapshot(tmp_path, corrupt_raw=False, corrupt_final=False):
    import csv
    from pathlib import Path
    from semantic_retraining import classification_r2 as r2
    from semantic_retraining.inventory import sha256
    from semantic_retraining.provenance import digest
    from semantic_retraining.taxonomy import load_taxonomy, taxonomy_hash

    taxonomy = load_taxonomy(
        Path(r2.__file__).parents[1] / "configs/task_taxonomy_32_reconstructed.json"
    )
    catalog = {"human": {"h1": "has a tail", "h2": "is a reptile"}}
    registry = r2.feature_registry(catalog)
    fingerprint = {"files": {"model.safetensors": "fixture-hash"}}
    fingerprint["revision"] = "local-sha256:" + digest(fingerprint["files"])
    config = {
        "model": "fixture",
        "temperature": 0,
        "seed": 0,
        "max_tokens": 2048,
        "response_protocol": r2.VERSION,
        "revision": fingerprint["revision"],
        "client_implementation_sha256": sha256(Path(r2.__file__)),
    }
    files = {}

    def add(name, value):
        files[name] = json.dumps(value).encode()

    sources = {"human": {"file_sha256": "fixture-matrix"}}
    add("inventory/catalog.json", catalog)
    add("inventory/sources.json", sources)
    add(
        "inventory/manifest.json",
        {
            "signature": {
                "catalog_sha256": digest(catalog),
                "matrix_sources": {"human": "fixture-matrix"},
                "taxonomy_sha256": taxonomy_hash(taxonomy),
            }
        },
    )
    add("classification/feature_registry.json", registry)
    add("classification/model_fingerprint.json", fingerprint)
    add(
        "classification/protocol.json",
        {
            "classifier": config,
            "registry_sha256": digest(registry),
            "taxonomy_sha256": taxonomy_hash(taxonomy),
            "initial_instruction": r2.instruction(),
            "adjudication_instruction": r2.instruction(True),
        },
    )
    add(
        "gates/preflight.json",
        {"passed": True, "returncode": 0, "preservation_changes": []},
    )
    cached = {}
    for phase in ["initial", "adjudication", "smoke"]:
        prefix = f"classification/{phase}"
        current = (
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
        texts = list(current.values()) if phase != "adjudication" else []
        rows = [
            {
                "feature_id": key,
                "task_id": r2.SMOKE_ANCHORS.get(
                    text, 0 if text == "is a reptile" else 6
                ),
                "uncertain": text == "cooked in a pot",
                "out_of_inventory": text == "cooked in a pot",
                "explanation": "Fixture evidence.",
                "description": text,
            }
            for key, text in current.items()
            if text in texts
        ]
        cached[phase] = {r["description"]: r for r in rows}
        manifest = {
            "classifier": config,
            "taxonomy": taxonomy_hash(taxonomy),
            "registry_sha256": digest(current),
            "instruction": r2.instruction(phase == "adjudication"),
        }
        add(prefix + "/classifier_manifest.json", manifest)
        add(
            prefix + "/progress.json",
            {
                "complete": True,
                "missing": [],
                "requested": len(rows),
                "completed": len(rows),
                "signature_sha256": digest(manifest),
            },
        )
        db = sqlite3.connect(":memory:")
        db.execute(
            "CREATE TABLE labels(description TEXT PRIMARY KEY,response TEXT NOT NULL)"
        )
        db.executemany(
            "INSERT INTO labels VALUES (?,?)",
            [(r["description"], json.dumps(r)) for r in rows],
        )
        db.commit()
        files[prefix + "/cache.sqlite3"] = db.serialize()
        db.close()
        if not rows:
            continue
        features = [
            {"feature_id": r["feature_id"], "description": r["description"]}
            for r in rows
        ]
        wire = {
            "labels": [{k: v for k, v in r.items() if k != "description"} for r in rows]
        }
        add(
            prefix + "/attempts/one.json",
            {"accepted": True, "response": wire, "features": features},
        )
        body = {
            key: config[key] for key in ["model", "temperature", "seed", "max_tokens"]
        }
        body.update(
            messages=[
                {"role": "system", "content": manifest["instruction"]},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"features": features, "taxonomy": taxonomy["classes"]}
                    ),
                },
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "isc_task_labels",
                    "schema": r2.response_schema(features, taxonomy),
                },
            },
        )
        altered = json.loads(json.dumps(wire))
        if corrupt_raw and phase == "initial":
            altered["labels"][0]["task_id"] = 9
        response = {
            "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps(altered)}}
            ]
        }
        log = {
            "request": body,
            "response": response,
            "raw_response": json.dumps(response),
        }
        target = (
            prefix + "/requests/"
            if phase == "smoke"
            else f"classification/requests/{phase}/"
        )
        add(target + digest(body) + ".fixture.json", log)
    final = {
        text: {
            **row,
            "initial_task_id": row["task_id"],
            "initial_uncertain": row["uncertain"],
            "initial_explanation": row["explanation"],
            "initial_out_of_inventory": row["out_of_inventory"],
            "adjudicated": False,
        }
        for text, row in cached["initial"].items()
    }
    if corrupt_final:
        final["has a tail"]["task_id"] = 9
    add("classification/classified_descriptions.json", final)
    add(
        "classification/completion.json",
        {
            "unique_descriptions": 2,
            "adjudicated": 0,
            "unresolved": 0,
            "inventory_gaps": 0,
            "requested_conditions": ["human"],
            "complete": True,
            "training_authorized": False,
        },
    )
    add(
        "classification/smoke/smoke_result.json",
        {
            "passed": True,
            "classifier_sha256": digest(config),
            "prompt_sha256": digest(r2.instruction()),
        },
    )
    stream = io.StringIO()
    writer = csv.DictWriter(
        stream,
        fieldnames=[
            "description",
            "predicted_task_id",
            "task_id",
            "reviewer",
            "strata",
        ],
    )
    writer.writeheader()
    writer.writerows(
        {**r, "strata": json.dumps(r["strata"])} for r in r2.review_rows(catalog, final)
    )
    files["classification/human_review.csv"] = stream.getvalue().encode()
    path = tmp_path / "complete.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for name, content in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return path, taxonomy


def test_complete_snapshot_is_verified_but_does_not_authorize_training(tmp_path):
    path, taxonomy = complete_snapshot(tmp_path)
    before = path.read_bytes()
    result = inspect_archive(path, taxonomy, ["human"])
    assert result["summary"]["technical_integrity_passed"]
    assert result["summary"]["classification_complete"]
    assert not result["summary"]["ready_for_training"]
    assert result["summary"]["completed_human_reviews"] == 0
    assert before == path.read_bytes()


def test_saved_labels_without_matching_raw_predictions_are_not_certified(tmp_path):
    path, taxonomy = complete_snapshot(tmp_path, corrupt_raw=True)
    result = inspect_archive(path, taxonomy, ["human"])
    assert not result["summary"]["technical_integrity_passed"]
    assert any(
        "raw evidence" in issue for issue in result["summary"]["integrity_issues"]
    )


def test_posthoc_final_relabel_is_detected(tmp_path):
    path, taxonomy = complete_snapshot(tmp_path, corrupt_final=True)
    result = inspect_archive(path, taxonomy, ["human"])
    assert not result["summary"]["technical_integrity_passed"]
    assert any(
        "Final merge mismatch" in issue
        for issue in result["summary"]["integrity_issues"]
    )
