import json
from pathlib import Path

import pytest

from leuven_expansion import luna_automated as auto


def test_original_domain_has_no_crosswalk_or_human_review_dependency():
    objects = auto.canonical_objects()
    assert len(objects) == 350 and len({r["object_id"] for r in objects}) == 350
    assert [int(r["object_index"]) for r in objects] == list(range(350))
    assert all(
        "legacy_current_object" not in r and "identity_reviewed" not in r
        for r in objects
    )
    assert (
        next(r for r in objects if r["original_name"] == "bowl")["category"] == "weapon"
    )


def test_resolution_preserves_source_and_uncertain_semantics():
    obj = next(r for r in auto.canonical_objects() if r["original_name"] == "bowl")
    suggestion = dict(
        object_id=obj["object_id"],
        inferred_meaning="a bow weapon",
        proposed_label="bow",
        confidence=0.95,
        uncertain=False,
        evidence=["source category weapon"],
        alternatives=["literal bowl"],
    )
    resolved = auto.resolve_record(obj, suggestion)
    assert (
        resolved["object_id"] == obj["object_id"]
        and resolved["original_name"] == "bowl"
    )
    assert (
        "bowl" in resolved["generation_target"]
        and "weapon" in resolved["generation_target"]
    )
    assert resolved["uncertain"] and resolved["lexical_change_proposed"]
    assert resolved["human_validated"] is False
    with pytest.raises(ValueError):
        auto.resolve_record(obj, dict(suggestion, object_id="DIFFERENT"))


def test_resolution_failure_falls_back_automatically_not_to_manual_review():
    obj = auto.canonical_objects()[0]
    resolved = auto.resolve_record(obj, None, error="invalid resolver output")
    assert obj["original_name"] in resolved["generation_target"]
    assert (
        resolved["uncertain"]
        and resolved["resolution_method"] == "source_metadata_fallback"
    )


def test_prepare_and_forecast_need_no_paid_calls_or_crosswalk_review(tmp_path):
    auto.prepare(tmp_path)
    result = auto.preflight(tmp_path, check_budget=False)
    assert result["ready"] and result["human_review_required"] is False
    assert result["objects"] == 350 and result["generation_responses"] == 42000
    forecast = auto.forecast(tmp_path)
    assert forecast["worst_case"]["total_usd"] > forecast["expected"]["total_usd"] > 0
    assert all(
        k in forecast["expected"]
        for k in (
            "resolution",
            "generation",
            "classification",
            "adjudication",
            "retries",
        )
    )
    assert forecast["paid_calls_made"] == 0


def test_preflight_honors_shared_financial_halt(tmp_path, monkeypatch):
    cfg = auto.config()
    cfg["budget_ledger"] = str(tmp_path / "budget/accounting.sqlite3")
    monkeypatch.setattr(auto, "config", lambda: cfg)
    auto.Journal(cfg["budget_ledger"], cap=50)
    (tmp_path / "budget/HALT.json").write_text(
        '{"reason":"uncertain prior provider receipt"}'
    )
    auto.prepare(tmp_path / "run")
    result = auto.preflight(tmp_path / "run")
    assert not result["ready"] and any("halt" in x.lower() for x in result["blockers"])


def test_generation_preserves_six_original_prompts_and_twenty_repetitions():
    from leuven_expansion.feature_prompts import load_generation_prompts

    obj = auto.resolve_record(auto.canonical_objects()[0], None)
    jobs = list(auto.generation_units([obj]))
    assert len(jobs) == 120
    for job in jobs:
        assert (
            job["system_prompt"]
            == load_generation_prompts(job["version"])[job["prompt_variant"]]
        )
        assert job["object_id"] == obj["object_id"]


def test_uncertain_task_labels_are_adjudicated_and_preserved():
    initial = dict(
        feature_id="f1",
        description="has a wooden handle",
        task_id=12,
        uncertain=True,
        out_of_inventory=False,
        explanation="material or part",
    )
    second = dict(
        initial,
        task_id=6,
        uncertain=True,
        explanation="external component; compound ambiguous",
    )
    result = auto.combine_labels(initial, second)
    assert result["automated"] and not result["human_validated"]
    assert result["uncertain"] and result["initial_task_id"] == 12
    assert result["adjudicated_task_id"] == 6
    assert 0 <= result["task_id"] < 33 and result["adjudication_performed"]
    assert result["explanation"] == second["explanation"]


def test_failed_adjudication_keeps_initial_label_and_uncertainty():
    initial = dict(
        feature_id="f",
        description="has a handle",
        task_id=6,
        uncertain=True,
        out_of_inventory=False,
        explanation="part",
    )
    result = auto.combine_labels(initial, error="invalid_response")
    assert (
        result["task_id"] == 6 and result["uncertain"] and not result["human_validated"]
    )
    assert result["adjudication_error"] == "invalid_response"


def test_missing_data_blocks_training_but_not_human_review(tmp_path):
    auto.prepare(tmp_path)
    qc = auto.quality_control(tmp_path)
    assert not qc["training_ready"] and not qc["human_review_required"]
    assert qc["generation"]["missing_units"] == 42000


def test_automatic_bounded_retry_and_completed_unit_resume(tmp_path):
    auto.prepare(tmp_path)
    calls = []

    class Backend:
        def scope(self, key, role):
            calls.append((key, role))
            return key

    def invalid(unit, client):
        raise ValueError("known malformed JSON")

    fallback = lambda unit, error: dict(uncertain=True, error=error)
    kwargs = dict(
        output=tmp_path,
        stage="resolve",
        units=[dict(key="fixture")],
        worker=invalid,
        role="resolution",
        backend=Backend(),
        fallback=fallback,
    )
    first = auto.collect(**kwargs)
    assert first["complete"] and len(calls) == 2
    auto.collect(**kwargs)
    assert len(calls) == 2
    rows = list(auto.complete_rows(tmp_path, "resolve"))
    assert rows[0][1]["uncertain"]


def test_v2_is_only_an_offline_recovery_audit(tmp_path):
    auto.prepare(tmp_path)
    report = auto.audit_v2_dictionary(tmp_path)
    assert report["original_feature_slots"] == 2541
    assert report["judgments_dispatched"] == 0
    assert not report["full_v2_authorized"]


def test_complete_automatic_pipeline_and_matrix_consistency(tmp_path, monkeypatch):
    import sqlite3

    auto.prepare(tmp_path)

    def fake_collect(output, stage, units, worker, role, backend, fallback=None):
        folder = output / "production" / stage / "0000"
        folder.mkdir(parents=True)
        auto.task.freeze(folder / "protocol.json", auto.protocol(output, stage))
        n = 0
        with sqlite3.connect(folder / "responses.sqlite3") as db:
            db.execute(
                "CREATE TABLE units (key TEXT PRIMARY KEY,payload TEXT,result TEXT,status TEXT)"
            )
            for u in units:
                if stage == "resolve":
                    o = u["object"]
                    r = auto.resolve_record(
                        o,
                        dict(
                            object_id=o["object_id"],
                            proposed_label=o["original_name"].replace("_", " "),
                            inferred_meaning=o["original_name"],
                            confidence=0.9,
                            uncertain=False,
                            evidence=["source metadata"],
                            alternatives=[],
                        ),
                    )
                elif stage == "generate":
                    r = dict(
                        features=["has a part"],
                        raw_json=json.dumps(
                            dict(
                                target_word=u["word_normalized"],
                                features=["has a part"],
                            )
                        ),
                    )
                else:
                    r = dict(
                        labels=[
                            dict(
                                feature_id=f["feature_id"],
                                description=f["description"],
                                task_id=6,
                                uncertain=stage == "classify_initial",
                                out_of_inventory=False,
                                explanation="fixture",
                            )
                            for f in u["features"]
                        ]
                    )
                db.execute(
                    "INSERT INTO units VALUES (?,?,?,?)",
                    (u["key"], json.dumps(u), json.dumps(r), "done"),
                )
                n += 1
        status = dict(
            complete=True,
            completed=n,
            pending=0,
            database_sha256=auto.task.sha(folder / "responses.sqlite3"),
        )
        auto.task.atomic_json(folder / "status.json", status)
        return status

    monkeypatch.setattr(auto, "collect", fake_collect)
    qc = auto.run_pipeline(tmp_path, None)
    assert qc["training_ready"] and qc["generation"]["valid_units"] == 42000
    assert qc["labels"]["uncertain"] == 1 and not qc["human_review_required"]
    manifest = json.loads((tmp_path / "semantic_matrices_manifest.json").read_text())
    assert len(manifest["conditions"]) == 6 and not manifest["human_validated"]
    path = tmp_path / "finalized/generate/v3_A_source_only.csv"
    rows = auto.task.read_csv(path)
    feature = next(k for k in rows[0] if k != "object_id")
    rows[0][feature] = "0"
    auto.task.write_csv(path, rows)
    # Even a materializer that hashes its own erroneous output must be caught.
    metadata = json.loads((path.parent / "manifest.json").read_text())
    metadata["files"][path.name] = auto.task.sha(path)
    auto.task.atomic_json(path.parent / "manifest.json", metadata)
    assert not auto.quality_control(tmp_path)["training_ready"]
