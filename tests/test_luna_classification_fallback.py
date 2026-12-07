import json
import sqlite3

import pytest

from leuven_expansion import luna_automated as auto
from leuven_expansion import luna_throughput as fast
from leuven_expansion import luna_automatic_recovery as automatic
from leuven_expansion import luna_classification_fallback as fallback

AUTH = dict(
    authorized_by="user",
    date="2026-11-24",
    record="Allow bounded single-feature fallback",
)


def reply(labels):
    return dict(
        id="fixture",
        model="gpt-6-luna",
        status="completed",
        output=[
            dict(
                content=[dict(type="output_text", text=json.dumps(dict(labels=labels)))]
            )
        ],
        usage=dict(input_tokens=100, output_tokens=50),
    )


def label(fid):
    return dict(
        feature_id=fid,
        task_id=6,
        uncertain=True,
        out_of_inventory=False,
        explanation="fixture",
    )


def setup(tmp_path, monkeypatch, second_timeout=False):
    cfg = auto.config()
    cfg["budget_ledger"] = str(tmp_path / "budget/accounting.sqlite3")
    monkeypatch.setattr(auto, "config", lambda: cfg)
    out = tmp_path / "isc_stage1_luna_automated_fixture"
    auto.prepare(out)
    ledger = tmp_path / "budget/accounting.sqlite3"
    features = [
        dict(feature_id="F" + "0" * 64, description="has wings"),
        dict(feature_id="F" + "1" * 64, description="has a tail"),
    ]
    unit = dict(key=auto.task.digest(features), features=features)
    old = []

    def bad(payload):
        old.append(payload)
        if second_timeout and len(old) == 2:
            raise TimeoutError("fixture")
        return reply([label(features[0]["feature_id"])] * 2)

    api = auto.hosted.PaidBackend(
        out, ledger, cfg, transport=bad, counter=lambda p: 100, pace=False
    )
    for i in range(2):
        with pytest.raises((ValueError, auto.hosted.RunHalted)):
            auto.hosted.classify_one(
                unit,
                api.scope(
                    f'automated:classify_initial:{unit["key"]}:attempt{i}',
                    "classification",
                ),
            )
    return out, ledger, unit


def test_singletons_reuse_original_classifier_and_never_repeat_paid_calls(
    tmp_path, monkeypatch
):
    out, ledger, unit = setup(tmp_path, monkeypatch)
    fallback.enable_policy(out, ledger, authorization=AUTH)
    paid = []

    def transport(payload):
        features = json.loads(payload["input"][1]["content"])["features"]
        assert len(features) == 1
        assert features[0] in unit["features"]
        paid.append(payload)
        return reply([label(features[0]["feature_id"])])

    with fast.runtime_environment(workers=2):
        api = auto.hosted.PaidBackend(
            out,
            ledger,
            auto.config(),
            transport=transport,
            counter=lambda p: 100,
            pace=False,
        )
        result = auto.collect(
            out,
            "classify_initial",
            [unit],
            auto.hosted.classify_one,
            "classification",
            api,
        )
        assert result["complete"]
        result = auto.collect(
            out,
            "classify_initial",
            [unit],
            auto.hosted.classify_one,
            "classification",
            api,
        )
        assert result["complete"]
    assert len(paid) == 2 and auto.Journal(ledger, cap=50).report()["n_jobs"] == 4
    rows = list(auto.complete_rows(out, "classify_initial"))
    assert rows[0][1]["singleton_fallback"]
    assert all(r["uncertain"] for r in rows[0][1]["labels"])


def test_second_attempt_timeout_is_quarantined_only_under_explicit_fallback_policy(
    tmp_path, monkeypatch
):
    out, ledger, unit = setup(tmp_path, monkeypatch, second_timeout=True)
    automatic.enable_automatic_policy(
        out,
        ledger,
        authorization=dict(
            AUTH, record="Apply bounded recovery automatically across stages"
        ),
    )
    before = auto.Journal(ledger, cap=50).report()
    with pytest.raises(ValueError):
        automatic.recover_pending_timeouts(out, ledger)
    fallback.enable_policy(out, ledger, authorization=AUTH)
    records = automatic.recover_pending_timeouts(out, ledger)
    assert len(records) == 1 and records[0]["replacement_mode"] == "singleton_fallback"
    assert auto.Journal(ledger, cap=50).report()["reserved"] == before["reserved"]
    assert not (ledger.parent / "HALT.json").exists()
    assert not automatic.manual.load_routes(
        ledger, auto.config()["protocol"] + ":" + out.name
    )


def test_fallback_needs_approval_and_two_exhausted_slots(tmp_path, monkeypatch):
    out, ledger, unit = setup(tmp_path, monkeypatch)
    assert fallback.inspect_exhausted(out, ledger, "classify_initial", unit) is None
    fallback.enable_policy(out, ledger, authorization=AUTH)
    assert fallback.inspect_exhausted(out, ledger, "classify_initial", unit)
    with sqlite3.connect(ledger) as db:
        db.execute(
            "DELETE FROM jobs WHERE json_extract(request,'$.unit') LIKE '%:attempt1'"
        )
    assert fallback.inspect_exhausted(out, ledger, "classify_initial", unit) is None


def test_valid_prior_batch_is_not_reclassified(tmp_path, monkeypatch):
    out, ledger, unit = setup(tmp_path, monkeypatch)
    fallback.enable_policy(out, ledger, authorization=AUTH)
    with sqlite3.connect(ledger) as db:
        lid, raw = db.execute(
            "SELECT id,response FROM jobs WHERE json_extract(request,'$.unit') LIKE '%:attempt0'"
        ).fetchone()
        receipt = json.loads(raw)
        receipt["raw_text"] = json.dumps(
            dict(labels=[label(f["feature_id"]) for f in unit["features"]])
        )
        db.execute("UPDATE jobs SET response=? WHERE id=?", (json.dumps(receipt), lid))
    auto.task.atomic_json(out / "receipts" / (lid + ".json"), receipt)
    assert fallback.inspect_exhausted(out, ledger, "classify_initial", unit) is None


def test_singleton_timeout_never_automatically_buys_another_singleton(
    tmp_path, monkeypatch
):
    out, ledger, unit = setup(tmp_path, monkeypatch)
    fallback.enable_policy(out, ledger, authorization=AUTH)
    automatic.enable_automatic_policy(
        out,
        ledger,
        authorization=dict(
            AUTH, record="Apply bounded recovery automatically across stages"
        ),
    )
    paid = []

    def timeout(p):
        paid.append(p)
        raise TimeoutError("fixture")

    with fast.runtime_environment(workers=2):
        api = auto.hosted.PaidBackend(
            out,
            ledger,
            auto.config(),
            transport=timeout,
            counter=lambda p: 100,
            pace=False,
        )
        with pytest.raises(auto.hosted.RunHalted):
            auto.collect(
                out,
                "classify_initial",
                [unit],
                auto.hosted.classify_one,
                "classification",
                api,
            )
    assert len(paid) == 1
    with pytest.raises(ValueError):
        automatic.recover_pending_timeouts(out, ledger)
    assert auto.Journal(ledger, cap=50).report()["n_jobs"] == 3


def test_new_exhaustion_falls_back_without_restarting_the_stage(tmp_path, monkeypatch):
    out, ledger, unit = setup(tmp_path, monkeypatch)
    # New namespace: no prior unit receipts can satisfy these fresh batch calls.
    unit = dict(
        key=auto.task.digest(
            [dict(f, description=f["description"] + " again") for f in unit["features"]]
        ),
        features=[
            dict(f, description=f["description"] + " again") for f in unit["features"]
        ],
    )
    fallback.enable_policy(out, ledger, authorization=AUTH)
    paid = []

    def transport(payload):
        features = json.loads(payload["input"][1]["content"])["features"]
        paid.append(features)
        return reply([label(features[0]["feature_id"]) for _ in features])

    with fast.runtime_environment(workers=2):
        api = auto.hosted.PaidBackend(
            out,
            ledger,
            auto.config(),
            transport=transport,
            counter=lambda p: 100,
            pace=False,
        )
        status = auto.collect(
            out,
            "classify_initial",
            [unit],
            auto.hosted.classify_one,
            "classification",
            api,
        )
    assert status["complete"] and status["failures_this_attempt"] == 0
    assert [len(f) for f in paid] == [2, 2, 1, 1]


def test_singleton_fallback_still_cannot_exceed_project_cap(tmp_path, monkeypatch):
    out, ledger, unit = setup(tmp_path, monkeypatch)
    fallback.enable_policy(out, ledger, authorization=AUTH)
    journal = auto.Journal(ledger, cap=50)
    journal.reserve("held", journal.report()["remaining"] - 0.00001, {})
    with fast.runtime_environment(workers=2):
        api = auto.hosted.PaidBackend(
            out,
            ledger,
            auto.config(),
            transport=lambda p: pytest.fail("budget"),
            counter=lambda p: 100,
            pace=False,
        )
        with pytest.raises(auto.hosted.RunHalted):
            auto.collect(
                out,
                "classify_initial",
                [unit],
                auto.hosted.classify_one,
                "classification",
                api,
            )
    assert journal.report()["n_jobs"] == 3 and journal.report()["remaining"] >= 0
