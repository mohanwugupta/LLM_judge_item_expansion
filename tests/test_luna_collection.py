import json
from pathlib import Path

import pytest

from leuven_expansion import luna_collection as lc


def reply(
    text='{"target_word":"bee","features":["has wings"]}',
    model="gpt-6-luna",
    usage=True,
):
    result = dict(
        id="resp-fixture",
        model=model,
        status="completed",
        service_tier="default",
        output=[dict(content=[dict(type="output_text", text=text)])],
    )
    if usage:
        result["usage"] = dict(
            input_tokens=100,
            output_tokens=50,
            output_tokens_details=dict(reasoning_tokens=10),
        )
    return result


def backend(tmp_path, transport):
    settings = lc.settings()
    return lc.PaidBackend(
        tmp_path,
        tmp_path / "accounting.sqlite3",
        settings,
        transport=transport,
        counter=lambda body: 100,
        pace=False,
    )


def test_payload_uses_luna_responses_and_omits_unsupported_sampling():
    payload = lc.make_payload("system", "user", None, 500, lc.settings())
    assert payload["model"] == "gpt-6-luna"
    assert payload["reasoning"] == {"effort": "low"}
    assert payload["store"] is False and payload["service_tier"] == "default"
    assert "seed" not in payload and "temperature" not in payload


def test_replays_same_logical_call_but_not_independent_identical_replicates(tmp_path):
    calls = []
    api = backend(tmp_path, lambda payload: (calls.append(payload) or reply()))
    for key in ["rep0", "rep0", "rep1"]:
        raw, meta = api.scope(key).generate("system", "user", max_tokens=500)
        assert "wings" in raw and meta["response_model"] == "gpt-6-luna"
    assert len(calls) == 2
    assert api.journal.report()["n_jobs"] == 2


def test_same_adjudicator_prompt_in_three_slots_is_three_paid_calls(tmp_path):
    calls = []
    api = backend(tmp_path, lambda payload: (calls.append(payload) or reply()))
    scoped = api.scope("one-cell")
    for _ in range(3):
        scoped.generate("identical", "identical", max_tokens=400)
    assert len(calls) == 3
    replay = api.scope("one-cell")
    for _ in range(3):
        replay.generate("identical", "identical", max_tokens=400)
    assert len(calls) == 3


def test_timeout_is_held_and_never_retried_or_released(tmp_path):
    calls = []

    def timeout(payload):
        calls.append(payload)
        raise TimeoutError("fixture")

    api = backend(tmp_path, timeout)
    with pytest.raises(lc.RunHalted):
        api.scope("cell").generate("s", "u", max_tokens=400)
    assert api.journal.report()["reserved"] > 0
    resumed = backend(tmp_path, lambda payload: (calls.append(payload) or reply()))
    with pytest.raises(lc.RunHalted):
        resumed.scope("different-cell").generate("s", "u", max_tokens=400)
    assert len(calls) == 1


def test_missing_usage_and_wrong_model_stop_collection(tmp_path):
    for name, response in [
        ("usage", reply(usage=False)),
        ("model", reply(model="other")),
    ]:
        api = backend(tmp_path / name, lambda p, r=response: r)
        with pytest.raises(lc.RunHalted):
            api.scope("one").generate("s", "u", max_tokens=400)


def test_global_budget_is_shared_across_collection_versions_and_never_reset(tmp_path):
    ledger = tmp_path / "shared.sqlite3"
    a = lc.PaidBackend(
        tmp_path / "v1",
        ledger,
        lc.settings(),
        transport=lambda p: reply(),
        counter=lambda p: 100,
        pace=False,
    )
    a.scope("smoke").generate("s", "u", max_tokens=400)
    b = lc.PaidBackend(
        tmp_path / "v2",
        ledger,
        lc.settings(),
        transport=lambda p: reply(),
        counter=lambda p: 100,
        pace=False,
    )
    assert a.journal.report()["settled"] == b.journal.report()["settled"] > 0
    assert b.journal.report()["cap"] == 25


def test_secret_loader_is_literal_and_receipts_do_not_contain_credentials(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text('OPENAI_API_KEY="fixture-key-DO-NOT-LOG"\nOTHER_KEY=ignored\n')
    lc.load_credentials(env)
    api = backend(tmp_path / "run", lambda p: reply())
    api.scope("one").generate("s", "u", max_tokens=400)
    for path in (tmp_path / "run").rglob("*.json"):
        assert "fixture-key-DO-NOT-LOG" not in path.read_text()


def test_luna_preparation_is_separate_and_preserves_dataset_blockers(tmp_path):
    lc.prepare(tmp_path)
    plan = lc.plan(tmp_path, "judge")
    assert plan["unreviewed_objects"] == 26
    assert plan["unverified_v2_features"] == 2541
    assert not plan["ready"] and plan["model"] == "gpt-6-luna"
    assert plan["budget_cap_usd"] == 25
    assert lc.plan(tmp_path, "smoke")["ready"]


def test_luna_generation_has_own_model_ids_with_same_original_prompt_text():
    unit = next(
        lc.generation_units(
            [dict(object_id="ISC0000", display_name="bee")], responses=1
        )
    )
    from leuven_expansion.generate_features import _response_id

    assert unit["response_id"] == _response_id(
        "bee", "A", 0, "gpt-6-luna", unit["sampling_seed"], unit["prompt_hash"]
    )
    assert unit["sampling_seed_sent_to_provider"] is False


def test_full_v2_cannot_be_promised_under_25_dollars(tmp_path):
    lc.prepare(tmp_path)
    result = lc.plan(tmp_path, "judge")
    assert result["configured_first_pass_output_envelope_usd"] > 25
    assert any("budget" in s.lower() for s in result["blockers"])


class FakeTransport:
    def __init__(self):
        self.calls = []

    def __call__(self, payload):
        import re

        self.calls.append(payload)
        user = payload["input"][1]["content"]
        if user.startswith("stimulus_word:"):
            text = json.dumps(
                dict(target_word=user.splitlines()[-1], features=["has wings"])
            )
        elif '"taxonomy"' in user:
            features = json.loads(user)["features"]
            text = json.dumps(
                dict(
                    labels=[
                        dict(
                            feature_id=f["feature_id"],
                            task_id=6,
                            uncertain=False,
                            out_of_inventory=False,
                            explanation="fixture",
                        )
                        for f in features
                    ]
                )
            )
        else:
            word = re.search(r"target_word:\s*([^\n]+)", user).group(1)
            fid = int(re.search(r"feature_id:\s*(\d+)", user).group(1))
            text = json.dumps(
                dict(
                    target_word=word,
                    feature_id=fid,
                    feature_value=0,
                    confidence=1,
                    ambiguous=False,
                    reason="fixture",
                )
            )
        return reply(text)


def test_full_hosted_smoke_resumes_and_never_reuses_smoke_as_production(tmp_path):
    lc.prepare(tmp_path)
    fake = FakeTransport()
    api = backend(tmp_path, fake)
    assert lc.execute(tmp_path, "smoke", api)["passed"]
    n = len(fake.calls)
    assert n == 37 and lc.execute(tmp_path, "smoke", api)["passed"]
    assert len(fake.calls) == n
    for path in (tmp_path / "receipts").glob("*.json"):
        assert json.loads(path.read_text())["request"]["unit"].startswith("smoke:")
    assert not (tmp_path / "production").exists()


def test_known_invalid_output_has_bounded_charged_retry_and_receipt_replay(tmp_path):
    count = []

    def transport(p):
        count.append(p)
        return reply(
            "not JSON"
            if len(count) == 1
            else '{"target_word":"bee","features":["has wings"]}'
        )

    api = backend(tmp_path, transport)
    unit = next(lc.generation_units([dict(object_id="ISC0000", display_name="bee")], 1))
    assert lc.run_worker(unit, api, "generation", lc.generate_one, "smoke:generate")[
        "features"
    ] == ["has wings"]
    lc.run_worker(unit, api, "generation", lc.generate_one, "smoke:generate")
    assert len(count) == 2


def test_budget_reservation_blocks_http_before_exceeding_cap(tmp_path):
    calls = []
    api = backend(tmp_path, lambda p: (calls.append(p) or reply()))
    api.journal.reserve("other", 24.999999, {"scope": "fixture"})
    with pytest.raises(lc.RunHalted):
        api.scope("one").generate("s", "u", max_tokens=400)
    assert calls == [] and api.journal.report()["remaining"] >= 0


def test_saved_receipt_recovers_settlement_without_another_paid_call(
    tmp_path, monkeypatch
):
    calls = []
    api = backend(tmp_path, lambda p: (calls.append(p) or reply()))

    def fail(*a, **k):
        raise OSError("simulated settlement crash")

    monkeypatch.setattr(api.journal, "finish", fail)
    with pytest.raises(lc.RunHalted):
        api.scope("one").generate("s", "u", max_tokens=400)
    assert api.journal.report()["states"].get("sent") == 1
    result = lc.reconcile(tmp_path, tmp_path / "accounting.sqlite3")
    assert result["provider_calls"] == 0 and result["receipts_recovered"] == 1
    resumed = backend(tmp_path, lambda p: (calls.append(p) or reply()))
    resumed.scope("one").generate("s", "u", max_tokens=400)
    assert len(calls) == 1


def test_source_only_finalization_keeps_rare_features_and_all_350_objects(
    tmp_path, monkeypatch
):
    lc.prepare(tmp_path)
    rows = lc.task.read_csv(tmp_path / "inputs/objects.csv")
    for row in rows:
        row.update(identity_reviewed="true", identity_evidence="fixture reviewer")
    lc.task.write_csv(tmp_path / "inputs/objects.csv", rows)

    def completed(output, stage):
        for i, obj in enumerate(rows):
            for version in ("v3", "v3.1"):
                for variant in ("A", "B", "C"):
                    for replicate in range(20):
                        yield dict(
                            key=f"{i}:{version}:{variant}:{replicate}",
                            object_id=obj["object_id"],
                            word_normalized=obj["display_name"],
                            version=version,
                            prompt_variant=variant,
                            replicate_id=replicate,
                        ), dict(
                            features=(
                                ["has wings"]
                                if i == 0
                                and version == "v3"
                                and variant == "A"
                                and replicate == 0
                                else []
                            )
                        )

    monkeypatch.setattr(lc, "completed_rows", completed)
    result = lc.finalize(tmp_path, "generate")
    assert result["complete"] and result["units"] == 42000
    matrix = lc.task.read_csv(tmp_path / "finalized/generate/v3_A_source_only.csv")
    assert len(matrix) == 350 and len(matrix[0]) == 2
    feature = next(k for k in matrix[0] if k != "object_id")
    assert sum(int(row[feature]) for row in matrix) == 1
    assert not result["training_authorized"]
