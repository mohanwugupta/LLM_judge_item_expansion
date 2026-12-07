"""Hosted Luna Stage 1 collection with the shared, user-authorized $25 ceiling."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from functools import lru_cache
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

from . import stage1_collection as task
from .generate_features import (
    build_generation_jobs,
    validate_generation_output,
    _RESPONSE_FORMAT,
)
from .feature_judge import judge_pair
from .feature_adjudicate import resolve_first_pass
from .feature_prompts import load_generation_prompts, load_prompts_by_version
from .feature_schema import load_json_schema
from .normalize import normalize_word
from .hosted_support.clients import HostedClient, build_payload, parse_api_response
from .hosted_support.environment import load_api_credentials
from .hosted_support.journal import Journal

ROOT = task.ROOT
CONFIG = ROOT / "configs/stage1_luna_collection.json"


class RunHalted(BaseException):
    """Safety stop must bypass the original judge's broad Exception/retry handler."""


@lru_cache(maxsize=1)
def _settings():
    value = json.loads(CONFIG.read_text())
    if (
        value["budget_cap_usd"] != 25
        or value["authorization"]["authorized_by"] != "user"
    ):
        raise ValueError("A different budget needs explicit user authorization")
    if (
        value["model_id"] != "gpt-6-luna"
        or value["base_url"] != "https://api.openai.com/v1"
    ):
        raise ValueError("Unapproved provider/model substitution")
    if (
        value["training_authorized"]
        or value["supports_seed"]
        or value["supports_temperature"]
    ):
        raise ValueError("Collection scope or effective sampling contract changed")
    rates = value["prices"]
    if any(
        type(rates[k]) not in (float, int)
        or not math.isfinite(rates[k])
        or rates[k] <= 0
        for k in ("accounted_input_upper_rate_per_million", "output_per_million")
    ):
        raise ValueError("Verified positive finite pricing required")
    return value


def settings():
    return dict(_settings())


def load_credentials(env_file=None):
    role = dict(api_key_env=settings()["api_key_env"])
    if env_file is not None and Path(env_file).name != ".env":
        raise ValueError("Use an explicit .env file or the existing shell environment")
    root = Path(env_file).resolve().parent if env_file else ROOT
    load_api_credentials(dict(root=str(root), generator=role, judge=role))


def make_payload(system, user, schema, limit, config):
    if schema is None:
        schema = load_json_schema()
    body = build_payload(
        dict(config, max_output_tokens=limit), system=system, user=user, schema=schema
    )
    body["service_tier"] = "default"
    return body


def prepare(output, input_dir=None):
    output = Path(output)
    task.freeze(output / "collection_config.json", settings())
    task.freeze(output / "task_specification.json", task.config())
    for source, target in [
        ("objects_template.csv", "objects.csv"),
        ("v2_features_template.csv", "v2_features.csv"),
    ]:
        path = output / "inputs" / target
        if not path.exists():
            origin = (
                Path(input_dir) / "inputs" / target
                if input_dir
                else task.ASSETS / source
            )
            task.write_csv(path, task.read_csv(origin))
    task.load_objects(output)
    task.load_v2_features(output)
    task.freeze(
        output / "source_manifest.json",
        json.loads((task.ASSETS / "source_manifest.json").read_text()),
    )
    return output


def plan(output, stage):
    output = Path(output)
    cfg = settings()
    if json.loads((output / "collection_config.json").read_text()) != cfg:
        raise ValueError("Hosted config changed; use a new collection version")
    objects = task.load_objects(output)
    features = task.load_v2_features(output)
    u = sum(r["identity_reviewed"] != "true" for r in objects)
    f = sum(r["verified"] != "true" for r in features)
    blockers = []
    if stage != "smoke" and u:
        blockers.append(f"Review {u} original object identities")
    if stage == "judge" and f:
        blockers.append(f"Verify {f} original V2 feature descriptions")
    if stage == "classify":
        folder = output / "finalized/generate"
        if not (folder / "manifest.json").exists():
            blockers.append("Finalize full generation before classification")
        else:
            record = json.loads((folder / "manifest.json").read_text())
            for name, h in record["files"].items():
                if task.sha(folder / name) != h:
                    raise ValueError("Finalized generation changed")
    bound_calls = {"generate": 42000, "judge": 3 * 350 * 2541}.get(stage)
    output_only = (
        (
            bound_calls
            * cfg["max_output_tokens"][
                "generation" if stage == "generate" else "judgment"
            ]
            * cfg["prices"]["output_per_million"]
            / 1e6
        )
        if bound_calls
        else None
    )
    if output_only is not None and output_only > cfg["budget_cap_usd"]:
        blockers.append(
            "Full-stage output reservation envelope exceeds the $25 budget; use the cluster or obtain new authorization"
        )
    return dict(
        ready=not blockers,
        blockers=blockers,
        model=cfg["model_id"],
        budget_cap_usd=25,
        unreviewed_objects=u,
        unverified_v2_features=f,
        expected_units={"generate": 42000, "judge": 350 * 2541}.get(stage),
        provider_paid_calls=0,
        training_authorized=False,
        configured_first_pass_output_envelope_usd=output_only,
        envelope_is_not_actual_cost_or_completion_promise=True,
        sampling="Provider defaults; no temperature/seed sent; Qwen paired RNG parity NOT claimed",
    )


def generation_units(objects, responses=20):
    for obj in objects:
        word = dict(
            word_original=obj["display_name"],
            word_normalized=normalize_word(obj["display_name"]),
        )
        for version in task.config()["generation_versions"]:
            for row in build_generation_jobs(
                [word],
                responses,
                settings()["model_id"],
                task.config()["base_seed"],
                load_generation_prompts(version),
            ):
                yield dict(
                    row,
                    key=f"{obj['object_id']}:{version}:{row['prompt_variant']}:{row['replicate_id']}",
                    object_id=obj["object_id"],
                    version=version,
                    collection_model="gpt-6-luna",
                    sampling_seed_sent_to_provider=False,
                )


class PaidBackend:
    def __init__(
        self, output, ledger, config, *, transport=None, counter=None, pace=True
    ):
        self.output = Path(output)
        self.config = config
        self.ledger_path = Path(ledger)
        self.journal = Journal(self.ledger_path, cap=config["budget_cap_usd"])
        self.transport = transport
        self.counter = counter
        self.pace = pace
        self.mutex = threading.Lock()
        self.next_request = 0.0
        self.halted = threading.Event()
        self.halt_path = self.ledger_path.parent / "HALT.json"
        self.scope_prefix = config["protocol"] + ":" + self.output.name
        task.freeze(
            (
                (self.ledger_path.parent / "budget_policy.json")
                if config["budget_cap_usd"] == 25
                else (
                    self.ledger_path.parent
                    / "budget_authorizations"
                    / (task.digest(config["authorization"]) + ".json")
                )
            ),
            dict(
                cap_usd=config["budget_cap_usd"],
                authorization=config["authorization"],
                model=config["model_id"],
                prices=config["prices"],
            ),
        )
        if (
            any(
                self.journal.report()["states"].get(k, 0)
                for k in ("sent", "unknown", "overrun")
            )
            or self.halt_path.exists()
        ):
            self.halted.set()

    def scope(self, key, role="generation"):
        return ScopedClient(self, key, role)

    def stop(self, message):
        self.halted.set()
        task.freeze(
            self.halt_path, dict(reason=message, manual_reconciliation_required=True)
        )
        raise RunHalted(message)

    def call(self, scope, slot, role, system, user, schema):
        if self.halted.is_set():
            raise RunHalted(
                "Unresolved prior API liability/safety halt; no requests sent"
            )
        limit = self.config["max_output_tokens"][role]
        payload = make_payload(system, user, schema, limit, self.config)
        request = dict(scope=self.scope_prefix, unit=scope, slot=slot, payload=payload)
        lid = task.digest(dict(scope=self.scope_prefix, unit=scope, slot=slot))
        state = self.journal.state(lid)
        if state == "complete":
            receipt = self.journal.result(lid)
            if receipt["request"] != request:
                self.stop("Request payload changed under the same logical ID")
            if receipt.get("fatal"):
                self.stop("Previously received incompatible response")
            if receipt.get("rejected"):
                raise ValueError("Known prior rejected admission")
            return receipt["raw_text"], receipt["metadata"]
        if state in {"sent", "unknown", "overrun"}:
            self.stop("Unknown prior dispatch; not automatically retried")
        if self.pace:
            with self.mutex:
                now = time.monotonic()
                when = max(now, self.next_request)
                self.next_request = when + 1 / self.config["max_requests_per_second"]
            if when > now:
                time.sleep(when - now)
        api = HostedClient(dict(self.config, max_output_tokens=limit))
        try:
            if self.counter is None:
                counted = api.count_payload(payload)
                bound = counted["input_token_bound"]
            else:
                counted = dict(
                    payload_tokens=self.counter(payload), exact_provider_count=True
                )
                bound = (
                    counted["payload_tokens"]
                    + self.config["token_counting"]["framing_margin_tokens"]
                )
            if (
                type(bound) is not int
                or not 0 < bound <= self.config["max_input_tokens"]
            ):
                raise ValueError("Invalid/excessive input token bound")
        except Exception:
            self.stop("Provider input counting failed before paid dispatch")
        prices = self.config["prices"]
        quote = (
            bound * prices["accounted_input_upper_rate_per_million"]
            + limit * prices["output_per_million"]
        ) / 1e6
        try:
            self.journal.reserve(lid, quote, request)
        except ValueError:
            self.halted.set()
            raise RunHalted(
                f"The shared ${self.config['budget_cap_usd']} budget cannot fund another request"
            )
        if not self.journal.mark_sent(lid):
            self.stop("Dispatch already acknowledged or uncertain")
        receipt = dict(
            request=request,
            model=self.config["model_id"],
            input_count=counted,
            input_bound=bound,
            output_bound=limit,
            quoted_upper_usd=quote,
            fatal=False,
        )
        amount = None
        problem = None
        try:
            response = (
                self.transport(payload) if self.transport else api.transport(payload)
            )
            receipt["raw_response"] = response
            receipt["provider_headers"] = {
                k: v
                for k, v in getattr(api, "last_response_headers", {}).items()
                if k.lower() in {"x-request-id", "openai-processing-ms"}
            }
            raw, metadata = parse_api_response(response)
            usage = response.get("usage") or {}
            n, o = metadata.get("input_tokens"), metadata.get("output_tokens")
            if type(n) is not int or type(o) is not int or min(n, o) < 0:
                raise ValueError("Missing provider token usage")
            amount = (
                n * prices["accounted_input_upper_rate_per_million"]
                + o * prices["output_per_million"]
            ) / 1e6
            metadata.update(
                requested_model=self.config["model_id"],
                input_count_bound=bound,
                output_token_bound=limit,
                effective_temperature="provider_default",
                effective_seed=None,
                reasoning_tokens=usage.get("output_tokens_details", {}).get(
                    "reasoning_tokens"
                ),
                accounted_upper_usd=amount,
                immutable_snapshot_verified=False,
            )
            receipt.update(raw_text=raw, metadata=metadata, accounted_upper_usd=amount)
            if metadata["response_model"] != self.config["model_id"]:
                raise ValueError("Returned model identity mismatch")
            if n > bound or o > limit:
                raise ValueError("Usage exceeded reserved envelope")
            if response.get("service_tier") not in (None, "default"):
                raise ValueError("Unexpected charged service tier")
        except urllib.error.HTTPError as exc:
            receipt.update(http_status=exc.code, error_class=type(exc).__name__)
            try:
                provider_code = json.loads(exc.read()).get("error", {}).get("code")
            except (ValueError, TypeError, AttributeError):
                provider_code = None
            # Only a known enum is retained; provider error bodies may echo credentials.
            quota = provider_code in {
                "insufficient_quota",
                "billing_hard_limit_reached",
            }
            if quota:
                receipt["quota_exhausted"] = True
            if exc.code in {400, 401, 403, 404, 422, 429}:
                amount = 0
                receipt["rejected"] = True
                receipt["fatal"] = exc.code != 429 or quota
                if exc.code == 429 and not quota:
                    try:
                        time.sleep(
                            min(30, max(1, float(exc.headers.get("Retry-After", 1))))
                        )
                    except (ValueError, TypeError):
                        pass
                problem = "Known rejected admission"
            else:
                problem = "Provider dispatch outcome is uncertain"
        except Exception as exc:
            receipt.update(error_class=type(exc).__name__, fatal=True)
            problem = "Provider accounting/identity or dispatch uncertainty"
        if amount is None:
            receipt["fatal"] = True
        receipt["settlement_upper_usd"] = amount
        try:
            task.freeze(self.output / "receipts" / (lid + ".json"), receipt)
            self.journal.finish(lid, receipt, cost=amount)
        except ValueError:
            self.stop("Usage exceeded reservation; actual accounting retained")
        except Exception:
            self.halted.set()
            raise RunHalted(
                "Receipt/ledger write interrupted; reconcile locally before any resume"
            ) from None
        if receipt.get("fatal") or amount is None:
            self.stop(problem or "Incompatible provider response")
        if receipt.get("rejected"):
            raise ValueError(problem)
        return receipt["raw_text"], receipt["metadata"]


class ScopedClient:
    def __init__(self, backend, key, role):
        self.backend, self.key, self.role = backend, key, role
        self.slot = 0

    def generate(self, system_prompt, user_prompt, **kwargs):
        slot = self.slot
        self.slot += 1
        schema = (
            (kwargs.get("response_format") or {}).get("json_schema", {}).get("schema")
        )
        return self.backend.call(
            self.key, slot, self.role, system_prompt, user_prompt, schema
        )


def generate_one(unit, client):
    raw, meta = client.generate(
        unit["system_prompt"], unit["user_message"], response_format=_RESPONSE_FORMAT
    )
    if meta.get("finish_reason") != "stop":
        raise ValueError("Generation truncated/refused")
    result, error = validate_generation_output(raw, unit["word_normalized"])
    if error:
        raise ValueError(error)
    return dict(result, raw_json=raw, metadata=meta)


def judge_one(unit, client):
    kwargs = dict(
        job_id="isc-stage1-luna-v2",
        word_normalized=unit["word_normalized"],
        feature_id=unit["feature_id"],
        feature_text=unit["feature_text"],
        prompts=load_prompts_by_version("v2"),
        client=client,
        model=settings()["model_id"],
        temperature=0,
        max_tokens=700,
    )
    votes = judge_pair(word_original=unit["word_normalized"], **kwargs)
    if any(v["parse_error"] for v in votes):
        raise ValueError("Invalid first-pass votes")
    resolution, adj = resolve_first_pass(votes=votes, **kwargs)
    if any(v["parse_error"] for v in adj):
        raise ValueError("Invalid adjudication votes")
    value = resolution["final_feature_value"]
    if value is None or not math.isfinite(float(value)) or not 0 <= float(value) <= 4:
        raise ValueError("Unresolved applicability")
    return dict(
        resolution=resolution,
        first_pass=votes,
        adjudicators=adj,
        binary_value=int(float(value) > 0),
        collection_model="gpt-6-luna",
    )


def classify_one(unit, client):
    # Reuse the unchanged generic R2 JSON contract, not its 32-class workflow.
    import sys

    sys.path.insert(0, str(ROOT / "ISC-CI_LLM_validation"))
    from semantic_retraining.classification_r2 import response_schema, validate_response

    taxonomy = task.collection_taxonomy()
    schema = response_schema(unit["features"], taxonomy)
    raw, meta = client.generate(
        task.classifier_instruction(),
        json.dumps(dict(taxonomy=taxonomy["classes"], features=unit["features"])),
        response_format=dict(json_schema=dict(schema=schema)),
    )
    if meta.get("finish_reason") != "stop":
        raise ValueError("Classification truncated/refused")
    rows = validate_response(json.loads(raw), unit["features"], taxonomy)
    return dict(
        labels=rows, metadata=meta, raw_json=raw, original_numeric_correspondence=False
    )


def run_worker(unit, backend, role, worker, stage):
    last = None
    for attempt in range(settings()["max_attempts_per_unit"]):
        try:
            return worker(
                unit, backend.scope(f"{stage}:{unit['key']}:attempt{attempt}", role)
            )
        except (ValueError, KeyError, TypeError) as exc:
            last = type(exc).__name__
    raise ValueError("Known invalid response after bounded attempts: " + str(last))


def protocol(output, stage):
    output = Path(output)
    inputs = [
        CONFIG,
        Path(__file__),
        task.CONFIG,
        Path(task.__file__),
        output / "inputs/objects.csv",
    ]
    inputs += list((ROOT / "leuven_expansion/hosted_support").glob("*.py")) + list(
        task.ASSETS.glob("*")
    )
    inputs += list((ROOT / "leuven_expansion/prompts").glob("*v[23]*.txt"))
    inputs += [
        ROOT / "leuven_expansion" / n
        for n in (
            "generate_features.py",
            "feature_judge.py",
            "feature_adjudicate.py",
            "feature_schema.py",
            "feature_prompts.py",
        )
    ]
    inputs += [
        ROOT / "leuven_expansion/normalize.py",
        ROOT / "leuven_expansion/hosted_support/PORT_PROVENANCE.json",
    ]
    inputs += list((ROOT / "leuven_expansion/schemas").glob("*.json"))
    inputs += [ROOT / "ISC-CI_LLM_validation/semantic_retraining/classification_r2.py"]
    if stage == "judge":
        inputs.append(output / "inputs/v2_features.csv")
    if stage == "classify":
        inputs.append(output / "finalized/generate/candidate_features.csv")
    return dict(
        config=settings(),
        stage=stage,
        model="gpt-6-luna",
        training_authorized=False,
        inputs={
            (
                str(p.relative_to(output))
                if p.is_relative_to(output)
                else str(p.relative_to(ROOT))
            ): task.sha(p)
            for p in inputs
        },
    )


def execute(output, stage, backend):
    output = Path(output)
    readiness = plan(output, stage)
    if not readiness["ready"]:
        raise ValueError("; ".join(readiness["blockers"]))
    objects = task.load_objects(output, require_reviewed=stage != "smoke")
    if stage == "smoke":
        objects = [
            next(o for o in objects if o["original_name"] == n)
            for n in ("bee", "monkey", "apple")
        ]
        stages = [
            ("generate", generation_units(objects, 1), "generation", generate_one),
            (
                "judge",
                task.judge_units(
                    objects,
                    [
                        dict(feature_id=0, feature_text="is an animal"),
                        dict(feature_id=1, feature_text="has wings"),
                    ],
                ),
                "judgment",
                judge_one,
            ),
            (
                "classify",
                task.classification_units(
                    [
                        dict(feature_id="wings", description="has wings"),
                        dict(feature_id="pot", description="is cooked in a pot"),
                    ]
                ),
                "classification",
                classify_one,
            ),
        ]
    elif stage == "generate":
        stages = [(stage, generation_units(objects), "generation", generate_one)]
    elif stage == "judge":
        stages = [
            (
                stage,
                task.judge_units(objects, task.load_v2_features(output, True)),
                "judgment",
                judge_one,
            )
        ]
    else:
        stages = [
            (
                stage,
                task.classification_units(
                    task.read_csv(output / "finalized/generate/candidate_features.csv")
                ),
                "classification",
                classify_one,
            )
        ]
    record = protocol(output, stage)
    results = []
    task.freeze(output / "protocols" / (stage + ".json"), record)
    for name, units, role, worker in stages:
        folder = (
            output / "smoke" / name
            if stage == "smoke"
            else output / "production" / name / "0000"
        )
        results.append(
            task.run_units(
                folder,
                name,
                record,
                units,
                lambda u, r=role, w=worker, s=(
                    "smoke:" if stage == "smoke" else "production:"
                ) + name: run_worker(u, backend, r, w, s),
                workers=settings()["workers"],
            )
        )
    result = dict(
        passed=all(r["complete"] for r in results),
        stages=results,
        budget=backend.journal.report(),
        training_authorized=False,
        effective_model="gpt-6-luna",
        immutable_snapshot_verified=False,
    )
    task.atomic_json(
        output / ("smoke_result.json" if stage == "smoke" else stage + "_result.json"),
        result,
    )
    if stage == "smoke":
        preview = []
        import sqlite3

        with sqlite3.connect(output / "smoke/generate/responses.sqlite3") as db:
            for payload, response in db.execute(
                "SELECT payload,result FROM units WHERE status='done' ORDER BY key"
            ):
                u, r = json.loads(payload), json.loads(response)
                preview.append(
                    dict(
                        object_id=u["object_id"],
                        word=u["word_normalized"],
                        version=u["version"],
                        prompt=u["prompt_variant"],
                        model="gpt-6-luna",
                        features_json=json.dumps(r["features"]),
                    )
                )
        task.write_csv(output / "smoke_preview.csv", preview)
    return result


def completed_rows(output, stage):
    import sqlite3

    output = Path(output)
    record = json.loads((output / "protocols" / (stage + ".json")).read_text())
    if record != protocol(output, stage):
        raise ValueError("Hosted inputs/source changed since collection")
    folder = output / "production" / stage / "0000"
    status = json.loads((folder / "status.json").read_text())
    if (
        not status["complete"]
        or task.sha(folder / "responses.sqlite3") != status["database_sha256"]
    ):
        raise ValueError(
            "Incomplete or changed hosted collection; never finalize missing cells as zero"
        )
    if json.loads((folder / "protocol.json").read_text()) != record:
        raise ValueError("Hosted protocol mismatch")
    with sqlite3.connect(f"file:{folder/'responses.sqlite3'}?mode=ro", uri=True) as db:
        for p, r, state in db.execute(
            "SELECT payload,result,status FROM units ORDER BY key"
        ):
            if state != "done":
                raise ValueError("Pending hosted unit")
            yield json.loads(p), json.loads(r)


def finalize(
    output,
    stage,
    *,
    object_rows=None,
    rows_source=None,
    protocol_source=None,
    automated=False,
):
    from collections import Counter

    output = Path(output)
    get_protocol = protocol_source or protocol
    get_rows = rows_source or completed_rows
    folder = output / "finalized" / stage
    if (folder / "manifest.json").exists():
        record = json.loads((folder / "manifest.json").read_text())
        if record["protocol_sha256"] != task.digest(get_protocol(output, stage)):
            raise ValueError("Finalized protocol changed")
        for name, h in record["files"].items():
            if task.sha(folder / name) != h:
                raise ValueError("Finalized CSV changed")
        return record
    objects = (
        object_rows if object_rows is not None else task.load_objects(output, True)
    )
    seen = set()
    records = []
    candidates = {}
    members = []
    counts = Counter()
    if stage == "generate":
        for u, r in get_rows(output, stage):
            if u["key"] in seen:
                raise ValueError("Duplicate generation response")
            seen.add(u["key"])
            records.append(
                dict(
                    unit_id=u["key"],
                    object_id=u["object_id"],
                    word=u["word_normalized"],
                    version=u["version"],
                    prompt_variant=u["prompt_variant"],
                    replicate_id=u["replicate_id"],
                    model="gpt-6-luna",
                    features_json=json.dumps(r["features"]),
                )
            )
            within = set()
            for text in r["features"]:
                normalized = task.normalize_generated_feature(text)
                fid = (
                    "F" + __import__("hashlib").sha256(normalized.encode()).hexdigest()
                )
                if fid not in candidates or text < candidates[fid]["description"]:
                    candidates[fid] = dict(
                        feature_id=fid, description=text, normalized_text=normalized
                    )
                members.append(
                    dict(
                        unit_id=u["key"],
                        object_id=u["object_id"],
                        version=u["version"],
                        prompt_variant=u["prompt_variant"],
                        feature_id=fid,
                        raw_text=text,
                    )
                )
                if fid not in within:
                    counts[u["version"], u["prompt_variant"], u["object_id"], fid] += 1
                within.add(fid)
        if len(seen) != 42000:
            raise ValueError("Full 350-object/6-prompt/20-response coverage required")
        task.write_csv(folder / "feature_generations.csv", records)
        task.write_csv(
            folder / "candidate_features.csv",
            [candidates[k] for k in sorted(candidates)],
            fields=["feature_id", "description", "normalized_text"],
        )
        task.write_csv(folder / "generated_features_long.csv", members)
        for version in ("v3", "v3.1"):
            for variant in ("A", "B", "C"):
                ids = sorted(
                    {key[3] for key in counts if key[:2] == (version, variant)}
                )
                for binary in (False, True):

                    def matrix_rows():
                        for obj in objects:
                            values = [
                                counts[version, variant, obj["object_id"], fid]
                                for fid in ids
                            ]
                            yield dict(
                                object_id=obj["object_id"],
                                **dict(
                                    zip(
                                        ids,
                                        (
                                            [int(v > 0) for v in values]
                                            if binary
                                            else values
                                        ),
                                    )
                                ),
                            )

                    task.write_csv(
                        folder
                        / f"{version.replace('.','_')}_{variant}_{'source_only' if binary else 'counts'}.csv",
                        matrix_rows(),
                        fields=["object_id", *ids],
                    )
    elif stage == "judge":
        features = task.load_v2_features(output, True)
        matrix = {o["object_id"]: {} for o in objects}

        def rows():
            for u, r in get_rows(output, stage):
                if u["key"] in seen:
                    raise ValueError("Duplicate V2 applicability cell")
                seen.add(u["key"])
                value = r["resolution"]["final_feature_value"]
                matrix[u["object_id"]][str(u["feature_id"])] = r["binary_value"]
                yield dict(
                    object_id=u["object_id"],
                    feature_id=u["feature_id"],
                    final_feature_value=value,
                    binary_value=r["binary_value"],
                    needs_human_audit=r["resolution"]["needs_human_audit"],
                    model="gpt-6-luna",
                )

        task.write_csv(folder / "feature_resolutions.csv", rows())
        if len(seen) != 350 * 2541:
            raise ValueError("Full original V2 cross product required")
        ids = [f["feature_id"] for f in features]
        if any(set(m) != set(ids) for m in matrix.values()):
            raise ValueError("Missing V2 cells")
        task.write_csv(
            folder / "binary_matrix.csv",
            [dict(object_id=o["object_id"], **matrix[o["object_id"]]) for o in objects],
            fields=["object_id", *ids],
        )
        task.write_csv(folder / "feature_metadata.csv", features)
    elif stage == "classify":
        for u, r in get_rows(output, stage):
            for row in r["labels"]:
                if row["feature_id"] in seen:
                    raise ValueError("Duplicate task label")
                seen.add(row["feature_id"])
                records.append(
                    dict(row, model="gpt-6-luna", original_numeric_correspondence=False)
                )
        if seen != {
            r["feature_id"]
            for r in task.read_csv(output / "finalized/generate/candidate_features.csv")
        }:
            raise ValueError("Missing task labels")
        task.write_csv(folder / "task_labels.csv", records)
    else:
        raise ValueError("Unknown finalization task")
    result = dict(
        complete=True,
        stage=stage,
        units=len(seen),
        training_authorized=False,
        model="gpt-6-luna",
        protocol_sha256=task.digest(get_protocol(output, stage)),
        source_only_zero="Not generated, NOT an adjudicated negative",
        consolidation="Exact-phrase candidates only; semantic review/consolidation still required",
        files={p.name: task.sha(p) for p in folder.glob("*.csv")},
    )
    if automated:
        result.update(
            human_review_required=False,
            human_validated=False,
            automated=True,
            consolidation="Exact phrase normalization; no embedding merges or manual coding",
        )
    task.atomic_json(folder / "manifest.json", result)
    return result


def reconcile(output, ledger):
    journal = Journal(ledger, cap=25)
    recovered = 0
    for path in sorted((Path(output) / "receipts").glob("*.json")):
        if journal.state(path.stem) == "sent":
            receipt = json.loads(path.read_text())
            journal.finish(path.stem, receipt, cost=receipt.get("settlement_upper_usd"))
            recovered += 1
    return dict(receipts_recovered=recovered, budget=journal.report(), provider_calls=0)


def identity(output):
    path = Path(output) / "identity.json"
    if path.exists():
        return json.loads(path.read_text())
    cfg = settings()
    req = urllib.request.Request(
        cfg["base_url"] + "/models/" + cfg["model_id"],
        headers={"Authorization": "Bearer " + os.environ[cfg["api_key_env"]]},
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        body = json.load(response)
    if body.get("id") != cfg["model_id"]:
        raise ValueError("Exact requested model unavailable; no fallback")
    result = dict(
        requested_model=cfg["model_id"],
        model=body,
        generation_calls=0,
        immutable_snapshot_verified=False,
    )
    task.freeze(path, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        required=True,
        choices=[
            "prepare",
            "plan",
            "identity",
            "smoke",
            "generate",
            "judge",
            "classify",
            "finalize",
            "reconcile",
            "status",
            "export",
            "verify-export",
        ],
    )
    parser.add_argument(
        "--task", default="generate", choices=["smoke", "generate", "judge", "classify"]
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / settings()["output_directory"]
    )
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args(argv)
    if not args.output_dir.name.startswith("isc_stage1_luna_collection_"):
        parser.error("Use a separate isc_stage1_luna_collection_<version> namespace")
    try:
        if args.stage == "prepare":
            prepare(args.output_dir, args.input_dir)
            result = plan(args.output_dir, args.task)
        elif args.stage == "plan":
            result = plan(args.output_dir, args.task)
        elif args.stage == "status":
            result = dict(stages=task.collection_status(args.output_dir))
            ledger = ROOT / settings()["budget_ledger"]
            if ledger.exists():
                result["budget"] = Journal(ledger, cap=25).report()
        elif args.stage == "finalize":
            result = finalize(args.output_dir, args.task)
        elif args.stage == "reconcile":
            result = reconcile(args.output_dir, ROOT / settings()["budget_ledger"])
        elif args.stage == "export":
            if args.archive is None:
                raise ValueError("--archive required")
            if any(
                p.name == ".env" or p.suffix in {".key", ".pem"}
                for p in args.output_dir.rglob("*")
            ):
                raise ValueError(
                    "Credential files must never be inside exported artifacts"
                )
            result = task.export_bundle(args.output_dir, args.archive)
        elif args.stage == "verify-export":
            result = task.verify_bundle(args.archive)
        else:
            if not args.live:
                raise ValueError("Explicit --live required for network calls")
            if args.stage != "identity":
                readiness = plan(args.output_dir, args.stage)
                if not readiness["ready"]:
                    raise ValueError("; ".join(readiness["blockers"]))
                if (
                    args.stage != "smoke"
                    and not json.loads(
                        (args.output_dir / "smoke_result.json").read_text()
                    )["passed"]
                ):
                    raise ValueError("Pass the Luna smoke test first")
            load_credentials(args.env_file)
            identity(args.output_dir)
            if args.stage == "identity":
                result = identity(args.output_dir)
            else:
                backend = PaidBackend(
                    args.output_dir, ROOT / settings()["budget_ledger"], settings()
                )
                try:
                    result = execute(args.output_dir, args.stage, backend)
                finally:
                    task.atomic_json(
                        args.output_dir / "budget_report.json", backend.journal.report()
                    )
        print(json.dumps(result, indent=2, sort_keys=True))
        return (
            0
            if args.stage == "prepare"
            or result.get("ready", result.get("passed", True))
            else 2
        )
    except (RunHalted, ValueError, OSError, KeyError) as exc:
        print(
            json.dumps(
                dict(
                    error=(
                        type(exc).__name__ + ": " + str(exc)
                        if not isinstance(exc, OSError)
                        else type(exc).__name__
                    ),
                    stage=args.stage,
                    training_authorized=False,
                )
            )
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
