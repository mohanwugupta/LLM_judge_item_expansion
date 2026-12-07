"""Approved one-call-per-feature fallback for exhausted classification batches."""

from contextlib import closing
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import re
import sqlite3
import sys

from . import luna_automated as auto
from . import luna_timeout_recovery as manual
from .luna_local_storage import logical_ledger_path

STAGES = ("classify_initial", "adjudicate")


def policy_path(output, ledger):
    key = auto.task.digest(
        dict(
            scope=auto.config()["protocol"] + ":" + Path(output).name,
            ledger=logical_ledger_path(ledger),
        )
    )
    return Path(ledger).parent / "classification_fallback_policies" / (key + ".json")


def enable_policy(output, ledger, *, authorization):
    if (
        not Path(ledger).exists()
        or authorization.get("authorized_by") != "user"
        or not authorization.get("record")
        or not authorization.get("date")
    ):
        raise ValueError(
            "Existing ledger and explicit singleton fallback approval required"
        )
    with sqlite3.connect(f"file:{ledger}?mode=ro", uri=True) as db:
        if (
            int(db.execute("SELECT value FROM metadata WHERE key='cap'").fetchone()[0])
            != 50 * 10**12
        ):
            raise ValueError("Existing authorized total-$50 ledger required")
    policy = dict(
        version="luna-singleton-fallback-1",
        scope=auto.config()["protocol"] + ":" + Path(output).name,
        ledger=logical_ledger_path(ledger),
        authorization=dict(authorization),
        stages=list(STAGES),
        budget_cap_usd=50,
        original_batch_attempts=2,
        max_calls_per_feature=1,
        retain_unknown_charges=True,
        batch_context_changed=True,
    )
    auto.task.freeze(policy_path(output, ledger), policy)
    return policy


def load_policy(output, ledger):
    path = policy_path(output, ledger)
    if not path.exists():
        return None
    policy = json.loads(path.read_text())
    if (
        policy.get("version") != "luna-singleton-fallback-1"
        or policy.get("scope") != auto.config()["protocol"] + ":" + Path(output).name
        or policy.get("ledger") != logical_ledger_path(ledger)
        or policy.get("budget_cap_usd") != 50
        or policy.get("stages") != list(STAGES)
        or policy.get("original_batch_attempts") != 2
        or policy.get("max_calls_per_feature") != 1
        or policy.get("retain_unknown_charges") is not True
        or policy.get("authorization", {}).get("authorized_by") != "user"
        or not policy.get("authorization", {}).get("record")
        or not policy.get("authorization", {}).get("date")
    ):
        raise ValueError("Singleton fallback policy differs from approved bounds")
    return policy


def _validate_labels(receipt, features):
    sys.path.insert(0, str(auto.ROOT / "ISC-CI_LLM_validation"))
    from semantic_retraining.classification_r2 import validate_response

    if receipt.get("metadata", {}).get("finish_reason") != "stop":
        raise ValueError("Incomplete response")
    return validate_response(
        json.loads(receipt["raw_text"]), features, auto.task.collection_taxonomy()
    )


def inspect_exhausted(
    output, ledger, stage, unit, *, _db=None, _allow_unknown=False, _policy=None
):
    if stage not in STAGES:
        return None
    policy = _policy or load_policy(output, ledger)
    if policy is None:
        return None
    features = unit["features"]
    if auto.task.digest(features) != unit["key"] or not 1 < len(features) <= 8:
        return None
    scope = auto.config()["protocol"] + ":" + Path(output).name
    own = _db is None
    db = sqlite3.connect(f"file:{ledger}?mode=ro", uri=True) if own else _db
    try:
        evidence = []
        for attempt in range(2):
            key = f'automated:{stage}:{unit["key"]}:attempt{attempt}'
            lid = auto.task.digest(dict(scope=scope, unit=key, slot=0))
            row = db.execute("SELECT * FROM jobs WHERE id=?", (lid,)).fetchone()
            if not row:
                return None
            req = json.loads(row[4])
            receipt = json.loads(row[5]) if row[5] else {}
            saved = Path(output) / "receipts" / (lid + ".json")
            if not saved.exists() or json.loads(saved.read_text()) != receipt:
                return None
            payload = json.loads(req["payload"]["input"][1]["content"])
            if payload["features"] != features or req["scope"] != scope:
                return None
            if row[3] == "complete" and not receipt.get("fatal"):
                try:
                    _validate_labels(receipt, features)
                except (ValueError, KeyError, TypeError):
                    pass
                else:
                    return None  # Valid paid results must replay, not be reclassified.
            elif row[3] in (
                {"abandoned_reserved", "unknown"}
                if _allow_unknown
                else {"abandoned_reserved"}
            ):
                if (
                    row[2] is not None
                    or receipt.get("error_class") != "TimeoutError"
                    or receipt.get("raw_response") is not None
                ):
                    return None
            else:
                return None
            if attempt and req["payload"] != evidence[0]["payload"]:
                return None
            evidence.append(
                dict(
                    request_id=lid,
                    payload=req["payload"],
                    state=row[3],
                    request_sha256=manual._hash(row[4]),
                    response_sha256=manual._hash(row[5]),
                )
            )
        return dict(
            stage=stage,
            unit_key=unit["key"],
            features=features,
            scope=scope,
            original_attempts=evidence,
            policy_sha256=auto.task.sha(policy_path(output, ledger)),
            authorization=policy["authorization"],
            max_calls_per_feature=1,
        )
    finally:
        if own:
            db.close()


def eligible_timeout(row, output, db):
    req = json.loads(row[4])
    receipt = json.loads(row[5]) if row[5] else {}
    m = re.fullmatch(
        r"automated:(classify_initial|adjudicate):([a-f0-9]{64}):attempt1",
        req.get("unit", ""),
    )
    if not m or req.get("slot") != 0 or row[3] != "unknown" or row[2] is not None:
        raise ValueError(
            "Only attempt0 timeouts qualify without an approved exhausted-classification fallback"
        )
    if (
        receipt.get("error_class") != "TimeoutError"
        or receipt.get("raw_response") is not None
    ):
        raise ValueError("Not an eligible classification timeout")
    payload = json.loads(req["payload"]["input"][1]["content"])
    unit = dict(key=m[2], features=payload["features"])
    if not inspect_exhausted(
        output, db_path(db), m[1], unit, _db=db, _allow_unknown=True
    ):
        raise ValueError(
            "Only attempt0 timeouts qualify; exhausted classification needs explicit fallback approval"
        )
    return m[1], req, receipt


def db_path(db):
    return Path(db.execute("PRAGMA database_list").fetchone()[2])


def validate_hold(db, record):
    row = db.execute(
        "SELECT * FROM jobs WHERE id=?", (record["request_id"],)
    ).fetchone()
    if (
        not row
        or row[3] != "abandoned_reserved"
        or row[2] is not None
        or row[1] != record["reserved_units"]
        or manual._hash(row[4]) != record["request_sha256"]
        or manual._hash(row[5]) != record["response_sha256"]
    ):
        raise ValueError("Singleton timeout hold evidence changed")
    req = json.loads(row[4])
    key = req["unit"].rsplit(":", 1)[0].split(":", 2)[2]
    if req["payload"] != record["original_payload"] or req["scope"] != record["scope"]:
        raise ValueError("Singleton timeout payload or scope changed")
    if (
        auto.task.sha(policy_path(record["output_directory"], db_path(db)))
        != record["singleton_policy_sha256"]
    ):
        raise ValueError("Singleton fallback authorization changed")
    features = json.loads(req["payload"]["input"][1]["content"])["features"]
    if not inspect_exhausted(
        record["output_directory"],
        db_path(db),
        record["stage"],
        dict(key=key, features=features),
        _db=db,
    ):
        raise ValueError("Singleton fallback eligibility changed")


def execute(output, stage, unit, worker, role, backend, *, _policy=None):
    info = inspect_exhausted(output, backend.ledger_path, stage, unit, _policy=_policy)
    if info is None:
        return None
    folder = Path(output) / "singleton_fallback" / stage
    # Keep prior failed-unit evidence before the ordinary runner replaces its row.
    path = Path(output) / "production" / stage / "0000/responses.sqlite3"
    previous = None
    if path.exists():
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
            previous = db.execute(
                "SELECT payload,result,status,error FROM units WHERE key=?",
                (unit["key"],),
            ).fetchone()
    authorization = dict(info, previous_unit_row=previous)
    auth_path = folder / (unit["key"] + ".authorization.json")
    if not auth_path.exists():
        auto.task.freeze(auth_path, authorization)
    labels = []
    provenance = []
    for feature in unit["features"]:
        single = dict(unit, features=[feature])
        if "initial_labels" in single:
            single["initial_labels"] = [
                r
                for r in unit["initial_labels"]
                if r["feature_id"] == feature["feature_id"]
            ]
        key = f'singleton:{stage}:{unit["key"]}:{feature["feature_id"]}:once'
        result = worker(single, backend.scope(key, role))
        if (
            len(result["labels"]) != 1
            or result["labels"][0]["feature_id"] != feature["feature_id"]
        ):
            raise ValueError("Singleton response must identify its one exact feature")
        labels.extend(result["labels"])
        provenance.append(
            dict(
                feature_id=feature["feature_id"],
                request_id=auto.task.digest(
                    dict(scope=backend.scope_prefix, unit=key, slot=0)
                ),
                response_id=result.get("metadata", {}).get("response_id"),
            )
        )
    result = dict(
        labels=labels,
        singleton_fallback=True,
        parent_unit=unit["key"],
        provenance=provenance,
        batch_context_changed=True,
        original_numeric_correspondence=False,
    )
    auto.task.freeze(folder / (unit["key"] + ".result.json"), result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enable", action="store_true")
    parser.add_argument(
        "--output-dir", type=Path, default=auto.ROOT / auto.config()["output_directory"]
    )
    args = parser.parse_args(argv)
    if not args.enable:
        parser.error("Explicit --enable required")
    ledger = auto.ROOT / auto.config()["budget_ledger"]
    policy = enable_policy(
        args.output_dir,
        ledger,
        authorization=dict(
            authorized_by="user",
            date="2026-11-24",
            record="Allow bounded single-feature fallback",
        ),
    )
    print(
        json.dumps(
            dict(
                policy_path=str(policy_path(args.output_dir, ledger)), provider_calls=0
            )
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
