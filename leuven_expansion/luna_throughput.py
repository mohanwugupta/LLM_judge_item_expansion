"""Runtime-only acceleration of the frozen Luna collection and its existing IDs.

The original modules are not edited: this process locally forwards a different
worker count and shares provider token counts, never generated responses.
"""

import argparse
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import sqlite3
import threading
from uuid import uuid4

from . import luna_automated as auto
from . import luna_timeout_recovery as recovery
from . import luna_automatic_recovery as automatic
from . import luna_classification_fallback as singleton
from . import luna_receipt_recovery as receipts
from . import luna_local_storage as storage
from . import luna_sqlite_runtime as durable


class GracefulStop(BaseException):
    """Stop admission, join submitted work, and leave paid receipts resumable."""


class TokenCountCache:
    def __init__(self, max_entries=8192):
        self.max_entries = max_entries
        self.lock = threading.Lock()
        self.entries = OrderedDict()
        self.hits = self.misses = 0

    def get(self, settings, payload, compute):
        key = auto.task.digest(dict(settings=settings, payload=payload))
        with self.lock:
            future = self.entries.get(key)
            owner = future is None
            if owner:
                future = Future()
                self.entries[key] = future
                self.misses += 1
                for candidate in list(self.entries):
                    if len(self.entries) <= self.max_entries:
                        break
                    if self.entries[candidate].done():
                        del self.entries[candidate]
            else:
                self.hits += 1
                self.entries.move_to_end(key)
        if owner:
            try:
                future.set_result(deepcopy(compute()))
            except BaseException as exc:
                future.set_exception(exc)
                with self.lock:
                    if self.entries.get(key) is future:
                        del self.entries[key]
                raise
        return deepcopy(future.result())

    def statistics(self):
        with self.lock:
            return dict(hits=self.hits, misses=self.misses, entries=len(self.entries))


class Runtime:
    def __init__(self, workers):
        if type(workers) is not int or not 1 <= workers <= 64:
            raise ValueError("workers must be an integer from 1 through 64")
        self.workers = workers
        self.stopping = threading.Event()
        self.cache = TokenCountCache()
        self.route_lock = threading.Lock()
        self.recovery_routes = {}

    def routes_for(self, backend):
        key = (str(backend.ledger_path.resolve()), backend.scope_prefix)
        with self.route_lock:
            if key not in self.recovery_routes:
                routes = recovery.load_routes(
                    backend.ledger_path, backend.scope_prefix
                )
                for record in routes.values():
                    automatic.validate_http520_authorization(
                        backend.output, backend.ledger_path, record
                    )
                self.recovery_routes[key] = routes
            return self.recovery_routes[key]

    def request_stop(self):
        self.stopping.set()


@contextmanager
def runtime_environment(workers=16):
    runtime = Runtime(workers)
    original_run_units = auto.task.run_units
    original_client = auto.hosted.HostedClient
    original_scope = auto.hosted.PaidBackend.scope
    original_collect = auto.collect

    def collect(output, stage, units, worker, role, backend, fallback=None):
        policy = (
            singleton.load_policy(output, backend.ledger_path)
            if stage in singleton.STAGES
            else None
        )
        if policy is None:
            return original_collect(
                output, stage, units, worker, role, backend, fallback=fallback
            )

        def classify(unit, client):
            result = singleton.execute(
                output, stage, unit, worker, role, backend, _policy=policy
            )
            if result is not None:
                return result
            try:
                return worker(unit, client)
            except (ValueError, KeyError, TypeError):
                result = singleton.execute(
                    output, stage, unit, worker, role, backend, _policy=policy
                )
                if result is None:
                    raise
                return result

        return original_collect(
            output, stage, units, classify, role, backend, fallback=fallback
        )

    def run_units(directory, stage, signature, units, worker, workers=8):
        def admitted_units():
            iterator = iter(units)
            while True:
                if runtime.stopping.is_set():
                    raise GracefulStop()
                try:
                    unit = next(iterator)
                except StopIteration:
                    return
                yield unit

        # Preserve original stage locking, transactional writes and replay logic.
        return original_run_units(
            directory,
            stage,
            signature,
            admitted_units(),
            worker,
            workers=runtime.workers,
        )

    class CountedClient(original_client):
        def count_payload(self, payload):
            return runtime.cache.get(
                self.settings,
                payload,
                lambda: original_client.count_payload(self, payload),
            )

    def scope(backend, key, role="generation"):
        record = runtime.routes_for(backend).get(key)
        if record is None:
            return original_scope(backend, key, role)
        delegate = original_scope(backend, record["replacement_unit"], role)

        class ReplacementClient:
            def generate(self, system_prompt, user_prompt, **kwargs):
                schema = (
                    (kwargs.get("response_format") or {})
                    .get("json_schema", {})
                    .get("schema")
                )
                payload = auto.hosted.make_payload(
                    system_prompt,
                    user_prompt,
                    schema,
                    backend.config["max_output_tokens"][role],
                    backend.config,
                )
                if payload != record["original_payload"]:
                    backend.stop("Authorized timeout replacement payload changed")
                raw, metadata = delegate.generate(system_prompt, user_prompt, **kwargs)
                return raw, dict(
                    metadata,
                    replacement_origin_error_class=record.get("error_class", "TimeoutError"),
                    replacement_origin_http_status=record.get("http_status"),
                    timeout_replacement_of_request_id=record["request_id"],
                    replacement_request_id=record["replacement_request_id"],
                    original_charge_status="unknown_full_reservation_retained",
                    original_reserved_usd=record["reserved_usd"],
                )

        return ReplacementClient()

    auto.task.run_units = run_units
    auto.hosted.HostedClient = CountedClient
    auto.hosted.PaidBackend.scope = scope
    auto.collect = collect
    try:
        with durable.ledger_runtime() as database_runtime:
            runtime.database = database_runtime
            yield runtime
    finally:
        auto.task.run_units = original_run_units
        auto.hosted.HostedClient = original_client
        auto.hosted.PaidBackend.scope = original_scope
        auto.collect = original_collect


@contextmanager
def stop_signals(runtime):
    def request_stop(signum, frame):
        first = not runtime.stopping.is_set()
        runtime.request_stop()
        if first:
            os.write(
                2,
                b"\nStop requested: draining submitted requests. Please wait for the shell.\n",
            )

    previous = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    for s in previous:
        signal.signal(s, request_stop)
    try:
        yield
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)


def verify_resume_protocols(output):
    output = Path(output)
    if json.loads((output / "automation_config.json").read_text()) != auto.config():
        raise ValueError("Frozen automation config differs; never migrate it silently")
    protocols = {}
    for path in sorted((output / "production").glob("*/0000/protocol.json")):
        stage = path.parent.parent.name
        if json.loads(path.read_text()) != auto.protocol(output, stage):
            raise ValueError("Existing scientific protocol changed: " + stage)
        protocols[stage] = auto.task.sha(path)
    return protocols


def assert_idle(output):
    import fcntl

    for path in (Path(output) / "production").glob("*/*/.lock"):
        with path.open("rb") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(
                    "Collection is still running; stop it and wait for the shell before resuming"
                ) from exc
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["run", "preflight"])
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--output-dir", type=Path, default=auto.ROOT / auto.config()["output_directory"]
    )
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 64:
        parser.error("workers must be in [1,64]")
    if args.stage == "run" and not args.live:
        parser.error("Explicit --live required; no paid requests sent")
    forwarded = ["--stage", args.stage, "--output-dir", str(args.output_dir)]
    if args.live:
        forwarded.append("--live")
    if args.env_file:
        forwarded += ["--env-file", str(args.env_file)]
    try:
        assert_idle(args.output_dir)
        protocols = verify_resume_protocols(args.output_dir)
        with auto.task.lock(args.output_dir / "runtime_control"):
            ledger = auto.ROOT / auto.config()["budget_ledger"]
            policy = automatic.load_automatic_policy(args.output_dir, ledger)
            folder = args.output_dir / "runtime_sessions"
            session = (
                datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex
            )
            audit = dict(
                version="luna-throughput-runtime-7",
                workers=args.workers,
                requests_per_second=auto.config()["max_requests_per_second"],
                token_count_cache_enabled=True,
                response_cache_enabled=False,
                stage=args.stage,
                started_utc=datetime.now(timezone.utc).isoformat(),
                launcher_sha256=auto.task.sha(__file__),
                timeout_recovery_sha256=auto.task.sha(recovery.__file__),
                automatic_recovery_sha256=auto.task.sha(automatic.__file__),
                singleton_fallback_sha256=auto.task.sha(singleton.__file__),
                receipt_recovery_sha256=auto.task.sha(receipts.__file__),
                local_storage_sha256=auto.task.sha(storage.__file__),
                sqlite_runtime_sha256=auto.task.sha(durable.__file__),
                physical_output_directory=str(args.output_dir.resolve()),
                physical_budget_ledger=str(ledger.resolve()),
                automatic_timeout_policy_sha256=(
                    auto.task.sha(automatic.policy_path(args.output_dir, ledger))
                    if policy
                    else None
                ),
                http520_policy_sha256=(
                    auto.task.sha(automatic.http520_policy_path(args.output_dir, ledger))
                    if automatic.load_http520_policy(args.output_dir, ledger) else None
                ),
                scientific_config_sha256=auto.task.sha(auto.CONFIG),
                original_protocols=protocols,
                request_identity="unchanged frozen scope/unit/slot",
                budget_cap_usd=auto.config()["budget_cap_usd"],
            )
            auto.task.freeze(folder / (session + ".started.json"), audit)
            code = 2
            recovered_ids = []
            reconciled_ids = []
            run_attempts = 0
            with runtime_environment(workers=args.workers) as runtime:
                try:
                    with stop_signals(runtime):
                        limit = (
                            policy["max_run_attempts_per_invocation"]
                            if policy and args.stage == "run"
                            else 1
                        )
                        for attempt in range(limit):
                            if runtime.stopping.is_set():
                                raise GracefulStop()
                            settled = receipts.reconcile(
                                args.output_dir, ledger, auto.config()
                            )
                            if settled:
                                reconciled_ids.extend(r["request_id"] for r in settled)
                                print(json.dumps(dict(saved_receipts_reconciled=settled,
                                                      provider_calls=0)), flush=True)
                            if policy and args.stage == "run":
                                records = automatic.recover_pending_timeouts(
                                    args.output_dir, ledger, _controller_locked=True
                                )
                                if attempt and not records and not settled:
                                    break
                                if records:
                                    recovered_ids.extend(
                                        r["request_id"] for r in records
                                    )
                                    with runtime.route_lock:
                                        runtime.recovery_routes.clear()
                                    print(
                                        json.dumps(
                                            dict(
                                                automatic_timeout_recoveries=[
                                                    r["request_id"] for r in records
                                                ],
                                                full_unknown_reservations_retained=True,
                                            )
                                        ),
                                        flush=True,
                                    )
                            if runtime.stopping.is_set():
                                raise GracefulStop()
                            run_attempts += 1
                            code = auto.main(forwarded)
                            if code != 2 or args.stage != "run" or not policy:
                                break
                except GracefulStop:
                    code = 130
                    print(
                        "Stopped after draining submitted requests. Resume with the same command; paid receipts replay without new charges.",
                        flush=True,
                    )
                finally:
                    auto.task.freeze(
                        folder / (session + ".finished.json"),
                        dict(
                            finished_utc=datetime.now(timezone.utc).isoformat(),
                            exit_code=code,
                            stop_requested=runtime.stopping.is_set(),
                            token_count_cache=runtime.cache.statistics(),
                            sqlite_runtime=runtime.database.statistics(),
                            timeout_recoveries=recovered_ids,
                            saved_receipts_reconciled=reconciled_ids,
                            run_attempts=run_attempts,
                        ),
                    )
            if args.stage == "run" and storage.is_local_run(args.output_dir, ledger):
                try:
                    backup = storage.snapshot(
                        args.output_dir, ledger, auto.ROOT / "artifacts/luna_snapshots",
                        controller_locked=True,
                    )
                    print(json.dumps(dict(verified_box_snapshot=backup)), flush=True)
                except (OSError, sqlite3.Error, ValueError) as exc:
                    print(json.dumps(dict(snapshot_warning=str(exc),
                                          authoritative_local_results_preserved=True)), flush=True)
            return code
    except (ValueError, OSError, KeyError, sqlite3.Error) as exc:
        print(
            json.dumps(
                dict(error=str(exc), collection_not_automatically_restarted=True)
            )
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
