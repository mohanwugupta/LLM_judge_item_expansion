"""Bounded automatic transport recovery around the frozen source-only collector."""
import argparse
from contextlib import contextmanager
from datetime import datetime,timezone
import json
from pathlib import Path
import sqlite3
import time
import urllib.error

from . import luna_source_judging as base
from . import luna_source_recovery as recovery
from . import luna_collection as hosted
from . import stage1_collection as task


class TemporaryOutage(Exception):
    """Free provider-count requests exhausted their bounded transport retries."""


def transient(error):
    if isinstance(error,urllib.error.HTTPError):return error.code in recovery.TRANSIENT_HTTP
    return isinstance(error,(TimeoutError,ConnectionError,urllib.error.URLError))


def retry_count(operation,sleep=time.sleep):
    for attempt in range(3):
        try:return operation()
        except (TimeoutError,ConnectionError,urllib.error.URLError) as exc:
            if not transient(exc):raise
            if attempt==2:raise TemporaryOutage(type(exc).__name__) from None
            sleep(2**(attempt+1))


def drive(collect,reconcile,progress,can_restart,sleep,emit,*,max_restarts=20,max_stalls=5):
    previous=progress();stalls=0
    for restart in range(max_restarts+1):
        try:
            reconcile()
            result=collect()
            if not result.get('complete'):raise ValueError('Incomplete non-network results require inspection; not automatically rerun')
            return result
        except (base.SafetyStop,TemporaryOutage) as exc:
            if not can_restart():raise
            now=progress();stalls=stalls+1 if now<=previous else 0;previous=now
            if stalls>=max_stalls:raise RuntimeError('Persistent outage without progress; automatic recovery stopped') from None
            if restart>=max_restarts:raise RuntimeError('Automatic recovery limit reached') from None
            delay=min(300,30*2**min(restart,4))
            emit(dict(state='backoff',completed=now,recovery_number=restart+1,
                      delay_seconds=delay,error_class=type(exc).__name__))
            sleep(delay)


@contextmanager
def counted_transport():
    original=hosted.HostedClient
    class RetriedCounter(original):
        def count_payload(self,payload):
            return retry_count(lambda:super(RetriedCounter,self).count_payload(payload))
    hosted.HostedClient=RetriedCounter
    try:yield
    finally:hosted.HostedClient=original


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=base.DEFAULT_OUTPUT)
    parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--env-file',type=Path)
    parser.add_argument('--live',action='store_true')
    args=parser.parse_args()
    if not args.live:parser.error('--live required for paid collection')
    if not 1<=args.workers<=32:parser.error('workers must be in [1,32]')
    output=args.output
    cfg=json.loads((output/'collection_config.json').read_text())
    base.verify_inputs(output)
    ledger=(base.ROOT/cfg['budget_ledger']).resolve();runtime=base.runtime_directory(cfg)
    base.budget_snapshot(ledger)
    scope=cfg['protocol']+':'+runtime.name
    hosted.load_credentials(args.env_file)
    policy=dict(version='source-transport-supervisor-2',authorized_by='user',date='2026-12-03',
        record='User requested continuing and preventing repeated transient snags; same $60 additional cap',
        max_restarts=20,max_stalls=5,backoff_seconds=[30,60,120,240,300],
        free_count_attempts=3,one_replacement_per_uncertain_paid_call=True,
        transient_http=sorted(recovery.TRANSIENT_HTTP),cap_unchanged=cfg['budget_cap_usd'],
        scientific_settings_unchanged=True)
    task.freeze(output/'supervisor_policy_v2.json',policy)
    def emit(record):
        record=dict(record,timestamp_utc=datetime.now(timezone.utc).isoformat())
        task.atomic_json(output/'supervisor_status.json',record)
        with (output/'supervisor_events.jsonl').open('a') as handle:handle.write(json.dumps(record,sort_keys=True)+'\n')
        print(json.dumps(record),flush=True)
    def progress():
        with sqlite3.connect(f'file:{runtime/"run/responses.sqlite3"}?mode=ro',uri=True) as db:
            return db.execute("SELECT COUNT(*) FROM units WHERE status='done'").fetchone()[0]
    def can_restart():
        halt=ledger.parent/'HALT.json'
        if not halt.exists() or base.budget_snapshot(ledger)['remaining']<=0:return False
        return json.loads(halt.read_text()).get('reason') in {
            'Provider input counting failed before paid dispatch',
            'Provider accounting/identity or dispatch uncertainty',
            'Provider dispatch outcome is uncertain'}
    def reconcile():
        emit(dict(state='checking_recovery',completed=progress()))
        # A fresh client prevents a cached token count from masquerading as
        # current provider connectivity after an outage.
        api=hosted.HostedClient(dict(cfg,max_output_tokens=cfg['max_output_tokens']['judgment']))
        audit=recovery.quarantine(ledger,runtime,cfg,authorization=policy,
            count_probe=lambda payload:retry_count(lambda:api.count_payload(payload)),
            probe_payload=recovery.representative_payload(ledger,scope))
        if audit['quarantined'] or audit.get('counting_only_recovery'):
            task.atomic_json(output/'last_network_recovery.json',audit)
        emit(dict(state='reconciled',completed=progress(),quarantined=audit['quarantined']))
    def collect():
        emit(dict(state='running',completed=progress()))
        with recovery.routed_calls(ledger,scope),counted_transport():
            return base.collect(output,'run',args.workers)
    try:
        with task.lock(runtime/'supervisor_lock'):
            result=drive(collect,reconcile,progress,can_restart,time.sleep,emit)
            emit(dict(state='finalizing',completed=progress()))
            base.finalize(output)
            emit(dict(state='complete',completed=progress(),result=result))
    except (Exception,base.SafetyStop) as exc:
        emit(dict(state='stopped',completed=progress(),error_class=type(exc).__name__,reason=str(exc)))
        raise SystemExit(1)


if __name__=='__main__':main()
