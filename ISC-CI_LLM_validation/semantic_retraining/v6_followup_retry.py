"""One explicitly authorized additional attempt on six failed pilot batches."""
import argparse
import json
from pathlib import Path
import sqlite3
from unittest.mock import patch

import pandas as pd

from . import v6_followup as study
from . import v6_followup_collection as original
from v6_completion_feasibility import validate_response
from leuven_expansion.hosted_support.environment import load_api_credentials

OUTPUT = study.OUTPUT / 'feature_first_retry_20261208_v2'
REPORT = study.ROOT / 'reports/v6_followup_feature_first_retry_20261208_v2'
PHASE = 'authorized_third_primary_20261208'
AUTHORIZATION = dict(authorized_by='user', date='2026-12-08', run_cap_usd=10,
    record='User: yes go aahead and rety; one additional attempt for only the six failed50-object batches, under the SAME existing10USD cap, including all previous spending and uncertain reservations.',
    maximum_additional_paid_requests=6, automatic_adjudication=False, automatic_additional_retries=False,
    timeout_seconds=300, scientific_payload_unchanged=True)


def retry_once(caller, unit):
    receipt = caller.one(unit, PHASE, unit['payload'], 0)
    if receipt and receipt.get('metadata', {}).get('finish_reason') == 'stop':
        try: return validate_response(json.loads(receipt['raw_text']), unit['object_ids'])
        except (ValueError, TypeError, KeyError): pass
    return None


def combine_predictions(original_frame, recovered):
    frame = original_frame.copy(deep=True)
    frame['authorized_third_attempt_recovered'] = False
    for key, values in recovered.items():
        if values is None: continue
        selected = frame.unit.eq(key)
        if not selected.any() or not frame.loc[selected, 'final_status'].eq('missing').all():
            raise ValueError('Recovery may only replace previously missing cells')
        if set(frame.loc[selected, 'object_id']) != set(values): raise ValueError('Recovery ID set changed')
        frame.loc[selected, 'final_status'] = frame.loc[selected, 'object_id'].map(values)
        frame.loc[selected, 'authorized_third_attempt_recovered'] = True
    return frame


def prepare():
    cfg = original.prepare()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = OUTPUT / 'sources.json'
    if manifest.exists():
        study.prior.verify(json.loads(manifest.read_text()))
        if json.loads((OUTPUT/'authorization.json').read_text()) != AUTHORIZATION:
            raise ValueError('Retry authorization changed')
        return cfg, json.loads((OUTPUT/'units.json').read_text())
    runtime = Path(cfg['runtime_directory'])
    with sqlite3.connect(f'file:{runtime / "responses.sqlite3"}?mode=ro', uri=True) as db:
        failed = {key for key, value in db.execute('SELECT key,result FROM units') if json.loads(value)['status'] == 'failed'}
    units = [u for u in json.loads((original.PLAN/'requests.json').read_text()) if u['key'] in failed]
    frame = pd.read_csv(original.OUTPUT/'main_predictions.csv.gz')
    if len(units) != 6 or sum(len(u['object_ids']) for u in units) != 300:
        raise ValueError('Only the authorized six failed batches/300 cells qualify')
    if any(u['check'] != 'main' or not frame[frame.unit.eq(u['key'])].final_status.eq('missing').all() for u in units):
        raise ValueError('Do not rejudge already labeled or different cells')
    study.prior.io.freeze(OUTPUT/'authorization.json', AUTHORIZATION)
    study.prior.io.freeze(OUTPUT/'units.json', units)
    sources = [Path(__file__), original.OUTPUT/'config.json', original.OUTPUT/'sources.json',
               original.OUTPUT/'main_predictions.csv.gz', original.OUTPUT/'all_requested_predictions.csv.gz',
               original.OUTPUT/'status.json', original.PLAN/'requests.json']
    study.prior.io.freeze(manifest, {str(p): study.prior.io.sha(p) for p in sources})
    return cfg, units


def run(live=False):
    cfg, units = prepare()
    if not live: raise ValueError('--live required for authorized retry')
    gate = json.loads((OUTPUT/'preflight.json').read_text())
    if not gate['passed']: raise ValueError('Retry/parser/budget tests required')
    role = dict(api_key_env=cfg['api_key_env'])
    load_api_credentials(dict(root='/Users/mg9965/Desktop/abstract-task-feature-space', generator=role, judge=role))
    ledger = Path(cfg['budget_ledger'])
    runtime = Path(cfg['runtime_directory'])
    recovery_runtime = runtime / 'authorized_third_attempt_20261208'
    recovery_runtime.mkdir(exist_ok=True); (recovery_runtime/'receipts').mkdir(exist_ok=True)
    existing = original.existing
    # Scope and cap are unchanged. A separate phase ID adds only the authorized calls.
    with study.prior.io.lock(runtime/'collector_lock'), existing.durable.ledger_runtime(), \
            patch.object(existing, 'RUN_ID', original.RUN_ID), patch.object(existing, 'AUTHORIZATION', AUTHORIZATION):
        journal = existing.ScopedJournal(ledger, cap=cfg['budget_cap_usd'], run_id=original.RUN_ID, run_cap=10)
        with journal._db() as db:
            pending = db.execute("SELECT state,request FROM jobs WHERE state IN ('sent','unknown','overrun')").fetchall()
            for state, request in pending:
                request = json.loads(request)
                if state == 'overrun' or request.get('scope') != original.RUN_ID or request.get('phase') != PHASE:
                    raise existing.SafetyStop('Unrelated unresolved dispatch/accounting; no new calls')
        before_path = OUTPUT/'budget_before.json'
        if before_path.exists(): before = json.loads(before_path.read_text())
        else:
            before = journal.run_report()
            study.prior.io.freeze(before_path, before)
        caller = existing.Caller({**cfg, 'timeout_seconds': 300}, journal, recovery_runtime)
        recovered = {}
        try:
            for unit in units:
                result_path = OUTPUT/(study.prior.io.digest(unit['key'])+'.json')
                if result_path.exists(): values = json.loads(result_path.read_text())['judgments']
                else:
                    values = retry_once(caller, unit)
                    study.prior.io.freeze(result_path, dict(unit=unit['key'], judgments=values,
                        explicit_uncertainty_preserved=True, no_automatic_adjudication=True))
                recovered[unit['key']] = values
                print(json.dumps(dict(unit=unit['key'], recovered_cells=len(values) if values else 0,
                                     budget=journal.run_report())), flush=True)
        finally:
            for name in ['all_requested_predictions.csv.gz', 'main_predictions.csv.gz']:
                old = pd.read_csv(original.OUTPUT/name)
                combined = combine_predictions(old, recovered)
                combined.to_csv(OUTPUT/name, index=False)
            main = pd.read_csv(OUTPUT/'main_predictions.csv.gz')
            status = dict(complete=not main.final_status.eq('missing').any(), main_associations=35000,
                known_associations=int(main.final_status.ne('missing').sum()),
                status_counts=main.final_status.value_counts().to_dict(), budget=journal.run_report(),
                recovered_cells=int(main.authorized_third_attempt_recovered.sum()),
                additional_requests=journal.run_report()['requests']-before['requests'],
                original_exports_preserved=True, matrices_unchanged=True, no_training=True)
            study.prior.io.atomic_json(OUTPUT/'status.json', status)
        study.prior.verify(json.loads((OUTPUT/'sources.json').read_text()))
    # Original partial-data report remains immutable; regenerated analyses get a new version.
    with patch.object(original, 'OUTPUT', OUTPUT), patch.object(study, 'REPORT', REPORT):
        original.summarize()
    study.prior.io.freeze(OUTPUT/'complete.json', status)
    print(json.dumps(status), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true')
    args = parser.parse_args()
    run(args.live)
