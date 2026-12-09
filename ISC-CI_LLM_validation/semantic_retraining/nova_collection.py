"""Separately authorized, budgeted NOVA classification; no feature judging."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from unittest.mock import patch

import pandas as pd

import v6_completion_collection as existing
from leuven_expansion import luna_automated as automated
from leuven_expansion import stage1_collection as original
from leuven_expansion.hosted_support.environment import load_api_credentials
from leuven_expansion.hosted_support.io import canonical
from . import nova_matched as study
from .nova_classification import classification_payload, import_final, validate_final_labels

RUN_ID = 'nova_matched277_classification_20261208_v1'
AUTHORIZATION = dict(authorized_by='user', date='2026-12-08', run_cap_usd=10,
    record='User: yes go ahead and run with the $10 cap. Separate NOVA semantic-task classification only, including retries, adjudication and uncertain charges; no generation or applicability calls.')


def validate_receipt(unit, receipt):
    if not receipt: return None
    class Cached:
        def generate(self, *args, **kwargs):
            return receipt['raw_text'], receipt['metadata']
    try:
        result = original.classify_one(unit, Cached())
        return {r['feature_id']: r for r in result['labels']}
    except (ValueError, TypeError, KeyError, original.json.JSONDecodeError):
        return None
    except Exception as error:
        import jsonschema
        if isinstance(error, jsonschema.ValidationError): return None
        raise


def resolve_batch(unit, phase):
    initial = phase(unit, 'primary', None)
    if initial is None: return dict(status='missing', labels=[])
    flagged = [f for f in unit['features'] if initial[f['feature_id']]['uncertain'] or initial[f['feature_id']]['out_of_inventory']]
    second = None
    if flagged:
        subset = dict(key=unit['key']+'-uncertain', features=flagged)
        second = phase(subset, 'adjudication', [initial[f['feature_id']] for f in flagged])
    flagged_ids = {f['feature_id'] for f in flagged}
    labels = []
    for feature in unit['features']:
        key = feature['feature_id']
        final = automated.combine_labels(initial[key], second.get(key) if second else None,
            error='No valid adjudication after bounded attempts; initial uncertain label retained' if key in flagged_ids and second is None else None)
        labels.append(dict(final, description=feature['description'], provenance='nova_luna_automated', unit_key=unit['key']))
    return dict(status='complete', labels=labels)


def call_phase(caller, unit, phase, prior, cfg):
    body = classification_payload(unit, cfg, prior)
    for attempt in range(2):
        parsed = validate_receipt(unit, caller.one(unit, phase, body, attempt))
        if parsed is not None: return parsed
    return None


def snapshot(ledger):
    from leuven_expansion.hosted_support.journal import SCALE
    with sqlite3.connect(f'file:{ledger}?mode=ro', uri=True) as db:
        cap = int(db.execute("SELECT value FROM metadata WHERE key='cap'").fetchone()[0])
        count, settled, reserved = db.execute('SELECT COUNT(*),COALESCE(SUM(cost),0),COALESCE(SUM(CASE WHEN cost IS NULL THEN bound ELSE 0 END),0) FROM jobs').fetchone()
        states = dict(db.execute('SELECT state,COUNT(*) FROM jobs GROUP BY state'))
    return dict(cap_usd=cap/SCALE, requests=count, settled_units=settled, reserved_units=reserved,
        accounted_usd=(settled+reserved)/SCALE, remaining_usd=(cap-settled-reserved)/SCALE, states=states)


def prepare():
    from .nova_setup import validate_preflight, engineering_sources
    study.prepare(); output, report = study.locations(); destination = output/'classification'
    validate_preflight(output/'gates/preflight.json', engineering_sources())
    study.followup.complete(report/'classification_feasibility')
    forecast = json.loads((report/'classification_feasibility/forecast.json').read_text())
    if forecast['conservative_upper_usd'] > 10: raise ValueError('Forecast exceeds authorized $10 cap')
    destination.mkdir(exist_ok=True)
    cfgpath = destination/'config.json'
    if cfgpath.exists():
        cfg = json.loads(cfgpath.read_text())
        if cfg['authorization'] != AUTHORIZATION or cfg['run_cap_usd'] != 10: raise ValueError('Authorization changed')
        study.previous.verify(json.loads((destination/'sources.json').read_text()))
        return cfg
    cfg = json.loads((study.previous.V6/'collection_config.json').read_text())
    ledger = (study.previous.PROJECT/cfg['budget_ledger']).resolve()
    before = snapshot(ledger)
    if any(before['states'].get(s, 0) for s in ['sent', 'unknown', 'overrun']) or (ledger.parent/'HALT.json').exists():
        raise existing.SafetyStop('Unresolved shared accounting; no dispatch')
    if before['remaining_usd'] < forecast['conservative_upper_usd']:
        raise existing.BudgetStop('Existing shared balance cannot cover forecast; do not silently amend cap')
    cfg.update(protocol=RUN_ID, run_cap_usd=10, authorization=AUTHORIZATION,
        budget_ledger=str(ledger), budget_cap_usd=before['cap_usd'], workers=8,
        runtime_directory=str(ledger.parent.parent/RUN_ID), max_requests_per_second=8,
        allow_generation_or_applicability_calls=False, training_authorized=False)
    audit = pd.read_csv(output/'labels/nova_reuse_audit.csv')
    units = list(original.classification_units(audit[audit.reuse_status.ne('exact_reuse')][['feature_id', 'description']].to_dict('records'), 8))
    planned = json.loads((report/'classification_feasibility/initial_requests.json').read_text())
    for unit, expected in zip(units, planned):
        if unit['key'] != expected['key'] or classification_payload(unit, cfg) != expected['payload']:
            raise ValueError('Authorized collection differs from costed scientific payload')
    if len(units) != len(planned): raise ValueError('Costed request coverage differs')
    original.freeze(destination/'budget_before.json', before)
    original.freeze(destination/'authorization.json', AUTHORIZATION)
    original.freeze(destination/'units.json', units)
    original.freeze(cfgpath, cfg)
    paths = [Path(__file__), output/'labels/nova_reuse_audit.csv', output/'nova_feature_inventory.csv',
        destination/'units.json', destination/'authorization.json', cfgpath,
        report/'classification_feasibility/manifest.json', report/'classification_feasibility/initial_requests.json',
        Path(existing.__file__), Path(automated.__file__), Path(original.__file__),
        study.ROOT/'semantic_retraining/nova_classification.py',
        study.previous.PROJECT/'leuven_expansion/hosted_support/journal.py',
        study.previous.PROJECT/'leuven_expansion/hosted_support/clients.py',
        original.ASSETS/'classifier_prompt.txt', original.ASSETS/'taxonomy_33_collection.json',
        study.previous.PROJECT/'configs/luna_automated/classification_adjudication.txt']
    original.freeze(destination/'sources.json', {str(p): original.sha(p) for p in paths})
    return cfg


def export(results, units, journal):
    output, _ = study.locations(); destination = output/'classification'
    catalog = pd.read_csv(output/'nova_feature_inventory.csv')
    audit = pd.read_csv(output/'labels/nova_reuse_audit.csv')
    source = pd.read_csv(study.locations()[1]/'classification_feasibility/exact_reused_source_records.csv')
    rows = []
    for record in audit[audit.reuse_status.eq('exact_reuse')].to_dict('records'):
        cached = source[source.description.eq(record['description'])].iloc[0].to_dict()
        cached.update(record); cached['provenance'] = 'exact_description_cached_label'; rows.append(cached)
    for unit in units: rows.extend(results.get(unit['key'], {}).get('labels', []))
    labels = pd.DataFrame(rows)
    if labels.feature_id.duplicated().any(): raise ValueError('Duplicate exported NOVA classification')
    labels.to_csv(destination/'automated_task_labels_partial.csv', index=False)
    report = dict(complete=len(labels) == len(catalog), features_labeled=len(labels), expected_features=len(catalog),
        reused_features=int(audit.reuse_status.eq('exact_reuse').sum()),
        batches_completed=sum(r['status'] == 'complete' for r in results.values()), batches_expected=len(units),
        failed_batches=sum(r['status'] == 'missing' for r in results.values()),
        uncertain_features=int(labels.uncertain.sum()), out_of_inventory_features=int(labels.out_of_inventory.sum()),
        adjudicated_features=int(labels.adjudication_performed.fillna(False).sum()),
        budget=journal.run_report(), no_generation_or_applicability_calls=True, no_training=True)
    if report['complete']:
        final = validate_final_labels(catalog, labels)
        path = destination/'automated_task_labels.csv'
        if path.exists():
            if path.read_bytes() != final.to_csv(index=False).encode(): raise ValueError('Existing final labels differ')
        else: final.to_csv(path, index=False)
        if not (output/'labels/final/manifest.json').exists(): import_final(path)
        from .nova_training import require_labels
        require_labels()
    original.atomic_json(destination/'status.json', report)
    return report


def collect(cfg):
    output, _ = study.locations(); destination = output/'classification'
    study.previous.verify(json.loads((destination/'sources.json').read_text()))
    runtime = Path(cfg['runtime_directory']); runtime.mkdir(parents=True, exist_ok=True)
    (runtime/'receipts').mkdir(exist_ok=True)
    units = json.loads((destination/'units.json').read_text())
    with original.lock(runtime/'collector_lock'), existing.durable.ledger_runtime(), \
            patch.object(existing, 'RUN_ID', RUN_ID), patch.object(existing, 'AUTHORIZATION', AUTHORIZATION):
        journal = existing.ScopedJournal(Path(cfg['budget_ledger']), cap=cfg['budget_cap_usd'], run_id=RUN_ID, run_cap=10)
        if (Path(cfg['budget_ledger']).parent/'HALT.json').exists(): raise existing.SafetyStop('Shared halt exists')
        with journal._db() as db:
            unresolved = db.execute("SELECT COUNT(*) FROM jobs WHERE state IN ('sent','unknown','overrun') AND id NOT IN (SELECT job_id FROM v6_run_jobs WHERE run_id=?)", (RUN_ID,)).fetchone()[0]
            if unresolved: raise existing.SafetyStop('Other run has unresolved accounting')
        caller = existing.Caller(cfg, journal, runtime)
        db = sqlite3.connect(runtime/'responses.sqlite3'); db.execute('PRAGMA synchronous=FULL')
        db.execute('CREATE TABLE IF NOT EXISTS units (key TEXT PRIMARY KEY,result TEXT)'); db.commit()
        results = {key: json.loads(result) for key, result in db.execute('SELECT key,result FROM units')}
        def work(unit): return resolve_batch(unit, lambda part, phase, prior: call_phase(caller, part, phase, prior, cfg))
        problem = None; pending = iter(u for u in units if u['key'] not in results)
        try:
            with ThreadPoolExecutor(max_workers=cfg['workers']) as pool:
                active = {}
                while True:
                    while len(active) < cfg['workers'] and not caller.stop.is_set():
                        unit = next(pending, None)
                        if unit is None: break
                        active[pool.submit(work, unit)] = unit
                    if not active: break
                    ready, _ = wait(active, return_when=FIRST_COMPLETED)
                    for future in ready:
                        unit = active.pop(future)
                        try:
                            result = future.result()
                            with db: db.execute('INSERT INTO units VALUES (?,?)', (unit['key'], canonical(result)))
                            results[unit['key']] = result
                        except BaseException as error:
                            caller.stop.set(); problem = problem or error
                    if len(results) % 20 == 0: print(json.dumps(export(results, units, journal)), flush=True)
            if problem is not None: raise problem
            return export(results, units, journal)
        finally:
            try: export(results, units, journal)
            finally: db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['prepare', 'run', 'status'], default='run')
    parser.add_argument('--live', action='store_true'); parser.add_argument('--background', action='store_true')
    parser.add_argument('--env-file', type=Path, default=Path('/Users/mg9965/Desktop/abstract-task-feature-space/.env'))
    args = parser.parse_args(); output, _ = study.locations(); destination = output/'classification'
    if args.stage == 'status':
        print((destination/'status.json').read_text()); return
    cfg = prepare()
    if args.stage == 'prepare': print(json.dumps(dict(run_cap_usd=10, requests=844, no_paid_calls=True))); return
    if not args.live: parser.error('--live required')
    if args.background:
        launch = destination/'launch.json'
        if launch.exists():
            try: os.kill(json.loads(launch.read_text())['pid'], 0)
            except ProcessLookupError: pass
            else: raise ValueError('Recorded collector is active')
        cmd = [sys.executable, '-m', 'semantic_retraining.nova_collection', '--live', '--env-file', str(args.env_file)]
        env = dict(os.environ, PYTHONPATH=str(study.ROOT)+os.pathsep+str(study.previous.PROJECT), PYTHONUNBUFFERED='1',
            OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        with (destination/'run.log').open('ab', buffering=0) as handle:
            child = subprocess.Popen(cmd, cwd=study.previous.PROJECT, env=env, stdin=subprocess.DEVNULL,
                stdout=handle, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        original.atomic_json(launch, dict(pid=child.pid, started=time.time(), run_cap_usd=10))
        time.sleep(2)
        if child.poll() is not None: raise RuntimeError('Collector exited; inspect run.log')
        print(json.dumps(dict(pid=child.pid, run_cap_usd=10))); return
    role = dict(api_key_env=cfg['api_key_env'])
    load_api_credentials(dict(root=str(args.env_file.resolve().parent), generator=role, judge=role))
    print(json.dumps(collect(cfg)), flush=True)


if __name__ == '__main__':
    try: main()
    except BaseException as error:
        if isinstance(error, SystemExit): raise
        output, _ = study.locations()
        original.atomic_json(output/'classification/last_error.json', dict(type=type(error).__name__, message=str(error)))
        raise
