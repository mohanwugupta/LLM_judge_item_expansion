"""Supplemental NOVA labels under one additional $20 transactional scope."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from decimal import Decimal
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from unittest.mock import patch

import pandas as pd

import v6_completion_collection as existing
from leuven_expansion import stage1_collection as io
from leuven_expansion.hosted_support.environment import load_api_credentials
from leuven_expansion.hosted_support.io import canonical
from leuven_expansion.hosted_support.journal import SCALE, amend_cap
from . import unified_expansion as study, unified_labels as labels
from . import nova_collection as old
from .nova_classification import classification_payload, validate_final_labels

RUN_ID = 'unified_nova_expansion_20261208_v1'
AUTHORIZATION = dict(authorized_by='user', date='2026-12-08', run_cap_usd=20,
    record='User: move forward, implement the unified expanded PRD and continue unattended; $20 additional for extra NOVA labels. Category-aware numeric size/category labels for every object, original labels unchanged; uncertainty retained as provenance. Includes retries, adjudication and uncertain charges.')


def resolve_unit(kind, unit, phase, single=False):
    key = 'features' if kind == 'features' else 'objects'
    id_key = 'feature_id' if kind == 'features' else 'object_id'
    initial = phase(unit, 'primary', None, single=single)
    if initial is None:
        if single: return dict(status='missing', labels=[])
        rows = []
        for obj in unit[key]:
            part = dict(key=unit['key']+':single:'+obj[id_key], **{key: [obj]})
            rows.extend(resolve_unit(kind, part, phase, single=True)['labels'])
        return dict(status='complete' if len(rows) == len(unit[key]) else 'missing', labels=rows)
    flagged = [o for o in unit[key] if (initial[o[id_key]]['uncertain'] or initial[o[id_key]]['out_of_inventory'])
               if kind == 'features'] if kind == 'features' else [o for o in unit[key]
               if initial[o[id_key]]['size_uncertain'] or initial[o[id_key]]['category_uncertain']]
    second = None
    if flagged:
        subset = dict(key=unit['key']+':uncertain', **{key: flagged})
        second = phase(subset, 'adjudication', [initial[o[id_key]] for o in flagged], single=single)
    rows = []
    flagged_ids = {o[id_key] for o in flagged}
    for obj in unit[key]:
        ident = obj[id_key]
        error = 'No valid bounded adjudication; initial assignment retained with uncertainty' if ident in flagged_ids and second is None else None
        if kind == 'features':
            row = old.automated.combine_labels(initial[ident], second.get(ident) if second else None, error=error)
            row.update(description=obj['description'], provenance='supplemental_nova_luna_automated')
        else: row = labels.combine_auxiliary(initial[ident], second.get(ident) if second else None, error=error)
        rows.append(dict(row, unit_key=unit['key']))
    return dict(status='complete', labels=rows)


def prepare():
    labels.prepare(); output, _ = study.locations(); destination = output/'collection'
    destination.mkdir(exist_ok=True)
    path = destination/'config.json'
    if path.exists():
        cfg = json.loads(path.read_text()); study.previous.previous.verify(json.loads((destination/'sources.json').read_text()))
        if cfg['authorization']['record'] != AUTHORIZATION['record']: raise ValueError('Authorization changed')
        return cfg
    cfg = json.loads((study.previous.previous.V6/'collection_config.json').read_text())
    ledger = (study.previous.previous.PROJECT/cfg['budget_ledger']).resolve(); before = old.snapshot(ledger)
    if any(before['states'].get(s, 0) for s in ['sent', 'unknown', 'overrun']) or (ledger.parent/'HALT.json').exists():
        raise existing.SafetyStop('Unresolved shared accounting; no new dispatch')
    cap = max(Decimal(str(before['cap_usd'])), Decimal(before['settled_units']+before['reserved_units'])/SCALE+Decimal('20'))
    cfg.update(protocol=RUN_ID, run_cap_usd=20, budget_cap_usd=float(cap), budget_ledger=str(ledger),
        old_budget_cap_usd=before['cap_usd'], amendment_id='20261208_unified_nova_extra20_v1',
        authorization=dict(AUTHORIZATION, total_usd=float(cap)), workers=8, max_requests_per_second=8,
        runtime_directory=str(ledger.parent.parent/RUN_ID), allow_generation_or_applicability_calls=False)
    io.freeze(path, cfg); io.freeze(destination/'budget_before.json', before)
    sources = [Path(__file__), Path(labels.__file__), output/'label_plan/manifest.json',
        output/'label_plan/forecast.json', output/'label_plan/auxiliary_decision.json', path,
        Path(old.__file__), Path(existing.__file__), Path(io.__file__), labels.PROMPT,
        study.ROOT/'semantic_retraining/nova_classification.py',
        study.previous.previous.PROJECT/'leuven_expansion/hosted_support/journal.py']
    io.freeze(destination/'sources.json', {str(p): io.sha(p) for p in sources})
    return cfg


def preflight():
    cfg = prepare(); output, _ = study.locations()
    tests = ['test_unified_expansion.py', 'test_unified_labels.py', 'test_unified_collection.py', 'test_v6_collection.py']
    command = [sys.executable, '-m', 'pytest', '-q']+[str(study.ROOT/'tests'/t) for t in tests]
    run = subprocess.run(command, capture_output=True, text=True)
    forecast = json.loads((output/'label_plan/forecast.json').read_text())
    record = dict(passed=run.returncode == 0 and forecast['conservative_upper_usd'] <= 20,
        command=command, returncode=run.returncode, stdout=run.stdout, stderr=run.stderr,
        source_sha256=io.sha(output/'collection/sources.json'), forecast=forecast,
        no_paid_calls=True, authorization=cfg['authorization'])
    io.atomic_json(output/'collection/preflight.json', record)
    if not record['passed']: raise ValueError('Offline preflight failed')
    return record


def export(results, units, journal):
    output, _ = study.locations(); destination = output/'collection'; stages = {}
    for kind in ['features', 'auxiliary']:
        part = [u for k, u in units if k == kind]
        rows = [r for u in part for r in results.get(u['key'], {}).get('labels', [])]
        expected = sum(len(u['features' if kind == 'features' else 'objects']) for u in part)
        table = pd.DataFrame(rows)
        table.to_csv(destination/(kind+'_partial.csv'), index=False)
        stages[kind] = dict(labels=len(rows), expected=expected, complete=len(rows) == expected,
            batches_completed=sum(results.get(u['key'], {}).get('status') == 'complete' for u in part), batches=len(part))
        if len(rows) != expected: continue
        if kind == 'features':
            catalog = pd.read_csv(output/'nova_feature_inventory_nonempty.csv')
            known = pd.read_csv(output/'task_labels/nova_full_reused.csv')
            final = validate_final_labels(catalog, pd.concat([known, table], ignore_index=True))
            path = output/'task_labels/nova787.csv'
        else:
            known = pd.read_csv(output/'objects/nova787_aux_reused.csv')
            profiles = {o['object_id']: o for _, u in units if 'objects' in u for o in u['objects']}
            for row in rows:
                features = profiles[row['object_id']]['source_features']
                row['evidence_original_feature_ids'] = json.dumps([features[int(i[1:])]['feature_id'] for i in row['evidence_feature_ids']])
            final = pd.concat([known, pd.DataFrame(rows)], ignore_index=True).set_index('object_id')
            roster = pd.read_csv(output/'objects/nova787.csv')
            if final.index.duplicated().any() or set(final.index) != set(roster.object_id): raise ValueError('Incomplete auxiliary inventory')
            final = final.loc[roster.object_id].reset_index()
            for field, valid in [('size_label', [0, 1]), ('category_label', [0, 1, 2])]:
                if not final[field].isin(valid).all(): raise ValueError('Missing/invalid numeric auxiliary label')
                final[field] = final[field].astype(int)
            path = output/'objects/nova787_aux.csv'
        content = final.to_csv(index=False).encode()
        if path.exists() and path.read_bytes() != content: raise ValueError('Final labels changed on replay')
        if not path.exists():
            with path.open('xb') as handle: handle.write(content)
    status = dict(complete=all(r['complete'] for r in stages.values()), stages=stages,
        budget=journal.run_report(), automated_not_human_validated=True, no_generation_or_applicability=True)
    io.atomic_json(destination/'status.json', status)
    if status['complete']:
        marker = destination/'complete.json'
        if not marker.exists(): io.freeze(marker, dict(complete=True, sources={str(p): io.sha(p) for p in
            [output/'objects/nova787_aux.csv', output/'task_labels/nova787.csv']}))
    return status


def collect(cfg, env_file):
    output, _ = study.locations(); destination = output/'collection'
    gate = json.loads((destination/'preflight.json').read_text())
    if not gate['passed'] or gate['source_sha256'] != io.sha(destination/'sources.json'): raise ValueError('Stale preflight')
    study.previous.previous.verify(json.loads((destination/'sources.json').read_text()))
    units = [(kind, u) for kind, file in [('features', 'feature_units.json'), ('auxiliary', 'auxiliary_units.json')]
             for u in json.loads((output/'label_plan'/file).read_text())]
    anchors = json.loads((output/'label_plan/anchors.json').read_text())
    role = dict(api_key_env=cfg['api_key_env'])
    load_api_credentials(dict(root=str(env_file.resolve().parent), generator=role, judge=role))
    runtime = Path(cfg['runtime_directory']); runtime.mkdir(parents=True, exist_ok=True); (runtime/'receipts').mkdir(exist_ok=True)
    ledger = Path(cfg['budget_ledger'])
    with io.lock(runtime/'collector_lock'), existing.durable.ledger_runtime(), patch.object(existing, 'RUN_ID', RUN_ID), patch.object(existing, 'AUTHORIZATION', cfg['authorization']):
        if (ledger.parent/'HALT.json').exists(): raise existing.SafetyStop('Shared halt remains')
        if cfg['budget_cap_usd'] > cfg['old_budget_cap_usd']:
            amendment = amend_cap(ledger, old_cap=cfg['old_budget_cap_usd'], new_cap=cfg['budget_cap_usd'],
                authorization=cfg['authorization'], amendment_id=cfg['amendment_id'])
            if not (destination/'budget_amendment.json').exists(): io.freeze(destination/'budget_amendment.json', amendment)
        journal = existing.ScopedJournal(ledger, cap=cfg['budget_cap_usd'], run_id=RUN_ID, run_cap=20)
        with journal._db() as db:
            if db.execute("SELECT COUNT(*) FROM jobs WHERE state IN ('sent','unknown','overrun') AND id NOT IN (SELECT job_id FROM v6_run_jobs WHERE run_id=?)", (RUN_ID,)).fetchone()[0]:
                raise existing.SafetyStop('Other run has unresolved accounting')
        caller = existing.Caller(cfg, journal, runtime)
        db = sqlite3.connect(runtime/'responses.sqlite3'); db.execute('PRAGMA synchronous=FULL')
        db.execute('CREATE TABLE IF NOT EXISTS units (key TEXT PRIMARY KEY,result TEXT)'); db.commit()
        results = {k: json.loads(v) for k, v in db.execute('SELECT key,result FROM units')}
        def work(kind, unit):
            single_used = [0]
            def phase(part, name, prior, single=False):
                body = classification_payload(part, cfg, prior) if kind == 'features' else labels.auxiliary_payload(part, anchors, cfg, prior)
                attempts = range(2) if not single else range(max(0, 2-single_used[0]))
                for attempt in attempts:
                    if single: single_used[0] += 1
                    receipt = caller.one(part, name, body, attempt)
                    if not receipt: continue
                    if kind == 'features': parsed = old.validate_receipt(part, receipt)
                    else:
                        try: parsed = labels.validate_auxiliary(json.loads(receipt['raw_text']), part, [a['object_id'] for a in anchors])
                        except (ValueError, TypeError, KeyError): parsed = None
                    if parsed is not None: return parsed
                return None
            # Each fallback item owns its own two-call allowance, shared across its phases.
            def bounded(part, name, prior, single=False):
                if single:
                    ident = part['key'].split(':uncertain')[0]
                    single_used[0] = used.get(ident, 0)
                    answer = phase(part, name, prior, single=True); used[ident] = single_used[0]
                    return answer
                return phase(part, name, prior)
            used = {}
            return resolve_unit(kind, unit, bounded)
        problem = None
        try:
            print(json.dumps(export(results, units, journal)), flush=True)
            pending = iter((k, u) for k, u in units if u['key'] not in results)
            with ThreadPoolExecutor(max_workers=cfg['workers']) as pool:
                active = {}
                while True:
                    while len(active) < cfg['workers'] and not caller.stop.is_set():
                        item = next(pending, None)
                        if item is None: break
                        kind, unit = item; active[pool.submit(work, kind, unit)] = unit
                    if not active: break
                    ready, _ = wait(active, return_when=FIRST_COMPLETED)
                    for future in ready:
                        unit = active.pop(future)
                        try:
                            result = future.result()
                            with db: db.execute('INSERT INTO units VALUES (?,?)', (unit['key'], canonical(result)))
                            results[unit['key']] = result
                        except BaseException as error: caller.stop.set(); problem = problem or error
                    if len(results) % 8 == 0: print(json.dumps(export(results, units, journal)), flush=True)
            status = export(results, units, journal)
            if problem: raise problem
            return status
        finally:
            try: export(results, units, journal)
            finally: db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['prepare', 'preflight', 'run', 'status'], default='prepare')
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--env-file', type=Path, default=Path('/Users/mg9965/Desktop/abstract-task-feature-space/.env'))
    args = parser.parse_args()
    if args.stage == 'status': print((study.locations()[0]/'collection/status.json').read_text()); return
    if args.stage == 'preflight': print(json.dumps(preflight())); return
    cfg = prepare()
    if args.stage == 'run':
        if not args.live: parser.error('--live required')
        print(json.dumps(collect(cfg, args.env_file)), flush=True)
    else: print(json.dumps(dict(run_cap_usd=20, no_paid_calls=True)))


if __name__ == '__main__': main()
