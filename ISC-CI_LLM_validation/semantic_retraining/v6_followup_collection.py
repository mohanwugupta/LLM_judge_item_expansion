"""Separately authorized $10 feature-first pilot using the existing live ledger."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import v6_followup as study
import v6_completion_collection as existing
from v6_completion_feasibility import validate_response, payload
from leuven_expansion.hosted_support.environment import load_api_credentials
from leuven_expansion.hosted_support.io import canonical

RUN_ID = 'v6_feature_first100_20261208_v1'
OUTPUT = study.OUTPUT / 'feature_first_collection'
PLAN = study.REPORT / 'experiment7_plan_only'
AUTHORIZATION = dict(authorized_by='user', date='2026-12-08', run_cap_usd=10,
    record='User: yeah i grant a10 dollar limit; interpreted as new feature-first100 pilot including checks, retries, adjudication and uncertain liabilities. No further production sweep.')


def select_units(units):
    return ([u for u in units if u['check'] != 'main'], [u for u in units if u['check'] == 'main'])


def feature_phase(caller, unit, phase, prior, cfg):
    body = unit['payload']
    if prior is not None:
        user = json.loads(next(message['content'] for message in body['input'] if message['role'] == 'user'))
        previous = [dict(judgments=[dict(id=key, status=prior[key]) for key in unit['object_ids']])]
        body = payload(cfg, 'B', user, unit['object_ids'], body['max_output_tokens'], previous)
    for attempt in range(2):
        receipt = caller.one(unit, phase, body, attempt)
        if receipt and receipt.get('metadata', {}).get('finish_reason') == 'stop':
            try: return validate_response(json.loads(receipt['raw_text']), unit['object_ids'])
            except (ValueError, TypeError, KeyError): pass
    return None


def prepare():
    if not study.complete(PLAN): raise ValueError('Frozen costed pilot plan required')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / 'config.json').exists():
        study.prior.verify(json.loads((OUTPUT / 'sources.json').read_text()))
        cfg = json.loads((OUTPUT / 'config.json').read_text())
        if cfg['authorization'] != AUTHORIZATION or cfg['run_cap_usd'] != 10: raise ValueError('Budget authorization changed')
        return cfg
    expected = json.loads((PLAN / 'budget_forecast.json').read_text())
    if expected['upper_usd'] > 10: raise ValueError('Frozen conservative bound exceeds authorized allowance')
    cfg = json.loads((study.prior.V6 / 'collection_config.json').read_text())
    ledger = (study.prior.PROJECT / cfg['budget_ledger']).resolve()
    before = existing.core.previous.ledger_snapshot(ledger)
    if any(before['states'].get(s, 0) for s in ['sent', 'unknown', 'overrun']) or (ledger.parent / 'HALT.json').exists():
        raise existing.SafetyStop('Unresolved shared accounting; no dispatch')
    if before['remaining_usd'] < expected['upper_usd']:
        raise existing.BudgetStop('Shared remaining balance cannot cover the forecast; no cap silently increased')
    cfg.update(protocol=RUN_ID, authorization=AUTHORIZATION, run_cap_usd=10,
        budget_ledger=str(ledger), budget_cap_usd=before['cap_usd'], max_requests_per_second=8,
        runtime_directory=str(ledger.parent.parent / RUN_ID), max_output_tokens={},
        training_authorized=False, workers=8)
    study.prior.io.freeze(OUTPUT / 'budget_before.json', before)
    study.prior.io.freeze(OUTPUT / 'authorization.json', AUTHORIZATION)
    study.prior.io.freeze(OUTPUT / 'config.json', cfg)
    paths = [Path(__file__), PLAN / 'manifest.json', PLAN / 'requests.json',
        PLAN / 'budget_forecast.json', Path(existing.__file__), study.prior.PROJECT / 'leuven_expansion/hosted_support/journal.py',
        study.prior.PROJECT / 'leuven_expansion/hosted_support/clients.py']
    study.prior.io.freeze(OUTPUT / 'sources.json', {str(p): study.prior.io.sha(p) for p in paths})
    return cfg


def export(units, results, journal):
    rows = []
    for unit in units:
        result = results.get(unit['key'], {})
        for obj in unit['object_ids']:
            rows.append(dict(feature_id=unit['feature_id'], object_id=obj, unit=unit['key'],
                check=unit['check'], primary_status=(result.get('primary') or {}).get(obj, 'missing'),
                final_status=(result.get('final') or {}).get(obj, 'missing'),
                adjudicated=result.get('adjudicated', False), batch_status=result.get('status', 'not_attempted')))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT / 'all_requested_predictions.csv.gz', index=False)
    main = frame[frame.check.eq('main')]
    if len(main) != 35000 or main.duplicated(['feature_id', 'object_id']).any(): raise ValueError('Pilot coverage changed')
    main.to_csv(OUTPUT / 'main_predictions.csv.gz', index=False)
    status = dict(complete=not main.final_status.eq('missing').any(),
        completed_batches=sum(r['status'] in ['complete', 'adjudication_failed'] for r in results.values()),
        expected_batches=len(units), known_associations=int(main.final_status.ne('missing').sum()),
        main_associations=35000, status_counts=main.final_status.value_counts().to_dict(),
        budget=journal.run_report(), matrices_unchanged=True, no_training=True)
    study.prior.io.atomic_json(OUTPUT / 'status.json', status)
    return status


def collect(cfg):
    gate = json.loads((study.OUTPUT / 'preflight.json').read_text())
    if not gate['passed']: raise ValueError('Offline parsing and budget tests required')
    runtime = Path(cfg['runtime_directory']); runtime.mkdir(parents=True, exist_ok=True)
    (runtime / 'receipts').mkdir(exist_ok=True)
    units = json.loads((PLAN / 'requests.json').read_text())
    checks, main = select_units(units)
    with study.prior.io.lock(runtime / 'collector_lock'), existing.durable.ledger_runtime(), \
            patch.object(existing, 'RUN_ID', RUN_ID), patch.object(existing, 'AUTHORIZATION', AUTHORIZATION):
        journal = existing.ScopedJournal(Path(cfg['budget_ledger']), cap=cfg['budget_cap_usd'], run_id=RUN_ID, run_cap=10)
        with journal._db() as db:
            if db.execute("SELECT COUNT(*) FROM jobs WHERE state IN ('sent','unknown','overrun') AND id NOT IN (SELECT job_id FROM v6_run_jobs WHERE run_id=?)", (RUN_ID,)).fetchone()[0]:
                raise existing.SafetyStop('Another run has unresolved accounting')
        caller = existing.Caller(cfg, journal, runtime)
        db = sqlite3.connect(runtime / 'responses.sqlite3')
        db.execute('PRAGMA synchronous=FULL')
        db.execute('CREATE TABLE IF NOT EXISTS units (key TEXT PRIMARY KEY,result TEXT)'); db.commit()
        results = {key: json.loads(value) for key, value in db.execute('SELECT key,result FROM units')}
        def work(unit):
            return existing.resolve_unit(unit, lambda phase, prior: feature_phase(caller, unit, phase, prior, cfg))
        try:
            for label, selected in [('batch_order_checks', checks), ('main', main)]:
                study.prior.io.atomic_json(OUTPUT / 'phase.json', dict(phase=label, complete=False))
                pending = iter(u for u in selected if results.get(u['key'], {}).get('status') not in ['complete', 'adjudication_failed', 'failed'])
                # Bound in-flight requests; never pre-submit the entire paid workload.
                with ThreadPoolExecutor(max_workers=8) as pool:
                    active = {}
                    while True:
                        while len(active) < 8 and not caller.stop.is_set():
                            unit = next(pending, None)
                            if unit is None: break
                            active[pool.submit(work, unit)] = unit
                        if not active: break
                        from concurrent.futures import wait, FIRST_COMPLETED
                        ready, _ = wait(active, return_when=FIRST_COMPLETED)
                        for future in ready:
                            unit = active.pop(future)
                            try:
                                result = future.result(); results[unit['key']] = result
                                with db: db.execute('INSERT OR REPLACE INTO units VALUES (?,?)', (unit['key'], canonical(result)))
                            except BaseException:
                                caller.stop.set()
                                raise
                        if len(results) % 20 == 0: print(json.dumps(export(units, results, journal)), flush=True)
                status = export(units, results, journal)
                if label == 'batch_order_checks':
                    if any(results.get(u['key'], {}).get('final') is None for u in checks):
                        raise existing.SafetyStop('Incomplete order/batch checks; preserve partial results before scaling')
                    # Scientific consistency is reported, never used to silently revise labels or prompts.
                    study.prior.io.freeze(OUTPUT / 'batch_order_gate.json', dict(passed=True,
                        coverage='All prespecified checks returned explicit labels for every requested ID',
                        consistency='Reported separately; no posthoc threshold tuning or pooling of omitted objects'))
            return status
        finally:
            export(units, results, journal); db.close()


def summarize():
    directory = study.REPORT / 'experiment7_collected'
    if study.complete(directory): return
    path = OUTPUT / 'main_predictions.csv.gz'
    main = pd.read_csv(path)
    regions = pd.read_csv(PLAN / 'sampled_association_regions.csv.gz')
    frame = main.merge(regions, on=['feature_id', 'object_id'], validate='one_to_one')
    frame['weight'] = 1 / frame.inclusion_probability
    frame['positive'] = frame.final_status.eq('positive')
    frame['known'] = frame.final_status.isin(['positive', 'negative'])
    matrices, objects, _, _ = study.inputs()
    categories = dict(zip(objects.object_id, objects.category))
    base = matrices['v5_nli']
    source_categories = {f: set(objects.loc[base[f].to_numpy(bool), 'category']) for f in frame.feature_id.unique()}
    frame['same_source_category'] = [categories[o] in source_categories[f] for o, f in zip(frame.object_id, frame.feature_id)]
    frame.to_csv(directory / 'all_region_predictions.csv.gz', index=False)
    rows = []
    for (region, same), group in frame.groupby(['region', 'same_source_category']):
        known = group[group.known]
        rows.append(dict(region=region, same_source_category=same, cells=len(group), explicit_binary=len(known),
            positives=int(group.positive.sum()), uncertain=int(group.final_status.eq('uncertain').sum()),
            missing=int(group.final_status.eq('missing').sum()),
            weighted_positive_total=float((group.weight*group.positive).sum()),
            weighted_binary_yield=float((known.weight*known.positive).sum()/known.weight.sum()) if len(known) else np.nan))
    pd.DataFrame(rows).to_csv(directory / 'positive_yield_by_region.csv', index=False)
    retained = []
    for k in ['k10', 'k20']:
        numerator = (frame.weight*frame.positive*(frame.source_positive | frame[k])).sum()
        denominator = (frame.weight*frame.positive).sum()
        retained.append(dict(neighborhood=k, weighted_feature_first_positive_recall=float(numerator/denominator) if denominator else np.nan,
            denominator_excludes_uncertain_and_missing=True, source_assignments_included=True))
    pd.DataFrame(retained).to_csv(directory / 'proxy_relative_recall.csv', index=False)
    # Feature-cluster bootstrap within sampling strata preserves all350 cells for each sampled feature.
    rng = np.random.default_rng(study.SEED); draws = []
    for _ in range(2000):
        parts = []
        for _, group in frame.groupby('stratum'):
            features = group.feature_id.unique()
            sampled = rng.choice(features, len(features), replace=True)
            parts.extend(group[group.feature_id.eq(f)] for f in sampled)
        draw = pd.concat(parts, ignore_index=True)
        denominator = (draw.weight*draw.positive).sum()
        draws.append({k: float((draw.weight*draw.positive*(draw.source_positive | draw[k])).sum()/denominator) if denominator else np.nan for k in ['k10', 'k20']})
    intervals = []
    for k in ['k10', 'k20']:
        values = np.array([r[k] for r in draws]); values = values[np.isfinite(values)]
        intervals.append(dict(neighborhood=k, ci_low=float(np.quantile(values, .025)), ci_high=float(np.quantile(values, .975)),
            method='Within-stratum sampled-feature cluster bootstrap, survey weights fixed; single-feature strata have no within-stratum variance estimate'))
    pd.DataFrame(intervals).to_csv(directory / 'proxy_recall_intervals.csv', index=False)
    all_rows = pd.read_csv(OUTPUT / 'all_requested_predictions.csv.gz')
    checks = all_rows[all_rows.check.ne('main')].merge(main[['feature_id', 'object_id', 'final_status']],
        on=['feature_id', 'object_id'], suffixes=('', '_main'), validate='many_to_one')
    checks['exact_agreement'] = checks.final_status.eq(checks.final_status_main)
    checks.to_csv(directory / 'batch_order_consistency.csv.gz', index=False)
    checks.groupby('check').exact_agreement.agg(['mean', 'count']).to_csv(directory / 'batch_order_summary.csv')
    prior_cells = pd.read_csv(study.prior.V6 / 'item_predictions.csv.gz')[['feature_id', 'object_id', 'final_status']]
    overlap = main.merge(prior_cells, on=['feature_id', 'object_id'], suffixes=('_feature_first', '_object_first'), validate='one_to_one')
    overlap.to_csv(directory / 'k10_prompt_direction_overlap.csv.gz', index=False)
    status = json.loads((OUTPUT / 'status.json').read_text())
    study.prior.io.freeze(directory / 'accounting.json', status['budget'])
    (directory / 'RESULTS.md').write_text('# Feature-first100 pilot\n\n' + json.dumps(status, indent=2) + '\n\n' +
        pd.DataFrame(rows).to_markdown(index=False) + '\n\n' + pd.DataFrame(retained).to_markdown(index=False) + '\n\n'
        'These are feature-first proxy judgments, not independent human ground truth. Uncertain/missing cells are explicit, not negatives. '
        'K10/K20 recall is relative to this frozen stratified feature sample and prompting protocol. '
        'No original semantic matrix changed or cognitive models retrained from these labels. '
        'Batch/order agreement, prompt-direction overlap, weighted region yields and feature-cluster intervals are separate outputs. '
        'No further collection authorized by unused balance.\n')
    study.save_manifest(directory, [path, OUTPUT / 'all_requested_predictions.csv.gz', PLAN / 'manifest.json', Path(__file__)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--background', action='store_true'); parser.add_argument('--live', action='store_true')
    parser.add_argument('--stage', choices=['prepare', 'run', 'summary'], default='run')
    parser.add_argument('--env-file', type=Path, default=Path('/Users/mg9965/Desktop/abstract-task-feature-space/.env'))
    args = parser.parse_args()
    cfg = prepare()
    if args.stage == 'prepare': print(json.dumps(dict(run_cap_usd=10, forecast=json.loads((PLAN/'budget_forecast.json').read_text())['upper_usd']))); return
    if args.stage == 'summary': summarize(); return
    if not args.live: parser.error('--live required for authorized paid pilot')
    if args.background:
        launch = OUTPUT / 'launch.json'
        if launch.exists():
            try: os.kill(json.loads(launch.read_text())['pid'], 0)
            except ProcessLookupError: pass
            else: raise ValueError('Collector already active')
        cmd = [sys.executable, '-m', __spec__.name, '--live', '--env-file', str(args.env_file)]
        env = dict(os.environ, PYTHONPATH=str(study.ROOT)+os.pathsep+str(study.prior.PROJECT), PYTHONUNBUFFERED='1',
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        with (OUTPUT / 'run.log').open('ab', buffering=0) as handle:
            child = subprocess.Popen(cmd, cwd=study.prior.PROJECT, env=env, stdin=subprocess.DEVNULL,
                stdout=handle, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        study.prior.io.atomic_json(launch, dict(pid=child.pid, started=time.time(), run_cap_usd=10))
        time.sleep(2)
        if child.poll() is not None: raise RuntimeError('Collector exited; inspect run.log')
        print(json.dumps(dict(pid=child.pid, run_cap_usd=10))); return
    role = dict(api_key_env=cfg['api_key_env'])
    load_api_credentials(dict(root=str(args.env_file.resolve().parent), generator=role, judge=role))
    status = collect(cfg)
    if status['complete']: summarize()


if __name__ == '__main__':
    main()
