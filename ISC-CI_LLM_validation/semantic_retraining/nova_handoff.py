"""Offline recovery of completed classification; never dispatches API calls."""
import json
from pathlib import Path
import sqlite3

from . import nova_matched as study
from .nova_training import require_labels


def readiness_status(record):
    result = dict(record)
    if not result.get('classification_complete'):
        result['label_handoff_ready'] = False
        return result
    try:
        require_labels()
        result.update(label_handoff_ready=True, labels_pending=0)
    except ValueError as error:
        result.update(label_handoff_ready=False, label_handoff_error=str(error))
    return result


def finalize():
    from .nova_setup import validate_preflight, engineering_sources
    output, report = study.locations(); study.prepare()
    validate_preflight(output/'gates/preflight.json', engineering_sources())
    labels = require_labels()
    destination = report/'classification_handoff_recovery_v2'
    if study.followup.complete(destination): return json.loads((destination/'status.json').read_text())
    cfgpath = output/'classification/config.json'; cfg = json.loads(cfgpath.read_text())
    # Read existing records only: no journal constructor, reservation or transport.
    with sqlite3.connect('file:'+cfg['budget_ledger']+'?mode=ro', uri=True) as db:
        rows = db.execute('SELECT j.state,COUNT(*),SUM(COALESCE(j.cost,j.bound)) FROM jobs j '
            'JOIN v6_run_jobs r ON r.job_id=j.id WHERE r.run_id=? GROUP BY j.state', (cfg['protocol'],)).fetchall()
    runtime = Path(cfg['runtime_directory'])
    with sqlite3.connect('file:'+str(runtime/'responses.sqlite3')+'?mode=ro', uri=True) as db:
        results = {key: json.loads(value) for key, value in db.execute('SELECT key,result FROM units')}
    units = json.loads((output/'classification/units.json').read_text())
    if set(results) != {u['key'] for u in units} or any(r['status'] != 'complete' for r in results.values()):
        raise ValueError('Incomplete saved classification batches; offline finalization cannot invent labels')
    if any(state != 'complete' for state, _, _ in rows):
        raise ValueError('Unresolved accounting; preserve reservations before finalizing')
    accounted = sum(amount for _, _, amount in rows)/10**12
    if accounted > cfg['run_cap_usd']: raise ValueError('Scoped authorized budget exceeded')
    status = dict(complete=True, label_handoff_ready=True,
        batches_completed=len(results), batches_expected=len(units), failed_batches=0,
        features_labeled=len(labels['nova']), expected_features=6993, labels_pending=0,
        uncertain_features=int(labels['nova'].uncertain.sum()),
        out_of_inventory_features=int(labels['nova'].out_of_inventory.sum()),
        per_condition_labels={c: len(f) for c, f in labels.items()},
        budget=dict(run_cap_usd=cfg['run_cap_usd'], accounted_usd=accounted,
            settled_usd=accounted, reserved_usd=0, states={s: n for s, n, _ in rows}),
        recovery='Read historical index header as feature_id in memory only; strict matrix-ID coverage checks preserved',
        all_label_files_and_matrices_unchanged=True, no_new_api_calls=True, no_training=True,
        supersedes_stale_status=str(output/'classification/status.json'))
    paths = [Path(__file__), study.ROOT/'semantic_retraining/nova_training.py',
        cfgpath, output/'labels/final/manifest.json', output/'labels/final/nova.csv',
        output/'labels/nova_reuse_audit.csv', output/'classification/units.json']
    paths += list((output/'labels').glob('*.csv'))+list((output/'stage1_matrices').glob('*.csv'))
    original = json.loads((output/'classification/sources.json').read_text())
    study.previous.verify(original)
    study.previous.io.freeze(destination/'status.json', status)
    (destination/'RESULTS.md').write_text('# NOVA Classification Handoff Recovery\n\n'
        'All844 batches completed and6993 final NOVA labels were already saved. The collector stopped '
        'during its downstream readiness check because historical V5/V6 label files used the CSV header '
        '`index` instead of `feature_id`. The loader now accepts that known header only for those sources, '
        'and still requires unique feature IDs exactly matching the associated matrix and integer task IDs0..32. '
        'The original label CSVs, feature matrices, classifications and uncertainty flags remain unchanged. '
        'No paid calls were retried and no models were trained.\n\n'+json.dumps(status, indent=2)+'\n\n'
        'This new recovery status supersedes the stale840/844 collection-status snapshot; that original '
        'snapshot and failure log remain preserved. Uncertain assignments are not human-verified ground truth.\n')
    study.followup.save_manifest(destination, paths)
    study.previous.verify(original)
    return status
