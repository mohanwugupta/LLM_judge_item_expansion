"""Budgeted source-only V4 judging of full Luna V3.1 A/B/C inventories.

No cross-product completion, feature subsampling, new labels or model training.
Existing first-pass/adjudication code supplies every scientific judgment.
"""
import argparse
from copy import deepcopy
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd

from . import luna_collection as hosted
from . import luna_automated as auto
from . import stage1_collection as task
from . import luna_sqlite_runtime as durable
from .feature_judge import judge_pair
from .feature_adjudicate import resolve_first_pass
from .feature_prompts import load_prompts_by_version
from .feature_schema import load_json_schema
from .hosted_support.journal import amend_cap, SCALE

ROOT=task.ROOT
SOURCE=ROOT/'artifacts/isc_stage1_luna_automated_20261123_v2'
PREVIOUS_OUTPUT=ROOT/'artifacts/luna_v4_source_only_v3_1_ABC_20261202_v1'
DEFAULT_OUTPUT=ROOT/'artifacts/luna_v4_source_only_v3_1_ABC_20261202_v2'
CONDITIONS=('A','B','C')


class SafetyStop(BaseException):
    """Never let generic parse-retry handlers swallow a paid-dispatch halt."""


def source_units(matrices, objects, labels):
    ids=[o['object_id'] for o in objects]
    by_id={o['object_id']:o for o in objects}
    inventory=sorted(set().union(*(set(x.columns) for x in matrices.values())))
    numeric={f:i for i,f in enumerate(inventory)}
    memberships={}
    for condition,matrix in matrices.items():
        if list(matrix.index)!=ids or not matrix.columns.is_unique or not np.isin(matrix.values,[0,1]).all():
            raise ValueError('Source object order, IDs or binary memberships invalid')
        a,b=np.nonzero(matrix.values)
        for i,j in zip(a,b):
            memberships.setdefault((ids[i],matrix.columns[j]),[]).append(condition)
    result=[]
    for (oid,fid),conditions in sorted(memberships.items()):
        obj=by_id[oid]
        text=labels.loc[fid,'description']
        if not isinstance(text,str) or not text.strip():
            raise ValueError('Missing canonical feature description')
        result.append(dict(key=f'{oid}:{fid}',object_id=oid,candidate_id=fid,
            feature_id=numeric[fid],feature_text=text,conditions=sorted(conditions),
            word_normalized=task.normalize_word(obj['generation_target']),
            original_name=obj['original_name']))
    return result


def validate_complete(expected, results):
    if set(expected)!=set(results):
        raise ValueError('Missing/extra source cells; no complete matrix export authorized')
    for key,result in results.items():
        value=result['resolution'].get('final_feature_value')
        if type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=4:
            raise ValueError('Failed cell is not a negative: '+key)


def budget_snapshot(ledger):
    if not ledger.is_file():raise ValueError('Existing shared ledger missing; never create a replacement')
    with sqlite3.connect(f'file:{ledger.resolve()}?mode=ro',uri=True) as db:
        cap=int(db.execute("SELECT value FROM metadata WHERE key='cap'").fetchone()[0])
        n,cost,held=db.execute('SELECT COUNT(*),COALESCE(SUM(cost),0),COALESCE(SUM(CASE WHEN cost IS NULL THEN bound ELSE 0 END),0) FROM jobs').fetchone()
        states=dict(db.execute('SELECT state,COUNT(*) FROM jobs GROUP BY state'))
    return dict(cap=cap/SCALE,settled=cost/SCALE,reserved=held/SCALE,
                accounted_units=cost+held,n_jobs=n,states=states,remaining=(cap-cost-held)/SCALE)


def prepare(output):
    output=Path(output)
    config_path=output/'collection_config.json'
    if config_path.exists():
        verify_inputs(output)
        return json.loads(config_path.read_text())
    cfg=deepcopy(auto.config())
    ledger=ROOT/cfg['budget_ledger']
    before=budget_snapshot(ledger)
    # The extra allowance includes uncertain charges arising in this run.
    total=float(Decimal(before['accounted_units'])/SCALE+Decimal('60'))
    original_before=None
    if (PREVIOUS_OUTPUT/'collection_config.json').exists():
        predecessor=json.loads((PREVIOUS_OUTPUT/'collection_config.json').read_text())
        original_before=json.loads((PREVIOUS_OUTPUT/'budget_before.json').read_text())
        total=predecessor['budget_cap_usd']
    cfg.update(protocol='luna-source-only-v4-v3_1-ABC-2',budget_cap_usd=total,
        output_directory=str(output),max_requests_per_second=16,workers=16,
        authorization=dict(authorized_by='user',date='2026-12-02',
            record='User: all three A/B/C; $60 additional for this run',
            additional_run_cap_usd=60,total_usd=total,
            prior_accounted_usd=before['accounted_units']/SCALE),
        amendment_id='20261202_user_additional60_v31_ABC',
        conditions=list(CONDITIONS),source_only=True,training_authorized=False)
    if original_before is not None:
        cfg['authorization']=predecessor['authorization']
    matrices={c:pd.read_csv(SOURCE/f'finalized/generate/v3_1_{c}_source_only.csv',index_col='object_id') for c in CONDITIONS}
    objects=json.loads((SOURCE/'resolved_objects.json').read_text())
    assert [o['object_id'] for o in objects]==[o['object_id'] for o in auto.canonical_objects()]
    labels=pd.read_csv(SOURCE/'finalized/classify/task_labels.csv').set_index('feature_id')
    units=source_units(matrices,objects,labels)
    inputs=[SOURCE/'resolved_objects.json',SOURCE/'finalized/classify/task_labels.csv',
            SOURCE/'semantic_matrices_manifest.json',Path(__file__),
            ROOT/'leuven_expansion/feature_judge.py',ROOT/'leuven_expansion/feature_adjudicate.py',
            ROOT/'leuven_expansion/feature_schema.py',ROOT/'leuven_expansion/feature_prompts.py',
            ROOT/'leuven_expansion/schemas/atomic_feature_judgment_schema_v1.json',
            ROOT/'artifacts/v4/judgments/judgment_threshold.json']
    inputs += list((ROOT/'leuven_expansion/prompts').glob('*v2_production.txt'))
    handoff=json.loads((SOURCE/'semantic_matrices_manifest.json').read_text())
    for c in CONDITIONS:
        path=SOURCE/f'finalized/generate/v3_1_{c}_source_only.csv'
        if task.sha(path)!=handoff['files'][str(path.relative_to(SOURCE))]:
            raise ValueError('Generation matrix differs from finalized handoff')
        inputs.append(path)
    output.mkdir(parents=True,exist_ok=True)
    task.freeze(config_path,cfg)
    task.freeze(output/'budget_before.json',original_before or before)
    task.freeze(output/'budget_at_version_start.json',before)
    task.freeze(output/'source_hashes.json',{str(p.relative_to(ROOT)):task.sha(p) for p in inputs})
    task.freeze(output/'units.json',units)
    task.freeze(output/'protocol.json',dict(
        generation_conditions=list(CONDITIONS),objects=350,feature_subsampling=False,
        source_pairs_per_condition={c:int(matrices[c].values.sum()) for c in CONDITIONS},
        features_per_condition={c:len(matrices[c].columns) for c in CONDITIONS},
        unique_source_pairs=len(units),first_pass_calls=3*len(units),
        cross_condition_reuse='Exact same object/candidate/protocol panel shared; membership retained',
        judge_prompts='Unchanged V2 A/B/C; same Luna model, provider-default sampling and low reasoning',
        adjudication='Unchanged resolve_first_pass with three adjudicators when triggered',
        object_identity='Same generation_target as original source generation; original IDs/names preserved',
        ungenerated_cells='UNJUDGED; never claimed verified negative',
        final_exports='Full ordinal values and locked >0 / previously calibrated >=1 source-pruned matrices',
        previous_calibration_not_refit=True,human_behavior_not_used=True,training_authorized=False,
        response_identity='Exact target_word and feature_id singleton enums; no score changes or aliases accepted',
        predecessor=str(PREVIOUS_OUTPUT),budget_allowance_not_reset=True,
        provisional_assignments='Retain needs_human_audit flag without requiring human review'))
    return cfg


def verify_inputs(output):
    for name,expected in json.loads((Path(output)/'source_hashes.json').read_text()).items():
        if task.sha(ROOT/name)!=expected:raise ValueError('Frozen source changed: '+name)


def runtime_directory(cfg):
    ledger=(ROOT/cfg['budget_ledger']).resolve()
    return ledger.parent.parent/(Path(cfg['output_directory']).name+'_runtime')


def preflight(output):
    output=Path(output);cfg=prepare(output);verify_inputs(output)
    budget=budget_snapshot(ROOT/cfg['budget_ledger'])
    units=json.loads((output/'units.json').read_text())
    cells=len(units)
    def cost(i,o):return (i*cfg['prices']['accounted_input_upper_rate_per_million']+o*cfg['prices']['output_per_million'])/1e6
    forecast=dict(
        planning_first_pass_range=[cells*3*cost(500,100),cells*3*cost(1000,300)],
        planning_20percent_adjudication_and_2percent_retry=cells*3*cost(800,200)*1.2*1.02,
        worst_case_all_cells_adjudicated_and_all_first_pass_retried=cells*9*cost(16000,700),
        assumptions='Planning tokens not observed usage; no cache discounts; measured smoke supersedes planning')
    smoke=output/'smoke_forecast.json'
    if smoke.exists():forecast['measured_smoke']=json.loads(smoke.read_text())
    blockers=[]
    if (ROOT/cfg['budget_ledger']).resolve().parent.joinpath('HALT.json').exists():blockers.append('Shared accounting safety halt')
    if any(budget['states'].get(s,0) for s in ('sent','unknown','overrun')):blockers.append('Unreconciled dispatch liability')
    gate=output/'offline_tests.json'
    if not gate.exists() or not json.loads(gate.read_text()).get('passed'):blockers.append('Offline tests not passed')
    if cells!=84643 or len({u['object_id'] for u in units})!=350:blockers.append('Unexpected source coverage')
    if smoke.exists() and forecast['measured_smoke']['projected_run_cost']>60:
        blockers.append('Smoke-estimated full run exceeds authorized additional $60; no automatic production launch')
    record=dict(passed=not blockers,blockers=blockers,forecast=forecast,budget=budget,
                configured_project_total_cap=cfg['budget_cap_usd'],additional_run_cap=60,
                unique_source_pairs=cells,paid_calls=0,config_sha256=task.sha(output/'collection_config.json'))
    task.atomic_json(output/'preflight.json',record)
    return record


class SafeClient:
    def __init__(self,client,unit):self.client,self.unit=client,unit
    def generate(self,*args,**kwargs):
        schema=load_json_schema()
        schema['properties']['target_word']['enum']=[self.unit['word_normalized']]
        schema['properties']['feature_id']['enum']=[self.unit['feature_id']]
        kwargs['response_format']=dict(type='json_schema',json_schema=dict(
            name='AtomicFeatureJudgment',strict=True,schema=schema))
        try:return self.client.generate(*args,**kwargs)
        except hosted.RunHalted as exc:raise SafetyStop(str(exc)) from exc


def judge_unit(unit,backend,cfg):
    client=SafeClient(backend.scope(unit['key'],role='judgment'),unit)
    kwargs=dict(job_id=cfg['protocol'],word_normalized=unit['word_normalized'],
        feature_id=unit['feature_id'],feature_text=unit['feature_text'],
        prompts=load_prompts_by_version('v2'),client=client,model=cfg['model_id'],
        temperature=0,max_tokens=700)
    votes=judge_pair(word_original=unit['original_name'],**kwargs)
    if any(v['parse_error'] for v in votes):raise ValueError('Invalid first pass; retained paid receipts, no guessed score')
    resolution,adjudicators=resolve_first_pass(votes=votes,**kwargs)
    if any(v['parse_error'] for v in adjudicators):raise ValueError('Invalid adjudication; retained paid receipts')
    result=dict(resolution=resolution,first_pass=votes,adjudicators=adjudicators)
    validate_complete([unit['key']],{unit['key']:result})
    return result


def smoke_units(units):
    chosen=[]
    # Stratify by source condition; deterministic hash ordering avoids hand-picking easy features.
    for condition in CONDITIONS:
        candidates=sorted((u for u in units if condition in u['conditions']),
                          key=lambda u:hashlib.sha256(('smoke:'+u['key']).encode()).hexdigest())
        chosen.extend(candidates[:8])
    return list({u['key']:u for u in chosen}.values())


def collect(output,stage,workers):
    output=Path(output);cfg=json.loads((output/'collection_config.json').read_text())
    gate=preflight(output)
    if not gate['passed']:raise ValueError('Preflight failed; no paid requests')
    if budget_snapshot(ROOT/cfg['budget_ledger'])['cap']!=cfg['budget_cap_usd']:
        raise ValueError('Budget amendment not applied; no paid requests')
    units=json.loads((output/'units.json').read_text())
    if stage=='smoke':units=smoke_units(units)
    elif not (output/'smoke_forecast.json').exists():raise ValueError('Measured smoke forecast required before production')
    runtime=runtime_directory(cfg)
    runtime.mkdir(parents=True,exist_ok=True)
    # PaidBackend scopes receipts to output.name. Smoke and production use the same
    # scope so validated smoke calls are replayed, never charged twice.
    with durable.ledger_runtime():
        backend=hosted.PaidBackend(runtime,(ROOT/cfg['budget_ledger']).resolve(),cfg)
        if backend.halted.is_set():raise ValueError('Shared budget safety halt remains')
        with task.lock(runtime/'collector_lock'):
            try:
                status=task.run_units(runtime/stage,stage,
                    dict(config=cfg,inputs=json.loads((output/'source_hashes.json').read_text())),
                    units,lambda unit:judge_unit(unit,backend,cfg),workers=workers)
            finally:
                task.atomic_json(output/'budget_report.json',backend.journal.report())
    task.atomic_json(output/(stage+'_status.json'),status)
    if stage=='smoke':
        with sqlite3.connect(runtime/'smoke/responses.sqlite3') as db:
            results=[json.loads(r[0]) for r in db.execute("SELECT result FROM units WHERE status='done'")]
        if not status['complete']:raise ValueError('Smoke incomplete; production not authorized by this gate')
        prefix=cfg['protocol']+':'+runtime.name
        costs=[];input_tokens=[];output_tokens=[]
        with sqlite3.connect(f"file:{(ROOT/cfg['budget_ledger']).resolve()}?mode=ro",uri=True) as db:
            for request,cost,response in db.execute('SELECT request,cost,response FROM jobs WHERE cost IS NOT NULL AND request LIKE ?',('%'+prefix+'%',)):
                receipt=json.loads(response)
                costs.append(cost/SCALE)
                input_tokens.append(receipt['metadata']['input_tokens'])
                output_tokens.append(receipt['metadata']['output_tokens'])
        total=len(json.loads((output/'units.json').read_text()))
        forecast=dict(smoke_cells=len(results),paid_calls=len(costs),observed_cost=sum(costs),
            mean_input_tokens=float(np.mean(input_tokens)),mean_output_tokens=float(np.mean(output_tokens)),
            adjudication_fraction=float(np.mean([r['resolution']['adjudicated'] for r in results])),
            projected_run_cost=total*sum(costs)/len(results),
            caveat='Tiny stratified smoke extrapolation, not a completion or worst-case guarantee')
        task.atomic_json(output/'smoke_forecast.json',forecast)
    return status


def finalize(output):
    output=Path(output);cfg=json.loads((output/'collection_config.json').read_text());verify_inputs(output)
    units=json.loads((output/'units.json').read_text())
    path=runtime_directory(cfg)/'run/responses.sqlite3'
    with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
        results={key:json.loads(result) for key,result in db.execute("SELECT key,result FROM units WHERE status='done'")}
    validate_complete([u['key'] for u in units],results)
    rows=[]
    for unit in units:
        r=results[unit['key']]['resolution']
        rows.append(dict(**unit,**r,source_judged=True))
    destination=output/'finalized';destination.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(destination/'source_resolutions.csv',index=False)
    quality={}
    from calibrate_v4_judgments import apply_threshold
    selected_rule=json.loads((ROOT/'artifacts/v4/judgments/judgment_threshold.json').read_text())['selected_rule']
    for condition in CONDITIONS:
        original=pd.read_csv(SOURCE/f'finalized/generate/v3_1_{condition}_source_only.csv',index_col='object_id')
        ordinal=pd.DataFrame(np.nan,index=original.index,columns=original.columns)
        judged=original.copy().astype(np.int8)
        locked=original.copy().astype(np.int8)
        for unit in units:
            if condition in unit['conditions']:
                score=results[unit['key']]['resolution']['final_feature_value']
                ordinal.loc[unit['object_id'],unit['candidate_id']]=score
                locked.loc[unit['object_id'],unit['candidate_id']]=int(score>0)
                judged.loc[unit['object_id'],unit['candidate_id']]=int(apply_threshold(np.array([score]),selected_rule)[0])
        ordinal.to_csv(destination/f'v4_source_v3_1_{condition}_ordinal.csv')
        locked.to_csv(destination/f'v4_source_v3_1_{condition}_locked.csv')
        judged.to_csv(destination/f'v4_source_v3_1_{condition}_calibrated.csv')
        quality[condition]=dict(features=original.shape[1],source_cells=int(original.values.sum()),
            retained_locked=int(locked.values.sum()),retained_calibrated=int(judged.values.sum()),
            empty_calibrated_objects=int(judged.sum(axis=1).eq(0).sum()))
    task.atomic_json(destination/'manifest.json',dict(complete=True,quality=quality,
        needs_human_audit_count=sum(bool(r['resolution'].get('needs_human_audit')) for r in results.values()),
        ungenerated_cells='NaN in ordinal; implicit source-membership zeros in binary are NOT verified negatives',
        task_labels='Existing automated task labels unchanged; not human validated',
        thresholds=dict(locked='>0',calibrated='>=1; original frozen rule, not refit'),
        training_authorized=False,source_hashes=json.loads((output/'source_hashes.json').read_text()),
        files={p.name:task.sha(p) for p in destination.iterdir() if p.is_file() and p.name!='manifest.json'}))
    return quality


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['prepare','preflight','amend-budget','smoke','run','finalize'],required=True)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--live',action='store_true')
    parser.add_argument('--env-file',type=Path)
    args=parser.parse_args()
    if not 1<=args.workers<=32:parser.error('workers must be in [1,32]')
    try:
        if args.stage=='prepare':result=prepare(args.output)
        elif args.stage=='preflight':result=preflight(args.output)
        elif args.stage=='amend-budget':
            cfg=json.loads((args.output/'collection_config.json').read_text())
            before=json.loads((args.output/'budget_before.json').read_text())
            result=amend_cap((ROOT/cfg['budget_ledger']).resolve(),old_cap=before['cap'],
                new_cap=cfg['budget_cap_usd'],authorization=cfg['authorization'],amendment_id=cfg['amendment_id'])
            task.freeze(args.output/'budget_amendment.json',result)
        elif args.stage=='finalize':result=finalize(args.output)
        else:
            if not args.live:raise ValueError('Explicit --live required for paid requests')
            hosted.load_credentials(args.env_file)
            result=collect(args.output,args.stage,args.workers)
            if args.stage=='run' and result['complete']:finalize(args.output)
        print(json.dumps(result,indent=2),flush=True)
    except (Exception,SafetyStop) as exc:
        print(json.dumps(dict(error=f'{type(exc).__name__}: {exc}',paid_collection_not_automatically_restarted=True)),flush=True)
        raise SystemExit(1)


if __name__=='__main__':main()
