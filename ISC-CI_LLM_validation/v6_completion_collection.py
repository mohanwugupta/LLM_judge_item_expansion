#!/usr/bin/env python3
"""Budgeted, resumable V6 K10 completion; existing provider and ledger infrastructure."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from decimal import Decimal
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error

import numpy as np
import pandas as pd

import v6_completion_feasibility as core
from leuven_expansion import stage1_collection as io
from leuven_expansion import luna_sqlite_runtime as durable
from leuven_expansion.hosted_support.clients import HostedClient, parse_api_response
from leuven_expansion.hosted_support.environment import load_api_credentials
from leuven_expansion.hosted_support.journal import Journal, SCALE, units, amend_cap
from leuven_expansion.hosted_support.io import canonical

OUTPUT = core.ROOT/'artifacts/semantic_retraining_v6_k10_collection_20261208_v2'
RUN_ID = 'v6_nli_k10_20261208_v2'
AUTHORIZATION = dict(authorized_by='user',date='2026-12-08',run_cap_usd=15,
    record='User authorized full K10 with one initial judge, increased the total new-run cap from10 to15 dollars. Includes smoke, adjudication, retries and uncertain charges. No training.')


class BudgetStop(BaseException):
    """Admission stopped before dispatch; not a retryable parse error."""


class SafetyStop(BaseException):
    """Unknown identity/accounting/infrastructure requires a safe stop."""


class ScopedJournal(Journal):
    def __init__(self,path,*,cap,run_id,run_cap):
        super().__init__(path,cap=cap)
        self.run_id,self.run_cap=run_id,units(run_cap)
        with self._db() as db:
            db.execute('CREATE TABLE IF NOT EXISTS v6_run_limits (id TEXT PRIMARY KEY,cap INTEGER)')
            db.execute('CREATE TABLE IF NOT EXISTS v6_run_jobs (job_id TEXT PRIMARY KEY,run_id TEXT)')
            db.execute('CREATE INDEX IF NOT EXISTS v6_run_jobs_scope ON v6_run_jobs(run_id)')
            db.execute('CREATE INDEX IF NOT EXISTS v6_jobs_accounting ON jobs(cost,bound)')
            db.execute('CREATE TABLE IF NOT EXISTS v6_network_quarantines (job_id TEXT PRIMARY KEY,record TEXT)')
            old=db.execute('SELECT cap FROM v6_run_limits WHERE id=?',(run_id,)).fetchone()
            if old and old[0]!=self.run_cap:raise ValueError('Run cap changed without new authorization')
            db.execute('INSERT OR IGNORE INTO v6_run_limits VALUES (?,?)',(run_id,self.run_cap))

    def reserve(self,job_id,bound,request):
        amount=units(bound);body=canonical(request)
        with self._db() as db:
            db.execute('BEGIN EXCLUSIVE')
            old=db.execute('SELECT request,bound FROM jobs WHERE id=?',(job_id,)).fetchone()
            if old:
                owner=db.execute('SELECT run_id FROM v6_run_jobs WHERE job_id=?',(job_id,)).fetchone()
                if old!=(body,amount) or owner!=(self.run_id,):raise ValueError('Request identity or scope changed')
                return
            total=db.execute('SELECT COALESCE(SUM(COALESCE(cost,bound)),0) FROM jobs').fetchone()[0]
            scoped=db.execute('SELECT COALESCE(SUM(COALESCE(j.cost,j.bound)),0) FROM jobs j JOIN v6_run_jobs r ON r.job_id=j.id WHERE r.run_id=?',(self.run_id,)).fetchone()[0]
            cap=int(db.execute("SELECT value FROM metadata WHERE key='cap'").fetchone()[0])
            if amount<=0 or total+amount>cap or scoped+amount>self.run_cap:raise BudgetStop('Run or shared cap cannot reserve another request')
            db.execute('INSERT INTO jobs VALUES (?,?,NULL,?,?,NULL)',(job_id,amount,'reserved',body))
            db.execute('INSERT INTO v6_run_jobs VALUES (?,?)',(job_id,self.run_id))

    def run_report(self):
        with self._db() as db:
            rows=db.execute('SELECT j.bound,j.cost,j.state FROM jobs j JOIN v6_run_jobs r ON r.job_id=j.id WHERE r.run_id=?',(self.run_id,)).fetchall()
        settled=sum(r[1] or 0 for r in rows);reserved=sum(r[0] for r in rows if r[1] is None)
        return dict(run_cap_usd=self.run_cap/SCALE,settled_usd=settled/SCALE,reserved_usd=reserved/SCALE,
            accounted_usd=(settled+reserved)/SCALE,remaining_usd=(self.run_cap-settled-reserved)/SCALE,
            requests=len(rows),states={s:sum(r[2]==s for r in rows) for s in sorted({r[2] for r in rows})})

    def abandon_network(self,job_id,*,attempt):
        if attempt not in [0,1]:raise ValueError('At most one replacement; never a third attempt')
        with self._db() as db:
            db.execute('BEGIN EXCLUSIVE')
            row=db.execute('SELECT j.bound,j.cost,j.state,j.request FROM jobs j JOIN v6_run_jobs r ON r.job_id=j.id WHERE r.run_id=? AND j.id=?',(self.run_id,job_id)).fetchone()
            if not row or row[1] is not None or row[2] not in ['sent','unknown','abandoned_reserved'] or json.loads(row[3]).get('attempt')!=attempt:
                raise ValueError('Only this run\'s uncertain network liability qualifies')
            record=dict(job_id=job_id,attempt=attempt,original_charge_unknown=True,full_reservation_retained=row[0],
                replacement_remaining=attempt==0,authorization=AUTHORIZATION)
            db.execute("UPDATE jobs SET state='abandoned_reserved' WHERE id=?",(job_id,))
            old=db.execute('SELECT record FROM v6_network_quarantines WHERE job_id=?',(job_id,)).fetchone()
            if old and old[0]!=canonical(record):raise ValueError('Recovery authorization changed')
            db.execute('INSERT OR IGNORE INTO v6_network_quarantines VALUES (?,?)',(job_id,canonical(record)))


def plan_units(candidates,batch,seed):
    rng=np.random.default_rng(seed);objects=rng.permutation(len(candidates));parts=[]
    for i in objects:
        features=np.flatnonzero(candidates[i])
        parts.append([dict(key=f'ISC{i:04d}:batch{start//batch:04d}',object_index=int(i),
            feature_indices=features[start:start+batch].tolist()) for start in range(0,len(features),batch)])
    # Round-robin prevents a budget-limited prefix covering only the first objects.
    return [p[i] for i in range(max(map(len,parts))) for p in parts if i<len(p)]


def resolve_unit(unit,call):
    primary=call('primary',None)
    if primary is None:return dict(status='failed',primary=None,final=None,adjudicated=False)
    uncertain=any(v=='uncertain' for v in primary.values())
    if not uncertain:return dict(status='complete',primary=primary,final=primary,adjudicated=False)
    try:adjudicated=call('adjudication',primary)
    except BudgetStop:return dict(status='pending_adjudication',primary=primary,final=None,adjudicated=False)
    return dict(status='complete' if adjudicated is not None else 'adjudication_failed',
        primary=primary,final=adjudicated if adjudicated is not None else primary,
        adjudicated=adjudicated is not None)


def freeze_smoke_gate(path,record):
    path=Path(path)
    if path.exists():
        old=json.loads(path.read_text())
        if {k:v for k,v in old.items() if k!='measured_budget'}!={k:v for k,v in record.items() if k!='measured_budget'}:
            raise SafetyStop('Smoke gate scientific settings changed')
        return
    io.freeze(path,record)


def prepare():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if (OUTPUT/'collection_config.json').exists():
        cfg=json.loads((OUTPUT/'collection_config.json').read_text());verify(cfg);return cfg
    feasibility=json.loads(core.CONFIG.read_text());base=core.ROOT/feasibility['output_directory']
    manifest=json.loads((core.ROOT/feasibility['report_directory']/'manifest.json').read_text())
    for path,digest in {**manifest['sources'],**manifest['files']}.items():
        if io.sha(Path(path))!=digest:raise ValueError('Frozen feasibility input changed')
    cfg=json.loads((core.PROJECT/feasibility['cost_source']).read_text())
    ledger=(core.PROJECT/cfg['budget_ledger']).resolve();before=core.previous.ledger_snapshot(ledger)
    if any(before['states'].get(s,0) for s in ['sent','unknown','overrun']) or (ledger.parent/'HALT.json').exists():
        raise SafetyStop('Shared accounting must be reconciled before a new run')
    total=float(Decimal(before['settled_units']+before['reserved_units'])/SCALE+Decimal('15'))
    if total<=before['cap_usd']:total=before['cap_usd']
    cfg.update(protocol=RUN_ID,run_cap_usd=15,budget_cap_usd=total,
        authorization=dict(AUTHORIZATION,total_usd=total,prior_accounted_usd=(before['settled_units']+before['reserved_units'])/SCALE),
        amendment_id='20261208_v6_k10_run15_v2',workers=8,max_requests_per_second=16,training_authorized=False,
        condition='bidirectional_nli',k=10,features_per_request=25,first_pass_judges=1,
        output_directory=str(OUTPUT),runtime_directory=str(ledger.parent.parent/OUTPUT.name),
        max_output_tokens={})
    sources=[Path(__file__),core.CONFIG,Path(core.__file__),base/'bidirectional_nli/feature_inventory.csv',
        base/'bidirectional_nli/candidate_pairs_name_category_k10.npz',base/'prompt_objects.json',base/'original_objects.csv',
        core.ROOT/feasibility['v5_directory']/'bidirectional_nli/presence_matrix.csv',
        core.PROJECT/'leuven_expansion/hosted_support/journal.py',core.PROJECT/'leuven_expansion/hosted_support/clients.py',
        core.PROJECT/'leuven_expansion/luna_sqlite_runtime.py']
    sources+=sorted((core.ROOT/'configs').glob('v6_*prompt.txt'))
    feature_table=pd.read_csv(base/'bidirectional_nli/feature_inventory.csv')
    z=np.load(base/'bidirectional_nli/candidate_pairs_name_category_k10.npz')
    candidates=np.unpackbits(z['packed'],axis=1)[:,:int(z['shape'][1])].astype(bool)
    if candidates.shape!=(350,12715) or int(candidates.sum())!=147384:raise ValueError('Not the frozen full K10 candidate inventory')
    units_list=plan_units(candidates,25,20261208)
    for n in range(1,26):
        response=dict(judgments=[dict(id=f'f{i:03d}',status='uncertain') for i in range(n)])
        limit=len(canonical(response).encode())+1024
        for phase in ['primary','adjudication']:cfg['max_output_tokens'][f'{phase}_{n}']=limit
    io.freeze(OUTPUT/'budget_before.json',before)
    io.freeze(OUTPUT/'source_hashes.json',{str(p):io.sha(p) for p in sources})
    io.freeze(OUTPUT/'collection_config.json',cfg)
    io.freeze(OUTPUT/'units.json',units_list)
    io.freeze(OUTPUT/'features.json',[dict(feature_id=r.feature_id,description=r.description,aliases=json.loads(r.aliases)) for r in feature_table.itertuples()])
    io.freeze(OUTPUT/'objects.json',json.loads((base/'prompt_objects.json').read_text()))
    io.freeze(OUTPUT/'protocol.json',dict(objects=350,features=12715,candidate_associations=147384,requests=len(units_list),
        k=10,neighbor_view='name_category',feature_subsampling=False,one_initial_judge=True,batch_size=25,
        automatic_adjudication='One same-model adjudication of the full batch only when any primary cell is uncertain.',
        retries='At most one replacement per phase for invalid/truncated responses or eligible uncertain network outcomes; retain all original possible charges.',
        unresolved='Preserve explicit uncertain judgments; failed primary batches remain missing, never negative.',
        budget=AUTHORIZATION,ordering='Fixed-seed round-robin original objects; feature IDs ascending within object.',
        no_source_matrix_edits=True,no_training=True))
    return cfg


def verify(cfg):
    for path,digest in json.loads((OUTPUT/'source_hashes.json').read_text()).items():
        if io.sha(Path(path))!=digest:raise ValueError('Frozen collection input changed: '+path)
    if cfg['run_cap_usd']!=15 or cfg['authorization']!={**AUTHORIZATION,'total_usd':cfg['budget_cap_usd'],
        'prior_accounted_usd':cfg['authorization']['prior_accounted_usd']}:raise ValueError('Run authorization changed')


class Caller:
    def __init__(self,cfg,journal,runtime,*,transport_factory=HostedClient):
        self.cfg,self.journal,self.runtime,self.factory=cfg,journal,runtime,transport_factory
        self.stop=threading.Event();self.pace_lock=threading.Lock();self.next_request=0.

    def pace(self):
        with self.pace_lock:
            now=time.monotonic();when=max(now,self.next_request);self.next_request=when+1/self.cfg['max_requests_per_second']
        if when>now:time.sleep(when-now)

    def one(self,unit,phase,body,attempt):
        job_id=io.digest(dict(run=RUN_ID,unit=unit['key'],phase=phase,attempt=attempt))
        request=dict(scope=RUN_ID,unit=unit['key'],phase=phase,attempt=attempt,payload=body)
        state=self.journal.state(job_id);receipt_path=self.runtime/'receipts'/f'{job_id}.json'
        if state=='complete':
            receipt=self.journal.result(job_id)
            if receipt['request']!=request:raise SafetyStop('Completed payload changed')
            if receipt.get('fatal'):raise SafetyStop('Cached fatal response: '+receipt['fatal'])
            return receipt
        if state in ['sent','unknown']:
            if receipt_path.exists():
                receipt=json.loads(receipt_path.read_text())
                if receipt['request']!=request:raise SafetyStop('Receipt identity differs')
                if state=='sent':self.journal.finish(job_id,receipt,cost=receipt['cost_usd'])
                if receipt.get('fatal'):raise SafetyStop('Cached fatal response: '+receipt['fatal'])
                if receipt['cost_usd'] is not None:return receipt
                if 'raw_response' in receipt:raise SafetyStop('Unknown provider usage cannot be retried as a timeout')
            self.journal.abandon_network(job_id,attempt=attempt);return None
        if state=='abandoned_reserved':return None
        if self.stop.is_set():raise BudgetStop('Admission stopped; prior receipts retained')
        api=self.factory(dict(self.cfg,max_output_tokens=body['max_output_tokens']))
        counted=None
        for trial in range(3):
            try:self.pace();counted=api.count_payload(body);break
            except (TimeoutError,ConnectionError,urllib.error.URLError) as error:
                if isinstance(error,urllib.error.HTTPError) and error.code not in [429,500,502,503,504,520]:
                    self.stop.set();raise SafetyStop(f'Free input counting rejected HTTP{error.code}') from None
                if trial==2:self.stop.set();raise SafetyStop('Free input counting unavailable; no paid dispatch') from None
                time.sleep(2**trial)
        bound=counted['input_token_bound'];limit=body['max_output_tokens']
        if counted.get('exact_provider_count') is not True or not 0<bound<=self.cfg['max_input_tokens']:
            self.stop.set();raise SafetyStop('Invalid/excessive provider count')
        quote=(bound*self.cfg['prices']['accounted_input_upper_rate_per_million']+limit*self.cfg['prices']['output_per_million'])/1e6
        try:self.journal.reserve(job_id,quote,request)
        except BudgetStop:self.stop.set();raise
        if not self.journal.mark_sent(job_id):raise SafetyStop('Dispatch state is uncertain')
        receipt=dict(request=request,provider_count=counted,quote_usd=quote,cost_usd=None)
        try:
            self.pace();response=api.transport(body);receipt['raw_response']=response
            raw,metadata=parse_api_response(response);n=metadata.get('input_tokens');o=metadata.get('output_tokens')
            if type(n) is not int or type(o) is not int or min(n,o)<0:raise ValueError('Missing provider usage')
            receipt['cost_usd']=(n*self.cfg['prices']['accounted_input_upper_rate_per_million']+o*self.cfg['prices']['output_per_million'])/1e6
            receipt.update(raw_text=raw,metadata=metadata)
            if metadata['response_model']!=self.cfg['model_id'] or n>bound or o>limit or response.get('service_tier') not in [None,'default']:
                receipt['fatal']='Provider identity/usage/tier mismatch'
        except urllib.error.HTTPError as error:
            receipt.update(error_class='HTTPError',http_status=error.code)
            if error.code in [400,401,403,404,422,429]:
                receipt['cost_usd']=0
                if error.code!=429:receipt['fatal']='Known rejected admission'
            elif error.code not in [500,502,503,504,520]:receipt['fatal']='Unrecognized uncertain HTTP failure'
        except (TimeoutError,ConnectionError,urllib.error.URLError) as error:
            receipt['error_class']=type(error).__name__
        except Exception as error:
            receipt.update(error_class=type(error).__name__,fatal='Accounting/response uncertainty')
        io.freeze(receipt_path,receipt)
        try:self.journal.finish(job_id,receipt,cost=receipt['cost_usd'])
        except BaseException:self.stop.set();raise
        if receipt.get('fatal'):
            self.stop.set();raise SafetyStop(receipt['fatal'])
        if receipt['cost_usd'] is None:
            self.journal.abandon_network(job_id,attempt=attempt);return None
        return receipt

    def phase(self,unit,phase,features,objects,prior):
        chosen=[features[i] for i in unit['feature_indices']]
        ids=[f'f{i:03d}' for i in range(len(chosen))]
        records=[{k:v for k,v in f.items() if k!='feature_id'} for f in chosen]
        user=dict(object=objects[unit['object_index']],features=list(map(list,zip(ids,records))))
        previous=[dict(judgments=[dict(id=i,status=prior[i]) for i in ids])] if prior is not None else None
        limit=self.cfg['max_output_tokens'][f'{phase}_{len(chosen)}']
        body=core.payload(self.cfg,'A',user,ids,limit,previous)
        for attempt in range(2):
            receipt=self.one(unit,phase,body,attempt)
            if receipt and receipt.get('metadata',{}).get('finish_reason')=='stop':
                try:return core.validate_response(json.loads(receipt['raw_text']),ids)
                except (ValueError,TypeError,KeyError):pass
            if attempt==0:time.sleep(.2)
        return None


def collect(cfg,workers):
    verify(cfg)
    if not json.loads((OUTPUT/'preflight.json').read_text()).get('passed'):raise SafetyStop('Offline preflight not passed')
    ledger=(core.PROJECT/cfg['budget_ledger']).resolve();runtime=Path(cfg['runtime_directory'])
    runtime.mkdir(parents=True,exist_ok=True);(runtime/'receipts').mkdir(exist_ok=True)
    units_list=json.loads((OUTPUT/'units.json').read_text());features=json.loads((OUTPUT/'features.json').read_text());objects=json.loads((OUTPUT/'objects.json').read_text())
    with io.lock(runtime/'collector_lock'),durable.ledger_runtime():
        journal=ScopedJournal(ledger,cap=cfg['budget_cap_usd'],run_id=RUN_ID,run_cap=15)
        if (ledger.parent/'HALT.json').exists():raise SafetyStop('Unrelated shared halt remains')
        with journal._db() as db:
            if db.execute("SELECT COUNT(*) FROM jobs WHERE state IN ('unknown','sent','overrun') AND id NOT IN (SELECT job_id FROM v6_run_jobs WHERE run_id=?)",(RUN_ID,)).fetchone()[0]:
                raise SafetyStop('Another run has unresolved accounting')
        caller=Caller(cfg,journal,runtime)
        db=sqlite3.connect(runtime/'responses.sqlite3');db.execute('PRAGMA synchronous=FULL')
        db.execute('CREATE TABLE IF NOT EXISTS units (key TEXT PRIMARY KEY,result TEXT)');db.commit()
        results={key:json.loads(result) for key,result in db.execute('SELECT key,result FROM units')}
        def emit(stage):
            completed=sum(r['status'] in ['complete','adjudication_failed'] for r in results.values())
            report=dict(stage=stage,complete=completed==len(units_list),batches_completed=completed,batches_expected=len(units_list),
                failed_batches=sum(r['status']=='failed' for r in results.values()),budget=journal.run_report())
            io.atomic_json(OUTPUT/'status.json',report);print(json.dumps(report),flush=True);return report
        def work(unit):return resolve_unit(unit,lambda phase,prior:caller.phase(unit,phase,features,objects,prior))
        def stage(selected,name):
            pending=iter(u for u in selected if results.get(u['key'],{}).get('status') not in ['complete','adjudication_failed','failed'])
            problem=None;finished=0
            with ThreadPoolExecutor(max_workers=workers) as pool:
                active={}
                while True:
                    while len(active)<workers and not caller.stop.is_set():
                        unit=next(pending,None)
                        if unit is None:break
                        active[pool.submit(work,unit)]=unit
                    if not active:break
                    done,_=wait(active,return_when=FIRST_COMPLETED)
                    for future in done:
                        unit=active.pop(future)
                        try:
                            result=future.result();results[unit['key']]=result
                            with db:db.execute('INSERT OR REPLACE INTO units VALUES (?,?)',(unit['key'],canonical(result)))
                        except (BudgetStop,SafetyStop) as error:
                            caller.stop.set();problem=type(error).__name__+': '+str(error)
                        except BaseException:
                            caller.stop.set();raise
                        finished+=1
                        if finished%50==0:emit(name)
            emit(name)
            return problem
        try:
            smoke=units_list[:12]
            issue=stage(smoke,'smoke')
            if issue or any(results.get(u['key'],{}).get('status') not in ['complete','adjudication_failed'] for u in smoke):
                raise SafetyStop(issue or 'Smoke response completeness failed; no full production')
            freeze_smoke_gate(OUTPUT/'smoke_gate.json',dict(passed=True,requests=12,production_receipts_reused=True,
                validation='Provider counts,usage/model/tier/finish,exact required IDs checked before production.',
                measured_budget=journal.run_report()))
            issue=stage(units_list,'run')
            if issue:io.atomic_json(OUTPUT/'stop_reason.json',dict(reason=issue,partial_results_preserved=True))
        finally:
            status=emit('stopped' if caller.stop.is_set() else 'finished')
            export(cfg,units_list,results,features,objects,status)
            db.close()
    return status


def export(cfg,units_list,results,features,objects,status):
    rows=[]
    for unit in units_list:
        result=results.get(unit['key'],{})
        for i,f in enumerate(unit['feature_indices']):
            key=f'f{i:03d}';final=result.get('final')
            rows.append(dict(object_id=objects[unit['object_index']]['id'],feature_id=features[f]['feature_id'],
                description=features[f]['description'],batch_id=unit['key'],request_local_id=key,
                primary_status=(result.get('primary') or {}).get(key,'missing'),
                final_status=final.get(key,'missing') if final else 'missing',adjudicated=result.get('adjudicated',False),
                batch_status=result.get('status','not_attempted')))
    frame=pd.DataFrame(rows)
    if frame.duplicated(['object_id','feature_id']).any() or len(frame)!=147384:raise SafetyStop('Export coverage/identity mismatch')
    frame.to_csv(OUTPUT/'item_predictions.csv.gz',index=False)
    known=frame.final_status.ne('missing');summary=dict(status,association_status_counts=frame.final_status.value_counts().to_dict(),
        associations_evaluated=int(known.sum()),total_candidates=len(frame),adjudicated_cells=int(frame.adjudicated.sum()),
        source_matrix_unchanged=True,training_launched=False,uncertain_not_negative=True)
    io.atomic_json(OUTPUT/'quality_report.json',summary)
    positive=frame[frame.final_status.eq('positive')]
    positive.to_csv(OUTPUT/'new_positive_associations.csv',index=False)
    (OUTPUT/'RESULTS.md').write_text('# V6 K10 Collection\n\n'+json.dumps(summary,indent=2)+'\n\nExplicit uncertain and missing labels remain separate. No original matrix overwritten; no training launched.\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['prepare','preflight','amend-budget','run'],required=True)
    parser.add_argument('--live',action='store_true');parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--env-file',type=Path)
    args=parser.parse_args();cfg=prepare()
    if args.stage=='prepare':print(json.dumps(dict(output=str(OUTPUT),run_cap=15,full_candidates=147384)));return
    if args.stage=='preflight':
        command=[sys.executable,'-m','pytest','-q',str(core.ROOT/'tests/test_v6_collection.py'),str(core.ROOT/'tests/test_v6_feasibility.py')]
        test=subprocess.run(command,capture_output=True,text=True)
        record=dict(passed=test.returncode==0,returncode=test.returncode,command=command,stdout=test.stdout,stderr=test.stderr,no_paid_calls=True)
        io.atomic_json(OUTPUT/'preflight.json',record);print(json.dumps(record));return
    if not args.live:parser.error('--live required for budget amendment or paid execution')
    if args.stage=='amend-budget':
        before=json.loads((OUTPUT/'budget_before.json').read_text())
        if cfg['budget_cap_usd']>before['cap_usd']:
            record=amend_cap((core.PROJECT/cfg['budget_ledger']).resolve(),old_cap=before['cap_usd'],new_cap=cfg['budget_cap_usd'],
                authorization=cfg['authorization'],amendment_id=cfg['amendment_id'])
            io.freeze(OUTPUT/'budget_amendment.json',record)
        print('Run cap15; prior jobs and liabilities preserved');return
    if not 1<=args.workers<=16:parser.error('workers must be1-16')
    role=dict(api_key_env=cfg['api_key_env'])
    load_api_credentials(dict(root=str(args.env_file.resolve().parent) if args.env_file else str(core.PROJECT),generator=role,judge=role))
    print(json.dumps(collect(cfg,args.workers)))


if __name__=='__main__':
    try:main()
    except (SafetyStop,BudgetStop) as error:
        print(json.dumps(dict(error=type(error).__name__+': '+str(error),paid_production_not_automatically_restarted=True)));sys.exit(2)
