"""Resume source judging with one labeled replacement per uncertain network call.

All original possible charges remain fully reserved. No model/prompt/score,
payload, source-unit signature, cap or completed response is changed.
"""
from contextlib import contextmanager
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
from uuid import uuid4

from . import luna_source_judging as base
from . import luna_collection as hosted
from . import stage1_collection as task
from .luna_sqlite_runtime import portable_backup
from .hosted_support.journal import SCALE,_jobs_hash

TRANSIENT_HTTP={500,502,503,504,520}


def representative_payload(ledger,scope):
    with sqlite3.connect(f'file:{Path(ledger).resolve()}?mode=ro',uri=True) as db:
        row=db.execute("SELECT request FROM jobs WHERE json_extract(request,'$.scope')=? ORDER BY rowid DESC LIMIT 1",(scope,)).fetchone()
    if row is None:raise ValueError('No preserved scoped payload for provider health check')
    return json.loads(row[0])['payload']


def _checked_probe(cfg,count_probe,payload):
    if count_probe is None or payload is None:raise ValueError('Provider input counting must be successfully rechecked first')
    proof=count_probe(payload)
    bound=proof.get('input_token_bound')
    if (proof.get('exact_provider_count') is not True or type(bound) is not int
        or not 0<bound<=cfg.get('max_input_tokens',16000)):
        raise ValueError('No valid provider counting proof; safety halt retained')
    return proof


def recovery_routes(ledger,scope):
    with sqlite3.connect(f'file:{Path(ledger).resolve()}?mode=ro',uri=True) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='source_network_recoveries'").fetchone():
            return {}
        records=[json.loads(r[0]) for r in db.execute('SELECT record FROM source_network_recoveries')]
    return {r['request_id']:r for r in records if r['scope']==scope}


def _hash_states(db,ids):
    digest=hashlib.sha256(b'[')
    for i,row in enumerate(db.execute('SELECT * FROM jobs ORDER BY id')):
        if i:digest.update(b',')
        row=list(row)
        if row[0] in ids:row[3]='abandoned_reserved'
        digest.update(json.dumps(row,separators=(',',':')).encode())
    digest.update(b']')
    return digest.hexdigest()


def quarantine(ledger,runtime,cfg,*,authorization,count_probe=None,probe_payload=None):
    ledger,runtime=Path(ledger).resolve(),Path(runtime).resolve()
    if not authorization.get('record'):raise ValueError('Explicit restart authorization required')
    scope=cfg['protocol']+':'+runtime.name
    with task.lock(runtime/'collector_lock'):
        db=sqlite3.connect(ledger,timeout=30,isolation_level=None)
        try:
            if int(db.execute("SELECT value FROM metadata WHERE key='cap'").fetchone()[0])!=int(round(cfg['budget_cap_usd']*SCALE)):
                raise ValueError('Budget cap differs; no recovery or reset allowed')
            rows=db.execute("SELECT * FROM jobs WHERE state IN ('unknown','sent','overrun') OR (state='complete' AND json_extract(response,'$.fatal')=1)").fetchall()
            if not rows:
                halt=ledger.parent/'HALT.json'
                if halt.exists():
                    raw=halt.read_bytes()
                    if json.loads(raw).get('reason')!='Provider input counting failed before paid dispatch':
                        raise ValueError('Unrelated safety halt remains')
                    proof=_checked_probe(cfg,count_probe,probe_payload)
                    folder=runtime/'network_recovery'/uuid4().hex;folder.mkdir(parents=True)
                    audit=dict(quarantined=0,new_paid_calls=0,ledger_rows_modified=False,
                        counting_only_recovery=True,counting_revalidation=proof,authorization=authorization,
                        cap_unchanged=cfg['budget_cap_usd'],timestamp_utc=datetime.now(timezone.utc).isoformat())
                    task.freeze(folder/'authorization.json',audit)
                    with (folder/'HALT.original.json').open('xb') as handle:
                        handle.write(raw);handle.flush();os.fsync(handle.fileno())
                    if halt.read_bytes()!=raw:raise ValueError('Halt changed; leave new halt intact')
                    halt.unlink()
                    return audit
                return dict(quarantined=0,new_paid_calls=0)
            records=[]
            for row in rows:
                rid,bound,cost,state,request_raw,response_raw=row
                request=json.loads(request_raw);receipt=json.loads(response_raw) if response_raw else {}
                unit=request.get('unit','')
                transient_http=receipt.get('error_class')=='HTTPError' and receipt.get('http_status') in TRANSIENT_HTTP
                if (state!='unknown' or cost is not None or bound<=0 or request.get('scope')!=scope
                    or not re.fullmatch(r'ISC\d{4}:F[a-f0-9]{64}',unit)
                    or type(request.get('slot')) is not int or not 0<=request['slot']<=8
                    or not (receipt.get('error_class') in {'TimeoutError','RemoteDisconnected','URLError'} or transient_http)
                    or not receipt.get('fatal') or any(receipt.get(k) is not None for k in
                        ['raw_response','raw_text','metadata','settlement_upper_usd'])):
                    raise ValueError('Only first uncertain network calls without response/usage qualify; no third attempt')
                path=runtime/'receipts'/f'{rid}.json'
                if not path.exists() or json.loads(path.read_text())!=receipt:
                    raise ValueError('Receipt/ledger mismatch; cannot authorize replacement')
                replacement=unit+':network_replacement1'
                replacement_id=task.digest(dict(scope=scope,unit=replacement,slot=request['slot']))
                if db.execute('SELECT 1 FROM jobs WHERE id=?',(replacement_id,)).fetchone():
                    raise ValueError('Replacement already used')
                records.append(dict(request_id=rid,scope=scope,original_unit=unit,
                    replacement_unit=replacement,replacement_request_id=replacement_id,
                    slot=request['slot'],original_payload=request['payload'],
                    reserved_units=bound,original_reserved_usd=bound/SCALE,
                    request_sha256=hashlib.sha256(request_raw.encode()).hexdigest(),
                    response_sha256=hashlib.sha256(response_raw.encode()).hexdigest(),
                    original_error=receipt['error_class'],original_http_status=receipt.get('http_status'),authorization=authorization))
            halt=ledger.parent/'HALT.json'
            if not halt.exists():raise ValueError('Matching safety halt required')
            halt_raw=halt.read_bytes()
            reason=json.loads(halt_raw).get('reason')
            proof=None
            allowed_reasons={'Provider input counting failed before paid dispatch',
                             'Provider accounting/identity or dispatch uncertainty',
                             'Provider dispatch outcome is uncertain'}
            if reason not in allowed_reasons:
                raise ValueError('Unrelated halt must remain')
            if (reason=='Provider input counting failed before paid dispatch'
                or any(r['original_error'] in {'URLError','HTTPError'} for r in records)):
                proof=_checked_probe(cfg,count_probe,records[0]['original_payload'])
            folder=runtime/'network_recovery'/uuid4().hex
            folder.mkdir(parents=True)
            backup=folder/'accounting.before.sqlite3'
            portable_backup(db,backup)
            with sqlite3.connect(f'file:{backup}?mode=ro',uri=True) as snapshot:
                before_hash=_jobs_hash(snapshot)
                expected_after=_hash_states(snapshot,{r['request_id'] for r in records})
            db.execute('BEGIN EXCLUSIVE')
            if _jobs_hash(db)!=before_hash:raise ValueError('Ledger changed since recovery snapshot')
            db.execute('CREATE TABLE IF NOT EXISTS source_network_recoveries (request_id TEXT PRIMARY KEY,record TEXT NOT NULL)')
            for record in records:
                record['timestamp_utc']=datetime.now(timezone.utc).isoformat()
                db.execute("UPDATE jobs SET state='abandoned_reserved' WHERE id=? AND state='unknown' AND cost IS NULL",(record['request_id'],))
                db.execute('INSERT INTO source_network_recoveries VALUES (?,?)',(record['request_id'],json.dumps(record,sort_keys=True)))
            actual_after=_jobs_hash(db)
            if actual_after!=expected_after:raise ValueError('Recovery changed more than the eligible state flags')
            audit=dict(quarantined=len(records),reserved_held_usd=sum(r['reserved_units'] for r in records)/SCALE,
                jobs_before_sha256=before_hash,jobs_after_sha256=actual_after,
                expected_jobs_after_sha256=expected_after,backup=str(backup),
                records=records,new_paid_calls=0,cap_unchanged=cfg['budget_cap_usd'],
                original_halt_reason=reason,counting_revalidation=proof)
            task.freeze(folder/'authorization.json',audit)
            with (folder/'HALT.original.json').open('xb') as handle:
                handle.write(halt_raw);handle.flush();os.fsync(handle.fileno())
            if halt.read_bytes()!=halt_raw:raise ValueError('Halt changed during recovery')
            db.commit()
            if halt.read_bytes()!=halt_raw:raise ValueError('Halt changed; leave new halt intact')
            halt.unlink()
            return audit
        except BaseException:
            db.rollback();raise
        finally:db.close()


@contextmanager
def routed_calls(ledger,scope):
    routes=recovery_routes(ledger,scope)
    original=hosted.PaidBackend.call
    def call(backend,unit,slot,role,system,user,schema):
        rid=task.digest(dict(scope=backend.scope_prefix,unit=unit,slot=slot))
        record=routes.get(rid)
        if record is None:return original(backend,unit,slot,role,system,user,schema)
        payload=hosted.make_payload(system,user,schema,backend.config['max_output_tokens'][role],backend.config)
        if payload!=record['original_payload']:raise hosted.RunHalted('Replacement payload differs; no request sent')
        state=backend.journal.state(rid)
        receipt=backend.journal.result(rid)
        if state!='abandoned_reserved' or receipt is None:
            raise hosted.RunHalted('Original unknown reservation evidence changed')
        raw,metadata=original(backend,record['replacement_unit'],slot,role,system,user,schema)
        return raw,dict(metadata,network_replacement_of=rid,original_charge_fully_reserved=True)
    hosted.PaidBackend.call=call
    try:yield
    finally:hosted.PaidBackend.call=original


def main():
    output=base.DEFAULT_OUTPUT
    if '--output' in sys.argv:output=Path(sys.argv[sys.argv.index('--output')+1])
    cfg=json.loads((output/'collection_config.json').read_text())
    base.verify_inputs(output)
    ledger=(base.ROOT/cfg['budget_ledger']).resolve();runtime=base.runtime_directory(cfg)
    authorization=dict(authorized_by='user',date='2026-12-02',
        record='User requested checking and restarting this run from where it stopped; retain every possible charge and allow one labeled replacement per interrupted network call within the existing $60 allowance')
    halt=ledger.parent/'HALT.json'
    count_probe=None
    if halt.exists():
        env_file=None
        if '--env-file' in sys.argv:env_file=Path(sys.argv[sys.argv.index('--env-file')+1])
        hosted.load_credentials(env_file)
        api=hosted.HostedClient(dict(cfg,max_output_tokens=cfg['max_output_tokens']['judgment']))
        count_probe=api.count_payload
    audit=quarantine(ledger,runtime,cfg,authorization=authorization,count_probe=count_probe,
        probe_payload=representative_payload(ledger,cfg['protocol']+':'+runtime.name) if count_probe else None)
    if audit['quarantined']:
        task.atomic_json(output/'last_network_recovery.json',audit)
    print(json.dumps({k:v for k,v in audit.items() if k not in ['records']}),flush=True)
    with routed_calls(ledger,cfg['protocol']+':'+runtime.name):base.main()


if __name__=='__main__':main()
