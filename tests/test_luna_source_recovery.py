import json
import sqlite3

import pytest

from leuven_expansion.hosted_support.journal import Journal
from leuven_expansion.luna_source_recovery import quarantine, recovery_routes


def setup(tmp_path,error='RemoteDisconnected'):
    ledger=tmp_path/'ledger.sqlite3';runtime=tmp_path/'runtime';runtime.mkdir()
    cfg=dict(budget_cap_usd=60,protocol='source-test')
    scope='source-test:runtime'
    unit='ISC0001:F'+'a'*64
    request=dict(scope=scope,unit=unit,slot=2,payload={'fixed':'payload'})
    receipt=dict(request=request,error_class=error,fatal=True,settlement_upper_usd=None)
    journal=Journal(ledger,cap=60)
    journal.reserve('a'*64,.001,request);journal.mark_sent('a'*64)
    journal.finish('a'*64,receipt,cost=None)
    (runtime/'receipts').mkdir()
    (runtime/'receipts'/('a'*64+'.json')).write_text(json.dumps(receipt))
    (tmp_path/'HALT.json').write_text(json.dumps(dict(reason='Provider accounting/identity or dispatch uncertainty',manual_reconciliation_required=True)))
    return ledger,runtime,cfg,journal


def test_retains_unknown_charge_and_unchanged_payload_with_one_replacement(tmp_path):
    ledger,runtime,cfg,journal=setup(tmp_path)
    record=quarantine(ledger,runtime,cfg,authorization={'record':'User requested restart'})
    assert journal.report()['reserved']==.001
    assert journal.state('a'*64)=='abandoned_reserved'
    assert not (tmp_path/'HALT.json').exists()
    routes=recovery_routes(ledger,'source-test:runtime')
    assert routes['a'*64]['original_payload']=={'fixed':'payload'}
    assert routes['a'*64]['replacement_unit'].endswith(':network_replacement1')
    assert quarantine(ledger,runtime,cfg,authorization={'record':'User requested restart'})['quarantined']==0


@pytest.mark.parametrize('error',['ValueError','JSONDecodeError'])
def test_does_not_clear_other_failure_classes(tmp_path,error):
    ledger,runtime,cfg,journal=setup(tmp_path,error)
    with pytest.raises(ValueError):quarantine(ledger,runtime,cfg,authorization={'record':'User requested restart'})
    assert journal.state('a'*64)=='unknown' and (tmp_path/'HALT.json').exists()


def test_no_third_attempt_and_no_cap_change(tmp_path):
    ledger,runtime,cfg,journal=setup(tmp_path)
    with sqlite3.connect(ledger) as db:
        request=json.loads(db.execute('select request from jobs').fetchone()[0])
        request['unit']+=':network_replacement1'
        receipt=json.loads(db.execute('select response from jobs').fetchone()[0]);receipt['request']=request
        db.execute('update jobs set request=?,response=?',(json.dumps(request),json.dumps(receipt)))
    with pytest.raises(ValueError):quarantine(ledger,runtime,cfg,authorization={'record':'User requested restart'})
    assert journal.report()['cap']==60


def test_slot_routing_keeps_payload_and_replays_other_slots(monkeypatch):
    from leuven_expansion import luna_source_recovery as recovery
    from leuven_expansion import luna_collection as hosted
    from leuven_expansion import stage1_collection as task
    cfg=dict(model_id='test',api_format='responses',supports_structured_outputs=True,
             max_output_tokens={'judgment':700})
    payload=hosted.make_payload('same system','same user',{'type':'object'},700,cfg)
    rid=task.digest(dict(scope='scope',unit='unit',slot=2))
    record=dict(original_payload=payload,replacement_unit='unit:network_replacement1')
    monkeypatch.setattr(recovery,'recovery_routes',lambda ledger,scope:{rid:record})
    calls=[]
    class Ledger:
        def state(self,rid):return 'abandoned_reserved'
        def result(self,rid):return {'fatal':True}
    class Backend:
        def __init__(self):self.scope_prefix='scope';self.config=cfg;self.journal=Ledger()
        def call(self,unit,slot,role,system,user,schema):
            calls.append((unit,slot));return 'response',{}
    monkeypatch.setattr(hosted,'PaidBackend',Backend)
    with recovery.routed_calls('unused','scope'):
        backend=Backend()
        result=backend.call('unit',2,'judgment','same system','same user',{'type':'object'})
        assert result[1]['network_replacement_of']==rid
        backend.call('unit',1,'judgment','same system','same user',{'type':'object'})
        with pytest.raises(hosted.RunHalted):
            backend.call('unit',2,'judgment','changed','same user',{'type':'object'})
    assert calls==[('unit:network_replacement1',2),('unit',1)]


def test_counting_outage_requires_successful_provider_recheck(tmp_path):
    ledger,runtime,cfg,journal=setup(tmp_path)
    halt=tmp_path/'HALT.json'
    halt.write_text(json.dumps(dict(reason='Provider input counting failed before paid dispatch',manual_reconciliation_required=True)))
    with pytest.raises(ValueError):
        quarantine(ledger,runtime,cfg,authorization={'record':'Restart'})
    assert journal.state('a'*64)=='unknown' and halt.exists()
    with pytest.raises(ValueError):
        quarantine(ledger,runtime,cfg,authorization={'record':'Restart'},count_probe=lambda payload:dict(exact_provider_count=False))
    assert journal.state('a'*64)=='unknown' and halt.exists()
    result=quarantine(ledger,runtime,cfg,authorization={'record':'Restart'},
        count_probe=lambda payload:dict(exact_provider_count=True,input_token_bound=700))
    assert result['counting_revalidation']['input_token_bound']==700
    assert journal.report()['reserved']==.001 and not halt.exists()


def test_url_transport_failure_needs_provider_health_proof(tmp_path):
    ledger,runtime,cfg,journal=setup(tmp_path,'URLError')
    with pytest.raises(ValueError):
        quarantine(ledger,runtime,cfg,authorization={'record':'Continue'})
    assert journal.state('a'*64)=='unknown'
    result=quarantine(ledger,runtime,cfg,authorization={'record':'Continue'},
        count_probe=lambda payload:dict(exact_provider_count=True,input_token_bound=750))
    assert result['quarantined']==1 and journal.report()['reserved']==.001


@pytest.mark.parametrize('status',[500,503,520,401])
def test_gateway_recovery_is_restricted_to_transient_statuses(tmp_path,status):
    ledger,runtime,cfg,journal=setup(tmp_path,'HTTPError')
    with sqlite3.connect(ledger) as db:
        receipt=json.loads(db.execute('select response from jobs').fetchone()[0]);receipt['http_status']=status
        db.execute('update jobs set response=?',(json.dumps(receipt),))
    (runtime/'receipts'/('a'*64+'.json')).write_text(json.dumps(receipt))
    (tmp_path/'HALT.json').write_text(json.dumps(dict(reason='Provider dispatch outcome is uncertain')))
    if status==401:
        with pytest.raises(ValueError):quarantine(ledger,runtime,cfg,authorization={'record':'Continue'},count_probe=lambda p:dict(exact_provider_count=True,input_token_bound=700))
        assert (tmp_path/'HALT.json').exists()
    else:
        with pytest.raises(ValueError):quarantine(ledger,runtime,cfg,authorization={'record':'Continue'})
        result=quarantine(ledger,runtime,cfg,authorization={'record':'Continue'},count_probe=lambda p:dict(exact_provider_count=True,input_token_bound=700))
        assert result['quarantined']==1 and journal.report()['reserved']==.001


def test_counting_only_halt_needs_proof_without_touching_paid_rows(tmp_path):
    ledger,runtime,cfg,journal=setup(tmp_path)
    with sqlite3.connect(ledger) as db:
        db.execute("UPDATE jobs SET state='abandoned_reserved'")
        before=db.execute('SELECT * FROM jobs').fetchall()
    (tmp_path/'HALT.json').write_text(json.dumps(dict(reason='Provider input counting failed before paid dispatch')))
    result=quarantine(ledger,runtime,cfg,authorization={'record':'Continue'},
        count_probe=lambda p:dict(exact_provider_count=True,input_token_bound=500),probe_payload={'saved':'payload'})
    with sqlite3.connect(ledger) as db:assert db.execute('SELECT * FROM jobs').fetchall()==before
    assert result['counting_only_recovery'] and not result['ledger_rows_modified']
    assert journal.report()['reserved']==.001
