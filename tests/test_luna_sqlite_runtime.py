import json
import sqlite3
import tarfile
from concurrent.futures import ThreadPoolExecutor

import pytest

from leuven_expansion import luna_automated as auto
from leuven_expansion import luna_sqlite_runtime as durable
from leuven_expansion import luna_local_storage as storage


def request(i):
    return dict(scope="fixture", unit=str(i), slot=0, payload={})


def test_serialized_writer_preserves_budget_under_concurrency_and_restores_api(tmp_path):
    path = tmp_path / "ledger.sqlite3"
    original = auto.Journal._db
    with durable.ledger_runtime() as runtime:
        journal = auto.Journal(path, cap=50)

        def run(i):
            journal.reserve(str(i), .01, request(i))
            assert journal.mark_sent(str(i))
            journal.finish(str(i), dict(answer=i), cost=.005)

        with ThreadPoolExecutor(max_workers=16) as pool:
            list(pool.map(run, range(100)))
        report = journal.report()
        assert report["n_jobs"] == 100 and report["settled"] == .5
        assert report["cap"] == 50 and report["reserved"] == 0
        assert runtime.statistics()["connections"] == 1
        with sqlite3.connect(path) as db:
            assert db.execute('PRAGMA journal_mode').fetchone()[0] == 'wal'
    assert auto.Journal._db is original
    with sqlite3.connect(path) as db:
        assert db.execute('PRAGMA quick_check').fetchone()[0] == 'ok'


@pytest.mark.parametrize("committed", [False, True])
def test_finish_io_error_reconciles_exact_result_without_api_call(tmp_path, monkeypatch, committed):
    original = auto.Journal.finish
    attempts = []

    def interrupted(self, *args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            if committed: original(self, *args, **kwargs)
            raise sqlite3.OperationalError("disk I/O error")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(auto.Journal, "finish", interrupted)
    with durable.ledger_runtime() as runtime:
        journal = auto.Journal(tmp_path / 'ledger.sqlite3', cap=50)
        journal.reserve('one', .01, request(1)); journal.mark_sent('one')
        journal.finish('one', dict(answer='saved'), cost=.005)
        assert journal.report()['states'] == {'complete': 1}
        assert journal.result('one') == {'answer': 'saved'}
        assert len(attempts) == (1 if committed else 2)
        assert runtime.statistics()['errors'][0]['operation'] == 'finish'


@pytest.mark.parametrize("committed", [False, True])
def test_mark_sent_error_only_retries_proven_unsent_state(tmp_path, monkeypatch, committed):
    original = auto.Journal.mark_sent
    attempts = []

    def interrupted(self, job_id):
        attempts.append(1)
        if len(attempts) == 1:
            if committed: original(self, job_id)
            raise sqlite3.OperationalError("disk I/O error")
        return original(self, job_id)

    monkeypatch.setattr(auto.Journal, "mark_sent", interrupted)
    with durable.ledger_runtime():
        journal = auto.Journal(tmp_path / 'ledger.sqlite3', cap=50)
        journal.reserve('one', .01, request(1))
        if committed:
            with pytest.raises(auto.hosted.RunHalted, match='dispatch state'):
                journal.mark_sent('one')
            assert len(attempts) == 1 and journal.state('one') == 'sent'
        else:
            assert journal.mark_sent('one') is True
            assert len(attempts) == 2


@pytest.mark.parametrize('message', ['database disk image is malformed', 'attempt to write a readonly database'])
def test_nontransient_errors_do_not_retry(tmp_path, monkeypatch, message):
    attempts=[]

    def fail(self, *args, **kw):
        attempts.append(1)
        raise sqlite3.OperationalError(message)

    monkeypatch.setattr(auto.Journal,'reserve',fail)
    with durable.ledger_runtime():
        journal=auto.Journal(tmp_path/'ledger.sqlite3',cap=50)
        with pytest.raises(sqlite3.OperationalError,match=message): journal.reserve('one',.01,request(1))
    assert len(attempts)==1


def test_bounded_failures_preserve_reservation_and_error_codes(tmp_path,monkeypatch):
    attempts=[]
    def fail(self,*args,**kwargs):
        attempts.append(1)
        error=sqlite3.OperationalError('disk I/O error')
        error.sqlite_errorcode=sqlite3.SQLITE_IOERR
        error.sqlite_errorname='SQLITE_IOERR'
        raise error
    monkeypatch.setattr(auto.Journal,'finish',fail)
    with durable.ledger_runtime() as runtime:
        journal=auto.Journal(tmp_path/'ledger.sqlite3',cap=50)
        journal.reserve('one',.01,request(1));journal.mark_sent('one')
        with pytest.raises(sqlite3.OperationalError): journal.finish('one',dict(answer='saved'),cost=.005)
        assert len(attempts)==3 and journal.state('one')=='sent'
        assert journal.report()['reserved']==.01
        assert runtime.statistics()['errors'][-1]['sqlite_errorname']=='SQLITE_IOERR'


def test_committed_finish_failure_does_not_repeat_paid_transport(tmp_path, monkeypatch):
    original = auto.Journal.finish
    calls = []
    finishes = []

    def finish(self, *args, **kwargs):
        original(self, *args, **kwargs)
        finishes.append(1)
        if len(finishes) == 1:
            raise sqlite3.OperationalError('disk I/O error')

    def transport(payload):
        calls.append(payload)
        return dict(id='fixture', model=auto.config()['model_id'], status='completed',
                    usage=dict(input_tokens=100, output_tokens=50),
                    output=[dict(content=[dict(type='output_text', text='saved')])])

    monkeypatch.setattr(auto.Journal, 'finish', finish)
    with durable.ledger_runtime():
        api = auto.hosted.PaidBackend(tmp_path/'output', tmp_path/'budget/accounting.sqlite3',
                                     auto.config(), transport=transport, counter=lambda p:100, pace=False)
        assert api.scope('same').generate('s','u')[0] == 'saved'
        assert api.scope('same').generate('s','u')[0] == 'saved'
    assert len(calls) == len(finishes) == 1


@pytest.mark.parametrize('committed', [False, True])
def test_reservation_commit_error_preserves_exact_identity_and_counts_once(tmp_path, monkeypatch, committed):
    original = auto.Journal.reserve
    attempts = []

    def reserve(self, *args):
        attempts.append(1)
        if len(attempts) == 1:
            if committed:
                original(self, *args)
            raise sqlite3.OperationalError('disk I/O error')
        return original(self, *args)

    monkeypatch.setattr(auto.Journal, 'reserve', reserve)
    with durable.ledger_runtime():
        journal = auto.Journal(tmp_path/'ledger.sqlite3', cap=50)
        journal.reserve('one', .01, request(1))
        assert journal.report()['n_jobs'] == 1
        assert journal.report()['reserved'] == .01
        assert len(attempts) == (1 if committed else 2)


def test_wal_backup_and_snapshot_are_portable_and_contain_committed_jobs(tmp_path):
    ledger = tmp_path/'budget/accounting.sqlite3'
    output = tmp_path/'output'
    output.mkdir()
    with durable.ledger_runtime():
        journal = auto.Journal(ledger, cap=50)
        journal.reserve('one',.01,request(1))
        with sqlite3.connect(ledger) as source:
            backup=tmp_path/'before.sqlite3'
            durable.portable_backup(source,backup)
        with sqlite3.connect(f'file:{backup}?mode=ro',uri=True) as db:
            assert db.execute('PRAGMA journal_mode').fetchone()[0]=='delete'
            assert db.execute('SELECT COUNT(*) FROM jobs').fetchone()[0]==1
        snapshot=storage.snapshot(output,ledger,tmp_path/'snapshots')
    with tarfile.open(snapshot['archive'],'r:gz') as archive:
        member=archive.extractfile('budget/accounting.sqlite3')
        restored=tmp_path/'restored.sqlite3'
        restored.write_bytes(member.read())
    with sqlite3.connect(restored) as db:
        assert db.execute('PRAGMA quick_check').fetchone()[0]=='ok'
        assert db.execute('SELECT state,bound,cost FROM jobs').fetchone()==('reserved',10_000_000_000,None)
