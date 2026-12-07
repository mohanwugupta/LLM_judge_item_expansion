import pytest
from leuven_expansion.luna_source_judging import SafetyStop
from leuven_expansion.luna_source_supervisor import drive, retry_count, TemporaryOutage


def test_supervisor_resumes_after_transient_failure_without_new_scientific_settings():
    attempts=[];reconciled=[];sleeps=[]
    def collect():
        attempts.append(1)
        if len(attempts)==1:raise SafetyStop('network')
        return {'complete':True}
    result=drive(collect,lambda:reconciled.append(1),lambda:len(attempts),lambda:True,sleeps.append,lambda x:None)
    assert result['complete'] and len(attempts)==2 and len(reconciled)==2 and sleeps==[30]


def test_budget_or_non_network_failure_is_not_restarted():
    attempts=[]
    def collect():attempts.append(1);raise SafetyStop('budget')
    with pytest.raises(SafetyStop):drive(collect,lambda:None,lambda:0,lambda:False,lambda n:None,lambda x:None)
    assert len(attempts)==1


def test_persistent_outage_has_bounded_restarts():
    attempts=[]
    def collect():attempts.append(1);raise SafetyStop('outage')
    with pytest.raises(RuntimeError,match='without progress'):
        drive(collect,lambda:None,lambda:0,lambda:True,lambda n:None,lambda x:None,max_stalls=2)
    assert len(attempts)==2


def test_free_count_retries_do_not_dispatch_paid_requests():
    attempts=[];delays=[]
    def count():
        attempts.append(1)
        if len(attempts)<3:raise TimeoutError()
        return {'exact_provider_count':True}
    assert retry_count(count,delays.append)['exact_provider_count']
    assert len(attempts)==3 and delays==[2,4]
    with pytest.raises(TemporaryOutage):retry_count(lambda:(_ for _ in ()).throw(TimeoutError()),lambda n:None)


def test_invalid_response_does_not_trigger_automatic_scientific_retry():
    with pytest.raises(ValueError,match='invalid'):
        drive(lambda:(_ for _ in ()).throw(ValueError('invalid')),lambda:None,lambda:0,lambda:True,lambda n:None,lambda x:None)


def test_authentication_errors_are_not_treated_as_transient_counts():
    from urllib.error import HTTPError
    with pytest.raises(HTTPError):
        retry_count(lambda:(_ for _ in ()).throw(HTTPError('https://example.org',401,'Unauthorized',{},None)),lambda n:None)


def test_restart_limit_is_bounded_even_with_progress():
    attempts=[]
    def collect():attempts.append(1);raise SafetyStop('network')
    with pytest.raises(RuntimeError,match='limit reached'):
        drive(collect,lambda:None,lambda:len(attempts),lambda:True,lambda n:None,lambda x:None,max_restarts=1)
    assert len(attempts)==2
