from pathlib import Path
import json
import pytest


def test_repeated_preflight_archives_attempts_without_overwriting_evidence(tmp_path):
    from semantic_retraining.functional_pipeline import store_preflight_attempt
    a={'passed':True,'stdout':'first','elapsed_seconds':1}
    b={'passed':True,'stdout':'second','elapsed_seconds':2}
    first=store_preflight_attempt(tmp_path,a); before=first.read_bytes()
    second=store_preflight_attempt(tmp_path,b)
    assert first!=second and first.read_bytes()==before
    assert json.loads(second.read_text())==b


def test_publication_refuses_incomplete_science_without_git(tmp_path,monkeypatch):
    from semantic_retraining import functional_publication as p
    monkeypatch.setattr(p.study,'OUTPUT',tmp_path)
    with pytest.raises(ValueError,match='Scientific completion'):
        p.publish(commit=True)


def test_figure_contract_requires_all_ten_nonblank_source_backed_panels(tmp_path):
    from semantic_retraining.functional_reporting import validate_figures
    with pytest.raises(ValueError): validate_figures([])
    with pytest.raises(ValueError): validate_figures([{'number':i,'nonblank':True,'files':{}} for i in range(1,11)])


def test_publication_keeps_unlicensed_originals_local_but_includes_generated_audits(tmp_path):
    from semantic_retraining.functional_publication import may_archive
    root=tmp_path/'external_sources'
    assert not may_archive(root/'Bhatia2024/original_main.py.txt')
    assert not may_archive(root/'Bhatia2024_tables/data - predictive accuracy.xlsx')
    assert may_archive(root/'Bhatia2024/osf_file_inventory.json')
    assert may_archive(tmp_path/'C/Bhatia_coverage/item_coverage.csv.gz')


def test_code_freeze_binds_input_registry_itself_not_only_current_input_hashes(tmp_path,monkeypatch):
    from semantic_retraining import functional_study as s
    from leuven_expansion.stage1_collection import atomic_json,sha
    monkeypatch.setattr(s,'OUTPUT',tmp_path)
    source=tmp_path/'source.py'; source.write_text('frozen = True\n')
    for name in ['source_registry','input_registry','additional_source_registry','correction_source_registry']:
        atomic_json(tmp_path/(name+'.json'),dict(sources={}))
    atomic_json(tmp_path/'preflight.json',dict(passed=True,validation_source_hashes={str(source):sha(source)}))
    s.freeze_code(); s.verify()
    atomic_json(tmp_path/'input_registry.json',dict(sources={},changed=True))
    with pytest.raises(ValueError): s.verify()


def test_live_resource_ledger_cannot_change_an_archive_after_member_hashing(tmp_path,monkeypatch):
    from semantic_retraining import functional_publication as p
    monkeypatch.setattr(p.study,'OUTPUT',tmp_path)
    assert not p.may_archive(tmp_path/'resource_progress.json')
    assert p.may_archive(tmp_path/'profile_gate.json')


def test_completion_note_is_append_only_idempotent_and_does_not_claim_a_push(tmp_path):
    from semantic_retraining.functional_publication import append_completion_note
    p=tmp_path/'SCRATCHPAD.md'; p.write_text('Existing user notes.\n')
    append_completion_note(p,dict(cpu_seconds=3600),192,96)
    before=p.read_bytes(); append_completion_note(p,dict(cpu_seconds=3600),192,96)
    assert p.read_bytes()==before and before.startswith(b'Existing user notes.\n')
    assert b'No automatic push' in before
