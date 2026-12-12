from pathlib import Path
import pytest
from leuven_expansion import stage1_collection as io
from semantic_retraining import environment_interactions_publication as publication


def test_archives_include_every_checkpoint_bound_by_a_completion_record(tmp_path):
    output=tmp_path/'artifacts';report=tmp_path/'reports';report.mkdir();folder=output/'B/fits/one';folder.mkdir(parents=True)
    checkpoint=folder/'epoch_005/model.pt';checkpoint.parent.mkdir();checkpoint.write_bytes(b'preserved intermediate')
    io.atomic_json(folder/'complete.json',{'files':{str(checkpoint):io.sha(checkpoint)}})
    assert not publication.include_member(checkpoint.relative_to(output))
    assert checkpoint in publication.publication_files(output,report)


def test_missing_bound_output_refuses_incomplete_archive(tmp_path):
    output=tmp_path/'artifacts';output.mkdir();report=tmp_path/'reports';report.mkdir()
    io.atomic_json(output/'complete.json',{'files':{str(output/'missing.pt'):'expected'}})
    with pytest.raises(ValueError,match='Missing'):publication.publication_files(output,report)


def test_archives_include_source_snapshots_required_by_engineering_registry(tmp_path):
    output=tmp_path/'artifacts';report=tmp_path/'reports';report.mkdir()
    revision=output/'engineering_revisions/recovery';revision.mkdir(parents=True)
    log=revision/'original_sources/failure.log';log.parent.mkdir();log.write_text('audited failure')
    io.atomic_json(revision/'code_registry.json',dict(parent_snapshot_hashes={str(log):io.sha(log)}))
    assert not publication.include_member(log.relative_to(output))
    assert log in publication.publication_files(output,report)
    log.unlink()
    with pytest.raises(ValueError,match='Missing'):publication.publication_files(output,report)
