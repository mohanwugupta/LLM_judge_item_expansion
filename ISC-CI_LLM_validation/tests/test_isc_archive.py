from pathlib import Path

import pytest

from archive_isc_history import archive_directory


def test_archive_moves_data_but_preserves_old_paths_and_bytes(tmp_path):
    source = tmp_path / "artifacts" / "old"
    source.mkdir(parents=True)
    (source / "result.csv").write_text("a,b\n1,2\n")
    target = tmp_path / "archive" / "old"
    archive_directory(source, target)
    assert source.is_symlink()
    assert source.resolve() == target
    assert (source / "result.csv").read_text() == "a,b\n1,2\n"
    archive_directory(source, target)


def test_archive_refuses_conflicting_destination(tmp_path):
    source = tmp_path / "old"
    source.mkdir()
    target = tmp_path / "archive"
    target.mkdir()
    with pytest.raises(ValueError):
        archive_directory(source, target)
