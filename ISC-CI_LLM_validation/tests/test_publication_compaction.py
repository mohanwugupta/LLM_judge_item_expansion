import hashlib
import io
import subprocess
import tarfile

import pytest


def test_lossless_bundle_roundtrip_and_tamper_detection(tmp_path):
    from publication_compaction import pack, verify_archive
    source = tmp_path/'source'; source.mkdir()
    (source/'a.txt').write_bytes(b'preserved scientific output\n'*100)
    (source/'b.bin').write_bytes(bytes(range(256))*100)
    members = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}
    target = tmp_path/'bundle.tar.zst'
    pack(source, members, target)
    assert verify_archive(target, members) == len(members)
    raw = subprocess.check_output(['zstd', '-q', '-dc', '--long=27', str(target)])
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        assert all(archive.extractfile(k).read() == (source/k).read_bytes() for k in members)
    with pytest.raises(ValueError, match='hash'):
        verify_archive(target, dict(members, **{'a.txt': '0'*64}))


def test_archive_rejects_unexpected_members_and_traversal(tmp_path):
    from publication_compaction import pack, verify_archive
    source = tmp_path/'source'; source.mkdir(); (source/'a').write_text('a')
    digest = hashlib.sha256(b'a').hexdigest(); target = tmp_path/'archive.tar.zst'
    pack(source, {'a': digest}, target)
    with pytest.raises(ValueError, match='membership'):
        verify_archive(target, {})
    with pytest.raises(ValueError, match='relative'):
        pack(source, {'../outside': digest}, tmp_path/'bad.tar.zst')


def test_cleanup_is_scoped_and_rechecks_all_retained_sources(tmp_path):
    from publication_compaction import remove_obsolete
    source = tmp_path/'science'; source.write_bytes(b'safe')
    inputs = tmp_path/'inputs'; inputs.mkdir()
    archive = inputs/'functional_predictive_foundations_v1_outputs.part01.tar.gz'
    archive.write_bytes(b'regenerable archive')
    hashes = {source: hashlib.sha256(source.read_bytes()).hexdigest()}
    old = {archive: hashlib.sha256(archive.read_bytes()).hexdigest()}
    with pytest.raises(ValueError, match='scope'):
        remove_obsolete({source: hashes[source]}, hashes, inputs)
    source.write_bytes(b'changed')
    with pytest.raises(ValueError, match='source'):
        remove_obsolete(old, hashes, inputs)
    assert archive.exists()
    source.write_bytes(b'safe'); remove_obsolete(old, hashes, inputs)
    assert source.read_bytes() == b'safe' and not archive.exists()
