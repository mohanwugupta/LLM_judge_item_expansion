import ast

from isc_cleanroom_audit import compatibility_cell, file_hashes


def test_cpu_compatibility_changes_only_explicit_mps_constructor_argument():
    original = "model = models.ISCModel(device='mps', num_tasks=5)\nnoise=1.175\n"
    fixed = compatibility_cell(original)
    assert fixed == original.replace("device='mps'", "device='cpu'")
    assert ast.parse(fixed).body[1].value.value == 1.175


def test_release_hash_snapshot_ignores_only_generated_bytecode(tmp_path):
    (tmp_path / "models.py").write_text("x=1")
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "models.pyc").write_bytes(b"cache")
    assert set(file_hashes(tmp_path)) == {"models.py"}
