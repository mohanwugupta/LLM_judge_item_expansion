"""Publish completed follow-up artifacts, excluding credentials, ledger and weights."""
import json
from pathlib import Path
import subprocess
import tarfile

from . import v6_followup as study


def archive_members(output):
    result = []
    for path in Path(output).rglob('*'):
        relative = path.relative_to(output)
        if not path.is_file() or relative.parts[0] == 'external': continue
        if path.suffix in ['.log', '.tmp'] or any(p.startswith('epoch_') for p in relative.parts): continue
        if path.name in ['.env', 'accounting.sqlite3'] or 'receipts' in relative.parts:
            raise ValueError('Unsafe member in follow-up publication')
        result.append(path)
    return sorted(result)


def publish():
    if not study.complete(study.REPORT / 'integrated'): raise ValueError('Completed validated integrated report required')
    for manifest in study.REPORT.rglob('manifest.json'):
        study.complete(manifest.parent)
    study.prior.verify(json.loads((study.OUTPUT / 'source_hashes.json').read_text()))
    archive = study.ROOT / 'inputs/v6_followup_20261208_outputs.tar.gz'
    if not archive.exists():
        temporary = archive.with_suffix('.partial')
        with tarfile.open(temporary, 'w:gz', compresslevel=3) as bundle:
            for path in archive_members(study.OUTPUT):
                bundle.add(path, arcname=str(path.relative_to(study.ROOT)), recursive=False)
        temporary.replace(archive)
    if archive.stat().st_size > 1_900_000_000: raise ValueError('Archive exceeds safe LFS limit; leave local')
    def git(*args):
        return subprocess.run(['git', *args], cwd=study.prior.PROJECT, check=True, text=True, capture_output=True).stdout.strip()
    if git('branch', '--show-current') != 'main' or git('diff', '--cached', '--name-only'):
        raise ValueError('Require main and no unrelated staged changes')
    git('fetch', 'origin')
    if git('rev-parse', 'HEAD') != git('rev-parse', 'origin/main'): raise ValueError('History changed; no automatic reset/rebase')
    paths = [study.prior.PROJECT / '.gitattributes', study.ROOT / 'run_v6_followup.py', study.ROOT / 'configs/v6_followup.json',
        study.prior.PROJECT / 'docs/iscci_semantic_retraining/SCRATCHPAD.md',
        study.prior.PROJECT / 'docs/iscci_semantic_retraining/PRD_V6_FOLLOWUP.md',
        study.prior.PROJECT / 'docs/iscci_semantic_retraining/V6_FOLLOWUP.md']
    paths += list((study.ROOT / 'semantic_retraining').glob('v6_followup*.py'))
    paths += list((study.ROOT / 'tests').glob('test_v6_followup*.py'))
    git('add', *[str(p.relative_to(study.prior.PROJECT)) for p in paths])
    git('add', '-f', str(archive.relative_to(study.prior.PROJECT)), str(study.REPORT.relative_to(study.prior.PROJECT)))
    git('diff', '--cached', '--check')
    git('commit', '-m', 'Publish V6 semantic structure and cognitive recovery follow-up')
    commit = git('rev-parse', 'HEAD')
    try: git('push', 'origin', 'main')
    except BaseException:
        study.prior.io.atomic_json(study.OUTPUT / 'publication.json', dict(complete=False, commit=commit, push_pending=True))
        raise
    study.prior.io.atomic_json(study.OUTPUT / 'publication.json', dict(complete=True, commit=commit,
        no_credentials=True, no_live_ledger=True, public_model_weights_excluded=True, archive_sha256=study.prior.io.sha(archive)))
