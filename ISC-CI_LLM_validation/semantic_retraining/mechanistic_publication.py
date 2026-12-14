"""Publish only completed verified studies, with bounded Git LFS objects."""
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tarfile
from leuven_expansion import stage1_collection as io
from . import mechanistic_study as study


def publish(push=False):
    marker = study.OUTPUT/'complete.json'
    if not marker.exists() or not study.read(marker).get('complete'):
        raise ValueError('Scientific completion required before publication')
    study.verify(); manifest = study.read(study.REPORT/'reproducibility_manifest.json')
    for key in ['source_hashes', 'code_hashes', 'report_hashes']:
        study.causal_execution._verify(manifest[key])
    from .environment_interactions_publication import publication_files
    from .unified_publication import partition
    files = publication_files(study.OUTPUT, study.REPORT)
    members = {str(p.relative_to(study.ROOT)): io.sha(p) for p in files}; archives = []
    secret = re.compile(rb'(?:sk-[A-Za-z0-9_-]{20,}|github_pat_[A-Za-z0-9_]{30,}|gh[pousr]_[A-Za-z0-9]{30,})')
    for p in files:
        if p.suffix in ['.json', '.md', '.txt', '.csv', '.html', '.log'] and secret.search(p.read_bytes()):
            raise ValueError('Potential credential in scientific publication')
    for i, group in enumerate(partition([(p, p.stat().st_size) for p in files], 900_000_000), 1):
        path = study.ROOT/'inputs'/f'mechanistic_foundations_v1_outputs.part{i:02d}.tar.gz'
        if not path.exists():
            temporary = path.with_suffix('.partial')
            with tarfile.open(temporary, 'w:gz', compresslevel=3) as bundle:
                for p in group:
                    bundle.add(p, arcname=str(p.relative_to(study.ROOT)), recursive=False)
            temporary.replace(path)
        with tarfile.open(path, 'r:gz') as bundle:
            if set(bundle.getnames()) != {str(p.relative_to(study.ROOT)) for p in group}:
                raise ValueError('Scientific archive member mismatch')
            for member in bundle:
                if not member.isfile():
                    raise ValueError('Nonregular archive member')
                with bundle.extractfile(member) as data:
                    digest = hashlib.file_digest(data, 'sha256').hexdigest()
                if digest != members[member.name]:
                    raise ValueError('Scientific archive content mismatch')
        if path.stat().st_size > 1_900_000_000:
            raise ValueError('Git LFS object safety limit exceeded')
        archives.append(dict(path=str(path.relative_to(study.ROOT)), sha256=io.sha(path), bytes=path.stat().st_size))
    record = study.ROOT/'inputs/mechanistic_foundations_v1_publication_manifest.json'
    io.freeze(record, dict(complete=True, archives=archives, members=members,
                          all_completion_bound_artifacts_included=True, reference_commit=study.config()['reference_commit']))
    if not push:
        return archives
    repo = study.ROOT.parent; env = os.environ.copy()
    env['GIT_SSH_COMMAND'] = 'ssh -o ServerAliveInterval=30 -o ServerAliveCountMax=10'
    def git(*args):
        return subprocess.run(['git', *args], cwd=repo, env=env, capture_output=True, text=True, check=True).stdout.strip()
    if git('branch', '--show-current') != 'main':
        raise ValueError('Publication requires main')
    if subprocess.run(['git', 'diff', '--cached', '--quiet'], cwd=repo).returncode:
        raise ValueError('Preexisting staged changes; refusing automatic commit')
    subprocess.run(['git', 'merge-base', '--is-ancestor', study.config()['reference_commit'], 'HEAD'], cwd=repo, check=True)
    paths = [Path(p) for p in study.read(study.active_code_registry_path())['files']]+list(study.DOC.glob('*.md'))
    paths += [repo/'docs/iscci_semantic_retraining/SCRATCHPAD.md', record]
    paths += [study.ROOT/a['path'] for a in archives]
    large = paths[-len(archives):]+[p for p in study.REPORT.rglob('*') if p.is_file() and p.stat().st_size >= 40_000_000]
    for p in large:
        git('lfs', 'track', str(p.relative_to(repo)))
    git('add', '--', *map(lambda p: str(p.relative_to(repo)), paths), '.gitattributes')
    git('add', '-f', '--', str(study.REPORT.relative_to(repo)))
    if large:
        git('add', '--renormalize', '-f', '--', *[str(p.relative_to(repo)) for p in large])
    # Historical immutable report bytes can include an extra final blank line.
    git('-c', 'core.whitespace=-blank-at-eof', 'diff', '--cached', '--check')
    for path in large:
        content = subprocess.run(['git', 'show', ':'+str(path.relative_to(repo))], cwd=repo, capture_output=True, check=True).stdout
        if not content.startswith(b'version https://git-lfs.github.com/spec/v1\n'):
            raise ValueError('Large staged output is not an LFS pointer: '+str(path))
    if subprocess.run(['git', 'diff', '--cached', '--quiet'], cwd=repo).returncode:
        git('commit', '-m', 'Complete ISC-CI mechanistic foundations study')
    git('push', 'origin', 'main'); head = git('rev-parse', 'HEAD')
    if git('ls-remote', 'origin', 'refs/heads/main').split()[0] != head:
        raise ValueError('Remote publication verification failed')
    io.atomic_json(study.OUTPUT/'publication_complete.json', dict(pushed=True, commit=head, archives=archives))
    print('Published '+head, flush=True)
    return archives
