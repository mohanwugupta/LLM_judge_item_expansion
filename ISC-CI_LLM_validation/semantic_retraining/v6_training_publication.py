"""Publish only completed V6 modeling results; never archive credentials or ledgers."""
import json
from pathlib import Path
import subprocess
import tarfile

from . import v6_training as study


def archive_members(output):
    result=[]
    for path in Path(output).rglob('*'):
        if not path.is_file() or path.name.startswith('.') or path.suffix in ['.log','.tmp']:continue
        relative=path.relative_to(output)
        if relative.parts[0]=='stage2' and any(part.startswith('epoch_') for part in relative.parts):continue
        if path.name in ['.env','accounting.sqlite3'] or path.suffix=='.key':raise ValueError('Unsafe publication member')
        result.append(path)
    return sorted(result)


def git(*args):
    return subprocess.run(['git',*args],cwd=study.PROJECT,check=True,capture_output=True,text=True).stdout.strip()


def run():
    output,report=study.locations();consolidated=report.with_name(report.name+'_consolidated_v1')
    for path in [report/'manifest.json',consolidated/'manifest.json']:
        record=json.loads(path.read_text())
        if not record['complete']:raise ValueError('Cannot publish incomplete scientific results')
        study.verify({**record.get('sources',{}),**record['files']})
    study.verify(json.loads((output/'source_hashes.json').read_text()))
    for c in study.config()['conditions']:
        for seed in range(4):
            if not (output/'stage1'/c/f'seed_{seed}/complete.json').exists():raise ValueError('Missing ISC checkpoint')
            for minimum in [4,1]:
                if not (output/'stage2'/f'{c}_min{minimum}'/f'seed_{seed}/complete.json').exists():raise ValueError('Missing ISC-CI checkpoint')
    archive=study.ROOT/'inputs/v6_full_pipeline_20261208_outputs.tar.gz'
    if not archive.exists():
        partial=archive.with_suffix('.partial')
        with tarfile.open(partial,'w:gz',compresslevel=3) as bundle:
            for path in archive_members(output):bundle.add(path,arcname=str(path.relative_to(study.ROOT)),recursive=False)
        partial.replace(archive)
    if archive.stat().st_size>1_900_000_000:raise ValueError('Publication archive exceeds safe per-file LFS limit; leave results local')
    if git('branch','--show-current')!='main':raise ValueError('Publication requires main; no automatic branch switching')
    if git('diff','--cached','--name-only'):raise ValueError('Existing staged user changes; publication left pending')
    git('fetch','origin')
    if git('rev-parse','HEAD')!=git('rev-parse','origin/main'):raise ValueError('Remote/local history changed; no rebase,stash or reset authorized')
    files=[study.PROJECT/'.gitattributes',study.PROJECT/'docs/iscci_semantic_retraining/SCRATCHPAD.md',
        study.PROJECT/'docs/iscci_semantic_retraining/V6_FULL_PIPELINE.md',study.PROJECT/'docs/iscci_semantic_retraining/PRD_V6_K10_FULL_PIPELINE.md',
        study.CONFIG,study.ROOT/'run_v6_training.py',study.ROOT/'run_v6_full_study.py']
    files += sorted((study.ROOT/'semantic_retraining').glob('v6_training*.py'))
    files += sorted((study.ROOT/'tests').glob('test_v6_training*.py'))
    git('add',*[str(p.relative_to(study.PROJECT)) for p in files])
    git('add','-f',str(archive.relative_to(study.PROJECT)),str(report.relative_to(study.PROJECT)),str(consolidated.relative_to(study.PROJECT)))
    git('diff','--cached','--check')
    git('commit','-m','Publish full V6 ISC40 to ISC-CI400 training and human evaluation')
    commit=git('rev-parse','HEAD')
    try:git('push','origin','main')
    except BaseException:
        study.io.atomic_json(output/'publication.json',dict(complete=False,local_commit=commit,push_pending=True));raise
    study.io.atomic_json(output/'publication.json',dict(complete=True,commit=commit,branch='main',archive_sha256=study.io.sha(archive),
        no_live_ledger=True,no_credentials=True,intermediate_ci_optimizer_states_remain_local=True))
    print('Published V6 study:',commit,flush=True)


if __name__=='__main__':run()
