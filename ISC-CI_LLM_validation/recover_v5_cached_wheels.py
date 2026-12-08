#!/usr/bin/env python3
"""Recover pinned dependency wheels from the local pip cache, without networking."""
import argparse
import email
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

from packaging.tags import sys_tags


def recover(cache,wheelhouse,requirements):
    pins={}
    for line in Path(requirements).read_text().splitlines():
        if line.strip() and not line.startswith('#'):
            name,version=line.split('==');pins[name.lower().replace('_','-')]=version
    supported={str(t) for t in sys_tags()};found={};wheelhouse=Path(wheelhouse)
    wheelhouse.mkdir(parents=True,exist_ok=True)
    for path in Path(cache).rglob('*.body'):
        try:
            with zipfile.ZipFile(path) as archive:
                meta=next((n for n in archive.namelist() if n.endswith('.dist-info/METADATA')),None)
                if not meta:continue
                fields=email.message_from_bytes(archive.read(meta));name=fields['Name'].lower().replace('_','-')
                if pins.get(name)!=fields['Version']:continue
                tags=email.message_from_bytes(archive.read(meta.rsplit('/',1)[0]+'/WHEEL')).get_all('Tag')
                tag=next((t for t in tags if t in supported),None)
                if tag is None:continue
                filename=f'{name.replace("-","_")}-{fields["Version"]}-{tag}.whl';target=wheelhouse/filename
                digest=hashlib.sha256(path.read_bytes()).hexdigest()
                if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()!=digest:raise ValueError('Existing wheel differs: '+filename)
                if not target.exists():shutil.copyfile(path,target)
                found[name]=dict(package=name,version=fields['Version'],file=filename,sha256=digest,cached_source=str(path))
        except (zipfile.BadZipFile,KeyError):continue
    missing=set(pins)-set(found)
    if missing:raise ValueError('Required wheels absent from local cache: '+str(sorted(missing)))
    (wheelhouse/'offline_recovery_manifest.json').write_text(json.dumps(list(found.values()),indent=2)+'\n')
    print(f'Recovered{len(found)} pinned cached wheels; no downloads or installation performed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,default=Path.home()/'Library/Caches/pip/http-v2')
    parser.add_argument('--wheelhouse',type=Path,default=Path('/private/tmp/iscci-v5-wheelhouse-20261207'))
    args=parser.parse_args();recover(args.cache,args.wheelhouse,Path(__file__).parent/'requirements-v5-offline.txt')
