"""Audited evaluation-only successor; retain original sources and trained states."""
from pathlib import Path
import shutil
import torch
from leuven_expansion import stage1_collection as io
from . import environment_interactions_study as study, causal_execution

REVISION = 'evaluation_resume_v2'


class RowwiseInference:
    """Keep float32 inference independent of the scorer's batch partitioning."""
    def __init__(self, wrapped):
        self.wrapped = wrapped

    def eval(self):
        self.wrapped.eval()
        return self

    def get_context_rep(self, support):
        with torch.no_grad():
            if not len(support):
                return self.wrapped.get_context_rep(support)
            return torch.cat([self.wrapped.get_context_rep(row[None]) for row in support])

    def get_ft_output(self, queries, context):
        if len(queries) != len(context):
            raise ValueError('Query/context batch mismatch')
        with torch.no_grad():
            if not len(queries):
                return self.wrapped.get_ft_output(queries, context)
            return torch.cat([self.wrapped.get_ft_output(q[None], c[None])
                              for q, c in zip(queries, context)])


def directory():
    return study.OUTPUT/'engineering_revisions'/REVISION


def snapshot():
    """Must run against the verified original before editing registered sources."""
    path = directory()/'snapshot.json'
    if path.exists():
        record = study.read(path)
        causal_execution._verify(record['parent_snapshot_hashes'])
        causal_execution._verify(record['retained_completed_output_hashes'])
        return record
    study.verify()
    folder = directory(); folder.mkdir(parents=True, exist_ok=True)
    active = study.active_code_registry_path()
    parent = study.read(active)
    original = study.read(study.OUTPUT/'code_registry.json')
    sources = [Path(p) for p in parent['files']] + [active]
    sources += [study.OUTPUT/name for name in ['code_registry.json', 'preflight.json',
                'source_registry.json', 'dependency_registry.json', 'resource_progress.json']
                if (study.OUTPUT/name).exists()]
    sources += list((study.OUTPUT/'workstreams').glob('*/status.json'))
    sources += list((study.OUTPUT/'logs').glob('*.log'))
    copied = dict(parent.get('parent_snapshot_hashes', {}))
    for i, source in enumerate(sorted(set(sources))):
        target = folder/'original_sources'/f'{i:03d}_{source.name}'
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied[str(target)] = io.sha(target)
    retained = {}
    for root in [study.OUTPUT, study.REPORT]:
        for marker in root.rglob('complete.json'):
            record = study.read(marker)
            causal_execution._verify(record.get('files', {}))
            retained.update(record.get('files', {}))
            retained[str(marker)] = io.sha(marker)
        for checkpoint in root.rglob('*.pt'):
            retained[str(checkpoint)] = io.sha(checkpoint)
    record = dict(engineering_revision=REVISION,
                  parent_code_registry_sha256=io.sha(study.OUTPUT/'code_registry.json'),
                  source_registry_sha256=io.sha(study.OUTPUT/'source_registry.json'),
                  dependency_registry_sha256=io.sha(study.OUTPUT/'dependency_registry.json'),
                  parent_snapshot_hashes=copied, retained_completed_output_hashes=retained,
                  parent_active_registry_path=str(active), parent_active_registry_sha256=io.sha(active),
                  original_files=original['files'], no_scientific_settings_changed=True)
    io.freeze(path, record)
    return record


def activate():
    record = study.read(directory()/'snapshot.json')
    gate = study.read(study.OUTPUT/'preflight.json')
    if not gate.get('passed') or not gate.get('validation_source_hashes'):
        raise ValueError('Passed source-bound preflight required for recovery')
    causal_execution._verify(gate['validation_source_hashes'])
    causal_execution._verify(record['parent_snapshot_hashes'])
    causal_execution._verify(record['retained_completed_output_hashes'])
    if io.sha(study.OUTPUT/'code_registry.json') != record['parent_code_registry_sha256']:
        raise ValueError('Original registry changed')
    parent = Path(record['parent_active_registry_path'])
    if parent != study.active_code_registry_path() or io.sha(parent) != record['parent_active_registry_sha256']:
        raise ValueError('Previous engineering revision changed')
    validation = directory()/'passed_preflight.json'
    io.freeze(validation, gate)
    value = dict(record, files=gate['validation_source_hashes'],
                 validation_record_path=str(validation), preflight_sha256=io.sha(validation))
    path = directory()/'code_registry.json'
    io.freeze(path, value)
    io.atomic_json(study.OUTPUT/'active_code_revision.json',
                   dict(path=str(path.relative_to(study.OUTPUT)), sha256=io.sha(path)))
    study.verify()
    return value


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=['snapshot', 'activate'])
    args = parser.parse_args()
    result = globals()[args.stage]()
    print(dict(stage=args.stage, complete=True,
               retained_files=len(result['retained_completed_output_hashes'])), flush=True)
