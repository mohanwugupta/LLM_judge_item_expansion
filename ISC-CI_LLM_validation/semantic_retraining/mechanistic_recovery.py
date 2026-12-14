"""Audited summary-repair successor; preserve the original registry and results."""
from pathlib import Path
import shutil
import time
from leuven_expansion import stage1_collection as io
from . import mechanistic_study as study

REVISION = 'summary_resume_v2'


def directory():
    return study.OUTPUT/'engineering_revisions'/REVISION


def _active():
    resolver = getattr(study, 'active_code_registry_path', lambda: study.OUTPUT/'code_registry.json')
    return resolver()


def snapshot():
    """Run after stopping workers and before editing their registered sources."""
    path = directory()/'snapshot.json'
    if path.exists():
        record = study.read(path)
        study.causal_execution._verify(record['parent_snapshot_hashes'])
        study.causal_execution._verify(record['retained_completed_output_hashes'])
        return record
    with io.lock(study.OUTPUT/'coordinator_lock'), io.lock(study.OUTPUT/'training_lock'):
        study.verify(); active = _active(); parent = study.read(active)
        progress = study.OUTPUT/'resource_progress.json'
        # One-thread worker CPU between its last accounting call and termination
        # is bounded by this wall interval; over-count rather than erase liability.
        unaccounted_upper = max(0., time.time()-progress.stat().st_mtime)
        study.charge_subprocess_cpu(unaccounted_upper, 'conservative worker-stop accounting upper bound')
        resource = study.read(progress)
        sources = [Path(p) for p in parent['files']]+[active]
        sources += [study.OUTPUT/name for name in ['code_registry.json', 'preflight.json',
            'source_registry.json', 'profile_gate.json', 'resource_progress.json',
            'subprocess_cpu_ledger.json', 'coordinator_pid.json', 'coordinator.log', 'status.json']
            if (study.OUTPUT/name).exists()]
        sources += list((study.OUTPUT/'workstreams').glob('*/status.json'))
        sources += list((study.OUTPUT/'logs').glob('*.log'))
        copied = dict(parent.get('parent_snapshot_hashes', {}))
        for i, source in enumerate(sorted(set(sources))):
            target = directory()/'original_sources'/f'{i:03d}_{source.name}'
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target); copied[str(target)] = io.sha(target)
        retained = {}; prefixes = {}
        for root in [study.OUTPUT, study.REPORT]:
            for marker in root.rglob('complete.json'):
                record = study.read(marker)
                study.causal_execution._verify(record.get('files', {}))
                retained.update(record.get('files', {})); retained[str(marker)] = io.sha(marker)
            for checkpoint in root.rglob('*.pt'):
                if str(checkpoint) not in retained:
                    prefixes[str(checkpoint)] = io.sha(checkpoint)
        record = dict(engineering_revision=REVISION,
            parent_code_registry_sha256=io.sha(study.OUTPUT/'code_registry.json'),
            parent_active_registry_path=str(active), parent_active_registry_sha256=io.sha(active),
            source_registry_sha256=io.sha(study.OUTPUT/'source_registry.json'),
            parent_snapshot_hashes=copied, retained_completed_output_hashes=retained,
            resumable_prefix_hashes_at_activation=prefixes, resource_before_repair=resource,
            no_scientific_settings_changed=True,
            repair='duplicate bootstrap model_seeds summary metadata; no changes to estimands or training')
        io.freeze(path, record)
    return record


def activate():
    """Activate only after current-source regression and preservation validation."""
    record = study.read(directory()/'snapshot.json'); gate = study.read(study.OUTPUT/'preflight.json')
    if not gate.get('passed') or not gate.get('validation_source_hashes'):
        raise ValueError('Passed source-bound preflight required for recovery')
    study.causal_execution._verify(gate['validation_source_hashes'])
    study.causal_execution._verify(record['parent_snapshot_hashes'])
    study.causal_execution._verify(record['retained_completed_output_hashes'])
    study.causal_execution._verify(record['resumable_prefix_hashes_at_activation'])
    if io.sha(study.OUTPUT/'code_registry.json') != record['parent_code_registry_sha256']:
        raise ValueError('Original code registry changed')
    if io.sha(study.OUTPUT/'source_registry.json') != record['source_registry_sha256']:
        raise ValueError('Scientific source registry changed')
    if _active() != Path(record['parent_active_registry_path']) or io.sha(_active()) != record['parent_active_registry_sha256']:
        raise ValueError('Parent active registry changed')
    progress = study.read(study.OUTPUT/'resource_progress.json')
    if progress['cpu_seconds'] < record['resource_before_repair']['cpu_seconds']:
        raise ValueError('Resource accounting was reset')
    validation = directory()/'passed_preflight.json'; io.freeze(validation, gate)
    value = dict(record, files=gate['validation_source_hashes'],
        validation_record_path=str(validation), preflight_sha256=io.sha(validation))
    path = directory()/'code_registry.json'; io.freeze(path, value)
    io.atomic_json(study.OUTPUT/'active_code_revision.json',
        dict(path=str(path.relative_to(study.OUTPUT)), sha256=io.sha(path)))
    study.verify(); return value


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=['snapshot', 'activate'])
    args = parser.parse_args(); record = globals()[args.stage]()
    print(dict(stage=args.stage, engineering_revision=REVISION,
               preserved_completed_files=len(record['retained_completed_output_hashes'])), flush=True)
