"""Manifest-gated mechanistic study; independent workers, one active neural fit."""
import argparse
import importlib
import importlib.metadata
import os
import resource
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from leuven_expansion import stage1_collection as io
from . import mechanistic_study as study

MODULES = dict(A='semantic', B='noise', C='context', D='integration', E='predictions')


def module(name):
    return importlib.import_module('.mechanistic_'+MODULES[name], __package__)


def resource_forecast(isc_epoch_seconds, readout_pass_seconds, nested_probe_seconds,
                      new_isc=120, new_readouts=392, probes=720, ci_epoch_seconds=.25):
    pieces = dict(primary_isc_seconds=new_isc*40*isc_epoch_seconds,
        primary_readout_seconds=new_readouts*80*readout_pass_seconds,
        primary_probe_seconds=probes*nested_probe_seconds,
        readout_sensitivity_seconds=32*80*readout_pass_seconds,
        conditional_isc_seconds=52*40*isc_epoch_seconds,
        conditional_ci_seconds=16*400*ci_epoch_seconds,
        conditional_readout_seconds=40*80*readout_pass_seconds,
        conditional_probe_seconds=(288+240)*nested_probe_seconds,
        linear_trajectory_seconds=240*nested_probe_seconds/10,
        analysis_reserve_seconds=3*3600)
    expected = sum(pieces.values())
    return dict(**pieces, expected_total_cpu_seconds=expected,
        conservative_total_cpu_seconds=2*expected, conditional_representations_included=True,
        includes_capacity_sensitivity_and_conditional_maxima=True,
        prediction='prefix extrapolation, not a guarantee; cumulative accounting remains binding')


def preflight():
    study.initialize(); sources = {str(p): io.sha(p) for p in study.source_files()}
    patterns = ['test_mechanistic_*.py', 'test_environment_interactions_*.py', 'test_hybrid_improvements_*.py',
                'test_foundations_*.py', 'test_causal_*.py', 'test_experience_math.py',
                'test_experience_pipeline.py', 'test_capacity_exposure.py', 'test_unified_training.py']
    files = sorted({p for pattern in patterns for p in (study.ROOT/'tests').glob(pattern)})
    command = [sys.executable, '-m', 'pytest', '-q', *map(str, files)]
    children_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    started = time.monotonic(); result = subprocess.run(command, capture_output=True, text=True)
    children_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    child_cpu = children_after.ru_utime+children_after.ru_stime-children_before.ru_utime-children_before.ru_stime
    study.charge_subprocess_cpu(child_cpu, 'mechanistic full old/new preflight')
    changed = [p for p, h in sources.items() if not Path(p).exists() or io.sha(Path(p)) != h]
    record = dict(passed=result.returncode == 0 and not changed, returncode=result.returncode,
        stdout=result.stdout, stderr=result.stderr, command=command, validation_source_hashes=sources,
        source_changes=changed, elapsed_seconds=time.monotonic()-started, subprocess_cpu_seconds=child_cpu)
    io.atomic_json(study.OUTPUT/'preflight.json', record)
    archive = study.OUTPUT/'validation/preflight'/f'{study.identity(sources)}.json'
    if not archive.exists():
        io.freeze(archive, record)
    if not record['passed']:
        raise ValueError('Preflight failed; inspect preflight.json')
    study.budget(); return record


def prepare():
    study.initialize(); a = module('A').prepare(); b = module('B').prepare()
    from .mechanistic_nonmonotonicity import prepare as c_prepare
    c = c_prepare(); probes = module('A').probe_jobs(a); c_jobs = module('C').readout_jobs()
    record = dict(primary_isc_jobs=a['jobs'], primary_isc_fits=a['new_native_fits'],
        native_reuses=a['reused_native_fits'], probe_jobs=probes, primary_nested_probes=len(probes),
        B_readout_jobs=b['jobs'], C_readout_jobs=c_jobs,
        primary_readout_fits=len(b['jobs'])+len(c_jobs),
        optimization_sensitivities=sum(j['budget_sensitivity'] for j in b['jobs']),
        conditional_maximum_isc=52, conditional_maximum_ci=16, conditional_maximum_readouts=40,
        no_reference_training=True, source_matrix_and_checkpoint_hashes_frozen=True,
        original_nonmonotonicity_items=c['common_items'], original_total_items=c['original_full_items'])
    io.freeze(study.OUTPUT/'fit_manifest.json', record)
    return record


def profile():
    path = study.OUTPUT/'profile_gate.json'
    if path.exists():
        record = study.read(path)
        if not record['passed']:
            raise ValueError('Measured full-scope forecast exceeds existing resources; do not launch sweep')
        return record
    study.require_training_gate(); manifest = prepare(); a, b = module('A'), module('B'); measurements = []
    for env in study.config()['primary_environments']:
        job = next(j for j in a.jobs() if j['environment'] == env and j['condition'] == 'R1_semantic_only' and j['seed'] == 0 and j['scope'] == 'full')
        a.fit_job(job, epochs=1)
        measured = study.read(Path(job['directory'])/'profile.json')
        measurements.append(dict(environment=env, kind='ISC_epoch', seconds=measured['actual_epoch1_cpu_seconds']))
        job = next(j for j in b.jobs() if j['environment'] == env and j['family'] == 'N3' and j['level'] == 1 and j['corruption_draw'] == 0 and j['seed'] == 0 and j['posterior'] == 'learned')
        measured = b.fit_job(job, profile_only=True)
        measurements.append(dict(environment=env, kind='readout_pass', seconds=measured['actual_pass1_cpu_seconds']))
        for decoder in ['linear', 'logistic', 'nonlinear']:
            job = next(j for j in manifest['probe_jobs'] if j['environment'] == env and j['condition'] == 'R0' and j['seed'] == 0 and j['scope'] == 'full' and j['target_partition'] == 'stratified_draw0' and j['decoder'] == decoder)
            target = study.OUTPUT/'profile_measurements'/f'{env}_{decoder}.json'
            if target.exists():
                measurement = study.read(target)
            else:
                dest = study.OUTPUT/'A/probes'/job['id']/job['target_partition']/decoder
                if (dest/'complete.json').exists():
                    raise ValueError('Completed probe lacks measured timing; refusing fabricated profile')
                start = time.process_time(); a.decode_one(job, decoder, job['target_partition'])
                measurement = dict(environment=env, kind='nested_probe_'+decoder, seconds=time.process_time()-start)
                io.freeze(target, measurement)
            measurements.append(measurement)
    rates = {kind: max(r['seconds'] for r in measurements if r['kind'] == kind)
             for kind in ['ISC_epoch', 'readout_pass', 'nested_probe_linear', 'nested_probe_logistic', 'nested_probe_nonlinear']}
    # Count the actual equal-family plan; do not extrapolate every probe as linear.
    rate = sum(rates['nested_probe_'+d] for d in ['linear', 'logistic', 'nonlinear'])/3
    forecast = resource_forecast(rates['ISC_epoch'], rates['readout_pass'], rate, probes=len(manifest['probe_jobs']))
    snapshot = study.budget(); limits = study.config()['resource_limits']
    # Explicit size estimate includes both semantic optimizer snapshots, all noisy
    # query predictions, corruption matrices, conditional checkpoints and reports.
    semantic_bytes = 0
    for job in manifest['primary_isc_jobs']:
        if not job['reuse']:
            data, _ = a.dataset_for(job)
            outputs = len(data.feature_ids); objects = len(data.object_ids)
            parameters = objects*64+36*16+80*128+192*outputs+outputs
            semantic_bytes += parameters*4*10+objects*64*4*7
    estimated_bytes = semantic_bytes*1.45+7_000_000_000
    passed = (snapshot['cpu_seconds']+forecast['conservative_total_cpu_seconds'] <= limits['cpu_hours']*3600 and
              snapshot['disk_bytes']+estimated_bytes <= limits['disk_bytes'] and
              estimated_bytes < shutil.disk_usage(study.OUTPUT).free and snapshot['peak_rss_bytes'] < limits['rss_bytes'])
    record = dict(passed=bool(passed), measurements=measurements, forecast=forecast,
        estimated_additional_output_bytes=estimated_bytes, resource_snapshot=snapshot,
        prefixes_and_completed_probes_retained=True, no_scientific_settings_shortened=True,
        resource_limits=limits, gate='full prespecified maxima plus analysis reserve; per-fit and cumulative limits still mandatory')
    io.freeze(path, record)
    if not passed:
        raise ValueError('Measured full-scope forecast exceeds existing resources; partial work retained')
    return record


def workstream(name, allow_training=False):
    folder = study.OUTPUT/'workstreams'/name; folder.mkdir(parents=True, exist_ok=True)
    try:
        study.verify(); study.budget()
        if study.done(folder):
            return True
        if allow_training and not study.read(study.OUTPUT/'profile_gate.json')['passed']:
            raise ValueError('Passed resource profile required')
        io.atomic_json(folder/'status.json', dict(stage='running', complete=False, allow_training=allow_training))
        result = module(name).run(allow_training=allow_training)
        complete = bool(result and result.get('complete'))
        io.atomic_json(folder/'status.json', dict(stage='complete' if complete else 'offline_complete', complete=complete, result=result))
        if complete:
            io.freeze(folder/'result.json', result); study.finish(folder, workstream=name)
        return True
    except Exception as exc:
        io.atomic_json(folder/'status.json', dict(stage='failed', complete=False, error=repr(exc)))
        traceback.print_exc(); return False


def require_workstreams():
    for name in MODULES:
        folder = study.OUTPUT/'workstreams'/name
        if not (folder/'result.json').exists() or not study.done(folder) or not study.read(folder/'result.json').get('complete'):
            raise ValueError('Incomplete scientific workstream '+name)


def finalize():
    require_workstreams(); study.verify()
    from .mechanistic_behavior import run as behavior
    from .mechanistic_reporting import reports
    behavior(); reports()
    for marker in study.OUTPUT.rglob('complete.json'):
        study.causal_execution._verify(study.read(marker).get('files', {}))
    for path in study.OUTPUT.rglob('scorer_parity.csv'):
        import pandas as pd
        if not pd.read_csv(path).passed.all():
            raise ValueError('Original scorer parity failed: '+str(path))
    figures = study.read(study.REPORT/'figure_manifest.json')
    if len(figures) != 12 or not all(f['nonblank'] for f in figures):
        raise ValueError('Twelve validated figures required')
    for figure in figures:
        study.causal_execution._verify(figure['files'])
    active = study.active_code_registry_path(); code = study.read(active)
    record = dict(complete=True, source_hashes=study.read(study.OUTPUT/'source_registry.json')['sources'],
        code_hashes=code['files'], active_code_registry=str(active), active_code_registry_sha256=io.sha(active),
        engineering_revision=code.get('engineering_revision'), parent_snapshot_hashes=code.get('parent_snapshot_hashes', {}),
        report_hashes={str(p): io.sha(p) for p in study.REPORT.rglob('*') if p.is_file() and p.name != 'reproducibility_manifest.json'},
        resource_snapshot=study.budget(), no_paid_calls=True, no_reference_retraining=True,
        packages={p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'scipy', 'torch', 'scikit-learn', 'matplotlib']})
    io.freeze(study.REPORT/'reproducibility_manifest.json', record)
    io.freeze(study.OUTPUT/'complete.json', dict(complete=True, manifest_sha256=io.sha(study.REPORT/'reproducibility_manifest.json')))


def run(publish_when_complete=False):
    from run_v6_training import job_batch
    with io.lock(study.OUTPUT/'coordinator_lock'):
        if (study.OUTPUT/'complete.json').exists():
            study.verify()
            for key in ['source_hashes', 'code_hashes', 'report_hashes']:
                study.causal_execution._verify(study.read(study.REPORT/'reproducibility_manifest.json')[key])
            if publish_when_complete:
                publish(True)
            return
        prepare(); preflight(); study.freeze_code()
        # All independent workstreams begin with offline evidence before fitting.
        from .mechanistic_nonmonotonicity import offline
        module('A').audit_existing(); offline()
        for ref in module('B').prepare()['references']:
            module('B').bank(ref)
        module('C').precision_audit(); profile()
        command = lambda n: [sys.executable, str(study.ROOT/'run_mechanistic_foundations.py'),
                              '--stage', 'workstream', '--workstream', n, '--allow-training', '--independent-worker']
        job_batch([command(n) for n in ['A', 'B', 'C']], 2, study.OUTPUT, 'independent_ABC')
        for name in ['A', 'B', 'C']:
            if not (study.OUTPUT/'workstreams'/name/'result.json').exists():
                raise ValueError('Primary workstream incomplete: '+name)
        for name in ['D', 'E']:
            if not workstream(name, True):
                raise ValueError('Integrated/prediction workstream incomplete: '+name)
        finalize()
        io.atomic_json(study.OUTPUT/'status.json', dict(complete=True, stage='complete', publication_pending=True))
        if publish_when_complete:
            publish(True)


def status():
    result = dict(complete=(study.OUTPUT/'complete.json').exists(),
        workstreams={n: study.read(p) if (p := study.OUTPUT/'workstreams'/n/'status.json').exists()
                     else dict(stage='not_started', complete=False) for n in MODULES},
        resources=study.read(p) if (p := study.OUTPUT/'resource_progress.json').exists() else None)
    path = study.OUTPUT/'fit_manifest.json'
    if path.exists():
        manifest = study.read(path)
        result['primary_fit_progress'] = {
            label: dict(completed_markers=sum((Path(j['directory'])/'complete.json').exists() for j in jobs), total=len(jobs))
            for label, jobs in [('new_ISC', [j for j in manifest['primary_isc_jobs'] if not j['reuse']]),
                                ('B_readouts', manifest['B_readout_jobs']), ('C_readouts', manifest['C_readout_jobs'])]}
    print(__import__('json').dumps(result), flush=True); return result


def launch(publish_when_complete=False):
    study.OUTPUT.mkdir(parents=True, exist_ok=True)
    with io.lock(study.OUTPUT/'coordinator_lock'):
        pass
    env = os.environ.copy(); env.update(PYTHONPATH=str(study.ROOT)+os.pathsep+str(study.ROOT.parent),
        OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        MPLCONFIGDIR='/tmp/iscci-mechanistic-matplotlib')
    command = [sys.executable, str(study.ROOT/'run_mechanistic_foundations.py'), '--stage', 'run']
    if publish_when_complete:
        command.append('--publish-on-complete')
    if Path('/usr/bin/caffeinate').exists():
        command = ['/usr/bin/caffeinate', '-i']+command
    with (study.OUTPUT/'coordinator.log').open('ab', buffering=0) as log:
        child = subprocess.Popen(command, env=env, cwd=study.ROOT.parent, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    io.atomic_json(study.OUTPUT/'coordinator_pid.json', dict(pid=child.pid, command=command))
    time.sleep(2)
    if child.poll() is not None:
        raise ValueError('Coordinator stopped; inspect coordinator.log')
    print(dict(pid=child.pid, log=str(study.OUTPUT/'coordinator.log')), flush=True)


def publish(push=False):
    from .mechanistic_publication import publish as publisher
    return publisher(push)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=['prepare', 'preflight', 'profile', 'run', 'launch', 'workstream', 'finalize', 'status', 'publish'])
    parser.add_argument('--workstream', choices=MODULES); parser.add_argument('--allow-training', action='store_true')
    parser.add_argument('--independent-worker', action='store_true', help='Record a worker failure and let other independent workers finish; parent verifies all result markers')
    parser.add_argument('--publish-on-complete', action='store_true'); args = parser.parse_args()
    try:
        if args.stage == 'workstream':
            if not args.workstream:
                parser.error('--workstream required')
            if not workstream(args.workstream, args.allow_training) and not args.independent_worker:
                raise SystemExit(1)
        elif args.stage in ['run', 'launch']:
            globals()[args.stage](publish_when_complete=args.publish_on_complete)
        elif args.stage == 'publish':
            publish(True)
        else:
            globals()[args.stage]()
    except Exception as exc:
        io.atomic_json(study.OUTPUT/'status.json', dict(complete=False, stage=args.stage, error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
