"""Offline-only completion, preservation and publication gates for Phase0/1.1."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import subprocess
import sys
import tarfile

from leuven_expansion import stage1_collection as io
from . import characterization_data as data


def validate_scope(record):
    expected = dict(new_cognitive_fits=0, provider_calls=0, next_experiments_authorized=False,
                    named_feature_sources=7, common_objects=228, matched_objects=277)
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError('Phase0/1.1 scope or domain gate failed')


def publication_member(relative):
    parts = Path(relative).parts
    if '..' in parts or 'views_initial_diagnostic' in parts or '__pycache__' in parts: return False
    name = parts[-1].lower() if parts else ''
    return not (name.startswith('.env') or '.sqlite' in name or name.endswith(('_lock', '.lock', '.log', '.tmp', '.pyc', '.partial')))


def preflight():
    output, _ = data.locations()
    tests = sorted((data.ROOT/'tests').glob('test_semantic_characterization_*.py'))
    tests += [data.ROOT/'tests'/f'test_unified_{name}.py' for name in ['evaluation', 'reporting', 'registry', 'expansion', 'publication']]
    command = [sys.executable, '-m', 'pytest', '-q']+[str(p) for p in tests]
    result = subprocess.run(command, capture_output=True, text=True)
    record = dict(passed=result.returncode == 0, test_command=command, returncode=result.returncode,
                  stdout=result.stdout, stderr=result.stderr, no_provider_calls=True, no_training=True)
    io.atomic_json(output/'preflight.json', record)
    print(json.dumps(record), flush=True)
    if not record['passed']: raise ValueError('Offline tests failed')


def finalize():
    output, report = data.locations(); registry = data.prepare(); validate_scope(registry)
    if not json.loads((output/'preflight.json').read_text())['passed']: raise ValueError('Preflight required')
    if not json.loads((output/'measurements_complete.json').read_text())['complete']: raise ValueError('Measurements required')
    verify = data.previous.previous.previous.verify
    sources = json.loads((output/'source_hashes.json').read_text()); verify(sources)
    previous = data.previous.locations()[0]
    preservation = json.loads((previous/'evaluation_checkpoint_hashes.json').read_text()); verify(preservation)
    for plan in registry['views']:
        folder = report/'views'/(plan['reuse_analysis'] or plan['id'])
        verify(json.loads((folder/'complete.json').read_text())['files'])
    figures = json.loads((report/'figure_manifest.json').read_text())
    for item in figures:
        verify({item['figure']: item['figure_sha256'], item['source_table']: item['source_sha256']})
    import pandas as pd
    contrasts = pd.read_csv(report/'observation_behavior_contrasts.csv')
    if contrasts.empty or contrasts.comparison.nunique() != 3:
        raise ValueError('Three saved behavioral comparisons with nonempty figure sources required')
    required = ['RESULTS.md', 'THEORETICAL_SYNTHESIS.md', 'COMPETING_EXPLANATIONS.md',
                'PROPOSED_INTERVENTIONS.md', 'LITERATURE_REVIEW.md', 'evidence_table.csv']
    if not all((report/p).is_file() for p in required): raise ValueError('Missing synthesis deliverable')
    scientific = sorted((data.ROOT/'semantic_retraining').glob('characterization_*.py'))
    scientific += sorted((data.ROOT/'tests').glob('test_semantic_characterization_*.py'))
    scientific += [data.CONFIG, data.SPEC]
    packages = {}
    for name in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'pytest']:
        packages[name] = importlib.metadata.version(name)
    hashes = {str(p.relative_to(data.ROOT)): io.sha(p) for p in report.rglob('*')
              if p.is_file() and publication_member(p.relative_to(report)) and p.name != 'reproducibility_manifest.json'}
    record = dict(complete=True, authorized_experiments=['Phase0', '1.1'], reference_commit=data.config()['reference_commit'],
        new_cognitive_fits=0, provider_calls=0, next_experiments_run=False,
        python=sys.version, platform=platform.platform(), packages=packages,
        scientific_sources={str(p.relative_to(data.ROOT.parent)): io.sha(p) for p in scientific},
        input_hashes=sources, preserved_checkpoint_hashes=preservation, preserved_checkpoint_count=len(preservation),
        report_hashes=hashes, source_views=len(registry['views']), unique_active_analyses=len({p['reuse_analysis'] or p['id'] for p in registry['views']}),
        figures_with_source_tables=len(figures),
        notes=['One randomized matrix; network seeds are not environments.',
               'Initial metadata/calibration diagnostics retained locally; corrections preserved in artifact records.',
               'Raw original task-number dictionary is unavailable; no invented semantic typing.',
               'No new behavioral evaluations; all behavioral and neural-geometry results reused.'])
    io.freeze(report/'reproducibility_manifest.json', record)
    io.atomic_json(output/'status.json', dict(complete=True, stage='Phase0_and_Experiment1.1_complete', new_cognitive_fits=0, provider_calls=0))
    print(json.dumps(dict(complete=True, figures=len(figures), preserved_checkpoints=len(preservation))), flush=True)


def publish():
    output, report = data.locations(); manifest = json.loads((report/'reproducibility_manifest.json').read_text())
    verify = data.previous.previous.previous.verify
    verify({str(data.ROOT/p): h for p, h in manifest['report_hashes'].items()})
    verify({str(data.ROOT.parent/p): h for p, h in manifest['scientific_sources'].items()})
    members = sorted(p for p in output.rglob('*') if p.is_file() and publication_member(p.relative_to(output)))
    archive = data.ROOT/'inputs/semantic_characterization_20261209_outputs.tar.gz'
    if not archive.exists():
        temporary = archive.with_suffix('.partial')
        with tarfile.open(temporary, 'w:gz', compresslevel=3) as bundle:
            for p in members: bundle.add(p, arcname=str(p.relative_to(data.ROOT)), recursive=False)
        temporary.replace(archive)
    hashes = {str(p.relative_to(data.ROOT)): io.sha(p) for p in members}
    with tarfile.open(archive, 'r:gz') as bundle:
        if set(bundle.getnames()) != set(hashes): raise ValueError('Publication members changed')
        for member in bundle:
            if not member.isfile(): raise ValueError('Only regular files allowed')
            with bundle.extractfile(member) as handle: actual = hashlib.file_digest(handle, 'sha256').hexdigest()
            if actual != hashes[member.name]: raise ValueError('Publication bytes changed: '+member.name)
    io.freeze(data.ROOT/'inputs/semantic_characterization_20261209_publication_manifest.json',
        dict(complete=True, archive=str(archive.relative_to(data.ROOT)), sha256=io.sha(archive), bytes=archive.stat().st_size,
             artifact_members=hashes, reports=manifest['report_hashes'], no_credentials_or_accounting_files=True,
             initial_report_diagnostic_copies_excluded=True))
    print(json.dumps(dict(archive=str(archive), bytes=archive.stat().st_size, files=len(members))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['phase0', 'preflight', 'measure', 'synthesize', 'finalize', 'publish', 'all'], required=True)
    args = parser.parse_args()
    if args.stage in ['phase0', 'all']: data.prepare()
    if args.stage in ['preflight', 'all']: preflight()
    if args.stage in ['measure', 'all']:
        from . import characterization_analysis
        characterization_analysis.run()
    if args.stage in ['synthesize', 'all']:
        from . import characterization_synthesis
        characterization_synthesis.run()
    if args.stage in ['finalize', 'all']: finalize()
    if args.stage == 'publish': publish()


if __name__ == '__main__': main()
