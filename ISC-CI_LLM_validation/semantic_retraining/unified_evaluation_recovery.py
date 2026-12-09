"""Resume completed unified training at evaluation, preserving frozen code/data."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pandas as pd
import torch

from leuven_expansion import stage1_collection as io
from . import unified_expansion as study


def control_protocol(record):
    return dict(version='unified-control-provenance-recovery-20261209-v1',
        reconstructed_after_execution=True,
        reason='Native reporting completed its numerical outputs but failed when hashing absent controls/protocol.json. Reconstruct metadata from frozen code, registry and completed adaptation records; do not represent it as a preregistration.',
        conditions=sorted({e['condition'] for e in record['encoders']}),
        semantic_models=len(record['encoders']), control_adaptations=3*len(record['encoders']),
        adaptation=dict(epochs=5, contexts=2, split_half_draws_per_logged_point=1000),
        behavior=dict(contexts=5, distractor_strength=.975, target_strength=1, criterion=.18,
            safety_cap=200, noise_repeats=71, rt_noise=1.2, choice_noise=1.175),
        updates='Literal native all-network updates and partial task-bias copy; only object/output inventory projection changes',
        scope='Original represented stimuli only; no substitutions. Human agreement is condition-level, not cross-inventory item matching.',
        no_training_or_paid_calls=True)


def validate_control_tables(summary, per_seed, expected):
    wanted = {(c, int(s), measure) for c, s in expected for measure in ['rt', 'error']}
    if per_seed.duplicated(['condition', 'seed', 'measure']).any(): raise ValueError('Duplicate control seed results')
    actual = set(per_seed[['condition', 'seed', 'measure']].itertuples(index=False, name=None))
    summary_keys = set(summary[['condition', 'measure']].itertuples(index=False, name=None))
    if actual != wanted or summary_keys != {(c, m) for c, _, m in wanted}:
        raise ValueError('Incomplete control report; summary file alone is not sufficient')
    if summary.duplicated(['condition', 'measure']).any(): raise ValueError('Duplicate control summaries')


def recover_controls(record):
    output, report = study.locations(); source = output/'controls'; destination = report/'controls'
    required = ['summary.csv', 'human_agreement_per_seed.csv', 'model_condition_predictions.csv',
        'control_learning_curves.csv', 'experiment2_size_geometry.csv', 'experiment2_original_human_geometry.csv',
        'human_retained_trials.csv.gz', 'human_condition_profile_reliability.csv', 'human_interference_effects.csv',
        'original_interference_effects.csv', 'human_agreement.png', 'human_agreement.pdf',
        'interference_effects.png', 'interference_effects.pdf', 'RESULTS.md']
    missing = [name for name in required if not (destination/name).is_file()]
    if missing: raise ValueError('Incomplete existing control outputs: '+str(missing))
    expected = [(e['condition'], e['seed']) for e in record['encoders']]
    validate_control_tables(pd.read_csv(destination/'summary.csv'), pd.read_csv(destination/'human_agreement_per_seed.csv'), expected)
    hashes = json.loads((source/'source_hashes.json').read_text()); study.previous.previous.verify(hashes)
    adaptations = []
    for condition, seed in expected:
        for kind in ['behavior', 'blocked', 'interleaved']:
            marker = source/'experiments'/condition/f'seed_{seed}'/kind/'complete.json'
            data = json.loads(marker.read_text())
            study.previous.previous.verify({str(marker.parent/p): h for p, h in data['files'].items()})
            adaptations.append(marker)
        for measure in ['rt', 'error']:
            for block in ['blocked', 'interleaved']:
                path = destination/'original_statistics'/f'{condition}_seed{seed}_{measure}_{block}.csv'
                if not path.is_file(): raise ValueError('Incomplete original control ANOVA: '+str(path))
    for measure in ['rt', 'error']:
        for block in ['blocked', 'interleaved']:
            if not (destination/'original_statistics'/f'human_{measure}_{block}.csv').exists():
                raise ValueError('Incomplete human control ANOVA')
    protocol = control_protocol(record)
    protocol['evidence'] = {str(p): io.sha(p) for p in [output/'registry.json', source/'source_hashes.json',
        study.ROOT/'semantic_retraining/unified_controls.py', study.ROOT/'semantic_retraining/luna_control_learning.py']+adaptations}
    io.freeze(source/'protocol.json', protocol)
    scope = destination/'SCOPE_RECOVERY.md'
    text = ('# Control Report Provenance Recovery\n\n'
        'All numerical analyses and figures existed before this recovery. The run failed only at the final protocol hash. '
        'The missing protocol is reconstructed after execution, not claimed to have existed beforehand.\n\n'
        f'This report concerns {len(expected)} semantic checkpoints and {3*len(expected)} completed control adaptations '
        'across human, V5, V6, randomized V6 and NOVA inventories. Generic V4-only scope text in the reused RESULTS template '
        'does not describe this registry. Original stimuli unavailable to a model are explicitly excluded; human comparisons '
        'are original factorial-condition comparisons, not fabricated item correspondences.\n\n'
        'No weights, labels, scoring thresholds, numerical tables or original figures were changed.\n')
    if not scope.exists():
        with scope.open('x') as handle: handle.write(text)
    manifest = dict(complete=True, provenance_reconstructed_after_execution=True,
        source_protocol_sha256=io.sha(source/'protocol.json'),
        output_hashes={str(p.relative_to(destination)): io.sha(p) for p in destination.rglob('*') if p.is_file() and p.name != 'manifest.json'})
    path = destination/'manifest.json'
    if path.exists():
        saved = json.loads(path.read_text())
        if saved != manifest: raise ValueError('Previously completed control report changed')
    else: io.freeze(path, manifest)
    io.atomic_json(source/'status.json', dict(stage='complete', complete=True, fits=len(adaptations),
        provenance_reconstructed_after_execution=True, report=str(destination)))


def preflight():
    output, _ = study.locations()
    tests = ['test_unified_evaluation_recovery.py', 'test_unified_evaluation.py', 'test_unified_controls.py',
        'test_unified_reporting.py', 'test_nova_comparisons.py']
    command = [sys.executable, '-m', 'pytest', '-q']+[str(study.ROOT/'tests'/name) for name in tests]
    result = subprocess.run(command, capture_output=True, text=True)
    sources = {str(p): io.sha(p) for p in [Path(__file__), study.ROOT/'semantic_retraining/unified_evaluation.py',
        study.ROOT/'semantic_retraining/unified_reporting.py', output/'evaluation_plan/manifest.json', output/'registry.json']}
    record = dict(passed=result.returncode == 0, command=command, stdout=result.stdout, stderr=result.stderr,
        returncode=result.returncode, sources=sources, no_training=True, no_paid_calls=True)
    io.atomic_json(output/'evaluation_recovery_preflight.json', record)
    if not record['passed']: raise ValueError('Evaluation recovery preflight failed')
    return record


def run(workers):
    from .unified_training import require_registry
    from . import unified_controls as controls, unified_evaluation as evaluation, unified_reporting as reporting
    output, report = study.locations(); gate = json.loads((output/'evaluation_recovery_preflight.json').read_text())
    if not gate['passed']: raise ValueError('Recovery preflight required')
    study.previous.previous.verify(gate['sources'])
    record = require_registry()
    completion = json.loads((output/'training_complete.json').read_text())
    if not completion['complete'] or completion['registry_sha256'] != io.sha(output/'registry.json'):
        raise ValueError('Completed training registry mismatch')
    with io.lock(output/'pipeline_lock'):
        snapshot = output/'evaluation_checkpoint_hashes.json'
        if not snapshot.exists():
            io.freeze(snapshot, {e['checkpoint']: io.sha(Path(e['checkpoint']))
                for e in record['encoders']+record['contexts']})
        checkpoint_hashes = json.loads(snapshot.read_text())
        study.previous.previous.verify(checkpoint_hashes)
        io.atomic_json(output/'pipeline_status.json', dict(stage='evaluation', training_complete=True, evaluation_complete=False, recovery=True))
        try:
            recover_controls(record); torch.set_num_threads(1)
            with patch.object(controls, 'compare', recover_controls): evaluation.run(workers)
            reporting.run()
            study.previous.previous.verify(checkpoint_hashes)
            io.atomic_json(output/'pipeline_status.json', dict(stage='complete', training_complete=True, evaluation_complete=True, recovery=True))
        except BaseException as error:
            io.atomic_json(output/'pipeline_status.json', dict(stage='evaluation_failed', training_complete=True,
                evaluation_complete=False, recovery=True, error=type(error).__name__+': '+str(error)))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['preflight', 'run', 'controls'], default='preflight')
    parser.add_argument('--workers', type=int, choices=[1, 2], default=2); args = parser.parse_args()
    if args.stage == 'preflight': print(json.dumps(preflight()))
    elif args.stage == 'controls':
        from .unified_training import require_registry
        recover_controls(require_registry()); print('Control report validated and finalized; no retraining')
    else: run(args.workers)


if __name__ == '__main__': main()
