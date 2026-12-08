"""Final synthesis after local follow-up; never dispatch API calls or upload."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pandas as pd

from . import v6_followup as study


def latest_pilot_paths(artifact=None, report=None, root=None):
    artifact = study.OUTPUT if artifact is None else Path(artifact)
    report = study.REPORT if report is None else Path(report)
    root = study.ROOT if root is None else Path(root)
    recovered = artifact/'feature_first_retry_20261208_v2/status.json'
    revised_report = root/'reports/v6_followup_feature_first_retry_20261208_v2/experiment7_collected'
    manifest = revised_report/'manifest.json'
    if recovered.exists() and manifest.exists() and json.loads(recovered.read_text()).get('complete') and json.loads(manifest.read_text()).get('complete'):
        return recovered, revised_report
    return artifact/'feature_first_collection/status.json', report/'experiment7_collected'


def synthesize():
    directory = study.REPORT / 'final_synthesis'
    if study.complete(directory): return
    integrated = study.REPORT / 'integrated'
    if not study.complete(integrated): raise ValueError('Original frozen follow-up evaluation incomplete')
    table = pd.read_csv(integrated / 'all_human_task_overview.csv')
    effects = pd.read_csv(integrated / 'factorial_effects.csv')
    identity = json.loads((study.REPORT / 'experiment2_identity_sensitivity/audit.json').read_text())
    paid_path, pilot_report = latest_pilot_paths()
    if not study.complete(pilot_report): raise ValueError('Completed pilot analysis required')
    paid = json.loads(paid_path.read_text())
    screens = pd.read_csv(study.REPORT / 'experiment6_instruction_extension/all_three_classifier_comparison.csv')
    primary = effects[effects.task.eq('thematic') & effects.metric.eq('directional_agreement')]
    lines = ['# V6 Follow-up: Final Synthesis', '',
        'This synthesis supersedes administrative/identity statements in the earlier frozen integrated report. '
        'The main local model controller makes no API calls; the separately authorized feature-first pilot did incur the spending below. '
        'All old scientific outputs remain unchanged. Publication of this new study is pending explicit upload approval.',
        '', '## Cognitive Recovery',
        'Six new ISC40 pilot encoders and30 ISC-CI400 fits.24 crossed fits use four paired seeds; '
        'three nested intermediates and three fixed draw0 random controls use only paired seed0. '
        'Original architecture,sampler,objectives,epochs,padding,queries and scorers remain frozen. '
        'Macro correlations below are descriptive,not a fitted omnibus score; dataset-wise intervals and original measures remain separate.',
        table.to_markdown(index=False), '', '## Encoder, Context and Interaction', primary.to_markdown(index=False)]
    for design, group in primary.groupby('design'):
        resolved = group[(group.ci_low > 0) | (group.ci_high < 0)]
        lines.append(f'{design}: paired thematic-agreement effects with95% intervals excluding zero: ' +
            (', '.join(f'{r.effect}={r.mean:+.3f} [{r.ci_low:+.3f},{r.ci_high:+.3f}]' for r in resolved.itertuples()) or 'none') +
            '. These are exploratory and not multiplicity-adjusted; main effects average over the other factor. '
            'Changing context sources also changes feature counts,episodes per feature and support distributions. '
            'Do not assign a unique causal percentage to semantic content versus exposure.')
    lines += ['', '## Thematic and NOVA Evidence',
        'Humans favor argument2 on57/58 thematic items; a general argument-preference shift and thematic sensitivity are poorly separable. '
        'Use the saved item-level logits,transitions,raw/hub/context/dependent geometries and connecting-feature descriptions rather than accuracy alone.',
        json.dumps(identity, indent=2),
        'NOVA contains787 distinct rows versus786 in the title.297 exact name matches are a sensitivity analysis only; '
        'the conservative277-object intersection flags known polysemies and unverified original identities. '
        'No independent NOVA sense dictionary exists,so even strict matches are not certified senses. '
        'Original plane is a tool while NOVA plane includes aircraft properties. No synonym substitution or NOVA training was performed.',
        '', '## Local Applicability Screens', screens.to_markdown(index=False),
        'Thresholds target95% development recall and are evaluated once on object-and-feature-disjoint held-out cells. '
        'All three screens forward roughly89-93% of held-out cells; these exact small-model/prompt setups do not offer a large high-recall cost reduction. '
        'This does not rule out stronger models or better formulations. K10 proxy labels do not establish recall outsideK10.',
        '', '## Authorized Feature-First Pilot', json.dumps(paid, indent=2),
        'Run allowance10USD includes order/batch checks,retries,adjudication and reserved possible charges. ' +
        ('Initial six failed batches were subsequently recovered by one explicitly authorized extra attempt each; all35000 cells now have explicit responses. '
         if paid.get('recovered_cells') == 300 else 'Six batches exhausted two network attempts,leaving300 cells missing. No third attempt was sent. ') +
        'Uncertain/missing cells are not negatives. The account preserves prior spending and all uncertain reservations; no shared cap was reset.',
        (pilot_report / 'RESULTS.md').read_text(),
        f'Current prompt-direction overlap and batch/order consistency are in {pilot_report}. '
        'Feature-first labels are not independent human truth; apparent positives outsideK20 could reflect real missing relationships, '
        'prompt-direction effects or both. Do not treat their yield as verified completion or feed it into ISC automatically.',
        '', '## Recommended Next Procedure',
        'Keep original identities and metadata,generate broad feature candidates,consolidate only verified equivalents,and complete applicability with explicit uncertainty. '
        'The cross-stage evidence above should determine which representation/task or context-distribution hypothesis merits a prespecified stage-specific replication. '
        'Do not select completion fractions or random draws by human benchmark agreement. Replicate single-seed findings before substantive claims.',
        'Retain K10 as an efficient proposal mechanism,not an exhaustive coverage guarantee. '
        'Use the current feature-first overlap/sensitivity audit before choosing larger neighborhoods or exhaustive verification. '
        'Do not adopt these local screens as high-recall pruning defaults on the current evidence. '
        'NOVA is informative as a descriptive comparator but not a plug-in full350-object encoder condition.',
        'Novel concepts and DRM costs are scenario calculations in integrated/novel_concept_drm_cost_scenarios.csv: '
        'object count x feature count x assumed forwarding rate x historical per-cell verification cost. '
        'No validated outside-K10 forwarding rate exists; no new production collection or architecture sweep follows automatically.',
        '', '## Files and Reproduction',
        'Cognitive figures/statistics: ../integrated/ and ../cognitive_evaluation/. '
        'Strict NOVA comparison: ../experiment2_identity_sensitivity/. '
        'Pilot figures: ../experiment7_figures/. '
        'Reproduction commands and TDD evidence: docs/iscci_semantic_retraining/V6_FOLLOWUP.md and SCRATCHPAD.md. '
        'All historical artifacts and checkpoint hashes are preserved. No hidden-unit coordinates are aligned or averaged across networks.']
    (directory / 'RESULTS.md').write_text('\n\n'.join(lines)+'\n')
    table.to_csv(directory / 'all_human_task_overview.csv', index=False)
    study.save_manifest(directory, [Path(__file__), integrated / 'manifest.json',
        study.REPORT / 'experiment2_identity_sensitivity/manifest.json',
        study.REPORT / 'experiment7_missingness_sensitivity/manifest.json',
        paid_path, pilot_report/'manifest.json'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--background', action='store_true'); parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if args.background:
        record = study.OUTPUT / 'finalization_launch.json'
        if record.exists():
            try: os.kill(json.loads(record.read_text())['pid'], 0)
            except ProcessLookupError: pass
            else: raise ValueError('Finalizer already running')
        env = dict(os.environ, PYTHONPATH=str(study.ROOT)+os.pathsep+str(study.prior.PROJECT), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        with (study.OUTPUT / 'finalization.log').open('ab', buffering=0) as handle:
            child = subprocess.Popen([sys.executable, '-m', __spec__.name, '--worker'], cwd=study.prior.PROJECT,
                env=env, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        study.prior.io.atomic_json(record, dict(pid=child.pid, no_paid_calls=True, no_publication=True))
        time.sleep(2)
        if child.poll() is not None: raise RuntimeError('Finalizer exited;inspect finalization.log')
        print(json.dumps(dict(pid=child.pid, no_publication=True))); return
    marker = study.OUTPUT / 'finalization_status.json'
    try:
        if args.worker:
            study.prior.io.atomic_json(marker, dict(stage='waiting_for_existing_model_controller', complete=False))
            for _ in range(5760):
                state = json.loads((study.OUTPUT / 'status.json').read_text())
                if state['complete']: break
                if state['stage'] == 'stopped': raise ValueError('Model controller stopped; do not synthesize incomplete results')
                time.sleep(30)
            else: raise ValueError('Finalization wait timeout')
        synthesize()
        study.prior.io.atomic_json(marker, dict(stage='complete', complete=True, publication='pending_user_approval'))
    except BaseException as error:
        study.prior.io.atomic_json(marker, dict(stage='stopped', complete=False, error=str(error)))
        raise


if __name__ == '__main__':
    main()
