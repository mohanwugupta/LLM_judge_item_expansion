"""Offline NOVA preparation report and source-bound engineering preflight."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

from . import nova_matched as study


def source_signature(paths):
    return {str(Path(p).resolve()): study.previous.io.sha(p) for p in paths}


def validate_preflight(path, sources):
    path = Path(path)
    if not path.exists() or not json.loads(path.read_text()).get('passed'):
        raise ValueError('A passed offline preflight is required before training')
    if json.loads(path.read_text())['source_hashes'] != source_signature(sources):
        raise ValueError('Offline preflight is stale; rerun it after source changes')


def engineering_sources():
    root = study.ROOT
    return [study.CONFIG, root/'run_nova_matched.py'] + sorted(
        (root/'semantic_retraining').glob('nova_*.py')) + sorted(
        (root/'tests').glob('test_nova_*.py'))


def validate_smoke(path):
    path = Path(path)
    record = json.loads(path.read_text()) if path.exists() else {}
    if not record.get('passed') or record.get('semantic_models') != 5 or record.get('context_models') != 10 or not record.get('files'):
        raise ValueError('Passed all-source seed0 smoke gate required')
    study.previous.verify(record['files'])


def smoke():
    """Full seed0 engineering check, never a favorable-behavior selection gate."""
    from . import nova_training as training
    from iscci_validation.training import load_trained_model
    from iscci_validation.behavior_fidelity import item_fidelity
    training.freeze_training(); output, report = study.locations()
    marker = output/'smoke_gate.json'
    if marker.exists(): validate_smoke(marker); return
    tasks = {path.stem.removesuffix('_trials'): pd.read_csv(path)
        for path in (output/'evaluation').glob('*_trials.csv')}
    names = pd.read_csv(output/'projection.csv').current_object.tolist()
    checks = []; files = []
    for condition in study.config()['conditions']:
        training.semantic(condition, 0)
        files.append(output/'stage1'/condition/'seed_0/complete.json')
        for minimum in [4, 1]:
            training.context(condition, minimum, 0)
            folder = output/'stage2'/f'{condition}_min{minimum}'/'seed_0'
            model, _ = load_trained_model(folder/'checkpoint.pt')
            check = item_fidelity(model, tasks, names, study.previous.UPSTREAM, 1e-5)
            if not check.passed.all(): raise ValueError('Original scorer smoke parity failed')
            check['condition'] = condition; check['minimum'] = minimum; checks.append(check)
            for name in ['complete.json', 'checkpoint.pt']: files.append(folder/name)
    destination = report/'seed0_engineering'; destination.mkdir(exist_ok=True)
    path = destination/'original_scorer_parity.csv'
    pd.concat(checks, ignore_index=True).to_csv(path, index=False); files.append(path)
    study.previous.io.freeze(marker, dict(passed=True, semantic_models=5, context_models=10,
        seed=0, criterion='Execution and native scorer parity only; no behavioral-agreement threshold',
        files=source_signature(files)))


def margin_audit(source, control):
    if not source.index.equals(control.index):
        raise ValueError('Random-control object identities/order differ')
    columns = source.columns.union(control.columns)
    a = source.reindex(columns=columns, fill_value=0)
    b = control.reindex(columns=columns, fill_value=0)
    delta = a.sum(0)-b.sum(0)
    return dict(objects=len(a), features_in_union=len(columns),
        row_margins_equal=bool(a.sum(1).equals(b.sum(1))),
        column_margins_equal=bool((delta == 0).all()),
        columns_with_changed_counts=int((delta != 0).sum()),
        column_count_l1_difference=int(abs(delta).sum()),
        maximum_column_count_difference=int(abs(delta).max()),
        interpretation='Inherited full350-domain margin-matched completion null, then restricted to the same277 objects; do not claim exact feature-margin matching on this restricted domain.')


def inventory_metrics(values, categories, human):
    from .v6_followup_diagnostics import structural_metrics
    x = np.asarray(values)
    metrics, _ = structural_metrics(x, categories, seed=study.config()['analysis_seed'])
    distance = pdist(x.astype(float), 'cosine')
    reference = pdist(np.asarray(human, dtype=float), 'cosine')
    finite = np.isfinite(distance) & np.isfinite(reference)
    metrics.update(empty_objects=int((x.sum(1) == 0).sum()),
        finite_geometry_pairs=int(finite.sum()), total_geometry_pairs=len(distance),
        human_rdm_spearman=float(spearmanr(distance[finite], reference[finite]).statistic))
    return metrics, x.sum(0)


def preflight():
    study.prepare()
    output, _ = study.locations()
    sources = engineering_sources()
    before = source_signature(sources)
    tests = sorted((study.ROOT/'tests').glob('test_nova_*.py'))
    tests += [study.ROOT/'tests'/name for name in [
        'test_v6_training_parity.py', 'test_v6_training_evaluation.py',
        'test_capacity_exposure.py', 'test_rare_feature_sensitivity.py']]
    command = [sys.executable, '-m', 'pytest', '-q', *map(str, tests)]
    result = subprocess.run(command, capture_output=True, text=True, cwd=study.previous.PROJECT)
    study.previous.verify(json.loads((output/'source_hashes.json').read_text()))
    record = dict(passed=result.returncode == 0 and before == source_signature(sources),
        returncode=result.returncode, stdout=result.stdout, stderr=result.stderr,
        test_command=command, source_hashes=before, paid_calls=False,
        new_primary_models_trained=False, synthetic_native_update_tests_only=True)
    study.previous.io.atomic_json(output/'gates/preflight.json', record)
    print(json.dumps(record), flush=True)
    if not record['passed']: raise ValueError('NOVA offline preflight failed')


def status():
    output, report = study.locations()
    catalog = output/'nova_feature_inventory.csv'
    result = dict(prepared=(output/'prepared.json').exists(),
        classification_complete=(output/'labels/final/manifest.json').exists(),
        stage1_completed=len(list((output/'stage1').glob('*/seed_*/complete.json'))),
        stage1_required=20,
        stage2_completed=len(list((output/'stage2').glob('*/seed_*/complete.json'))),
        stage2_required=40, report=str(report), no_paid_transport_in_this_runner=True)
    if catalog.exists(): result['nova_features'] = len(pd.read_csv(catalog))
    forecast = report/'classification_feasibility/forecast.json'
    if forecast.exists():
        cost = json.loads(forecast.read_text())
        result.update(exact_labels_reusable=cost['reusable_exact_descriptions'],
            labels_pending=cost['unresolved_features'], expected_classification_usd=cost['expected_usd'],
            conservative_classification_usd=cost['conservative_upper_usd'])
    return result


def preparation_report():
    from .nova_classification import forecast
    from .nova_ablations import freeze_plan
    study.prepare(); forecast(); freeze_plan()
    output, base = study.locations(); report = base/'preparation'
    if study.followup.complete(report): return
    objects = pd.read_csv(output/'objects.csv')
    human = pd.read_csv(output/'stage1_matrices/human.csv', index_col=0)
    metrics = []; prevalences = []; matrices = {}; sources = [study.CONFIG, Path(__file__)]
    for condition in study.config()['conditions']:
        path = output/'stage1_matrices'/f'{condition}.csv'
        frame = pd.read_csv(path, index_col=0)
        if not frame.index.equals(human.index): raise ValueError('Matched source object order differs')
        record, prevalence = inventory_metrics(frame.values, objects.category, human.values)
        metrics.append(dict(condition=condition, **record))
        prevalences.append(pd.DataFrame(dict(condition=condition, feature_id=frame.columns, prevalence=prevalence)))
        matrices[condition] = frame; sources.append(path)
    metrics = pd.DataFrame(metrics); metrics.to_csv(report/'raw_feature_metrics.csv', index=False)
    pd.concat(prevalences).to_csv(report/'feature_prevalences.csv.gz', index=False)
    audit = margin_audit(matrices['v6'], matrices['v6_random'])
    study.previous.io.freeze(report/'restricted_random_control_audit.json', audit)
    from .v6_training_evaluation import _matplotlib
    plt = _matplotlib()
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
    for part in prevalences:
        condition = part.condition.iloc[0]
        axes[0].hist(part.prevalence, bins=np.arange(1, 279), cumulative=True,
            density=True, histtype='step', label=condition)
    axes[0].set(xlabel='Objects per feature', ylabel='Cumulative feature fraction', title='Feature prevalence')
    axes[0].legend()
    positions = np.arange(len(metrics)); width = .35
    axes[1].bar(positions-width/2, metrics.within_cosine, width, label='Within source category')
    axes[1].bar(positions+width/2, metrics.between_cosine, width, label='Between source categories')
    axes[1].set_xticks(positions, metrics.condition)
    axes[1].set(ylabel='Mean object cosine similarity', title='Raw semantic overlap'); axes[1].legend(fontsize=8)
    for extension in ['png', 'pdf']: figure.savefig(report/f'feature_structure.{extension}', dpi=180)
    plt.close(figure)
    coverage = pd.read_csv(base/'behavioral_coverage.csv')
    forecast_record = json.loads((base/'classification_feasibility/forecast.json').read_text())
    lines = ['# NOVA Matched-Domain Preparation', '',
        '## Status', '',
        'Phase1 and offline cost planning are complete. No paid NOVA task classification or primary model training has run. '
        'This is not a completed cognitive-model experiment. All20 ISC and40 ISC-CI fits remain gated on validated NOVA labels.', '',
        '## Domain and Provenance', '',
        'All five Stage1 sources use the same277 independently rechecked original ISC objects. '
        'The common independently verified ISC-CI projection contains228 objects. '
        'Original IDs, auxiliary size/category targets and compact name-identity outputs are preserved. '
        'No missing stimuli are imputed or renamed. Features with no positives in this domain alone were dropped.', '',
        'Pinned NOVA source: Knowledge-and-Concepts-Lab/llm-norms-cogsci2025 commit '
        '`f79c0936fbdff695bf7d33d018b050603466b324`. Its matrix is787x8202; '
        'the paper reports786 concepts. This discrepancy remains unresolved and no row was arbitrarily deleted. '
        'NOVA retains original human positives; Flan screens missing associations and GPT verifies proposed additions. '
        'It is not an independent human verification of every cell. '
        'See [paper](https://doi.org/10.1111/tops.70037) and [source](https://github.com/Knowledge-and-Concepts-Lab/llm-norms-cogsci2025).', '',
        '## Raw Feature Inventories', '',
        metrics.to_markdown(index=False), '',
        'Correlations are descriptive raw feature-RDM agreement, not new learned-model or human-behavior results. '
        'No hidden-unit coordinates are aligned across networks.', '',
        '## Frozen Behavioral Coverage', '',
        coverage.to_markdown(index=False), '',
        'The frozen item list was saved before consulting historical model predictions. '
        'The retained/excluded human distributions and exact missing stimuli are saved separately. '
        'Historical predictions are restricted to these same items and rating mappings are refitted using cross-validation. '
        'Historical models still have different training domains. Severe exclusions in context, tools and weapons '
        'limit generalization; these comparisons must not be presented as full-domain replications.', '',
        '## Task Classification and Cost', '',
        f"Exact reused labels: {forecast_record['reusable_exact_descriptions']}; unresolved: {forecast_record['unresolved_features']}. "
        f"Expected cost ${forecast_record['expected_usd']:.3f}; conservative bound ${forecast_record['conservative_upper_usd']:.3f}. "
        'A separate authorization is required. No existing budget allowance has been repurposed or modified. '
        'The forecast covers batches8, uncertainty adjudication and bounded replacements. '
        'It uses conservative existing input pricing and output caps; actual charges depend on usage. '
        'The exact requests, token assumptions and source hashes are in classification_feasibility. '
        'Luna task names reconstruct33 named classes; their numeric correspondence to the original human task IDs '
        'is not independently verified. Reused uncertainty stays uncertain; automated labels are not human-validated.', '',
        '## Training Deviations and Exposure', '',
        'Native ISC constructor and updates are reused with277 object inputs and name outputs, '
        '36 tasks,64D hub,16D task layer,128D dependent layer,Adam.05,batch64,40epochs. '
        'The previously approved full-target parser correction is retained; the literal released dropped-last-feature bug is not reproduced. '
        'For human ISC-CI, original response count>3 is applied per cell before either object-prevalence filter. '
        'The filtered threshold is >=4 positive objects, not four judges. Unfiltered means every eligible nonempty feature. '
        'ISC-CI uses frozen epoch40 embeddings,128D layers,400epochs,1024episodes/epoch,batch128,.001 and original zero padding. '
        'No support-padding intervention is included.', '',
        pd.read_csv(base/'context_inventory.csv').to_markdown(index=False), '',
        'At fixed400epochs, filtered NOVA gets about84 episodes per feature versus1260 for filtered human. '
        'Matching that human exposure would require about5996 NOVA epochs. '
        'The sensitivity plan records intermediate800/1600 checkpoints; it does not authorize an automatic extension.', '',
        '## Inherited Random Control Limitation', '',
        json.dumps(audit, indent=2), '',
        'This inherited control is retained, not silently regenerated. Source-preserving fresh matched-domain '
        'NOVA degree-null controls are separately prespecified in the later ablation plan.', '',
        '## Remaining Execution', '',
        'Authorize and collect unresolved NOVA labels with the existing transactional ledger; import complete labels. '
        'Then run all-source seed0 training and native scorer checks before seeds1-3, regardless of behavioral favorability. '
        'New behavioral evaluation, original ISC controls/triplets, checkpoint learning curves, ablation construction/training '
        'and final synthesis are pending. Offline ablation primitives and grouping rules are implemented and tested; '
        'no ablation matrices or neural ablations have run. No V7 collection or additional feature judging is authorized.', '']
    (report/'RESULTS.md').write_text('\n'.join(lines))
    sources += [base/'behavioral_coverage.csv', base/'classification_feasibility/forecast.json',
        base/'ablation_plan.json', output/'source_hashes.json', output/'evaluation/frozen_subset.json']
    study.followup.save_manifest(report, sources)
