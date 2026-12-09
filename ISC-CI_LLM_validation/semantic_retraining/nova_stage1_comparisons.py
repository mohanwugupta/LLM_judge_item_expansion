"""Original ISC triplets and semantic geometry, restricted to verified NOVA objects."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from . import nova_comparisons as comparison
from . import luna_stage1_figures as original


def matched_triplets(trials, variants, original_indices):
    compact = {int(index): i for i, index in enumerate(original_indices)}
    selected = {}; mappings = {}; excluded = []
    for variant, saved in variants.items():
        mappings[variant] = dict(label=saved['label'], indices={name: compact[index] for name, index in saved['indices'].items() if index in compact})
        selected[variant] = []
        for trial in trials:
            missing = [trial[key] for key in ['head', 'O1', 'O2'] if trial[key] not in mappings[variant]['indices']]
            if missing: excluded.append(dict(variant=variant, item=trial['tname'], missing_stimuli=missing))
            else: selected[variant].append(trial)
    return selected, mappings, excluded


def run():
    inputs, _, _ = comparison.prepare(); study = comparison.study; old = study.previous
    destination = comparison.REPORT/'stage1'
    if study.followup.complete(destination): return
    from . import luna_epoch_extension as extension
    from summarize_isc_training import hub as checkpoint_hub
    from isc_cleanroom_independent_scoring import cosine_matrix
    objects = pd.read_csv(inputs/'objects.csv'); indices = objects.original_index.to_numpy(int)
    variants_path = extension.v4.OLD_REPORT/'source_data/mapping_variants.json'
    variants = json.loads(variants_path.read_text())
    trials_path = old.SOURCE/'data/leuven_triplets_meanagree.csv'
    all_trials = original.original_trials(trials_path).to_dict('records')
    trials, mappings, excluded = matched_triplets(all_trials, variants, indices)
    pd.DataFrame(excluded).to_csv(destination/'excluded_triplets.csv', index=False)
    pd.DataFrame([dict(variant=k, mapping_label=v['label'], original_items=len(all_trials), retained=len(trials[k]), excluded=len(all_trials)-len(trials[k]))
        for k, v in variants.items()]).to_csv(destination/'triplet_coverage.csv', index=False)
    old_triplets = old.locations()[1]/'stage1/triplet_item_predictions.csv.gz'
    historical = pd.read_csv(old_triplets)
    wanted = {(int(variant), row['tname']) for variant, part in trials.items() for row in part}
    historical = historical[[((int(v), item) in wanted and seed in range(4))
        for v, item, seed in zip(historical.variant, historical.item, historical.seed)]]
    rows = [historical]; curves = []; sources = [Path(__file__), variants_path, trials_path, old_triplets]
    for seed in range(4):
        folder = comparison.trained.OUTPUT/'stage1/nova'/f'seed_{seed}'
        with np.load(folder/'epoch_040/semantic_representations.npz') as snapshot: hub = snapshot['hub']
        predicted = []
        for variant, part in trials.items():
            predicted += original.trial_predictions(cosine_matrix(hub), part, {variant: mappings[variant]}, 'hub:nova', seed)
        rows.append(pd.DataFrame(predicted))
        frame = pd.read_csv(folder/'learning_curves.csv'); frame['condition'] = 'nova'; frame['seed'] = seed; curves.append(frame)
        sources += [folder/'epoch_040/model.pt', folder/'learning_curves.csv']
    predictions = pd.concat(rows, ignore_index=True)
    predictions.to_csv(destination/'common_triplet_predictions.csv.gz', index=False)
    original.summarize_trials(predictions, comparison.REPETITIONS).to_csv(destination/'triplet_summary.csv', index=False)
    old_curves = old.locations()[1]/'stage1/learning_curves.csv'
    curves.append(pd.read_csv(old_curves)); sources.append(old_curves)
    registry_path = old.PARENT/'model_registry.json'; registry = json.loads(registry_path.read_text()); sources.append(registry_path)
    human = pd.read_csv(inputs/'stage1_matrices/human.csv', index_col=0).to_numpy(float)
    geometry = []
    for seed in range(4):
        entry = next(r for r in registry['models'] if r['condition'] == 'human' and r['seed'] == seed)
        checkpoint = Path(entry['stage1_checkpoint'])
        path = checkpoint.parent.parent/'learning_curves.csv'; frame = pd.read_csv(path)
        frame = frame[frame.epoch <= 40].copy(); frame['condition'] = 'human'; frame['seed'] = seed; curves.append(frame); sources.append(path)
        refs = {'human': checkpoint, 'released_isc': old.SOURCE/f'models/csc_model_{seed}.torch'}
        for name in ['v5_nli', 'v6_k10', 'v6_k10_random']:
            refs[name] = old.locations()[0]/'stage1'/name/f'seed_{seed}/model.pt'
        for condition, path in refs.items():
            state = torch.load(path, map_location='cpu', weights_only=True)
            hub = checkpoint_hub(state)[indices]
            geometry.append(dict(condition=condition, seed=seed, **comparison.representation_metrics(hub, objects.category, human)))
            sources.append(path)
    pd.concat(curves, ignore_index=True).to_csv(destination/'semantic_learning_curves.csv', index=False)
    pd.DataFrame(geometry).to_csv(destination/'historical_semantic_geometry_common_objects.csv', index=False)
    study.followup.save_manifest(destination, sources)


if __name__ == '__main__': run()
