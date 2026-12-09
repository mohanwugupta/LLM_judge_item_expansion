"""Original control tasks, with explicit inventory-only input/output projection."""
from contextlib import chdir
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from leuven_expansion import luna_automated_training as native, stage1_collection as io
from . import unified_expansion as study, luna_control_learning as original


def remap_original_trials(x, y, mapping, objects, semantic_features):
    active = x[0].ne(0).numpy()
    available = np.zeros(active.shape[1], bool); available[list(mapping)] = True
    keep = ~(active & ~available).any(1)
    projected = torch.zeros((int(keep.sum()), objects), dtype=x[0].dtype)
    for source, target in mapping.items(): projected[:, target] = x[0][keep, source]
    target = torch.zeros((int(keep.sum()), semantic_features+5+objects), dtype=y.dtype)
    target[:, semantic_features:semantic_features+2] = y[keep, 2541:2543]
    return [projected, x[1][keep].clone()], target, keep


def object_mapping(condition):
    output, _ = study.locations()
    if condition.endswith('350'): return {i: i for i in range(350)}
    if condition.startswith('nova787'):
        roster = pd.read_csv(output/'objects/nova787.csv').dropna(subset=['verified_original_index'])
        return {int(r.verified_original_index): r.nova_index for r in roster.itertuples()}
    return {int(index): i for i, index in enumerate(pd.read_csv(output/'objects/matched277.csv').original_index)}


def run_one(eid):
    from .unified_training import require_registry, encoder_values
    record = require_registry(); output, _ = study.locations()
    _, entry = encoder_values(record, eid); condition = entry['condition']; seed = entry['seed']
    destination = output/'controls/experiments'/condition/f'seed_{seed}'
    if condition in ['human350', 'v6350']:
        source = study.previous.previous.locations()[0]/'controls/experiments'/('human40' if condition == 'human350' else 'v6_k10')/f'seed_{seed}'
        for kind in ['behavior', 'blocked', 'interleaved']:
            marker = source/kind/'complete.json'
            study.previous.previous.verify({str(marker.parent/n): h for n, h in json.loads(marker.read_text())['files'].items()})
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists(): destination.symlink_to(source, target_is_directory=True)
        return
    state = torch.load(entry['checkpoint'], weights_only=True, map_location='cpu')
    n = len(entry['object_ids']); semantic = len(entry['feature_ids'])-5-n
    mapping = object_mapping(condition); models = native.original_models(); data = sys.modules['data']; analysis = sys.modules['analysis']
    with chdir(study.previous.previous.SOURCE):
        groups_original = [data.get_item_indices_by_category_and_size(c, s) for c in
            [['bird', 'fish', 'mammal', 'reptile'], ['instrument']] for s in ['small', 'large']]
    groups = [[mapping[int(i)] for i in group if int(i) in mapping] for group in groups_original]
    if any(len(group) < 2 for group in groups): raise ValueError('Original control groups lack enough represented stimuli')
    destination.mkdir(parents=True, exist_ok=True); torch.set_num_threads(1)
    base = models.ISCModel(num_objects=n, num_output=state['hub_to_output_weights.weight'].shape[0], device='cpu'); base.load_state_dict(state)
    with chdir(study.previous.previous.SOURCE):
        if not (destination/'geometry.json').exists():
            np.random.seed(20261206+seed); io.freeze(destination/'geometry.json', original._size_geometry(base, analysis, groups, 10000))
        for kind in ['behavior', 'blocked', 'interleaved']:
            folder = destination/kind; marker = folder/'complete.json'
            if marker.exists():
                study.previous.previous.verify({str(folder/p): h for p, h in json.loads(marker.read_text())['files'].items()}); continue
            folder.mkdir(exist_ok=True); np.random.seed(20261206+seed); torch.manual_seed(20261206+seed)
            tasks = 5 if kind == 'behavior' else 2
            model = models.ISCModel(num_objects=n, num_output=state['hub_to_output_weights.weight'].shape[0], num_tasks=tasks, device='cpu')
            model.load_old_model_weights(state, use_old_size_starting_point=True); model.metrics = []
            if kind == 'behavior':
                x, y, sizes, categories, random, blocks = data.make_behavioral_experiment_training_data(distractor_strength=.975)
                stimuli = original._stimuli(x, pd.read_csv('data/leuven_size.csv'))
                stimuli['size_condition'] = sizes; stimuli['cat_condition'] = categories; stimuli['rand_condition'] = random; stimuli['block_type'] = blocks
            else:
                x, y, *_ = data.make_full_distractor_training_data()
                if kind == 'interleaved': x[1][:, 0] = 0; x[1][:, 1] = 1
                stimuli = original._stimuli(x, pd.read_csv('data/leuven_size.csv'))
            xx, yy, keep = remap_original_trials(x, y, mapping, n, semantic)
            stimuli.assign(retained=keep).to_csv(folder/'coverage.csv', index=False)
            stimuli = stimuli.loc[keep].reset_index(drop=True); rows = []
            metric = models.SizeOrthogonalityMetric()
            metric.small_animal_idxs, metric.large_animal_idxs, metric.small_instrument_idxs, metric.large_instrument_idxs = groups
            def predict():
                p = original.size_predictions(model, xx, semantic)
                return p, (p-yy[:, semantic:semantic+2]).abs().mean(1)
            p, error = predict(); epoch = 0
            while (float(error.mean()) > .18 and epoch < 200) if kind == 'behavior' else epoch < 5:
                if kind != 'behavior': metric(None, None, model)
                model.train(xx, yy, epochs=1, batch_size=64); epoch += 1
                if kind != 'behavior': metric(None, None, model)
                p, error = predict(); rows.append(dict(epoch=epoch, mean_size_error=float(error.mean())))
                pd.DataFrame(rows).to_csv(folder/'training_progress.csv', index=False)
            torch.save(model.state_dict(), folder/'model.pt')
            pd.DataFrame(dict(item=np.arange(len(p)), small=p[:, 0].numpy(), large=p[:, 1].numpy(), rt=error.numpy(),
                error=1-((p[:, 0] > p[:, 1]) == yy[:, semantic]).float().numpy())).to_csv(folder/'native_predictions.csv', index=False)
            if kind == 'behavior':
                stimuli.to_csv(folder/'stimuli.csv', index=False); noisy = []; generator = torch.Generator().manual_seed(20261306+seed)
                for repetition in range(71):
                    rt, choices = original.noisy_scores(p, yy[:, semantic:semantic+2], generator)
                    frame = stimuli.copy(); frame['repeat'] = repetition; frame['rt'] = rt.numpy()
                    frame['error'] = 1-((choices[:, 0] > choices[:, 1]) == yy[:, semantic]).float().numpy(); noisy.append(frame)
                pd.concat(noisy).to_csv(folder/'noisy_predictions.csv.gz', index=False)
            else: pd.DataFrame(metric.values).to_csv(folder/'orthogonality_curve.csv', index=False)
            io.freeze(marker, dict(kind=kind, seed=seed, epochs=epoch, criterion_reached=bool(float(error.mean()) <= .18),
                capped=bool(kind == 'behavior' and epoch >= 200 and float(error.mean()) > .18), original_trials=int(len(keep)), retained=int(keep.sum()),
                inventory_only_projection=True, original_all_network_updates=True,
                files={p.name: io.sha(p) for p in folder.iterdir() if p.is_file() and p != marker}))


def compare(record):
    output, report = study.locations(); destination = report/'controls'
    if destination.exists() and (destination/'summary.csv').exists(): return
    paths = {e['condition']: {row['seed']: Path(row['checkpoint']) for row in record['encoders'] if row['condition'] == e['condition']} for e in record['encoders']}
    source = output/'controls'; source.mkdir(exist_ok=True)
    io.freeze(source/'source_hashes.json', {str(p): io.sha(p) for group in paths.values() for p in group.values()})
    with patch.object(original, 'registry', lambda: paths): original.compare(source, destination)
