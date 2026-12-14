"""A: explicitly named objective interventions around the released ISC layers."""
import hashlib
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from leuven_expansion import stage1_collection as io

CONDITIONS = ('R0', 'R1_semantic_only', 'R2_task_balanced', 'R3_joint',
              'R3w_native_expectation', 'R4_linear')


def task_weights(dataset):
    counts = np.bincount(dataset.pairs[:, 1], minlength=dataset.task_count)
    active = np.flatnonzero(counts[:33]); weights = np.ones(dataset.task_count)
    if len(active):
        weights[active] = counts[active].sum()/(len(active)*counts[active])
    weights[np.flatnonzero(counts == 0)] = 0
    return weights


def objective_loss(logits, dataset, indices, condition):
    if condition not in CONDITIONS:
        raise ValueError('Unknown semantic-learning intervention')
    indices = np.asarray(indices, int); pairs = dataset.pairs[indices]
    target = dataset.targets(indices).to(logits.dtype)
    semantic = torch.as_tensor(dataset.feature_tasks < 33, dtype=logits.dtype)
    if condition in ['R3_joint', 'R3w_native_expectation']:
        n = len(dataset.object_ids)
        sem_counts = np.bincount(dataset.pairs[dataset.pairs[:, 1] < 33, 0], minlength=n)
        total_counts = np.bincount(dataset.pairs[:, 0], minlength=n)
        target = torch.tensor(dataset.values[pairs[:, 0]].copy(), dtype=logits.dtype)
        if condition == 'R3w_native_expectation':
            target /= torch.as_tensor(np.maximum(sem_counts[pairs[:, 0]], 1), dtype=logits.dtype)[:, None]
        weights = torch.as_tensor(sem_counts[pairs[:, 0]]/total_counts[pairs[:, 0]], dtype=logits.dtype)
        return (torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction='none')*
                semantic[None]*weights[:, None]).mean()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction='none')
    if condition == 'R1_semantic_only':
        loss = loss*semantic[None]*torch.as_tensor(pairs[:, 1] < 33, dtype=logits.dtype)[:, None]
    elif condition == 'R2_task_balanced':
        loss = loss*torch.as_tensor(task_weights(dataset)[pairs[:, 1]], dtype=logits.dtype)[:, None]
    return loss.mean()


class ObjectiveModel:
    """Keep native parameter initialization, Adam and layer shapes, name departures."""
    def __init__(self, dataset, seed, condition):
        from leuven_expansion.luna_automated_training import original_models
        if condition not in CONDITIONS:
            raise ValueError('Unknown semantic-learning intervention')
        torch.set_num_threads(1); torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        self.condition = condition
        self.base = original_models().ISCModel(num_objects=len(dataset.object_ids),
            num_output=len(dataset.feature_ids), num_tasks=36, num_hub_hidden_units=64,
            num_task_context_units=16, num_context_dependent_hidden_units=128,
            biases=True, lr=.05, device='cpu')
        self.base.metrics = []

    def __call__(self, inputs):
        b = self.base
        if self.condition == 'R4_linear':
            h = b.item_input_to_hub_weights(inputs[0])
            t = b.context_input_to_task_context_rep_weights(inputs[1])
            dependent = b.hub_to_context_dependent_rep_weights(h)+b.task_context_rep_to_context_dependent_rep_weights(t)
            return b.hub_to_output_weights(h)+b.context_dependent_rep_to_output_weights(dependent)
        if self.condition.startswith('R3'):
            h = b.get_context_independent_rep(inputs)
            dependent = torch.sigmoid(b.hub_to_context_dependent_rep_weights(h))
            return b.hub_to_output_weights(h)+b.context_dependent_rep_to_output_weights(dependent)
        return b(inputs, take_sigmoid=False)

    def parameters(self):
        return self.base.parameters()

    def state_dict(self):
        return self.base.state_dict()

    def hub(self):
        with torch.no_grad():
            x = torch.eye(self.base.num_objects)
            h = self.base.item_input_to_hub_weights(x)
            if self.condition != 'R4_linear':
                h = torch.sigmoid(h)
        return h.detach().numpy().copy()


def train_epoch(model, dataset):
    order = np.random.permutation(range(len(dataset)))
    total = 0.
    for start in range(0, len(order), 64):
        selected = order[start:start+64]
        model.base.optimizer.zero_grad()
        loss = objective_loss(model(dataset.inputs(selected)), dataset, selected, model.condition)
        loss.backward(); model.base.optimizer.step()
        total += float(loss.detach())*len(selected)
    return total/len(dataset)


def signature(dataset, condition, seed):
    return dict(condition=condition, seed=int(seed), objects=dataset.object_ids, features=dataset.feature_ids,
                targets=hashlib.sha256(dataset.values.tobytes()+dataset.feature_tasks.tobytes()+dataset.pairs.tobytes()).hexdigest(),
                hub=64, task=16, dependent=128, learning_rate=.05, batch_size=64,
                full_output_denominator=len(dataset.feature_ids), schedule=40, optimizer='native Adam')


def fit(dataset, condition, seed, directory, epochs=40, milestones=(1, 5, 10, 20, 30, 40), budget=None):
    if not 1 <= epochs <= 40:
        raise ValueError('Only native ISC40 and its retained prefixes are authorized')
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    model = ObjectiveModel(dataset, seed, condition); identity = signature(dataset, condition, seed)
    start = 0; history = []
    saved = sorted(directory.glob('epoch_*/resume.pt'))
    if saved:
        state = torch.load(saved[-1], weights_only=False, map_location='cpu')
        if state['identity'] != identity:
            raise ValueError('Semantic resume identity changed')
        model.base.load_state_dict(state['model']); model.base.optimizer.load_state_dict(state['optimizer'])
        np.random.set_state(state['numpy_rng']); torch.set_rng_state(state['torch_rng'])
        random.setstate(state['python_rng']); start = state['epoch']; history = state['history']
        if start > epochs:
            raise ValueError('Cannot resume an earlier endpoint from a later state')
    for epoch in range(start, epochs):
        if budget:
            budget()
        loss = train_epoch(model, dataset)
        if not np.isfinite(loss) or not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError('Nonfinite semantic-learning fit')
        hub = model.hub()
        history.append(dict(epoch=epoch+1, objective_loss=loss, hub_mean=float(hub.mean()),
                            hub_sd=float(hub.std()), hub_mean_norm=float(np.linalg.norm(hub, axis=1).mean())))
        pd.DataFrame(history).to_csv(directory/'learning_curves.csv', index=False)
        if epoch+1 in [5, 10, 20, 30, 40]:
            hubs = directory/'hub_epochs'; hubs.mkdir(exist_ok=True)
            temporary = hubs/f'epoch_{epoch+1:03d}.tmp.npz'
            np.savez_compressed(temporary, hub=hub, object_ids=np.array(dataset.object_ids, dtype=str))
            temporary.replace(hubs/f'epoch_{epoch+1:03d}.npz')
        if epoch+1 in milestones or epoch+1 == epochs:
            folder = directory/f'epoch_{epoch+1:03d}'; folder.mkdir(exist_ok=True)
            state = dict(identity=identity, epoch=epoch+1, model=model.state_dict(), optimizer=model.base.optimizer.state_dict(),
                         numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                         python_rng=random.getstate(), history=history)
            temporary = folder/'resume.tmp'; torch.save(state, temporary); temporary.replace(folder/'resume.pt')
            temporary = folder/'model.tmp'; torch.save(model.state_dict(), temporary); temporary.replace(folder/'model.pt')
            np.savez_compressed(folder/'representations.npz', hub=hub, object_ids=np.array(dataset.object_ids, dtype=str))
    return model, history


def allocation_audit(dataset, condition='R0'):
    counts = np.bincount(dataset.pairs[:, 1], minlength=36); full = len(dataset.feature_ids)
    balanced = task_weights(dataset); rows = []
    for task in np.flatnonzero(counts):
        selected = dataset.pairs[dataset.pairs[:, 1] == task, 0]
        positives = int(dataset.values[selected][:, dataset.feature_tasks == task].sum())
        weight = balanced[task] if condition == 'R2_task_balanced' else float(task < 33) if condition == 'R1_semantic_only' else 1.
        rows.append(dict(task_id=int(task), auxiliary=bool(task >= 33), patterns=int(counts[task]),
            sampling_probability=float(counts[task]/len(dataset)), row_weight=float(weight),
            effective_task_mass=float(counts[task]/len(dataset)*weight), positive_targets=positives,
            negative_targets=int(counts[task]*full-positives), outputs_per_example=full,
            element_weight=1/(len(dataset)*full), reduction='mean over all rows and ALL output features'))
    return pd.DataFrame(rows)


def gradient_audit(model, dataset, seed=20261212, maximum_rows=32):
    rng = np.random.default_rng(seed); rows = []; total_gradient = None
    for task in sorted(set(dataset.pairs[:, 1])):
        indices = np.flatnonzero(dataset.pairs[:, 1] == task)
        selected = rng.choice(indices, min(maximum_rows, len(indices)), replace=False)
        model.base.optimizer.zero_grad()
        loss = objective_loss(model(dataset.inputs(selected)), dataset, selected, model.condition)
        loss.backward()
        gradient = model.base.item_input_to_hub_weights.weight.grad.detach().numpy().copy()
        weighted = gradient*(len(indices)/len(dataset))
        total_gradient = weighted if total_gradient is None else total_gradient+weighted
        rows.append(dict(task_id=int(task), full_task_patterns=len(indices), gradient_sample_patterns=len(selected),
                         loss=float(loss.detach()), hub_gradient_norm=float(np.linalg.norm(gradient)),
                         exposure_weighted_gradient_norm=float(np.linalg.norm(weighted)),
                         method='fixed outcome-blind task-row subsample; exact exposure weights; within-model coordinates only'))
    for row in rows:
        row['summed_weighted_hub_gradient_norm'] = float(np.linalg.norm(total_gradient))
    model.base.optimizer.zero_grad()
    return pd.DataFrame(rows)
