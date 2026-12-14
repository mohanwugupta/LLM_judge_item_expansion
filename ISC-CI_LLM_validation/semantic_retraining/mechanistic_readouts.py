"""Information-matched readouts; native small-fit prefix and corruption isolation."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from leuven_expansion import stage1_collection as io
from .environment_interactions_controls import LearnedQueryReadout, validation_convergence, _array_hash


class VectorReadout(torch.nn.Module):
    """C diagnostic: rank-eight bilinear state/query model, no shared unit axes."""
    def __init__(self, context_dimension, query_dimension, rank=8):
        super().__init__()
        self.left = torch.nn.Linear(context_dimension, rank, bias=False)
        self.right = torch.nn.Linear(query_dimension, rank, bias=False)
        self.context_bias = torch.nn.Parameter(torch.randn(context_dimension)*.02)
        self.query_bias = torch.nn.Parameter(torch.randn(query_dimension)*.02)
        self.bias = torch.nn.Parameter(torch.zeros(()))

    def forward(self, context, membership):
        return self.left(context)@self.right(membership).T+(context@self.context_bias)[:, None]+(membership@self.query_bias)[None]+self.bias


def fit_application(context, membership, labels, validation_context, validation_labels,
                    directory, seed=0, passes=80, maximum_passes=160,
                    validation_membership=None, kind='posterior', budget=None):
    if not 1 <= passes <= maximum_passes or kind not in ['posterior', 'label', 'hidden']:
        raise ValueError('Unknown readout or invalid registered optimization budget')
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    validation_membership = membership if validation_membership is None else validation_membership
    arrays = [np.asarray(v, np.float32) for v in [context, membership, labels,
              validation_context, validation_labels, validation_membership]]
    cp, x, y, vp, vy, vx = [torch.from_numpy(a) for a in arrays]
    if (cp.ndim != 2 or x.ndim != 2 or y.shape != (len(cp), len(x)) or
            vp.shape[1] != cp.shape[1] or vx.shape != x.shape or vy.shape != (len(vp), len(x)) or
            not all(torch.isfinite(a).all() for a in [cp, x, vp, vx])):
        raise ValueError('Readout arrays have inconsistent information identities')
    if kind == 'posterior' and cp.shape[1] != x.shape[1]:
        raise ValueError('Posterior head and feature membership inventory differ')
    identity = dict(kind=kind, hashes=[_array_hash(a) for a in arrays], seed=int(seed),
                    maximum_passes=maximum_passes, rank=8, batch_size=128, learning_rate=.01, weight_decay=1e-4)
    torch.set_num_threads(1)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = LearnedQueryReadout(cp.shape[1]) if kind == 'posterior' else VectorReadout(cp.shape[1], x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=.01, weight_decay=1e-4)
    rng = np.random.default_rng(seed); curve = []; start = 0
    checkpoint = directory/'optimizer.pt'
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=False, map_location='cpu')
        if state['identity'] != identity:
            raise ValueError('Readout resume input identity changed')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        rng.bit_generator.state = state['rng']; curve = state['curve']; start = state['completed_passes']
        if start > passes:
            raise ValueError('Cannot recover an earlier endpoint from later weights')
    for epoch in range(start, passes):
        if budget:
            budget()
        model.train(); order = rng.permutation(len(cp))
        for offset in range(0, len(order), 128):
            idx = order[offset:offset+128]; target = y[idx]; mask = torch.isfinite(target)
            if not mask.any():
                raise ValueError('No permitted training-query labels')
            optimizer.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(model(cp[idx], x)[mask], target[mask])
            loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            valid = torch.isfinite(vy)
            validation = float(torch.nn.functional.binary_cross_entropy_with_logits(model(vp, vx)[valid], vy[valid]))
        if not np.isfinite(validation):
            raise ValueError('Nonfinite readout validation')
        curve.append(dict(pass_number=epoch+1, validation_bce=validation))
        state = dict(identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     rng=rng.bit_generator.state, curve=curve, completed_passes=epoch+1)
        temporary = directory/'optimizer.tmp'; torch.save(state, temporary); temporary.replace(checkpoint)
        if epoch+1 in [80, 160] or epoch+1 == passes:
            temporary = directory/'milestone.tmp'; torch.save(state, temporary)
            temporary.replace(directory/f'epoch_{epoch+1:04d}.pt')
    info = dict(identity=identity, completed_passes=len(curve), validation_curve=curve,
                parameters=sum(p.numel() for p in model.parameters()), context_dimension=cp.shape[1],
                query_dimension=x.shape[1], training_episodes=len(cp), validation_episodes=len(vp),
                training_query_labels=int(torch.isfinite(y).sum()), episode_presentations=len(cp)*len(curve),
                no_analytical_initialization=True, no_analytical_dot_input=True,
                hidden_units_aligned_across_models=False, validation_used_for_selection=False,
                **validation_convergence([r['validation_bce'] for r in curve]))
    pd.DataFrame(curve).to_csv(directory/'validation_curve.csv', index=False)
    io.atomic_json(directory/'fit_information.json', info)
    return model, info


class ApplicationAdapter:
    def __init__(self, network, membership, readout, kind='posterior'):
        self.network = network.eval(); self.membership = torch.as_tensor(np.asarray(membership), dtype=torch.float32)
        self.readout = readout.eval(); self.kind = kind
        for p in network.parameters():
            p.requires_grad_(False)

    def eval(self):
        self.network.eval(); self.readout.eval(); return self

    def get_context_rep(self, support):
        return self.network.get_context_rep(support)

    def get_ft_output(self, query, context):
        with torch.no_grad():
            values = context if self.kind == 'hidden' else torch.softmax(self.network.context_to_task_output(context), -1)
            logits = self.readout(values, self.membership)
            padding = torch.full((len(logits), 1), float(torch.logit(torch.tensor(1e-7))))
            return torch.gather(torch.cat([logits, padding], 1), 1, query.long()).unsqueeze(-1)
