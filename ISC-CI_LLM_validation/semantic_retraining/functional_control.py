"""Two fixed common controllers over immutable, within-model semantic hubs."""
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from leuven_expansion import stage1_collection as io
from . import functional_study as study
from .functional_math import pair_holdout, control_metrics
from .environment_interactions_controls import _array_hash

REPRESENTATIONS = ['R0', 'R3_joint', 'R3w_matched', 'R5_PCA64', 'R6_SVD64', 'R7_RP64']


def validate_representation(hub):
    if np.shape(hub)!=(228,64) or not np.isfinite(hub).all():
        raise ValueError('Frozen common228 by64 representation required')
    return True


class Controller(torch.nn.Module):
    def __init__(self, hub, feature_tasks, task_count, family, seed):
        super().__init__()
        if family not in ['direct', 'learned']:
            raise ValueError('Only two registered controller families')
        self.family = family
        self.register_buffer('hub', torch.as_tensor(np.array(hub, dtype=np.float32, copy=True)))
        self.register_buffer('feature_tasks', torch.tensor(np.asarray(feature_tasks), dtype=torch.long))
        width = self.hub.shape[1]; outputs = len(feature_tasks)
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.skip = torch.nn.Linear(width, outputs)
            if family == 'learned':
                self.task = torch.nn.Embedding(task_count, 16)
                self.hub_dependent = torch.nn.Linear(width, 128)
                self.task_dependent = torch.nn.Linear(16, 128)
                self.output = torch.nn.Linear(128, outputs)
            for name, p in self.named_parameters():
                torch.nn.init.uniform_(p, -.01, .01)

    def forward(self, objects, cues):
        h = self.hub[objects]; logits = self.skip(h)
        if self.family == 'learned':
            task = torch.sigmoid(self.task(cues))
            dependent = torch.sigmoid(self.hub_dependent(h)+self.task_dependent(task))
            logits = logits+self.output(dependent)
        return logits

    def predict(self, objects, cues):
        p = torch.sigmoid(self(objects, cues))
        return p*(cues[:, None] == self.feature_tasks) if self.family == 'direct' else p


def controller_loss(logits, target, cues, model):
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction='none')
    if model.family == 'direct':
        loss = loss*(cues[:, None] == model.feature_tasks)
    return loss.mean()


def native_predictions(data, checkpoint, condition, pairs):
    from .mechanistic_learning import ObjectiveModel
    before=io.sha(Path(checkpoint)); wrapper=ObjectiveModel(data,0,condition)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    wrapper.base.load_state_dict(saved.get('state_dict',saved))
    # The release overrides train(x,y); its inherited eval() is therefore invalid.
    torch.nn.Module.train(wrapper.base,False)
    predictions=[]
    with torch.no_grad():
        for start in range(0,len(pairs),64):
            pp=np.asarray(pairs)[start:start+64]
            inputs=[torch.nn.functional.one_hot(torch.tensor(pp[:,0]),len(data.object_ids)).float(),
                    torch.nn.functional.one_hot(torch.tensor(pp[:,1]),36).float()]
            predictions.append(wrapper(inputs).sigmoid().numpy())
    if io.sha(Path(checkpoint))!=before:
        raise ValueError('Native checkpoint changed')
    return np.concatenate(predictions)


def pack_relevant_predictions(prediction,tasks,cues):
    ids=[np.flatnonzero(tasks==t) for t in cues]
    return dict(probability=np.concatenate([prediction[i,ff] for i,ff in enumerate(ids)]),
                feature_indices=np.concatenate(ids).astype(np.int32),
                offsets=np.r_[0,np.cumsum([len(ff) for ff in ids])])


def fit_controller(hub, values, tasks, pairs, train_rows, family, seed, directory, epochs=40, budget=None):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    arrays = [np.asarray(v) for v in [hub, values, tasks, pairs, train_rows]]
    identity = dict(hashes=[_array_hash(a) for a in arrays], family=family, seed=int(seed),
                    batch_size=64, learning_rate=.05, maximum_epochs=40)
    if not 1 <= epochs <= 40:
        raise ValueError('Only registered controller schedule/prefixes allowed')
    torch.set_num_threads(1)
    model = Controller(hub, tasks, int(np.max(tasks))+1, family, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=.05)
    rng = np.random.default_rng(seed); curve = []; start = 0
    checkpoint = directory/'resume.pt'
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if saved['identity'] != identity:
            raise ValueError('Controller resume identity differs')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        rng.bit_generator.state = saved['rng']; curve = saved['curve']; start = saved['epoch']
        if start > epochs:
            raise ValueError('Later weights cannot supply an earlier endpoint')
    pairs = np.asarray(pairs); values = np.asarray(values)
    for epoch in range(start, epochs):
        if budget:
            budget()
        began = time.process_time(); total = 0
        order = rng.permutation(train_rows)
        for offset in range(0, len(order), 64):
            rows = order[offset:offset+64]; objects, cues = [torch.tensor(pairs[rows, k]) for k in range(2)]
            target = torch.from_numpy(values[pairs[rows, 0]].astype(np.float32))*(cues[:, None] == model.feature_tasks)
            optimizer.zero_grad(); loss = controller_loss(model(objects, cues), target, cues, model)
            loss.backward(); optimizer.step(); total += float(loss.detach())*len(rows)
        curve.append(dict(epoch=epoch+1, bce=total/len(order), cpu_seconds=time.process_time()-began))
        if not np.isfinite(curve[-1]['bce']):
            raise ValueError('Nonfinite controller fit')
        saved = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), rng=rng.bit_generator.state,
                     curve=curve, epoch=epoch+1, identity=identity)
        temporary = directory/'resume.tmp'; torch.save(saved, temporary); temporary.replace(checkpoint)
        if epoch+1 in [1, 40]:
            temporary = directory/'model.tmp'; torch.save(saved, temporary); temporary.replace(directory/f'epoch_{epoch+1:03d}.pt')
    pd.DataFrame(curve).to_csv(directory/'learning_curve.csv', index=False)
    return model.eval(), curve


def planned_jobs(environments, seeds, draws):
    return [dict(id=f'A_{env}_{rep}_seed{s}_draw{d}_{family}', environment=env, condition=rep,
                 seed=int(s), draw=int(d), family=family, encoder_training=False)
            for env in environments for rep in REPRESENTATIONS for s in seeds for d in draws
            for family in ['direct', 'learned']]


def representation(environment, condition, seed):
    from . import mechanistic_semantic as semantic
    record = study.read(study.previous.OUTPUT/'A/manifest.json')
    if environment=='nova':
        extra=study.read(study.previous.OUTPUT/'A/conditional/manifest.json')
        record=dict(environments=record['environments']+extra['additional_environments'],jobs=record['jobs']+extra['jobs'])
    e = next(e for e in record['environments'] if e['id'] == environment)
    actual = 'R3w_native_expectation' if condition == 'R3w_matched' else condition
    if condition.startswith(('R5_', 'R6_', 'R7_')):
        source_seed = seed if condition == 'R7_RP64' else 0
        base = next(j for j in record['jobs'] if j['environment'] == environment and j['condition'] == 'R0' and j['scope'] == 'full' and j['seed'] == source_seed)
        ident = base['id'].replace('_R0_', '_'+condition+'_')
        folder = study.previous.OUTPUT/'A/analytic_controls'/ident
        path = folder/'representations.npz'
        if not path.exists():
            raise ValueError('Existing analytic representation unavailable: '+str(path))
        with np.load(path) as z:
            values = z['hub'].copy()
        job = base
    else:
        job = next(j for j in record['jobs'] if j['environment'] == environment and j['condition'] == actual and j['scope'] == 'full' and j['seed'] == seed)
        if condition == 'R0':
            values = semantic.old._hub(job['checkpoint'])
            path = Path(job['checkpoint'])
        else:
            path = Path(job['directory'])/'epoch_040/representations.npz'
            with np.load(path) as z:
                values = z['hub'].copy()
    data, audit = semantic.dataset_for(job)
    indices = np.asarray(e['common_indices'], int)
    validate_representation(values[indices])
    return values[indices], data, indices, dict(path=str(path), sha256=io.sha(path),
        full_pretraining_objects=len(data.object_ids), full_pretraining_features=len(data.feature_ids),
        independent_representation_seeds=4 if condition not in ['R5_PCA64', 'R6_SVD64'] else 1)


def dataset(environment):
    h, full, indices, provenance = representation(environment, 'R0', 0)
    values = full.values[indices].copy(); tasks = full.feature_tasks.copy()
    lookup = {int(old): new for new, old in enumerate(indices)}
    pairs = np.array([(lookup[int(o)], int(t)) for o,t in full.pairs if int(o) in lookup], dtype=int)
    return values, tasks, pairs, [full.object_ids[i] for i in indices]


def prepare():
    from .functional_sources import capability_inventory
    capability_inventory()
    folder = study.OUTPUT/'A'; folder.mkdir(parents=True, exist_ok=True)
    path = folder/'manifest.json'
    if path.exists():
        return study.read(path)
    jobs = planned_jobs(study.config()['primary_environments'], study.config()['seeds'], [0,1]); inputs = {}
    for env in study.config()['primary_environments']:
        values, tasks, pairs, objects = dataset(env)
        splits = [pair_holdout(pairs, .2, 20261214+d) for d in range(2)]
        target = folder/'inputs'/env; target.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target/'targets.npz', values=values, tasks=tasks, pairs=pairs, objects=np.asarray(objects, str))
        io.freeze(target/'splits.json', splits)
        inputs[env] = dict(directory=str(target), hashes={str(p):io.sha(p) for p in target.iterdir() if p.is_file()})
        for rep in REPRESENTATIONS:
            for seed in range(4):
                _, _, _, source = representation(env, rep, seed)
                inputs[env].setdefault('representations', []).append(dict(condition=rep,seed=seed,**source))
    for j in jobs:
        j['directory'] = str(folder/'controllers'/j['id'])
    result = dict(jobs=jobs, inputs=inputs, max_new_fits=192, new_encoders=0, new_ci=0,
                  source_human_outcomes_used=False, downstream_objects=228, schedule=study.config()['controller'])
    io.freeze(path, result); return result


def fit_job(job, epochs=40):
    folder = Path(job['directory'])
    if study.done(folder):
        return
    study.require_training_gate()
    h, _, _, provenance = representation(job['environment'], job['condition'], job['seed'])
    inputdir = Path(job.get('input_directory',prepare()['inputs'].get(job['environment'],{}).get('directory','')))
    with np.load(inputdir/'targets.npz') as z:
        values, tasks, pairs = [z[k].copy() for k in ['values','tasks','pairs']]
    split = study.read(inputdir/'splits.json')[job['draw']]
    scaler = StandardScaler().fit(h[np.unique(pairs[split['train'],0])]); h = scaler.transform(h).astype(np.float32)
    io.freeze(folder/'source.json', dict(provenance, encoder_weights_frozen=True,
        scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
        split=split, target_sha256=io.sha(inputdir/'targets.npz')))
    with study.blocking_lock(study.OUTPUT/'training_lock'):
        model, curve = fit_controller(h, values, tasks, pairs, split['train'], job['family'], job['seed'], folder, epochs, study.budget)
    if epochs < 40:
        return
    summaries = []; rows = []
    for scope, selected in [('practiced',split['train']),('heldout_pair',split['test'])]:
        for start in range(0,len(selected),64):
            ids = np.asarray(selected[start:start+64]); pp = pairs[ids]
            with torch.no_grad():
                pred = model.predict(torch.tensor(pp[:,0]),torch.tensor(pp[:,1])).numpy()
            target = values[pp[:,0]]*(tasks[None,:] == pp[:,1,None])
            for k, (o,t) in enumerate(pp):
                if t >=33:
                    domain = 'size' if t==33 else 'category' if t==34 else 'identity'
                else:
                    domain = 'semantic'
                metric = control_metrics(pred[k:k+1],target[k:k+1],tasks,np.array([t]))
                rows.append(dict(row=int(ids[k]), object=int(o), task=int(t), domain=domain, scope=scope,
                                 competition_positive_features=int(values[o,tasks!=t].sum()), **metric))
    frame = pd.DataFrame(rows); frame.to_csv(folder/'item_metrics.csv.gz', index=False)
    # Full, unrounded predictions are retained independently of summary metrics.
    predictions = []; packed=[]; unconditional_rows=[]
    with torch.no_grad():
        for start in range(0,len(pairs),64):
            pp = pairs[start:start+64]
            prediction=model.predict(torch.tensor(pp[:,0]),torch.tensor(pp[:,1])).numpy()
            packed.append(pack_relevant_predictions(prediction,tasks,pp[:,1]))
            if job['family']=='direct':
                unmasked=model(torch.tensor(pp[:,0]),torch.tensor(pp[:,1])).sigmoid().numpy()
                target=values[pp[:,0]]*(tasks[None,:]==pp[:,1,None])
                for k,(o,t) in enumerate(pp):
                    unconditional_rows.append(dict(row=start+k,object=int(o),task=int(t),
                        **control_metrics(unmasked[k:k+1],target[k:k+1],tasks,np.array([t]))))
    offsets=[0]
    for chunk in packed:
        offsets.extend((chunk['offsets'][1:]+offsets[-1]).tolist())
    np.savez_compressed(folder/'predictions.npz',probability=np.concatenate([c['probability'] for c in packed]),
        feature_indices=np.concatenate([c['feature_indices'] for c in packed]),offsets=np.asarray(offsets),pairs=pairs)
    if unconditional_rows:
        pd.DataFrame(unconditional_rows).to_csv(folder/'unconditional_item_metrics.csv.gz',index=False)
    io.freeze(folder/'prediction_storage.json',dict(exact_task_relevant_float32_predictions=True,
        irrelevant_cell_statistics='item_metrics.csv.gz; all cell probabilities reproducible from frozen checkpoint',
        no_precision_reduction=True))
    study.finish(folder, **job, epochs=40, frozen_hub=True)


def run(allow_training=False):
    record = prepare()
    if not allow_training:
        return dict(complete=False, planned_fits=len(record['jobs']))
    for j in record['jobs']:
        fit_job(j)
    from . import functional_control_analysis as analysis
    analysis.native_systems(); analysis.summarize()
    decision=analysis.conditional_nova()
    if decision['triggered']:
        for j in analysis.prepare_nova()['jobs']:
            fit_job(j)
        analysis.summarize_nova()
    return dict(complete=True, fits=len(record['jobs']), new_semantic_encoders=0)
