"""C: within-checkpoint argument traces, algebra and label-head information audit."""
import math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logsumexp
from leuven_expansion import stage1_collection as io
from . import mechanistic_study as study


def decompose(p, extended_p, membership, native, extended_native):
    p, extended_p, membership = [np.asarray(v, float) for v in [p, extended_p, membership]]
    if p.ndim != 1 or p.shape != extended_p.shape or p.shape != membership.shape:
        raise ValueError('Aligned context dimensions required')
    if not np.isfinite([p, extended_p, membership]).all():
        return dict(status='undefined_posterior', analytic_delta=np.nan, native_delta=float(extended_native-native),
                    residual_delta=np.nan, context_contributions=np.full_like(p, np.nan))
    if min(p.min(), extended_p.min(), membership.min()) < -1e-12 or membership.max() > 1+1e-12:
        raise ValueError('Probability or membership outside its domain')
    if not np.allclose([p.sum(), extended_p.sum()], 1, atol=1e-5):
        raise ValueError('Context posterior must be normalized')
    contribution = (extended_p-p)*membership
    m, extended_m = float(p@membership), float(extended_p@membership)
    residual, extended_residual = native-m, extended_native-extended_m
    delta = float(extended_native-native); shift = float(extended_residual-residual)
    if not np.isclose(delta, contribution.sum()+shift, atol=1e-12, rtol=0):
        raise ValueError('Native residual decomposition failed')
    return dict(status='defined', analytic_original=m, analytic_extended=extended_m,
                analytic_delta=float(contribution.sum()), native_delta=delta,
                residual_original=float(residual), residual_extended=float(extended_residual),
                residual_delta=shift, context_contributions=contribution)


def extension_identity(first, second, first_query, second_query):
    a, b = set(first), set(second)
    if first_query != second_query:
        raise ValueError('Conclusions differ; not a premise-extension comparison')
    if a < b:
        return dict(original_argument=1, extended_argument=2)
    if b < a:
        return dict(original_argument=2, extended_argument=1)
    raise ValueError('Arguments are not strict support-set extensions')


def head_information(weight, bias, contexts):
    """Softmax may be invertible on this model's context manifold; test rank."""
    w, b, c = [np.asarray(v, float) for v in [weight, bias, contexts]]
    if w.ndim != 2 or b.shape != (len(w),) or c.ndim != 2 or c.shape[1] != w.shape[1]:
        raise ValueError('Context-label head dimensions disagree')
    wc, bc = w-w.mean(0), b-b.mean()
    singular = np.linalg.svd(wc, compute_uv=False)
    rank = int(np.linalg.matrix_rank(wc)); full = rank == w.shape[1]
    logits = c@w.T+b; logp = logits-logsumexp(logits, axis=1, keepdims=True)
    recovered = (logp-logp.mean(1, keepdims=True)-bc)@np.linalg.pinv(wc).T
    return dict(centered_rank=rank, context_dimension=w.shape[1], label_dimension=len(w),
                full_column_rank=full, condition_number=float(singular[0]/singular[-1]) if full else np.inf,
                maximum_recovery_error=float(abs(recovered-c).max()) if c.size else 0.,
                interpretation='theoretically_injective_label_head; readout accessibility can still differ' if full else
                'rank_deficient_label_head; omitted directions possible, not established as behavioral cause')


def native_trace(model, support, query, padding):
    support = list(map(int, support)); query = int(query)
    if not support or len(support) != len(set(support)) or min(support) < 0 or max(support) >= padding or not 0 <= query < padding:
        raise ValueError('Unique real support/query identities required')
    padded = support+[padding] if len(support) == 1 else support
    model.eval()
    with torch.no_grad():
        s = torch.tensor([padded]); q = torch.tensor([[query]])
        embeddings = model.get_independent_rep(s)
        pooled = embeddings.mean(1)
        context_pre = model.independent_to_context(pooled)
        context = model.get_context_rep(s)
        labels = torch.softmax(model.context_to_task_output(context), -1)
        dependent_pre = model.independent_to_dependent(model.get_independent_rep(q))+model.context_to_dependent(context).unsqueeze(1)
        dependent = model.get_context_dependent_rep(q, context)
        logit = float(model.get_ft_output(q, context).item())
    def array(tensor):
        return tensor.detach().cpu().numpy().reshape(-1).copy()
    return dict(logit=logit, probability=float(expit(logit)), support_cardinality=len(support),
                padded_support=padded, sampler_in_distribution=len(support) in [1, 2],
                embeddings=embeddings[0].detach().cpu().numpy().copy(), pooled=array(pooled),
                context_pre=array(context_pre), context=array(context), posterior=array(labels),
                dependent_pre=array(dependent_pre), dependent=array(dependent))


def majority_baseline(human):
    human = np.asarray(human, float); human = human[np.isfinite(human)]
    if not len(human):
        raise ValueError('No observed human judgments')
    choice = float((human > .5).mean() >= .5)
    return dict(constant_argument2_rate=choice, item_majority_agreement=float(((human > .5) == bool(choice)).mean()),
                constant_probability=math.fsum(map(float, human))/len(human),
                demonstrates_nonmonotonic_computation=False, descriptive_in_sample_intercept_baseline=True)


def prepare():
    folder = study.OUTPUT/'C'; report = study.REPORT/'C'
    folder.mkdir(parents=True, exist_ok=True); report.mkdir(parents=True, exist_ok=True)
    path = folder/'manifest.json'
    if path.exists():
        record = study.read(path); study.causal_execution._verify(record['sources']); return record
    from .unified_evaluation import _tasks
    from iscci_validation.behavior import item_table
    tasks = _tasks('common'); items, _ = item_table('nonmonotonicity', tasks['nonmonotonicity'])
    tasks['nonmonotonicity'].to_csv(folder/'original_trials.csv', index=False)
    items.to_csv(folder/'original_items.csv', index=False)
    refs = [j for j in study.references() if j['representation'] == 'ISC64']
    if len(refs) != 16:
        raise ValueError('Four environments by four frozen seeds required')
    sources = {str(Path(j[k])): io.sha(Path(j[k])) for j in refs for k in ['matrix', 'checkpoint']}
    sources.update({str(p): io.sha(p) for p in [folder/'original_trials.csv', folder/'original_items.csv']})
    record = dict(references=refs, sources=sources, common_items=len(items), original_full_items=80,
                  missing_original_items=80-len(items), human_selection=False, exact_cardinality_domain=[1, 2],
                  decomposition_is_algebra_not_causal_mediation=True, hidden_units_aligned_across_models=False,
                  majority_baseline=majority_baseline(items.human))
    io.freeze(path, record)
    return record


def offline():
    """Original human items, frozen model traces, and exact per-context contributions."""
    from iscci_validation.training import load_trained_model
    from iscci_validation.simulations import _paired_arguments, score_arguments
    from .experience_math import Experience
    from .hybrid_improvements_application import scorer_parity
    from .unified_expansion import previous as original
    record = prepare(); rows = []; summaries = []; heads = []
    items = pd.read_csv(study.OUTPUT/'C/original_items.csv'); first, second = _paired_arguments(items)
    torch.set_num_threads(1)
    for j in record['references']:
        folder = study.OUTPUT/'C/traces'/j['id']
        if study.done(folder):
            rows.append(pd.read_csv(folder/'items.csv.gz')); heads.append(study.read(folder/'label_head_information.json')); continue
        study.budget(); before = io.sha(Path(j['checkpoint']))
        model, metadata = load_trained_model(Path(j['checkpoint']))
        matrix = pd.read_csv(j['matrix'], index_col=0)
        names = matrix.index.tolist(); lookup = {v: k for k, v in enumerate(names)}
        if metadata['object_names'] != names or metadata['task_names'] != matrix.columns.tolist():
            raise ValueError('Checkpoint identity differs from original frozen matrix')
        parity = scorer_parity(model, dict(nonmonotonicity=items, induction=first), names, original.previous.UPSTREAM)
        if parity.empty or not parity.passed.all():
            raise ValueError('Original C argument scorer parity failed')
        parity.to_csv(folder/'scorer_parity.csv', index=False)
        score1, score2 = score_arguments(model, first, names), score_arguments(model, second, names)
        experience = Experience(matrix.values); contexts = []; trace_arrays = {}; contributions = []; output = []
        for i, item in items.iterrows():
            args = []; queries = []
            for frame in [first, second]:
                a = frame.iloc[i]
                args.append([lookup[str(a[c])] for c in ['Premise 1', 'Premise 2', 'Premise 3'] if pd.notna(a[c])])
                queries.append(lookup[str(a['Conclusion'])])
            extension = extension_identity(*args, *queries)
            traces = [native_trace(model, s, q, len(names)) for s, q in zip(args, queries)]
            for k, trace in enumerate(traces):
                if not np.isclose(trace['logit'], [score1[i], score2[i]][k], atol=1e-5, rtol=0):
                    raise ValueError('Item trace failed native prediction parity')
                for key in ['pooled', 'context', 'context_pre', 'posterior', 'dependent_pre', 'dependent']:
                    trace_arrays[f'{i}_argument{k+1}_{key}'] = trace[key]
                contexts.append(trace['context'])
            a, b = extension['original_argument']-1, extension['extended_argument']-1
            base, extended = traces[a], traces[b]
            d = decompose(base['posterior'], extended['posterior'], matrix.values[queries[a]], base['probability'], extended['probability'])
            exact = [experience.infer(s) for s in args]
            exact_p = [float(v['posterior']@matrix.values[q]) if v['status'] == 'defined' else np.nan for v, q in zip(exact, queries)]
            row = dict(item_id=item.item_id, cluster_id=item.cluster_id, human=item.human,
                       environment=j['environment'], seed=j['seed'], model_id=j['id'], **extension,
                       argument1_logit=traces[0]['logit'], argument2_logit=traces[1]['logit'],
                       original_raw_margin=float(score2[i]-score1[i]), native_argument2=float(score2[i] > score1[i]),
                       original_probability=base['probability'], extended_probability=extended['probability'],
                       original_support_count=len(args[a]), extended_support_count=len(args[b]),
                       sampler_in_distribution=base['sampler_in_distribution'] and extended['sampler_in_distribution'],
                       exact_original_status=exact[a]['status'], exact_extended_status=exact[b]['status'],
                       exact_original=exact_p[a], exact_extended=exact_p[b], exact_delta=exact_p[b]-exact_p[a],
                       context_change=float(np.linalg.norm(extended['context']-base['context'])),
                       dependent_change=float(np.linalg.norm(extended['dependent']-base['dependent'])),
                       context_gate_switch=float(np.mean((base['context_pre'] > 0) != (extended['context_pre'] > 0))),
                       dependent_gate_switch=float(np.mean((base['dependent_pre'] > 0) != (extended['dependent_pre'] > 0))),
                       posterior_entropy_change=float(-np.sum(extended['posterior']*np.log(np.maximum(extended['posterior'], 1e-30)))+
                                                        np.sum(base['posterior']*np.log(np.maximum(base['posterior'], 1e-30)))),
                       **{k: v for k, v in d.items() if k != 'context_contributions'})
            output.append(row)
            contributions.append(pd.DataFrame(dict(item_id=item.item_id, context_id=matrix.columns,
                probability_change=extended['posterior']-base['posterior'], conclusion_membership=matrix.values[queries[a]],
                contribution=d['context_contributions'])))
        frame = pd.DataFrame(output); frame.to_csv(folder/'items.csv.gz', index=False)
        pd.concat(contributions, ignore_index=True).to_csv(folder/'context_contributions.csv.gz', index=False)
        np.savez_compressed(folder/'traces.npz', **trace_arrays)
        head = dict(environment=j['environment'], seed=j['seed'], model_id=j['id'],
                    **head_information(model.context_to_task_output.weight.detach().numpy(),
                       model.context_to_task_output.bias.detach().numpy(), np.array(contexts)))
        io.freeze(folder/'label_head_information.json', head)
        if io.sha(Path(j['checkpoint'])) != before:
            raise ValueError('Frozen C checkpoint changed')
        study.finish(folder, checkpoint_sha256=before, original_scorer_parity=True)
        rows.append(frame); heads.append(head); study.budget()
    all_items = pd.concat(rows, ignore_index=True)
    all_items.to_csv(study.REPORT/'C/item_decompositions.csv.gz', index=False)
    pd.DataFrame(heads).to_csv(study.REPORT/'C/label_head_information.csv', index=False)
    for (environment, seed), group in all_items.groupby(['environment', 'seed']):
        summaries.append(dict(environment=environment, seed=seed, items=len(group),
             argument2_rate=group.native_argument2.mean(), native_probability_delta=group.native_delta.mean(),
             mathematical_probability_delta=group.analytic_delta.mean(), residual_delta=group.residual_delta.mean(),
             exact_defined=int(np.isfinite(group.exact_delta).sum()),
             human_directional_agreement=float(((group.original_raw_margin > 0) == (group.human > .5)).mean()),
             majority_baseline_agreement=record['majority_baseline']['item_majority_agreement']))
    pd.DataFrame(summaries).to_csv(study.REPORT/'C/per_seed_summary.csv', index=False)
    return all_items
