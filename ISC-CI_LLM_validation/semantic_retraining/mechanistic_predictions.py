"""E prospective bank: model-only selection; no new behavioral responses."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from leuven_expansion import stage1_collection as io
from . import mechanistic_study as study, mechanistic_noise as noise

REQUIRED = ['family', 'scientific_question', 'competing_accounts', 'manipulation', 'candidate_stimuli',
            'predictions', 'predicted_effect', 'environmental_statistics', 'seed_robustness', 'confounds',
            'behavioral_measure', 'falsification', 'provenance', 'new_responses_collected']


def validate_prediction(record):
    missing = [k for k in REQUIRED if k not in record]
    if missing:
        raise ValueError('Missing prospective design fields: '+str(missing))
    if record['new_responses_collected'] is not False:
        raise ValueError('No new responses authorized')
    return record


def _record(family, row, effect, predictions, question, accounts, manipulation, source):
    return validate_prediction(dict(family=family, scientific_question=question,
        competing_accounts=accounts, manipulation=manipulation,
        candidate_stimuli=str({k: row[k] for k in ['premise', 'additional_premise', 'conclusion'] if k in row}),
        predictions=predictions, predicted_effect=float(effect),
        environmental_statistics=str({k: row[k] for k in ['environment', 'shared_contexts', 'conclusion_shared_contexts'] if k in row}),
        seed_robustness=float(row.get('seed_direction_agreement', np.nan)),
        confounds='object familiarity, wording, feature redundancy, exposure compliance, premise order',
        behavioral_measure='counterbalanced within-item inductive-strength ratings',
        falsification='independent shared-item human mechanism contrast has opposite sign or excludes the frozen predicted contrast',
        provenance=str(source), new_responses_collected=False, original_human_item=False,
        domain='existing semantic knowledge; noisy cues require an explicit controlled-learning design'))


def run(allow_training=False):
    from iscci_validation.training import load_trained_model
    from . import mechanistic_integration as integration
    folder = study.OUTPUT/'E'
    if study.done(folder):
        return dict(complete=True, new_responses=0)
    source = study.OUTPUT/'C/prospective/prediction_bank.csv.gz'
    bank = pd.read_csv(source); records = []; sources = {str(source): io.sha(source)}
    for row in bank.to_dict('records'):
        records.append(_record('context_application_nonmonotonicity', row, row['mechanism_difference'],
            str(dict(native=row['native_delta'], mathematical=row['analytic_delta'], native_seed_deltas=row['native_seed_deltas'],
                     mathematical_seed_deltas=row['analytic_seed_deltas'])),
            'Does native query computation support different premise-extension effects at the same learned context probabilities?',
            'native learned application versus explicit mathematical application',
            'add one premise, hold conclusion and predicate fixed', source))
    numeric = []
    for env in study.config()['primary_environments']:
        selected = bank[bank.environment.eq(env)].reset_index(drop=True)
        if selected.empty:
            continue
        refs = [r for r in noise.prepare()['references'] if r['environment'] == env]
        matrix = pd.read_csv(refs[0]['matrix'], index_col=0); lookup = {n: i for i, n in enumerate(matrix.index)}
        a = np.array([lookup[n] for n in selected.premise]); b = np.array([lookup[n] for n in selected.additional_premise]); q = np.array([lookup[n] for n in selected.conclusion])
        support = np.vstack([np.column_stack([a, np.full(len(a), len(matrix))]), np.column_stack([a, b])])
        query = np.tile(q, 2); count = len(a); differences = []
        for ref in refs:
            job = next(j for j in noise.jobs() if j['reference_id'] == ref['id'] and j['posterior'] == 'learned' and
                       j['family'] == 'N6' and j['level'] == 1 and j['corruption_draw'] == 0)
            if not study.done(Path(job['directory'])):
                raise ValueError('Completed B anchor required before E predictions')
            z, params = noise.corruption(env, 'N6', 1, 0, 'test'); readout = noise.load_readout(job)
            network, _ = load_trained_model(Path(ref['checkpoint'])); network.eval()
            cp = []; native = []
            with torch.no_grad():
                for start in range(0, len(support), 32):
                    c = network.get_context_rep(torch.tensor(support[start:start+32]))
                    cp.extend(network.context_to_task_output(c).softmax(-1).numpy())
                    native.extend(network.get_ft_output(torch.tensor(query[start:start+32, None]), c).squeeze(-1).squeeze(-1).sigmoid().numpy())
            cp = np.array(cp); analytic = np.sum(cp*z[query], axis=1)
            learned = noise._predict(readout, cp, z)[np.arange(len(query)), query]
            corrected_z = noise.correct_process(z, study.read(Path(job['directory'])/'estimated_process.json'))
            corrected = np.sum(cp*corrected_z[query], axis=1)
            values = dict(native=np.array(native), analytic=analytic, learned=learned, corrected=corrected)
            differences.append((learned[count:]-learned[:count])-(analytic[count:]-analytic[:count]))
            for name, predictions in values.items():
                for i, delta in enumerate(predictions[count:]-predictions[:count]):
                    numeric.append(dict(environment=env, seed=ref['seed'], candidate_index=i, mechanism=name,
                        extended_minus_original_probability=float(delta)))
            sources[str(Path(job['directory'])/'epoch_0080.pt')] = io.sha(Path(job['directory'])/'epoch_0080.pt')
            study.budget()
        d = np.array(differences)
        for i, row in selected.iterrows():
            effect = float(d[:, i].mean()); agreement = float((np.sign(d[:, i]) == np.sign(effect)).mean())
            if agreement < .75 or abs(effect) < .01:
                continue
            row = dict(row); row['seed_direction_agreement'] = agreement
            records.append(_record('information_quality', row, effect, str(dict(seed_paired_differences=d[:, i].tolist())),
                'Does information degradation alter the relative effect of learned versus mathematical query application?',
                'compensatory learned application versus uncorrected and reliability-corrected mathematical application',
                'controlled learning of accurate versus incomplete property cues; freeze N6 intermediate noise for model predictions', source))
    d_manifest = integration.prepare(); prospective_native = []
    for j in d_manifest['jobs']:
        if not j['new_ci_fit']:
            continue
        selected = bank[bank.environment.eq(j['environment'])].reset_index(drop=True)
        matrix = pd.read_csv(integration.reference(j)['matrix'], index_col=0); lookup = {n: i for i, n in enumerate(matrix.index)}
        network, _ = load_trained_model(Path(j['directory'])/'native_end_to_end/checkpoint.pt')
        from .mechanistic_nonmonotonicity import native_trace
        for i, row in selected.iterrows():
            a, b, q = [lookup[row[k]] for k in ['premise', 'additional_premise', 'conclusion']]
            singleton = native_trace(network, [a], q, len(matrix))['probability']; pair = native_trace(network, [a, b], q, len(matrix))['probability']
            prospective_native.append(dict(environment=j['environment'], condition=j['condition'], seed=j['seed'], candidate_index=i, delta=pair-singleton))
    if prospective_native:
        table = pd.DataFrame(prospective_native)
        for (env, condition, candidate), group in table.groupby(['environment', 'condition', 'candidate_index']):
            row = bank[bank.environment.eq(env)].iloc[candidate].to_dict()
            native = np.array(__import__('ast').literal_eval(row['native_seed_deltas']))
            modified = group.sort_values('seed').delta.to_numpy(); delta = modified-native
            agreement = float((np.sign(delta) == np.sign(delta.mean())).mean())
            if agreement >= .75 and abs(delta.mean()) >= .01:
                row['seed_direction_agreement'] = agreement
                records.append(_record('semantic_learning', row, delta.mean(), str(dict(native=native.tolist(), modified=modified.tolist(), condition=condition)),
                    'Do learning objectives alter subsequent contextual predictions for the same semantic environment?',
                    'objective-dependent information accessibility versus invariant semantic inference',
                    'change training objective during controlled acquisition; hold semantic targets and context sampling fixed', source))
        table.to_csv(folder/'new_encoder_candidate_predictions.csv', index=False)
    pd.DataFrame(numeric).to_csv(folder/'information_quality_candidate_predictions.csv', index=False)
    pd.DataFrame(records, columns=None if records else REQUIRED).to_csv(folder/'prospective_predictions.csv.gz', index=False)
    prior = study.previous.REPORT/'novel_predictions.csv'
    if prior.exists():
        import shutil
        shutil.copy2(prior, folder/'retained_experience_predictions.csv'); sources[str(prior)] = io.sha(prior)
    counts = pd.Series([r['family'] for r in records], dtype=str).value_counts().to_dict()
    io.freeze(folder/'manifest.json', dict(sources=sources, records=len(records), families=counts,
        semantic_learning_status='eligible predictions retained' if counts.get('semantic_learning') else 'no robust qualifying objective-linked prediction',
        information_quality_status='eligible predictions retained' if counts.get('information_quality') else 'no robust qualifying noise-linked prediction',
        absence_is_not_filled_with_speculative_numbers=True, new_responses_collected=False, human_selection=False))
    study.finish(folder); return dict(complete=True, predictions=len(records), new_responses=0)
