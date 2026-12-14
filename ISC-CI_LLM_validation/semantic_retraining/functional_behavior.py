"""Outcome-blind identity/independence audit and sampler-correct predictions."""
import ast
import json
import numpy as np
import pandas as pd
from leuven_expansion import stage1_collection as io
from . import functional_study as study, mechanistic_noise as noise
from .functional_math import premise_extension


def argument_signature(premises, conclusion):
    return json.dumps([sorted(premises), conclusion], separators=(',',':'))


def identity_mapper(names, aliases):
    canonical = {str(n).casefold():str(n) for n in names}
    alias = {str(a).casefold():str(b) for a,b in aliases.items() if str(b) in names}
    return lambda name: canonical.get(str(name).casefold(),alias.get(str(name).casefold()))


def coverage_gate(retained, total):
    passed = retained >= 20 and total > 0 and retained/total >= .5
    return dict(passed=bool(passed),status='eligible_pending_independence' if passed else 'incompatible',
                retained=retained,total=total,fraction=retained/total if total else 0.)


def independence_gate(retained,total,overlapping_eligible):
    unused = retained-overlapping_eligible
    return dict(passed=bool(coverage_gate(unused,total)['passed']),
                unused_eligible_items=unused,
                limitation='Unused items are not a new experiment; previously evaluated arguments do not count toward independent coverage')


def workbook_argument(row,mapper):
    premises=[row.get(f'PREMISE CATEGORY {i}') for i in [1,2,3,4]]
    premises=[p for p in premises if p is not None and not pd.isna(p) and str(p)!='-99']
    mapped=[mapper(p) for p in premises]; q=mapper(row.get('CONCLUSION CATEGORY'))
    reasons=[]
    if any(p is None for p in mapped) or q is None: reasons.append('unmapped_concept_or_general_category')
    if len(mapped) not in [1,2] or len(set(premises))!=len(premises): reasons.append('unsupported_support_set')
    if str(row.get('PROPERTY',-99)) not in ['-99','-99.0']: reasons.append('nonblank_property_not_represented_by_frozen_model')
    return mapped,q,';'.join(reasons)


def bhatia_audit():
    folder=study.OUTPUT/'C/Bhatia_coverage'
    if study.done(folder): return study.read(folder/'registration.json')
    historical,_,source=historical_signatures()
    aliases=pd.read_csv(source/'leuven_dataset/leuven_singular_to_plural.csv',index_col=0)
    matrices={env:pd.read_csv(next(r for r in noise.prepare()['references'] if r['environment']==env and r['representation']=='ISC64' and r['seed']==0)['matrix'],index_col=0)
              for env in ['human_unified','v6']}
    mapper=identity_mapper(matrices['human_unified'].index.tolist(),dict(zip(aliases.plural,aliases.singular)))
    archive=study.OUTPUT/'external_sources/Bhatia2024_tables'
    if not (archive/'complete.json').exists(): raise ValueError('Public original Bhatia workbook archive required')
    study.done(archive); records=[]; summaries=[]
    for path in sorted(archive.glob('*.xlsx')):
        for sheet in pd.ExcelFile(path).sheet_names:
            columns=pd.read_excel(path,sheet_name=sheet,nrows=0).columns
            keep=[c for c in columns if c.startswith('PREMISE CATEGORY') or c in ['CONCLUSION CATEGORY','PROPERTY','GROUP']]
            frame=pd.read_excel(path,sheet_name=sheet,usecols=keep)
            part=[]
            for i,row in enumerate(frame.to_dict('records')):
                pp,q,reason=workbook_argument(row,mapper)
                if not reason:
                    for env,matrix in matrices.items():
                        indices=[matrix.index.get_loc(p) for p in pp]
                        if not (matrix.values[indices].prod(0)>0).any(): reason+=';zero_joint_evidence_'+env
                sig=argument_signature(pp,q) if not reason else ''
                part.append(dict(dataset='Bhatia2024/'+sheet,source_file=path.name,source_index=i,
                    eligible=not reason,reason=reason,signature=sig,historical_overlap=sig in historical,
                    human_outcomes_available='DATA' in columns,
                    source_role='human strength judgments' if path.name=='data - predictive accuracy.xlsx' else 'published phenomenon/norm/model examples; not automatically new human responses'))
            retained=sum(r['eligible'] for r in part); overlap=sum(r['eligible'] and r['historical_overlap'] for r in part)
            summaries.append(dict(dataset='Bhatia2024/'+sheet,**coverage_gate(retained,len(part)),
                independence_gate=independence_gate(retained,len(part),overlap),
                human_outcomes_available='DATA' in columns,source_role=part[0]['source_role'] if part else 'empty'))
            records.extend(part)
    pd.DataFrame(records).to_csv(folder/'item_coverage.csv.gz',index=False)
    pd.DataFrame(summaries).to_csv(folder/'coverage_summary.csv',index=False)
    record=dict(summaries=summaries,human_outcome_columns_not_read=True,
        source_archive_sha256=io.sha(archive/'manifest.json'),source_model_code_available=True,
        source_model='summed premise Feature-BERT memberships; conclusion-normalized dot product; optional premise normalization and property-similarity weights',
        published_predictions_in_source_workbooks=True,
        baseline_status='published model exists; do not relabel our weighted overlap as Bhatia. No new model calls or Feature-BERT reconstruction authorized.',
        source='https://osf.io/gebqv/',paper='https://doi.org/10.1037/rev0000446')
    io.freeze(folder/'registration.json',record); study.finish(folder); return record


def historical_signatures():
    from iscci_validation.behavior import load_tasks
    ref = noise.prepare()['references'][0]
    source = study.ROOT/'upstream/IntegratedSemanticsControlContextInference/data'
    if not source.exists():
        from .unified_expansion import previous
        source = previous.previous.UPSTREAM/'data'
    tasks = load_tasks(source); signatures = set(); rows = []
    for task,frame in tasks.items():
        for row in frame.to_dict('records'):
            args = [('',None)] if 'Premise 1' in frame and 'Conclusion' in frame else [(f'Argument {a}-',None) for a in [1,2]]
            for prefix,_ in args:
                conclusion = row.get(prefix+'Conclusion')
                if not isinstance(conclusion,str):
                    continue
                premises = [row.get(prefix+f'Premise {p}') for p in [1,2,3]]
                premises = [p for p in premises if isinstance(p,str) and p.strip()]
                sig = argument_signature(premises,conclusion); signatures.add(sig)
                rows.append(dict(task=task,dataset=row.get('Dataset',task),signature=sig))
    return signatures,pd.DataFrame(rows),source


def audit():
    folder = study.OUTPUT/'C/coverage_v2'
    if study.done(folder):
        return study.read(folder/'registration.json')
    historical,prior,source = historical_signatures()
    prior.to_csv(folder/'historical_argument_signatures.csv.gz',index=False)
    aliasfile = source/'leuven_dataset/leuven_singular_to_plural.csv'
    aliases = pd.read_csv(aliasfile,index_col=0)
    ref = next(r for r in noise.prepare()['references'] if r['environment']=='human_unified' and r['representation']=='ISC64' and r['seed']==0)
    names = pd.read_csv(ref['matrix'],index_col=0).index.tolist()
    mapper = identity_mapper(names,dict(zip(aliases.plural,aliases.singular)))
    external = study.OUTPUT/'external_sources/Han2023'
    if not (external/'complete.json').exists():
        raise ValueError('Pinned external source archive required; run the unpaid source fetch first')
    study.done(external)
    definitions = [
        ('Han2023_Experiment1',external/'data/experiment_1/aggregated_human_ratings.csv',
         ['stronger_arg_premises','stronger_arg_conclusion','weaker_arg_premises','weaker_arg_conclusion','phenomenon']),
        ('Han2023_Experiment2',external/'data/experiment_2/experiment_trials.csv',['premises','conclusion','domain','conclusion_type'])]
    items = []; summaries = []
    matrices = {env:pd.read_csv(next(r for r in noise.prepare()['references'] if r['environment']==env and r['representation']=='ISC64' and r['seed']==0)['matrix'],index_col=0)
                for env in ['human_unified','v6']}
    for dataset,path,columns in definitions:
        frame = pd.read_csv(path,usecols=columns).drop_duplicates()
        for idx,row in enumerate(frame.to_dict('records')):
            args = [('stronger_arg_premises','stronger_arg_conclusion'),('weaker_arg_premises','weaker_arg_conclusion')] if 'stronger_arg_premises' in row else [('premises','conclusion')]
            mapped = []; reasons=[]; signatures=[]; evidence=[]
            for pc,qc in args:
                pp = ast.literal_eval(row[pc]); qq = row[qc]
                mp = [mapper(p) for p in pp]; mq = mapper(qq)
                signatures.append(argument_signature([p if p is not None else str(o).casefold() for p,o in zip(mp,pp)],mq if mq is not None else str(qq).casefold()))
                if any(p is None for p in mp) or mq is None:
                    reasons.append('unmapped_concept_or_general_category')
                if len(pp) not in [1,2] or len(set(pp)) != len(pp):
                    reasons.append('unsupported_support_set')
                mapped.append(dict(premises=mp,conclusion=mq))
                if not reasons:
                    for env,matrix in matrices.items():
                        ids = [matrix.index.get_loc(p) for p in mp]
                        positive = bool((matrix.values[ids].prod(0)>0).any())
                        evidence.append(dict(environment=env,positive_joint_evidence=positive))
                        if not positive:
                            reasons.append('zero_joint_evidence_'+env)
            overlaps = sum(s in historical for s in signatures)
            items.append(dict(dataset=dataset,source_index=idx,phenomenon=row.get('phenomenon','argument_strength'),
                eligible=not reasons,reason=';'.join(sorted(set(reasons))),mapped=json.dumps(mapped),
                signatures=json.dumps(signatures),historical_argument_overlaps=overlaps,
                independence='development' if overlaps else 'unused_items' if dataset.endswith('2') else 'unused_conditions_or_items',
                evidence=json.dumps(evidence)))
        part = [r for r in items if r['dataset']==dataset]
        counts = coverage_gate(sum(r['eligible'] for r in part),len(part))
        summaries.append(dict(dataset=dataset,**counts,
            historically_overlapping_items=sum(r['historical_argument_overlaps']>0 for r in part),
            independent_source=False if dataset.endswith('2') else 'source-level overlap audited; new items are not a new experiment'))
        summaries[-1]['independence_gate'] = independence_gate(counts['retained'],len(part),
            sum(r['eligible'] and r['historical_argument_overlaps']>0 for r in part))
    pd.DataFrame(items).to_csv(folder/'item_coverage.csv.gz',index=False)
    pd.DataFrame(summaries).to_csv(folder/'coverage_summary.csv',index=False)
    record = dict(summaries=summaries,aliases={str(aliasfile):io.sha(aliasfile)},
        human_outcome_columns_not_read=True, minimum_coverage_frozen_before_acquisition=True,
        comparisons=['raw_cosine','inverse_prevalence_weighted_cosine','sampler_exact','native_R0_CI400','native_R3_CI400','PCA_CI400','training_corrected_R0','independent_application_R0'],
        scoring='Experiment1 stronger-minus-weaker logit preference; original centered ordinal human preference, grouped CV scale mapping only. Experiment2 source blockwise Spearman/Pearson, grouped CV rating mapping.',
        eligibility='source-wide>=50% and20 items;>=5/phenomenon manipulation level; real1/2 premises; shared positive evidence',
        source_archive_sha256=io.sha(external/'manifest.json'),
        no_new_objects_or_aliases=True,no_human_selection=True)
    io.freeze(folder/'registration.json',record); study.finish(folder)
    return record


def nonmonotonicity_identity():
    folder = study.OUTPUT/'C/premise_extension'
    if study.done(folder):
        return
    source = study.previous.OUTPUT/'C/prospective/prediction_bank.csv.gz'; bank=pd.read_csv(source); rows=[]
    for env,m in bank.groupby('environment'):
        ref=next(r for r in noise.prepare()['references'] if r['environment']==env and r['representation']=='ISC64' and r['seed']==0)
        matrix=pd.read_csv(ref['matrix'],index_col=0); lookup={n:i for i,n in enumerate(matrix.index)}
        for i,r in m.iterrows():
            a,b,q=[lookup[r[k]] for k in ['premise','additional_premise','conclusion']]
            result=premise_extension(matrix.values,a,b,q)
            residual=result['difference']-result['covariance']/result['mean_reweighting'] if result['status']=='defined' else np.nan
            if np.isfinite(residual) and abs(residual)>1e-12:
                raise ValueError('Actual-sampler covariance identity failed')
            rows.append(dict(environment=env,source_index=int(i),premise=r['premise'],added=r['additional_premise'],query=r['conclusion'],residual=residual,**result))
    pd.DataFrame(rows).to_csv(folder/'item_identity.csv.gz',index=False)
    io.freeze(folder/'derivation.json',dict(reweighting='I(b in f) * [size_mass2(f)/size_mass1(f)] / (n_f-1), zero at n_f<=1',
        identity='m(pair)-m(single)=Cov_single(x_query,reweight)/E_single(reweight)',
        ordered_pair_likelihood='I(a,b in f)*.5/[n_f*(n_f-1)]',
        singleton_likelihood='I(a in f)*(.5 if n_f>=2 else1)/n_f',
        not_ordinary_independent_sampling=True,unsupported_above_two=True,original_records_sha256=io.sha(source)))
    study.finish(folder)


def run(allow_training=False):
    registration=audit(); extra=bhatia_audit(); nonmonotonicity_identity()
    combined=registration['summaries']+extra['summaries']
    eligible=[r for r in combined if r['passed'] and r['independence_gate']['passed'] and r.get('human_outcomes_available',True)]
    if eligible:
        raise ValueError('Compatible external source passed; source-appropriate evaluator must complete before C can be marked finished')
    return dict(complete=True,status='external_sources_incompatible_under_frozen_coverage_gate',
                new_human_outcomes_evaluated=False,source_coverage=combined,
                independent_behavioral_validation_established=False)
