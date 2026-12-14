"""Source-backed synthesis; coverage failures are not behavioral theory failures."""
from pathlib import Path
import ast
import html
import json
import shutil
import numpy as np
import pandas as pd
from leuven_expansion import stage1_collection as io
from . import functional_study as study

REPORTS=['EXPERIMENT_A_FUNCTIONAL_SEMANTIC_CONTROL.md','EXPERIMENT_B_PREDICTIVE_ERROR_THEORY.md',
    'EXPERIMENT_C_INDEPENDENT_BEHAVIORAL_VALIDATION.md','EXPERIMENT_D_CONDITIONAL_MECHANISM_ANALYSIS.md',
    'ORIGINAL_ISC_CAPABILITY_INVENTORY.md','BEHAVIORAL_DATASET_PROVENANCE.md','EXPERIMENT_COVERAGE_MANIFEST.md',
    'PREDICTIVE_THEORY_VALIDATION.md','TDD_EVIDENCE.md','MASTER_RESEARCH_QUESTION_LEDGER.md',
    'CONSOLIDATED_RESEARCH_RESULTS.md','LITERATURE_AND_THEORETICAL_CONTRIBUTIONS.md',
    'SUPPORTED_AND_UNSUPPORTED_HYPOTHESES.md','PROSPECTIVE_BEHAVIORAL_EXPERIMENTS.md',
    'REMAINING_UNCERTAINTIES.md','LAB_PRESENTATION_NARRATIVE.md','PRESENTATION_FIGURE_INVENTORY.md']


def validate_figures(figures):
    if len(figures)!=10 or {f['number'] for f in figures}!=set(range(1,11)):
        raise ValueError('Ten distinct required figures')
    for f in figures:
        if not f['nonblank'] or not f['files'] or not any(str(p).endswith('_source.csv') for p in f['files']):
            raise ValueError('Nonblank, source-backed figure required')
        study.previous.causal_execution._verify(f['files'])
    return True


def external_interpretation(summaries):
    unused=sum(r['independence_gate']['unused_eligible_items'] for r in summaries)
    return ('Independent human validation is not established: no source meets both the frozen compatibility '
            'and independence gates. There are '+str(unused)+' unused compatible records across these sources; '
            'this sum is not a pool of independent human experiments and may include model-generated examples. '
            'Incompatible or previously used data cannot establish a negative behavioral result.')


def table(path,columns=None,limit=30):
    frame=pd.read_csv(path)
    if columns is not None: frame=frame[columns]
    return f'[Machine-readable source]({Path(path).relative_to(study.REPORT)})\n\n'+frame.head(limit).to_markdown(index=False,floatfmt='.6g')+('\n\nFull table linked above; rows not selected by outcome.' if len(frame)>limit else '')


def select_prospective_candidates(group):
    eligible=group[group.seed_robustness.ge(.75)&np.isfinite(group.reference_delta)]
    if 'reference_seed_agreement' in eligible:
        eligible=eligible[eligible.reference_seed_agreement.ge(.75)]
    selected=[]
    for contrast in [-1,1]:
        parts=[eligible[(np.sign(eligible.reference_delta)==response)&(np.sign(eligible.predicted_effect)==effect)]
               for response,effect in [(-1,contrast),(1,-contrast)]]
        count=min(4,*[len(p) for p in parts])
        for part in parts:
            selected.extend(part.sort_values('predicted_effect',key=abs,ascending=False).head(count).index)
    return group.loc[selected].copy()


def curate_predictions():
    source=study.previous.OUTPUT/'E/prospective_predictions.csv.gz'; frame=pd.read_csv(source)
    bank=pd.read_csv(study.previous.OUTPUT/'C/prospective/prediction_bank.csv.gz')
    lookup={}
    for row in bank.to_dict('records'):
        key=tuple(row[k] for k in ['environment','premise','additional_premise','conclusion'])
        deltas=np.asarray(ast.literal_eval(row['native_seed_deltas']),float)
        lookup[key]=(float(row['native_delta']),float((np.sign(deltas)==np.sign(np.mean(deltas))).mean()))
    reference=[]; agreement=[]
    for row in frame.to_dict('records'):
        try:
            stimuli=ast.literal_eval(row['candidate_stimuli']); metadata=ast.parse(row['environmental_statistics'],mode='eval').body
            env=next(ast.literal_eval(v) for k,v in zip(metadata.keys,metadata.values) if ast.literal_eval(k)=='environment')
            value=lookup[(env,stimuli['premise'],stimuli['additional_premise'],stimuli['conclusion'])]
        except (ValueError,KeyError,TypeError,StopIteration,SyntaxError):
            value=(np.nan,np.nan)
        reference.append(value[0]); agreement.append(value[1])
    frame['reference_delta']=reference; frame['reference_seed_agreement']=agreement
    rows=[]; designs=[]
    for family,group in frame.groupby('family'):
        chosen=select_prospective_candidates(group); chosen['source_record_index']=chosen.index; rows.append(chosen)
        first=group.iloc[0]
        designs.append(dict(family=family,question=first.scientific_question,
            manipulation=first.manipulation,competing_mechanisms=first.competing_accounts,
            retained_records=len(chosen),negative=int((chosen.predicted_effect<0).sum()),positive=int((chosen.predicted_effect>0).sum()),
            reference_decrease=int((chosen.reference_delta<0).sum()),reference_increase=int((chosen.reference_delta>0).sum()),
            minimum_seed_agreement=.75,behavioral_measure=first.behavioral_measure,
            confounds=first.confounds,falsification=first.falsification,
            source=str(source),source_sha256=io.sha(source),new_responses=False,
            balance_status='balanced response/contrast directions' if len(chosen) and (chosen.reference_delta<0).sum()==(chosen.reference_delta>0).sum() and (chosen.predicted_effect<0).sum()==(chosen.predicted_effect>0).sum() else 'insufficient stable source candidates for exact balance; do not manufacture records'))
    folder=study.REPORT/'C'; folder.mkdir(exist_ok=True)
    pd.concat(rows,ignore_index=True).to_csv(folder/'curated_prospective_items.csv.gz',index=False)
    pd.DataFrame(designs).to_csv(folder/'prospective_design_families.csv',index=False)
    return pd.DataFrame(designs)


def historical_ledger():
    folder=study.OUTPUT/'E/historical_evidence'; folder.mkdir(parents=True,exist_ok=True)
    rows=[]; sources={}; previous=pd.read_csv(study.previous.REPORT/'research_question_ledger.csv')
    evidence={
        '1.1':study.ROOT/'reports/semantic_characterization_20261209_v1/evidence_table.csv',
        '1.2':study.ROOT/'reports/experience_bayes_20261209_v1/experience_summary.csv',
        '1.3':study.ROOT/'reports/causal_environments_20261210_v1/research_question_ledger.csv',
        '1.4':study.ROOT/'reports/environment_computation_interactions_v1/D/validity_summary.csv',
        '1.6':study.ROOT/'reports/environment_computation_interactions_v1/A/paired_contrasts.csv',
        '2.1':study.previous.REPORT/'A/paired_accessibility.csv',
        '2.5':study.previous.REPORT/'B/paired_interactions.csv',
        '2.5C':study.previous.REPORT/'C/hidden_versus_label.csv',
        '2.6':study.previous.REPORT/'D/representation_application_interactions.csv'}
    for r in previous.to_dict('records'):
        path=evidence.get(str(r['experiment']))
        if path is None or not path.exists():
            candidate=study.previous.REPORT/str(r['evidence'])
            path=candidate if candidate.is_file() else study.previous.REPORT/'research_question_ledger.csv'
        sources[str(path)]=io.sha(path)
        sample=pd.read_csv(path,nrows=3).to_json(orient='records') if path.suffix=='.csv' else 'See original source'
        rows.append(dict(research_question=r['question'],motivation='Separate semantic environment, representation, experience and inference',
            experiment=r['experiment'],competing_hypotheses='Representation content versus learning objective versus inference computation; see source-specific contrasts',
            result='Historical decision: '+r['status'],quantitative_source_rows=sample,evidential_status=r['status'],
            interpretation='Retain source-specific scope; do not generalize a failed feasibility gate into a null theory result',
            limitation=r['remaining_uncertainty'],source_report=str(study.previous.REPORT/'THEORETICAL_SYNTHESIS.md'),
            source_table=str(path),configuration=str(study.previous.CONFIG),commit=study.config()['reference_commit'],
            presentation_priority='main narrative' if str(r['experiment']) in ['1.3','2.1','2.5','2.6'] else 'supporting evidence'))
    studies=[('Initial V2/V3/V4','v4_20261002','RESULTS.md','Historical human293/385 adaptation is not original full Stage1 pretraining'),
        ('V3.1 prompt comparison','v3_1','RESULTS.md','Different generation objective; historical comparison, not corrected Stage1 baseline'),
        ('V4 compression and candidate selection','v4_compression_20261201_v3','RESULTS.md','Global geometry alone can be preserved by random subsampling'),
        ('V5 semantic consolidation','semantic_retraining_v5_consolidation_20261207_v3','RESULTS.md','Consolidation does not verify missing memberships'),
        ('V6 neighbor completion','semantic_retraining_v6_training_20261208_v2_consolidated_v1','RESULTS.md','K10 coverage proxy is not human-verified recall'),
        ('NOVA comparisons','nova_only_comparisons_20261208_v2','RESULTS.md','Vocabulary, auxiliary label provenance and context eligibility differ'),
        ('Unified vocabularies and randomized features','unified_expanded_20261208_v1','CONSOLIDATED_RESULTS.md','Seeds do not replace independent randomized matrices'),
        ('Feature cutoff removal','semantic_retraining_no_prevalence_20261207_v1','RESULTS.md','Input inventory and per-context exposure change together'),
        ('Capacity by exposure pilot','semantic_retraining_capacity_exposure_20261207_v1','RESULTS.md','Exploratory single seed; not a four-seed confirmation'),
        ('Statistical characterization','semantic_characterization_20261209_v1','RESULTS.md','Descriptor correlations are not uniquely causal effects'),
        ('Exact context sampling','experience_bayes_20261209_v1','EXPERIMENT_2_3_RESULTS.md','Exactness is sampler-conditional; unsupported >2 premises remain undefined'),
        ('Compression and query identification/application','computational_foundations_20261210_v1/completion_v1','THEORETICAL_SYNTHESIS.md','Cross-mechanism information access and probe optimization matter'),
        ('Hybrid corrections and pooling','hybrid_improvements_20261210_v1','THEORETICAL_SYNTHESIS.md','No component has passed the entire behavioral/computational adoption gate'),
        ('Environmental and computational interactions','environment_computation_interactions_v1','THEORETICAL_SYNTHESIS.md','Preserve20deferred/12unavailable prior contrasts; infeasible bridge nulls are not null effects')]
    for question,directory,report_name,limitation in studies:
        base=study.ROOT/'reports'/directory; report=base/report_name
        if not report.exists():
            options=sorted(base.glob('*.md')); report=options[0] if options else None
        if report is None: continue
        options=sorted(base.glob('*.csv'))
        source=options[0] if options else report
        sample=pd.read_csv(source,nrows=3).to_json(orient='records') if source.suffix=='.csv' else 'Source report; no fabricated numeric estimate'
        sources[str(report)]=io.sha(report); sources[str(source)]=io.sha(source)
        rows.append(dict(research_question=question,motivation='Automated semantic spaces enable source and mechanism comparisons',
            experiment=directory,competing_hypotheses='Semantic structure versus density, vocabulary, exposure and computation',
            result='Historical source-backed findings; exact illustrative rows retained separately',quantitative_source_rows=sample,
            evidential_status='source_specific_evidence_not_universal_recovery',interpretation='Read original matched contrasts, not raw aggregation across incompatible protocols',
            limitation=limitation,source_report=str(report),source_table=str(source),configuration='See source reproducibility manifest/configuration',
            commit=study.config()['reference_commit'],presentation_priority='appendix'))
    io.freeze(folder/'source_hashes.json',sources)
    pd.DataFrame(rows).to_csv(folder/'ledger.csv',index=False)
    return pd.DataFrame(rows)


def figures():
    existing=study.REPORT/'figure_manifest.json'
    if existing.exists():
        manifest=study.read(existing); validate_figures(manifest); return manifest
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    folder=study.REPORT/'figures'; folder.mkdir(exist_ok=True); manifest=[]
    def save(number,title,frame,draw,caption):
        path=folder/f'figure_{number:02d}'; frame.to_csv(path.with_name(path.name+'_source.csv'),index=False)
        fig,ax=plt.subplots(figsize=(10,5.5)); draw(ax); ax.set_title(title,fontsize=13,pad=14)
        fig.tight_layout(); fig.savefig(path.with_suffix('.png'),dpi=170); fig.savefig(path.with_suffix('.pdf')); plt.close(fig)
        with Image.open(path.with_suffix('.png')) as im: nonblank=bool(np.asarray(im.convert('L')).std()>3)
        files=[path.with_suffix('.png'),path.with_suffix('.pdf'),path.with_name(path.name+'_source.csv')]
        manifest.append(dict(number=number,title=title,caption=caption,rows=len(frame),nonblank=nonblank,files={str(p):io.sha(p) for p in files}))
    controls=pd.read_csv(study.REPORT/'A/control_summary.csv')
    contrasts=pd.read_csv(study.REPORT/'A/paired_control_contrasts.csv')
    access=pd.read_csv(study.previous.REPORT/'A/paired_accessibility.csv')
    a=access[(access.scope=='full')&(access.decoder=='nonlinear')&(access['mode']=='oof')&(access.metric=='balanced_brier')].copy()
    a.condition=a.condition.replace({'R3w_native_expectation':'R3w_matched'})
    b=contrasts[(contrasts.domain=='semantic')&(contrasts.scope=='heldout_pair')&(contrasts.family=='learned')&(contrasts.metric=='relevant_balanced_brier')]
    data=a.merge(b,on=['environment','condition'],suffixes=('_access','_control'))
    def scatter(ax):
        markers=['o','s','^','D','v']
        for i,(condition,g) in enumerate(data.groupby('condition')):
            for env,part in g.groupby('environment'):
                ax.scatter(part.difference_access,part.difference_control,marker=markers[i%len(markers)],label=env+' / '+condition)
        ax.axhline(0,color='.7',lw=1); ax.axvline(0,color='.7',lw=1); ax.set_xlabel('Feature recovery difference versus R0 (lower better)'); ax.set_ylabel('Heldout control balanced Brier difference'); ax.legend(fontsize=7,loc='center left',bbox_to_anchor=(1,.5))
    save(1,'Does better feature access preserve semantic control?',data,scatter,'Paired differences versus native; A analytic controls are all-target matched. Neither axis establishes a beneficial tradeoff by itself.')
    data=controls[(controls.domain=='semantic')&(controls.scope=='heldout_pair')]
    def controlplot(ax):
        for (env,family),g in data.groupby(['environment','family']):
            ax.plot(g.condition,g.relevant_balanced_brier,'o-',label=env+' / '+family)
        ax.set_ylabel('Relevant balanced Brier (lower better)'); ax.tick_params(axis='x',rotation=20); ax.legend(fontsize=8)
    save(2,'Information-matched frozen-hub control',data,controlplot,'Same downstream rows, targets, schedules and capacity within family. Direct heads explicitly mask; learned heads must suppress irrelevant outputs.')
    data=pd.read_csv(study.REPORT/'B/global_and_relevant_error.csv')
    def infoplot(ax):
        for env,g in data.groupby('environment'): ax.scatter(g.global_training_mse,g.training_error_posterior_prediction,s=12,alpha=.5,label=env)
        ax.set_xlabel('Global TRAIN-query membership MSE'); ax.set_ylabel('Predicted posterior-weighted membership risk'); ax.legend()
    save(3,'Global and posterior-relevant errors differ',data,infoplot,'Both axes derive from training-query errors; they are not measured test prediction accuracy.')
    observed=pd.read_csv(study.REPORT/'B/observed_inference_risks.csv')
    identity=observed[(observed.kind=='controlled')&(observed.family=='N0')].copy(); identity['condition']='E0'
    data=pd.concat([observed[observed.kind=='structured'],identity])
    data=data[(data.scope=='heldout_query')&(data.mechanism.isin(['M1_direct','M3_learned','M4_corrected']))]
    def errorsplot(ax):
        for (env,mechanism),g in data.groupby(['environment','mechanism']):
            mean=g.groupby('condition').excess_brier.mean(); ax.plot(mean.index,mean.values,'o-',label=env+' / '+mechanism)
        ax.set_ylabel('Expected-query excess Brier'); ax.legend(fontsize=7,ncol=2)
    save(4,'Equal error counts, different error placement',data,errorsplot,'E1--E5 match global error and FP/FN counts exactly; featurewise/prevalence residual confounds are reported. Error structure is not uniquely identified by MSE.')
    decomposition=pd.read_csv(study.REPORT/'B/exact_error_decomposition.csv'); data=decomposition[decomposition.kind=='actual']
    def decompplot(ax):
        mean=data.groupby(['condition','component']).value.mean().unstack(); mean.plot.bar(ax=ax)
        ax.axhline(0,color='.5',lw=1); ax.set_ylabel('Squared-error contribution'); ax.tick_params(axis='x',rotation=20); ax.legend(fontsize=8)
    save(5,'Context and membership errors can cancel',data,decompplot,'Exact retrospective identity: total=a²+b²+2ab. A negative cross term is cancellation, not negative error or causal mediation.')
    prediction=pd.read_csv(study.REPORT/'B/predicted_versus_observed.csv.gz')
    data=prediction[(prediction.regime=='controlled_to_actual_representation')&(prediction.mechanism=='M3_learned')&prediction.theory.isin(['T0','T4'])]
    def predplot(ax):
        for theory,g in data.groupby('theory'): ax.scatter(g.predicted_risk,g.observed_risk,label=theory,s=20,alpha=.7)
        limits=np.r_[data.predicted_risk,data.observed_risk]; limits=limits[np.isfinite(limits)]
        if len(limits): ax.plot([limits.min(),limits.max()],[limits.min(),limits.max()],color='.6',ls='--')
        ax.set_xlabel('Risk forecast frozen before scoring'); ax.set_ylabel('Observed heldout-query excess Brier'); ax.legend()
    save(6,'Controlled errors predict actual-representation risk?',data,predplot,'Empirical grouped response, not an exact derivation of learned application. Previously examined representations are retrospective transfer.')
    data=pd.read_csv(study.REPORT/'B/advantage_predictions.csv.gz')
    data=data[(data.kind=='actual')&(data.regime=='controlled_to_actual_representation')&(data.theory=='T4')]
    def interactionplot(ax):
        for env,g in data.groupby('environment'):
            ax.scatter(g.M3_learned_advantage_predicted,g.M3_learned_advantage_observed,label=env)
        ax.axhline(0,color='.6'); ax.axvline(0,color='.6'); ax.set_xlabel('Predicted learned-minus-direct risk'); ax.set_ylabel('Observed learned-minus-direct risk'); ax.legend()
    save(7,'Predicting the direction of mechanism advantages',data,interactionplot,'Signed within-representation contrasts; direct interactions, not differences between significance levels.')
    c=study.read(study.OUTPUT/'C/coverage_v2/registration.json')['summaries']+study.read(study.OUTPUT/'C/Bhatia_coverage/registration.json')['summaries']
    data=pd.DataFrame([dict(dataset=r['dataset'],compatible=r['retained'],total=r['total'],unused_compatible=r['independence_gate']['unused_eligible_items'],independent_gate=r['independence_gate']['passed'],
        strength_rating_source=r['dataset'].startswith('Han') or r.get('source_role')=='human strength judgments') for r in c])
    def coverageplot(ax):
        z=data[data.strength_rating_source].sort_values('total',ascending=False).head(12); y=np.arange(len(z))
        ax.barh(y-.18,z.compatible/z.total,height=.35,label='compatible'); ax.barh(y+.18,z.unused_compatible/z.total,height=.35,label='unused compatible')
        ax.set_yticks(y,z.dataset,fontsize=8); ax.axvline(.5,color='.4',ls='--'); ax.set_xlabel('Fraction of original source items'); ax.legend(fontsize=8)
    save(8,'Independent behavioral evidence remains a coverage problem',data,coverageplot,'Coverage is not a human effect estimate. No independent source meets both frozen gates; no outcomes are fabricated.')
    data=pd.read_csv(study.OUTPUT/'C/premise_extension/item_identity.csv.gz')
    def monotonicplot(ax):
        for env,g in data.groupby('environment'): ax.scatter(g.covariance/g.mean_reweighting,g.difference,s=14,label=env)
        ax.axhline(0,color='.6'); ax.axvline(0,color='.6'); ax.set_xlabel('Covariance / expected sampler reweighting'); ax.set_ylabel('Exact pair-minus-singleton probability'); ax.legend()
    save(9,'Sampler-correct premise-extension prediction',data,monotonicplot,'Cardinality-dependent mass and without-replacement denominator are included. Three-plus premises are unsupported, not assigned an exact posterior.')
    data=pd.DataFrame([dict(stage=i,label=label,question=q) for i,(label,q) in enumerate([
        ('Knowledge','Which semantic structure matters?'),('Learning','What survives semantic compression?'),('Experience','What contexts are sampled?'),
        ('Inference','How is membership applied?'),('Human behavior','Does the account transfer independently?')])])
    def framework(ax):
        ax.axis('off')
        for r in data.itertuples():
            y=4-r.stage; ax.text(.08,y,r.label,fontsize=13,weight='bold'); ax.text(.38,y,r.question,fontsize=11)
            if r.stage<4: ax.annotate('',xy=(.1,y-.7),xytext=(.1,y-.15),arrowprops=dict(arrowstyle='->',color='.5'))
        ax.set_xlim(0,1); ax.set_ylim(-.5,4.5)
    save(10,'Semantic knowledge, learning and inference are distinct claims',data,framework,'Automated feature construction enables interventions; similarity geometry alone, an exact identity, or an in-sample fit does not establish an account of human cognition.')
    validate_figures(manifest)
    io.freeze(study.REPORT/'figure_manifest.json',manifest)
    return manifest


def reports():
    if (study.OUTPUT/'complete.json').exists():
        for key in ['source_hashes','code_hashes','report_hashes']:
            study.previous.causal_execution._verify(study.read(study.REPORT/'REPRODUCIBILITY_MANIFEST.json')[key])
        return
    from .functional_behavior import audit,bhatia_audit
    from .functional_conditional import run as conditional
    primary=pd.read_csv(study.REPORT/'A/paired_control_contrasts.csv')
    primary=primary[(primary.domain=='semantic')&(primary.scope=='heldout_pair')&(primary.family=='learned')&(primary.metric=='relevant_balanced_brier')]
    predictive=pd.read_csv(study.REPORT/'B/paired_predictive_improvement.csv')
    target=predictive[(predictive.kind=='actual')&(predictive.regime=='controlled_to_actual_representation')&(predictive.mechanism=='M3_learned')]
    coverage=audit()['summaries']+bhatia_audit()['summaries']; external=external_interpretation(coverage)
    designs=curate_predictions(); ledger=historical_ledger(); d=conditional()
    prefix=('Reference '+study.config()['reference_commit']+'. [Frozen configuration](../../configs/functional_predictive_foundations.json). '
        'Historical artifacts unchanged; four paired neural seeds are not four environments. No paid calls, new labels, human responses or encoder/context training.\n\n')
    def write(name,title,body): (study.REPORT/name).write_text('# '+title+'\n\n'+prefix+body+'\n')
    write(REPORTS[0],'Functional Semantic Control',
        'New heads compare the same frozen64D inputs, object/task splits and targets within each environment. '
        'Full pretraining provenance is the 350-object human dataset (2,541 semantic + 355 auxiliary outputs) and the 277-object V6 dataset; '
        'the 228 downstream objects do not replace Stage 1. Tasks 0--32 are semantic, 33 is size, 34 is category, and 35 is identity. '
        'No original unnamed-task dictionary is invented.\n\n'+
        '[Control summary](A/control_summary.csv); [paired uncertainty](A/paired_control_contrasts.csv); [native-system availability](../../artifacts/functional_predictive_foundations_v1/A/native_systems/availability.csv).\n\n'+
        primary[['environment','condition','difference','ci_low','ci_high','holm_p']].to_markdown(index=False,floatfmt='.6g')+
        '\n\nLower balanced-Brier differences favor the alternative. A tradeoff requires recovery and control effects in opposite directions; poor recovery alone does not establish specialization. '
        'Direct heads receive explicit task masking; their zero irrelevant activation is engineered, not learned suppression. '
        'R3 has no trained task path and R3w native outputs target expected task frequencies; DesignA is not the primary matched binary retrieval comparison. '
        'See zero/oracle, unconditional, competition and practiced/heldout tables in A. Existing property-excluded and CI400 behavioral evidence is linked as reused evidence, not new human confirmation. '
        'The original ISC control-learning curves, human interference profiles, reliability and size/kind geometry are retained in A/reused_original_ISC_* with their SCOPE_RECOVERY notes. '
        'Those are historical native-system results, not newly fitted PCA/R3 control-learning replications. '
        'Genuinely new task definitions and unseen concepts are unavailable under this fixed one-hot vocabulary.\n\n'+
        'NOVA gate: '+json.dumps(study.read(study.OUTPUT/'A/conditional_nova_decision.json')))
    write(REPORTS[1],'Predictive Error Theory',
        'Exact decomposition is retrospective: a=(p-p*)X, b=p(Z-X), squared error=a²+b²+2ab. '
        'Train-only predictors T0--T4 separate global error, marginal bias, relevance, conditional rank8 covariance and context/error cross moments. '
        'Four entropy bins weight training-query availability. Low-rank shrinkage is .5; no full feature covariance is estimated. '
        'These approximations can fail; identities do not imply their prospective accuracy.\n\n'+
        '[Risk metrics](B/predictive_metrics.csv); [paired improvements](B/paired_predictive_improvement.csv); [frozen predictions versus observations](B/predicted_versus_observed.csv.gz).\n\n'+
        target[['environment','theory','relative_rmse_improvement','ci_low','ci_high','holm_p']].to_markdown(index=False,floatfmt='.6g')+
        '\n\nThe meaningful gain gate is>=5% relative RMSE reduction with paired intervals excluding0 in both primary environments, not selection of a best human score. '
        'Empirical ridge predicts corrected, recalibrated and learned risks; it is not an exact theory of learned compensation. '
        'All actual representations are held out from response fitting, simultaneously stronger than training on all-but-one actual representation; previously examined representations remain retrospective transfer. '
        'Leave-noise-family/level/environment-out and independent-draw/heldout-query tests are retained. Extrapolating descriptors are flagged. '
        'E1--E5 match global FP/FN counts; E4/E5 exactly preserve featurewise margins. Other prevalence residuals limit unique causal attribution. '
        'M5 membership and source-process oracles are privileged; marginal corrections are not joint Bayes-optimal under correlated errors.')
    write(REPORTS[2],'Independent Behavioral Validation',external+'\n\n'+
        pd.DataFrame([dict(dataset=r['dataset'],retained=r['retained'],total=r['total'],unused=r['independence_gate']['unused_eligible_items'],eligible_independent=r['passed'] and r['independence_gate']['passed']) for r in coverage]).to_markdown(index=False)+
        '\n\nOriginal stimuli, aliases and source-defined support sets are preserved. Han GitHub and Zenodo are the same study. '
        'Existing Han2/Bhatia1/3/Rips arguments are development evidence. Bhatia2/4 require unavailable category concepts. '
        'The Bhatia code and public Feature-BERT matrices/predictions exist; our inverse-prevalence overlap is NOT that published model. '
        'Model-generated examples in regularities workbooks are not new human outcomes. No eligible outcome columns were read for selection. '
        'The exact sampler premise-extension identity passes with its actual cardinality reweighting; it does not validate independent human nonmonotonicity. '
        'See curated prospective designs; no new responses are collected.')
    write(REPORTS[3],'Conditional Mechanism Analysis',json.dumps(d,indent=2)+
        '\n\nKnown-head inversion is within-model and privileged. Theoretical injectivity, numerical recovery and independent learnability remain different claims. '
        'No arbitrary hidden-unit coordinates are aligned or exchanged. Failure to trigger is scientific deferral, not incomplete execution.')
    write('BEHAVIORAL_DATASET_PROVENANCE.md','Behavioral Provenance',
        '[Han outcome-blind item audit](../../artifacts/functional_predictive_foundations_v1/C/coverage_v2/item_coverage.csv.gz); '
        '[Bhatia item audit](../../artifacts/functional_predictive_foundations_v1/C/Bhatia_coverage/item_coverage.csv.gz).\n\n'+external+
        '\n\nPublic sources: [Han repository](https://github.com/S-J-HAN/InductiveReasoningInLargeLanguageModels), '
        '[same-study Zenodo CC-BY4.0 archive](https://zenodo.org/records/8393168), [Bhatia original OSF](https://osf.io/gebqv/). '
        'Han repository MIT license and Zenodo license are separately recorded. OSF original checksums and download metadata are retained; no license for a third-party model is inferred from public accessibility. '
        'The original OSF node returned no license metadata; its unmodified code/workbooks remain local and are excluded from publication bundles, with checksums and retrieval commands retained. '
        'Outcome-blind tables use stimulus columns only. Historical argument signatures ignore premise order but preserve conclusion and premise count; aliases come only from the original singular/plural file. '
        'Unused items do not become a fully external experiment. The old preliminary coverage audit is preserved as v1; v2 adds the necessary unused-item gate.')
    counts=study.read(study.OUTPUT/'fit_manifest.json')
    write('EXPERIMENT_COVERAGE_MANIFEST.md','Coverage Manifest',json.dumps(counts['counts'],indent=2)+
        '\n\nA:192 primary fixed-controller fits; at most32 gate-triggered NOVA fits. B:96new application readouts,328reused;424 source-bound inference cases. '
        'D:no new fits. C:no compatible independent outcomes. Conditional unavailability/deferment is explicit. '
        'Earlier20deferred/12unavailable contrasts are retained in the source ledger, not marked repaired merely because old fits completed.')
    write('PREDICTIVE_THEORY_VALIDATION.md','Predictive Validation',
        '[Detailed predictions](B/predicted_versus_observed.csv.gz); [metrics](B/predictive_metrics.csv); [item uncertainty](B/paired_item_risk_intervals.csv); [advantage directions](B/advantage_predictions.csv.gz). '
        'Risk responses fit original controlled validation episodes on permitted training-query objects; all seeds/draws of a condition remain grouped. '
        'Heldout test-query truth never fits moments or response coefficients. Predictions are completion-bound before scoring. '
        'Intervals resample condition groups, neural seeds, independent corruption realizations, episodes and query objects, conditional on the frozen predictive coefficients. '
        'Grouped-CV residual bands are empirically checked for coverage; they are not a formal coverage guarantee. '
        'Report RMSE/MAE/rank/calibration, advantage signs and quantitative interaction residuals; undefined ranks remain undefined. '
        'Previous scalar-response discrepancies are retained in the linked previous D table, not overwritten. A high retrospective decomposition fit is not prospective success.')
    tdd=study.read(study.OUTPUT/'preflight.json')
    write('TDD_EVIDENCE.md','RED/GREEN Evidence',
        'Observed RED executions before their implementations: math6missing-module failures; controller4; prediction3; external3; validation4; statistics3; gates3. '
        'Later targeted RED checks: weighted conditional moments1TypeError; independent-coverage1ImportError; workbook sentinel1ImportError; item-risk bootstrap1ImportError. '
        'The original native replay then exposed ISCModel.eval()->train(False) incompatibility; fixed by explicit nn.Module mode switching without changing source scientific code. '
        'A test-fixture missing import was repaired without weakening assertions. Raw initial math RED log is archived; other RED outputs were observed in the implementation tool transcript and summarized here, not fabricated as raw logs.\n\n'+
        'A broad `pytest tests -k functional` attempt collected unrelated legacy consolidation modules and stopped with seven collection errors (missing nltk/pyarrow). '
        'No legacy tests or code were weakened. The required regression below is the previous matched mechanistic suite plus all new functional tests, not a claim that every historical test in the repository ran.\n\n'+
        'Final source-bound regression:\n\n```text\n'+tdd['stdout']+'\n'+tdd['stderr']+'\n```\n\n'+
        'Tests cover native byte-exact prediction/checkpoint preservation, same-width frozen readouts, resume-prefix parity, target masks, crossed uncertainty, error identities, matching, train-query isolation, prediction freezes, source/coverage gates and report interpretation. '
        'Reproduce: `.venv/bin/python ISC-CI_LLM_validation/run_functional_predictive_foundations.py --stage preflight`.')
    additional=[]
    for label,source in [('A',study.REPORT/'A/paired_control_contrasts.csv'),('B',study.REPORT/'B/paired_predictive_improvement.csv')]:
        sample=pd.read_csv(source,nrows=3)
        additional.append(dict(research_question='Current '+label+' functional/predictive test',motivation='Adjudicate functional specialization versus information organization',experiment='functional_predictive_foundations_v1/'+label,
            competing_hypotheses='Native specialization versus avoidable information/control constraints' if label=='A' else 'Global MSE versus structured error moments',
            result='See paired source table; no predetermined superiority criterion',quantitative_source_rows=sample.to_json(orient='records'),evidential_status='tested_under_registered_scope',
            interpretation='Conditional on two semantic environments and the fixed readout families',limitation='Not independent human validation',source_report=str(study.REPORT/REPORTS[0 if label=='A' else 1]),
            source_table=str(source),configuration=str(study.CONFIG),commit='new source registry, parent '+study.config()['reference_commit'],presentation_priority='main narrative'))
    ledger=pd.concat([ledger,pd.DataFrame(additional)],ignore_index=True)
    ledger.to_csv(study.REPORT/'MASTER_RESEARCH_QUESTION_LEDGER.csv',index=False)
    write('MASTER_RESEARCH_QUESTION_LEDGER.md','Master Research Ledger',ledger[['research_question','experiment','result','evidential_status','limitation','source_table','presentation_priority']].to_markdown(index=False)+
        '\n\nMachine-readable ledger preserves exact illustrative source rows, provenance, competing accounts and scope. These excerpts are not pooled across incompatible measures.')
    findings=primary[['environment','condition','difference','ci_low','ci_high','holm_p']].copy()
    findings['question']='heldout semantic control balanced Brier difference versus native'; findings['source_table']='A/paired_control_contrasts.csv'
    findings['metric']='balanced_brier_difference'; findings['study']='current A'
    b=target[['environment','theory','relative_rmse_improvement','ci_low','ci_high','holm_p']].rename(columns={'theory':'condition','relative_rmse_improvement':'difference'})
    b['question']='controlled-to-actual learned-application risk prediction versus global-error baseline'
    b['metric']='relative_rmse_improvement'; b['study']='current B'; b['source_table']='B/paired_predictive_improvement.csv'
    prior=pd.read_csv(study.previous.REPORT/'D/representation_application_interactions.csv')
    prior=prior[(prior.scope=='heldout_query')&(prior.metric=='excess_brier')][['environment','condition','difference','ci_low','ci_high','holm_p']]
    prior['question']='Representation change in learned-minus-direct expected-query risk versus R0'
    prior['metric']='excess_brier_interaction'; prior['study']='historical mechanistic D'; prior['source_table']='../mechanistic_foundations_v1/D/representation_application_interactions.csv'
    findings=pd.concat([findings,b,prior],ignore_index=True)
    findings['configuration']=str(study.CONFIG); findings['reference_commit']=study.config()['reference_commit']
    findings.to_csv(study.REPORT/'KEY_FINDINGS_AND_EFFECT_SIZES.csv',index=False)
    synthesis=('Semantic structure, its learned accessibility, the distribution of context experience and the application rule are distinct determinants of model behavior. '
        'Automated feature inventories provide a way to vary these factors, not a proof that any particular cognitive mechanism is uniquely correct. '
        'Global geometry is insufficient, statistical compression is a strong accessibility control, and input quality changes the usefulness of learned application. '
        'The new matched control results and out-of-sample risk tests qualify these claims; independently observed human generalization remains unresolved.\n\n')
    write('CONSOLIDATED_RESEARCH_RESULTS.md','Consolidated Research Results',synthesis+
        '[A](EXPERIMENT_A_FUNCTIONAL_SEMANTIC_CONTROL.md), [B](EXPERIMENT_B_PREDICTIVE_ERROR_THEORY.md), [C](EXPERIMENT_C_INDEPENDENT_BEHAVIORAL_VALIDATION.md), [D](EXPERIMENT_D_CONDITIONAL_MECHANISM_ANALYSIS.md), [ledger](MASTER_RESEARCH_QUESTION_LEDGER.csv). '
        'Historical comparison labels and source inventories are preserved; source-only, completion, probability threshold and min-prevalence choices must not be collapsed into a single V4 condition. '
        'Neither improved reconstruction nor a failed external coverage gate justifies replacing native ISC-CI.')
    write('SUPPORTED_AND_UNSUPPORTED_HYPOTHESES.md','Supported And Unsupported Claims',
        'Established within implementation: native scorer fidelity; exact error and sampler identities; train/test prediction separation; reused checkpoint integrity. '
        'Empirical support for specialization or structured predictive superiority is determined by the signed paired A/B tables, not asserted from a poorer native cosine score. '
        'Not established: independent human validation, globally optimal probes, unique causal mediation percentages, superiority on every human task, lossless finite-precision inversion, or a reason to adopt a modified architecture. '
        'Feasibility failures remain feasibility failures; null effects remain separate from missing data.')
    write('PROSPECTIVE_BEHAVIORAL_EXPERIMENTS.md','Prospective Behavioral Designs',designs.to_markdown(index=False)+
        '\n\n[Candidate records](C/curated_prospective_items.csv.gz). Selection uses model-only contrasts, >=75% seed direction stability, and up to8positive/8negative examples per family. '
        'Selection crosses reference premise-extension direction with the competing-mechanism contrast sign (up to4per cell), requiring>=75% seed stability for both. '
        'Counterbalance premise order, response positions and predicate wording; control familiarity, feature redundancy and sampling compliance. '
        'Use controlled learning when manipulating information reliability or training objective; do not pretend that native world knowledge was experimentally manipulated. '
        'Freeze a subsequent human protocol independently; no new responses are authorized or collected here. These are candidate designs, not simulated human observations.')
    write('REMAINING_UNCERTAINTIES.md','Remaining Uncertainty',
        'Only two primary semantic environments; four neural seeds do not establish population generalization. '
        'Readout stationarity and fixed schedules do not establish globally optimal accessible information. '
        'The corrected full-target human350 procedure is different from the literal released parser bug and from historical293/385 adaptations. '
        'Native versus matched analytical PCA provenance scopes differ slightly across A and the historical B contextual baselines; do not equate them. '
        'Grouped predictive validation is retrospective transfer for already examined representations. '
        'Binary feature applicability does not specify salience, natural temporal experience or causal knowledge. '
        'Rare-feature completion quality and missing original feature-description mappings remain upstream limitations. '
        'No independent human source satisfies the frozen scope; this task does not resolve new-concept or three-premise reasoning.')
    write('LAB_PRESENTATION_NARRATIVE.md','Lab Presentation Narrative',synthesis+
        '1. Begin with automated feature construction and the original coverage bottleneck.\n'
        '2. Show why matching global object geometry does not isolate behaviorally useful structure.\n'
        '3. Separate semantic accessibility from task-specific control using paired common heads.\n'
        '4. Explain context inference versus membership application, including cancellation of errors.\n'
        '5. Test quantitative predictions on heldout corruption/representation conditions, keeping negative transfer visible.\n'
        '6. End with the independence/coverage audit and three prospective, balanced experiment families.\n\n'
        'Main negative results: original complement-control numerical mismatch, infeasible bridge interventions, residual theory errors, failed universal architecture-adoption gates and absence of independent human confirmation. '
        'Appendix: original parser correction,35/33 versus32task taxonomy history, auxiliary provenance, unsupported support sizes, full protocols and failed eligibility cells. No final slide deck is generated.')
    literature()
    manifest=figures()
    write('PRESENTATION_FIGURE_INVENTORY.md','Presentation Figure Inventory',pd.DataFrame([dict(number=r['number'],title=r['title'],caption=r['caption'],source=f"figures/figure_{r['number']:02d}_source.csv") for r in manifest]).to_markdown(index=False)+
        '\n\nHistorical figure references: ../mechanistic_foundations_v1/figure_manifest.json; ../environment_computation_interactions_v1/figure_manifest.json; ../hybrid_improvements_20261210_v1/. '
        'All ten new figures have exact source tables and PNG/PDF bytes in the new manifest. Automatic pixel checks are not a claim of human visual review.')
    sections=['<!doctype html><html lang="en"><meta charset="utf-8"><title>Functional and Predictive Foundations</title>',
        '<style>body{font:15px system-ui;max-width:1100px;margin:40px auto;padding:0 24px;color:#222}img{max-width:100%;height:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere}section{border-top:1px solid #ccc;margin-top:30px;padding-top:20px}a{color:#125c75}</style>',
        '<h1>Functional and Predictive Foundations</h1><p>'+html.escape(synthesis)+'</p>']
    for r in manifest:
        sections.append(f'<section><h2>{r["number"]}. {html.escape(r["title"])}</h2><img src="figures/figure_{r["number"]:02d}.png" alt="{html.escape(r["title"])}"><p>{html.escape(r["caption"])}</p><a href="figures/figure_{r["number"]:02d}_source.csv">Source data</a></section>')
    sections.append('<section><h2>Reports and evidence</h2><ul>'+''.join(f'<li><a href="{name}">{html.escape(name)}</a></li>' for name in REPORTS)+'</ul></section></html>')
    (study.REPORT/'index.html').write_text('\n'.join(sections))


def literature():
    rows=[
        ('Connectionist semantics','Rogers & McClelland2004;2008 precis','https://www.cambridge.org/core/journals/behavioral-and-brain-sciences/article/abs/precis-of-semantic-cognition-a-parallel-distributed-processing-approach/F3157F4E1DFF90DA60B0542E80586468',
         'Learning and using semantic knowledge through distributed representations already has a mature connectionist account.',
         'Current contribution is a controlled realistic-inventory decomposition, not discovery that coherent covariance matters.'),
        ('Learning theory','Saxe, McClelland & Ganguli2019','https://pmc.ncbi.nlm.nih.gov/articles/PMC6561300/',
         'Deep linear learning dynamics supply a mathematical account of semantic differentiation.',
         'Our nonlinear task-trained ISC readouts are not covered by an exact deep-linear solution.'),
        ('Controlled semantic cognition','Lambon Ralph et al.2017','https://www.nature.com/articles/nrn.2016.150',
         'Semantic representations and control jointly support flexible use of conceptual knowledge.',
         'Information-matched controls can separate access from retrieval; a synthetic diagnostic is not a neuropsychological replication.'),
        ('Original ISC','Giallanza et al.2025','https://github.com/tylergiallanza/IntegratedSemanticsControl',
         'Original semantic tasks, auxiliary supervision, task-dependent RSA and control learning are implemented in the released notebook.',
         'Local manuscript and source audit distinguish human data, demonstrations, source bugs and incomplete numerical replication.'),
        ('Original ISC-CI','Giallanza, Rogers & Cohen2026','https://doi.org/10.31234/osf.io/fxc87_v3',
         'Learned context inference changes semantic processing under the local supplied manuscript and original release.',
         'Our exactness claims are specific to the operational one/two-support sampler, not every manuscript-generative interpretation.'),
        ('Bayesian property induction','Kemp & Tenenbaum2009','https://pubmed.ncbi.nlm.nih.gov/19159147/',
         'Structured hypothesis spaces combine background knowledge with statistical generalization.',
         'Finite feature contexts and cardinality likelihoods are explicit modeling assumptions, not a uniquely normative account.'),
        ('Resource rationality','Lieder & Griffiths2020','https://www.cambridge.org/core/journals/behavioral-and-brain-sciences/article/abs/resourcerational-analysis-understanding-human-cognition-as-the-optimal-use-of-limited-computational-resources/586866D9AD1D1EA7A1EECE217D392F4A',
         'Computational limits and task goals jointly constrain cognitive mechanisms.',
         'Our fixed training/resource budgets define experiments; they do not estimate human computational costs or prove resource optimality.'),
        ('Human and machine induction','Han et al.2024 (2023 preprint/data)','https://www.sciencedirect.com/science/article/pii/S1389041723000839',
         'Human property-induction judgments and explicit argument manipulations support model comparisons.',
         'Their GitHub and Zenodo are one study; source/item independence must be audited.'),
        ('Knowledge plus cognitive rules','Bhatia2024 (2023 online)','https://osf.io/gebqv/',
         'The original code combines Feature-BERT knowledge with summed premise and normalized conclusion computations.',
         'Do not mislabel a cosine heuristic over different matrices as the published model; original public predictions exist.'),
        ('AI-enhanced norms','Suresh et al., NOVA','https://onlinelibrary.wiley.com/doi/10.1111/tops.70037',
         'Human feature elicitation combined with model-based verification produces shared semantic norms.',
         'This is close precedent for AI-assisted completion, not evidence that our fully automated labels are human-validated.')]
    frame=pd.DataFrame(rows,columns=['family','reference','primary_source','prior_result','contribution_and_limit'])
    frame.to_csv(study.REPORT/'literature_sources.csv',index=False)
    (study.REPORT/'LITERATURE_AND_THEORETICAL_CONTRIBUTIONS.md').write_text('# Literature And Contributions\n\n'+frame.to_markdown(index=False)+
        '\n\nPrimary-source metadata and original published specifications were checked during implementation; source documents and pinned public repositories are archived separately. '
        'No priority claim follows from this targeted review. Potential novelty lies in predictive, matched environment-by-mechanism tests; independent cognitive validity remains unestablished.\n')
