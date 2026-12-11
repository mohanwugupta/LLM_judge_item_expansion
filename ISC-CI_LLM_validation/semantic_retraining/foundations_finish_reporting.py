"""Numeric, task-specific synthesis and figures for the completion stage."""
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from leuven_expansion import stage1_collection as io
from . import foundations_study as study
from .foundations_supplement import OUTPUT,REPORT,models


def figures():
    marker=REPORT/'figure_manifest.json'
    if marker.exists():
        from .causal_execution import _verify
        for row in json.loads(marker.read_text()):_verify(row['files'])
        return
    from .v6_training_evaluation import _matplotlib
    plt=_matplotlib();folder=REPORT/'figures';folder.mkdir(parents=True,exist_ok=True);manifest=[]
    def save(number,title,frame,x,y,group=None,scatter=False):
        if frame.empty:raise ValueError('No data for required figure '+str(number))
        stem=f'figure_{number:02d}';frame.to_csv(folder/(stem+'_source.csv'),index=False);fig,ax=plt.subplots(figsize=(14,8))
        if group:
            for name,p in frame.groupby(group):
                if scatter:ax.scatter(p[x],p[y],s=15,alpha=.65,label=str(name))
                elif number==8:
                    line,=ax.plot(p[x].astype(str),p[y],'o',label=str(name));ax.vlines(p[x].astype(str),p.ci_low,p.ci_high,color=line.get_color(),linewidth=1)
                else:ax.plot(p[x].astype(str),p[y],marker='o',label=str(name))
            ax.legend(fontsize=7,loc='best')
        else:ax.scatter(frame[x],frame[y],s=18)
        ax.set_title(title);ax.set_xlabel(x.replace('_',' '));ax.set_ylabel(y.replace('_',' '));ax.grid(alpha=.2)
        if number in [8,10]:ax.axhline(0,color='black',linewidth=.6,alpha=.5)
        if number==10:ax.axvline(0,color='black',linewidth=.6,alpha=.5)
        if not pd.api.types.is_numeric_dtype(frame[x]):ax.tick_params(axis='x',rotation=60,labelsize=7)
        fig.tight_layout();fig.savefig(folder/(stem+'.png'),dpi=180);fig.savefig(folder/(stem+'.pdf'));plt.close(fig)
        from PIL import Image
        pixels=np.asarray(Image.open(folder/(stem+'.png')).convert('RGB'))
        if pixels.std()<2:raise ValueError('Blank figure '+stem)
        manifest.append(dict(number=number,title=title,files={str(p):io.sha(p) for p in folder.glob(stem+'*')}))
    geo=pd.read_csv(study.REPORT/'representation_geometry.csv');geo=geo[geo.scope.eq('common228')]
    save(1,'Environmental geometry versus learned geometry',geo,'effective_dimension','human_rdm_r','environment',True)
    probes=pd.read_csv(study.REPORT/'accessibility_probes.csv');p=probes.groupby(['environment','representation']).pearson_r.mean().reset_index();save(2,'Known-object accessibility (not feature discovery)',p,'representation','pearson_r','environment')
    g=geo[geo.representation.str.startswith('ISC64')].copy();g['epoch']=g.representation.str.extract(r'_e(\d+)').fillna('40').astype(int);g=g.groupby(['environment','epoch']).human_rdm_r.mean().reset_index();save(3,'Existing ISC learning trajectories',g,'epoch','human_rdm_r','environment')
    triplets=pd.read_csv(OUTPUT/'representations/original_triplet_items.csv.gz');triplets['environment']=triplets['group'].str.split('/').str[0];triplets['representation']=triplets['group'].str.split('/').str[1].str.replace(r'_seed\d+','',regex=True);triplets=triplets[triplets.representation.isin(['RAW','PCA64','SVD64','ISC64'])];t=triplets.groupby(['environment','representation']).correct.mean().reset_index();save(4,'Original human triplet agreement (mapping variants retained)',t,'representation','correct','environment')
    stat=pd.read_csv(OUTPUT/'behavior_summary/all_per_seed_statistics.csv');primary={p+'_'+r for p in ['human_original','human_unified','v6','nova'] for r in ['ISC64','PCA64','SVD64','RP64','IDENTITY64']};primary.update({'human_unified_RAW','v6_B1_ISC64','v6_B1_PCA64'});primary.update({'human_unified_Z_'+r for r in ['ISC64','PCA64','SVD64']});s=stat[stat.condition.isin(primary)&stat.mechanism.eq('native')&stat.task.eq('similarity')].groupby('condition').pearson_r.mean().reset_index();save(5,'Frozen inputs and downstream CI: descriptive similarity macro',s,'condition','pearson_r')
    refs=['human_original_ISC64','human_unified_ISC64','v6_ISC64','nova_ISC64'];s=stat[stat.condition.isin(refs)&stat.mechanism.isin(['native','hybrid','exact'])&stat.task.eq('similarity')].groupby(['condition','mechanism']).pearson_r.mean().reset_index();save(6,'Exact, label-posterior hybrid and native inference',s,'condition','pearson_r','mechanism')
    probe=[]
    for path in (study.OUTPUT/'localization').glob('*/probe_statistics.csv'):
        f=pd.read_csv(path);f['model']=path.parent.name;probe.append(f)
    p=pd.concat(probe);p=p[p.status.eq('defined')&p.scope.eq('training')];s=p.groupby(['model','mechanism']).brier_excess.mean().reset_index();ctx=pd.read_csv(OUTPUT/'context_metrics/per_model_statistics.csv');s=s.merge(ctx[ctx.scope.eq('training')][['model','context_kl']],on='model',validate='many_to_one');save(7,'Context identification versus query application',s,'context_kl','brier_excess','mechanism',True)
    inter=pd.read_csv(study.REPORT/'four_cell_interactions.csv');s=inter[inter.metric.eq('pearson')].copy();s['label']=s.task+' / '+s.dataset;save(8,'Direct AA-RA-AR+RR interaction (negative: superadditive deficit)',s,'label','interaction','family')
    s=stat[stat.condition.isin(refs)&stat.mechanism.isin(['semantic_informed','native','exact'])&stat.task.eq('induction')].groupby(['condition','mechanism']).pearson_r.mean().reset_index();save(9,'Information-matched extension: descriptive induction macro',s,'condition','pearson_r','mechanism')
    rows=[]
    for family in ['B1','B2']:
        f=pd.read_csv(OUTPUT/'novel'/(family+'_candidates.csv'));f['family']=family;rows.append(f)
    s=pd.concat(rows);save(10,'Novel diagnostic probes: robust opposition flagged in source table',s,'native_mean','hybrid_mean','family',True)
    io.freeze(REPORT/'figure_manifest.json',manifest)


def reports():
    REPORT.mkdir(parents=True,exist_ok=True)
    marker=REPORT/'report_content_manifest.json'
    if marker.exists():
        from .causal_execution import _verify
        _verify(json.loads(marker.read_text())['files']);return
    stats=pd.read_csv(OUTPUT/'behavior_summary/all_per_seed_statistics.csv');contrasts=pd.read_csv(OUTPUT/'behavior_summary/paired_contrasts.csv');inter=pd.read_csv(study.REPORT/'four_cell_interactions.csv')
    from . import causal_study,causal_execution
    previous=causal_study.locations()[1];baseline_manifest=previous/'evaluation_complete.json'
    if baseline_manifest.exists():
        hashes=json.loads(baseline_manifest.read_text())['files']
        for name in ['constant_response_baselines.csv','human_reliability.csv','human_participant_agreement.csv']:
            p=previous/name;causal_execution._verify({str(p):hashes[str(p)]});shutil.copy2(p,REPORT/name)
    def macro(condition,mechanism,task):
        p=stats[stats.condition.eq(condition)&stats.mechanism.eq(mechanism)&stats.task.eq(task)];v=p.pearson_r.to_numpy(float);v=v[np.isfinite(v)];return f'{v.mean():.3f} ({len(v)} defined dataset/seed statistics)' if len(v) else 'undefined/not available'
    common='All macros below are descriptive; dataset-specific paired estimates and intervals are in paired_contrasts.csv. Missing correlations are not zero. Scientific conclusions are restricted to these environments, probes and controls.\n\n'
    evidence=contrasts[contrasts.comparison.eq('representation')&contrasts.replication_status.eq('four_seed')]
    if 'metric' in evidence:evidence=evidence[evidence.metric.eq('pearson_r')]
    positive=evidence[(evidence.holm_p<=.05)&(evidence.difference>0)];negative=evidence[(evidence.holm_p<=.05)&(evidence.difference<0)]
    evidence_text=f'Across {len(evidence)} defined four-seed representation/dataset contrasts, {len(positive)} statistically compressed alternatives exceed native ISC and {len(negative)} favor ISC after the specified Holm correction. These counts are not independent votes and must not be interpreted as a universal learner ranking.'
    def write(name,title,question,purpose,body,limits,next_test):
        text=f'# {title}\n\nImmediate question: {question}\n\nTheoretical purpose: {purpose}\n\n'+common+body+'\n\nAlternative explanations and limits: '+limits+'\n\nFalsifiable next prediction/test: '+next_test+'\n'
        (REPORT/(name+'.md')).write_text(text)
    probe=pd.read_csv(study.REPORT/'accessibility_probes.csv');scores=probe.groupby(['environment','representation']).pearson_r.mean();lines=[]
    for env in ['human350','v6277','nova277','nova787']:
        p=probe[probe.environment.eq(env)];isc=p[p.representation.str.startswith('ISC64')].pearson_r.mean();pca=p[p.representation.eq('PCA64')].pearson_r.mean();svd=p[p.representation.eq('SVD64')].pearson_r.mean();lines.append(f'- {env}: mean known-object feature accessibility ISC r={isc:.3f}, PCA={pca:.3f}, target-SVD={svd:.3f}.')
    domain_path=OUTPUT/'representations/domain_probe_statistics.csv'
    if domain_path.exists():
        domain=pd.read_csv(domain_path);a=domain[domain.representation.str.startswith('ISC64')].groupby(['environment','domain_label']).pearson_r.mean();b=domain[domain.representation.eq('PCA64')].groupby(['environment','domain_label']).pearson_r.mean();dif=(a-b).rename('ISC_minus_PCA_r').reset_index();dif.to_csv(REPORT/'domain_accessibility_differences.csv',index=False)
        for env,p in dif.dropna().groupby('environment'):
            if env=='human350':continue
            high=p.loc[p.ISC_minus_PCA_r.idxmax()];low=p.loc[p.ISC_minus_PCA_r.idxmin()];lines.append(f'- {env}, exploratory reconstructed-domain contrasts: largest ISC-minus-PCA difference {high.domain_label} ({high.ISC_minus_PCA_r:+.3f}r); smallest {low.domain_label} ({low.ISC_minus_PCA_r:+.3f}r). These are selected descriptive contrasts, not independent confirmatory findings.')
    write('EXPERIMENT_2_1_RESULTS','Information Preservation Through Learning','What becomes accessible after semantic learning?','Distinguish compression and task-dependent reorganization, rather than equating cosine with information.',
        'Competing accounts predict equivalent low-dimensional readouts (compression), selective ISC advantages (task organization), or statistical/raw advantages (bottleneck).\n\n'+'\n'.join(lines)+'\n\nRaw target/near-duplicate columns are removed. Learned representations saw targets, so these results measure accessibility, not feature discovery. Identical-target NOVA readouts and exact-versus-near exclusion sensitivity are saved separately. Principal subspaces are compared in object space only; mode energies quantify reorganization without neuron alignment. Original triplets use every existing audited mapping and report exclusions.',
        'One selected feature per numeric task group is limited coverage. Original human task names cannot be verified. Linear probe failure is not information absence. Full-domain and common-domain geometry remain separate. Held-out-feature ISC retraining was not performed and no held-out-feature discovery claim is made.',
        'If ISC benefits reflect task organization rather than compression alone, its task-specific accessibility advantage should survive matched readouts on additional preregistered target properties.')
    lines=[]
    for prefix in ['human_original','human_unified','v6','nova']:
        for rep in ['ISC64','PCA64','SVD64','RP64','IDENTITY64']:lines.append(f'- {prefix}/{rep}: similarity {macro(prefix+"_"+rep,"native","similarity")}; induction {macro(prefix+"_"+rep,"native","induction")}.')
    write('EXPERIMENT_2_2_RESULTS','Bypassing Semantic Learning','Does native ISC help beyond compact statistical inputs?','Identify whether compression or learned organization supplies useful downstream information.',
        'The primary alternatives were fixed before human scores: replicated PCA/SVD, with single-seed RP/identity pilots and a supplementary raw-input test. Native references were not retrained.\n\n'+'\n'.join(lines)+'\n\n'+evidence_text+'\n\nInterpret superiority only against paired intervals, not descriptive rankings. If PCA/SVD matches or exceeds ISC on a task, nonlinear ISC is not necessary for that task under this readout; a residual ISC advantage is compatible with task-dependent organization but not proof of it.',
        'Global mean/RMS matching does not match every coordinate covariance or row norm. A targeted human-unified ISC/PCA/SVD centered-and-scaled sensitivity is reported separately as human_unified_Z, not silently substituted for native inputs; it changes spectrum as well as mean and is not a pure mean intervention. Raw changes width and parameter count and is supplementary. RP/identity pilots cannot support four-seed equivalence. Nonsignificance is not equivalence.',
        'Replicate an identity/RP pilot only by theoretical priority and feasibility, not by selecting its most favorable human score.')
    proto=pd.DataFrame([json.loads(p.read_text()) for p in (OUTPUT/'models').glob('*/prototype_completion_v2/prototype_validation.json')]);valid=int(proto.validated.sum());total=len(proto)
    lines=[f'- {c}: native similarity {macro(c,"native","similarity")}; hybrid {macro(c,"hybrid","similarity")}; exact {macro(c,"exact","similarity")}.' for c in ['human_original_ISC64','human_unified_ISC64','v6_ISC64','nova_ISC64']]
    identification=[];context_stats=pd.read_csv(OUTPUT/'context_metrics/per_model_statistics.csv')
    for condition,prefix in [('human_original','A0_context'),('human_unified','A1_context'),('v6','B0_context'),('nova','nova277_restricted228_min4')]:
        paths=[study.OUTPUT/'localization'/f'{prefix}_seed{s}'/'probe_statistics.csv' for s in range(4)]
        if not all(p.exists() for p in paths):continue
        native=[];hybrid=[]
        for path in paths:
            f=pd.read_csv(path);f=f[f.scope.eq('training')&f.status.eq('defined')];native.append(f[f.mechanism.eq('native')].sort_values('probe').brier_excess.values);hybrid.append(f[f.mechanism.eq('hybrid')].sort_values('probe').brier_excess.values)
        a=np.array(native);b=np.array(hybrid);rng=np.random.default_rng(20261210);ss=rng.integers(4,size=(2000,4));ii=rng.integers(a.shape[1],size=(2000,a.shape[1]));delta=(a-b)[ss[:,:,None],ii[:,None,:]].mean((1,2));kl=context_stats[context_stats.model.isin([f'{prefix}_seed{s}' for s in range(4)])&context_stats.scope.eq('training')].context_kl.mean()
        row=dict(condition=condition,seeds=4,paired_training_episodes=a.shape[1],context_kl_mean=kl,native_query_brier_excess=float(a.mean()),hybrid_query_brier_excess=float(b.mean()),native_minus_hybrid=float((a-b).mean()),ci_low=float(np.quantile(delta,.025)),ci_high=float(np.quantile(delta,.975)));identification.append(row)
        lines.append(f"- {condition}, paired training-distribution diagnostics: mean context KL={kl:.3f}; native-minus-hybrid query Brier excess={row['native_minus_hybrid']:+.5f}, paired95%CI[{row['ci_low']:+.5f},{row['ci_high']:+.5f}]. Negative favors native query computation; positive favors analytic application of the label head. These intervals resample both episodes and the four seeds, not human judgments.")
    pd.DataFrame(identification).to_csv(REPORT/'query_identification_application_paired.csv',index=False)
    sensitivity=OUTPUT/'decision_sensitivity_summary/summary.csv'
    if sensitivity.exists():
        ds=pd.read_csv(sensitivity);p=ds[ds.diagnostic.eq('float64_clipping')];mx=float(p.direction_changes.max());change=float(p.mean_absolute_change.max());lines.append(f'- Fixed LCA numerical sensitivities: maximum per-model directional-change fraction={mx:.3f}; maximum mean absolute effect change={change:.5f}. '+('Some directional effects depend on the tested numerical choices.' if mx>0 else 'No directional changes were observed for these clips; this does not establish continuous validity or robustness to all decision parameters.'))
    write('EXPERIMENT_2_5_RESULTS','Localizing Inference Differences','Does the label posterior explain native query behavior?','Separate explicit label identification from use of a distributed context representation.',
        '\n'.join(lines)+f'\n\nPrototype validation passed for {valid}/{total} checkpoints on independently sampled held-out episodes. Failed prototypes are not used as valid oracles. Exact and generating-context analytic readouts are explicit matrix-membership oracles, not substitutions for a native128-dimensional state. Native/hybrid/query-excess errors, ambiguity, prevalence, cross-category supports, calibration and coverage are saved item-wise. Original scorer parity is checked and LCA uses fixed decision parameters. Clip and probability/logit sensitivities are recorded rather than tuned.',
        'The label head need not exhaust information in the hidden context state. A hybrid/native difference does not uniquely identify failed application. Prototype decoding validates a fixed context library, not every global context ID, and averaged prototypes may be OOD.',
        'A true identification bottleneck predicts improved query prediction when independently validated context information is supplied; failures despite valid identification instead implicate application/readout.')
    lines=[]
    for family in ['B1','B2']:
        for task in ['similarity','induction']:
            p=inter[inter.family.eq(family)&inter.task.eq(task)&inter.metric.eq('pearson')];finite=p[np.isfinite(p.interaction)];negative=int((finite.ci_high<0).sum());positive=int((finite.ci_low>0).sum());lines.append(f'- {family}/{task}: descriptive mean interaction {finite.interaction.mean():.3f}; {negative} negative and {positive} positive unadjusted95%intervals excluding zero among {len(finite)} defined datasets. Consult Holm-adjusted statistics before confirmatory claims.')
    write('LEARNING_STAGE_INTERACTIONS','Learning-Stage Interactions','Does one valid stage protect against corruption of the other?','Test compensation directly, not from separate significance tests.',
        'The sign convention is AA-RA-AR+RR: negative values on larger-is-better performance indicate a superadditive combined deficit. AA is a single shared reference per seed; matrix draws, seeds and items are paired.\n\n'+'\n'.join(lines)+'\n\nMean-prediction and CV-mapped squared-error interactions are reported separately: loss reverses the better/worse sign convention. A correlation interaction alone is not a mechanistic interaction in predictions. Targeted PCA+B1 estimates ask whether an accessible statistical code can also be protective.',
        'Six-item Osherson correlations can be undefined or unstable; new centered calculations and explicit missingness replace neither with zero. Bootstrap intervals are task/dataset-specific. Protection does not assign unique causal percentages.',
        'A learned-integration account requires native compensation beyond matched analytic access and beyond statistically compressed semantic protection, consistently across independent matrices.')
    lines=[f'- {c}: informed induction {macro(c,"semantic_informed","induction")}, native {macro(c,"native","induction")}, context-only exact {macro(c,"exact","induction")}.' for c in ['human_original_ISC64','human_unified_ISC64','v6_ISC64','nova_ISC64']]
    information=pd.read_csv(OUTPUT/'information_interactions/matched_information_interactions.csv');delta=information[information.mechanism.eq('native_minus_semantic_informed')];lines.append(f'- Direct native-minus-informed interaction intervals on shared-defined items: {int((delta.ci_high<0).sum())} below zero, {int((delta.ci_low>0).sum())} above zero, out of {len(delta)} task/dataset contrasts. These are unadjusted95%intervals, not an aggregate test or causal percentage.')
    write('INFORMATION_MATCHED_INFERENCE','Information-Matched Inference','Can access to both sources explain compensation?','Avoid confounding an inference mechanism with privileged semantic input.',
        'The fixed k10/.5extension applies semantic-neighbor smoothing to contextual membership with the same frozen semantic encoder, using no human-fitted weights. Semantic-only inference is reported as a distinct source.\n\n'+'\n'.join(lines)+'\n\nThe extension remains undefined when its context-only posterior has zero evidence; it is not claimed to solve every unsupported context. Deterministic semantic-only predictions are deduplicated across identical input inventories rather than counted as four inference seeds.',
        'This tests one interpretable integration rule, not every analytic model. The smoothing extension uses the same64-dimensional frozen encoder; semantic-only feature inference has access to raw semantic memberships and is a different information-rich baseline, not an exactly matched compressed-input comparison. Any remaining neural advantage can reflect a better integration rule, continuous hidden information or behavioral readout. The original exact model is optimal for its specified context sampler, not necessarily for human cognition.',
        'If information availability is sufficient, fixed semantic-informed models should reduce the context-only deficit on new corruption draws without fitting human responses.')
    nrows=[]
    for family in ['B1','B2']:
        f=pd.read_csv(OUTPUT/'novel'/(family+'_candidates.csv'));nrows.append(f'- {family}: {int(f.robust_opposition.sum())}/{len(f)} candidate arguments meet the three-matrix/four-seed opposition criterion.')
    write('NOVEL_PREDICTIONS','Diagnostic Novel Predictions','Where do mechanisms predict opposite consequences?','Translate computational disagreements into falsifiable learning studies.',
        '\n'.join(nrows)+'\n\nManipulation: cross valid/degraded prior semantic learning with valid/degraded contextual exposure, then test the saved argument stimuli. Predictions are changes relative to the same actual/actual checkpoint per seed, not raw disagreements in one corrupted model. Positive context-degradation delta means increased pair-versus-singleton support (more monotonic); negative means the reverse. Semantic-only degradation, joint degradation and direct prediction-level factorial effects are also saved. Native versus label-posterior hybrid predictions are saved for every matrix/seed. A possible human/LLM study would teach controlled artificial properties and measure continuous induction before forced choice. Falsify the prediction if the preregistered signed interaction is absent or reverses on held-out stimuli. No responses were collected.',
        'Candidates are random object combinations and plausibility-flagged, not certified natural arguments. Zero robust disagreements is retained as a negative result. No single-checkpoint extreme is presented as robust.',
        'Use held-out, semantically plausible artificial-learning stimuli with the same counterbalanced source manipulations; do not select only favorable examples.')
    write('COMPETING_EXPLANATIONS','Competing Explanations','Which accounts survive the combined controls?','Adjudicate availability, accessibility and learned integration separately.',
        evidence_text+' Compression is strengthened where paired statistical alternatives match ISC; selective ISC gains favor accessibility, not universal superiority. Hybrid/native residuals show that interpreting label-head probabilities as a calibrated latent posterior and multiplying by X does not reproduce native computation. This does not establish that the head loses information in an invertible mathematical sense, or uniquely isolate context application. Information-matched reductions favor availability; residuals leave the choice of integration rule unresolved. Stage interactions must agree across metrics and matrices to support compensation.',
        'No generic latent-neuron alignment, unique mediation percentage or equivalence-from-nonsignificance claim is made. Examine the task-specific tables, not an overall winner.',
        'The smallest decisive extension is a preregistered new synthetic environment that holds information access fixed while contrasting the surviving integration rules.')
    write('THEORETICAL_SYNTHESIS','Theoretical Synthesis','What do semantic learning and context learning contribute jointly?','Seek a predictive explanation rather than the highest-performing architecture.',
        'The historical large original/unified neural similarity deficit is not reproduced on matched common228encoders; failure to exploit the Bayesian gain is the relevant finding. Semantic learning reorganizes geometry and accessibility, context learning adds a query-computation pathway, and the explicit-label hybrid isolates one observable pathway rather than the complete hidden state. Statistical controls establish when nonlinear pretraining is unnecessary within this limited design. Compensation must be assessed by direct four-cell tests and equally informed alternatives, not by assigning the context-only Bayes gap to superior neural inference.',
        'The conclusions are limited to the14frozen environments, known concepts and selected probes. No general predictive law or held-out-feature discovery is established. Supplemental raw capacity and pilot seed counts limit strong architectural claims.',
        'Generalization beyond these environments requires a new held-out semantic environment and the same frozen comparison rules, not tuning to these human benchmarks.')
    write('RECOMMENDED_NEXT_EXPERIMENTS','Recommended Next Experiments','Which unresolved distinction deserves the next test?','Choose an intervention that can falsify the remaining explanation.',
        'First verify task-specific replication and interval/equivalence coverage. If compression suffices, test a smaller interpretable statistical learner on a new environment. If information-matched analytic rules close the gap, vary the semantic/contextual reliability in synthetic data with known optima. If native residuals survive, test a validated query-application intervention with equal information access. Promote single-seed identity/RP controls by theoretical relevance, not favorable score. No further experiment is automatically launched.',
        'The current study is not evidence that human cognition uses any particular neural or Bayesian implementation.',
        'Preregister the reliability manipulation and test the predicted environment-by-mechanism interaction on held-out stimuli.')
    (REPORT/'PREVIOUS_RESULTS_SYNTHESIS.md').write_text((study.REPORT/'PREVIOUS_RESULTS_SYNTHESIS.md').read_text())
    (REPORT/'SCIENTIFIC_SPECIFICATION.md').write_text((study.DOC/'SCIENTIFIC_SPECIFICATION.md').read_text()+'\n\n'+(study.DOC/'COMPLETION_SPECIFICATION.md').read_text())
    manifest=json.loads((study.OUTPUT/'alternative_training_manifest.json').read_text())
    lines=['# Completed Computational Manifest','','52 primary alternative CI400 fits:32 replicated PCA/SVD,8 single-seed RP/identity,12 targeted PCA+B1; plus12 targeted matched-preprocessing sensitivity fits (human-unified ISC/PCA/SVD, four seeds). Exact native references were reused. Every fit has409600episodes and four-seed comparisons use seeds0..3. Raw input is a separate resource-gated supplementary pilot, with outcome in raw_pilot/complete.json.','','| Fit | Seed | Trainable Parameters | Input Width |','|---|---:|---:|---:|']
    lines.extend(f"| {j['id']} | {j['seed']} | {j['trainable_parameters']} |64|" for j in manifest['jobs'])
    pp=OUTPUT/'preprocessing_manifest.json'
    if pp.exists():lines.extend(f"| {j['id']} | {j['seed']} | {j['trainable_parameters']} |64|" for j in json.loads(pp.read_text())['jobs'])
    raw=OUTPUT/'raw_pilot/design.json'
    if raw.exists():
        d=json.loads(raw.read_text());lines.append(f"| human_unified_RAW (supplementary) |0|{d['trainable_parameters']}|{d['input_width']}|")
    (REPORT/'COMPUTATIONAL_MANIFEST.md').write_text('\n'.join(lines)+'\n\nSee the frozen training manifest, actual signed-input profile and raw_pilot/design.json for source hashes, computational estimates and raw width/capacity controls. Final validation is separate; training completion alone is not the scientific completion gate.\n')
    io.freeze(marker,dict(files={str(p):io.sha(p) for p in REPORT.iterdir() if p.is_file() and p.suffix in ['.md','.csv']}))
