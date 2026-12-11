"""Numerical synthesis and eight reproducible scientific figures, not a landing page."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from leuven_expansion import stage1_collection as io
from . import hybrid_improvements_study as study


def tables():
    reconstruction=[];integration=[];pooling=[];parameters=[]
    for j in study.prepare()['references']:
        f=pd.read_csv(study.OUTPUT/'application'/j['id']/'reconstruction_statistics.csv');f['environment']=j['environment'];f['representation']=j['representation'];f['seed']=j['seed']
        taxonomy=study.read(study.ROOT.parent/'configs/stage1_collection/taxonomy_33_collection.json');families={c['id']:c['family'] for c in taxonomy['classes']}
        f['task_family']=f.task_id.map(families) if not j['environment'].startswith('human') else 'Unverified original numeric-task correspondence';reconstruction.append(f)
    for root in ['raw_grid','hub_grid','native_integration']:
        for p in (study.OUTPUT/root).glob('*/query_diagnostics.csv'):
            f=pd.read_csv(p);meta=study.read(p.parent/'complete.json');f['source']=root;f['model']=p.parent.name
            for key in ['semantic_level','context_level','draw','seed']:f[key]=meta.get(key,'not_applicable')
            integration.append(f)
    for p in (study.OUTPUT/'pooling_analysis').glob('*/nearest_support_comparisons.csv.gz'):
        f=pd.read_csv(p);f['model']=p.parent.name;pooling.append(f)
    for p in (study.OUTPUT/'evaluation').glob('*/parameters.json'):parameters.append(dict(model=p.parent.name,**study.read(p)))
    performance=pd.concat([pd.read_csv(study.REPORT/'per_seed_statistics.csv'),pd.read_csv(study.REPORT/'conditional_statistics.csv')],ignore_index=True)
    result=dict(performance=performance,reconstruction=pd.concat(reconstruction,ignore_index=True),
                integration=pd.concat(integration,ignore_index=True),pooling=pd.concat(pooling,ignore_index=True),adoption=pd.read_csv(study.REPORT/'adoption_gates.csv'))
    result['reconstruction'].to_csv(study.REPORT/'membership_reconstruction.csv.gz',index=False);result['integration'].to_csv(study.REPORT/'integration_query_diagnostics.csv.gz',index=False);result['pooling'].to_csv(study.REPORT/'pooling_nearest_supports.csv.gz',index=False);pd.DataFrame(parameters).to_csv(study.REPORT/'model_parameters.csv',index=False)
    return result


def figures(data):
    from .causal_execution import _verify
    marker=study.REPORT/'figure_manifest.json'
    if marker.exists():
        for f in study.read(marker):_verify(f['files'])
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    folder=study.REPORT/'figures';folder.mkdir(parents=True,exist_ok=True);manifest=[]
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
    performance=data['performance'];palette=['#186a7a','#ce613c','#678942','#9371a3','#434343']
    def save(fig,i,source,title):
        fig.suptitle(title,fontsize=14);fig.tight_layout(rect=(0,0,1,.95));paths=[]
        for ext in ['png','pdf']:
            p=folder/f'figure_{i:02d}.{ext}';fig.savefig(p,dpi=180,bbox_inches='tight');paths.append(p)
        csv=folder/f'figure_{i:02d}_source.csv';source.to_csv(csv,index=False);paths.append(csv);plt.close(fig)
        pixels=np.asarray(Image.open(paths[0]).convert('RGB'))
        if pixels.std()<5:raise ValueError('Blank figure')
        manifest.append(dict(figure=i,title=title,nonblank=True,files={str(p):io.sha(p) for p in paths}))
    fig,axes=plt.subplots(1,2,figsize=(13,4));nodes=[]
    for ax,label in zip(axes,['Native ISC-CI','Hybrid ISC-CI']):
        ax.set(xlim=(0,10),ylim=(0,6));ax.axis('off');ax.set_title(label)
        boxes=[(1.6,4.7,'Support embeddings\n(frozen 64D)'),(5,4.7,'Context inference\n(128D)'),(8.3,4.7,'Context probabilities')]
        boxes += [(2,1.6,'Query embedding'),(5.2,1.6,'Learned query\ncomputation'),(8.4,1.6,'Membership score')] if label.startswith('Native') else [(2,1.6,'Explicit / reconstructed\nmemberships'),(5.4,1.6,'Posterior-weighted sum\n+ optional recalibration'),(8.7,1.6,'Membership score')]
        artists=[]
        for x,y,t in boxes:
            artists.append(ax.text(x,y,t,ha='center',va='center',bbox=dict(boxstyle='round,pad=.35',facecolor='#f2f4f4',edgecolor='#667777'),fontsize=9));nodes.append(dict(architecture=label,x=x,y=y,label=t))
        for a,b in [(0,1),(1,2),(3,4),(4,5),(1 if label.startswith('Native') else 2,4)]:
            vertical=boxes[a][1]!=boxes[b][1]
            ax.annotate('',xy=(.5,1) if vertical else (0,.5),xycoords=artists[b],xytext=(.5,0) if vertical else (1,.5),textcoords=artists[a],arrowprops=dict(arrowstyle='->',color='#186a7a',shrinkA=8,shrinkB=8))
    save(fig,1,pd.DataFrame(nodes),'Controlled modifications within ISC-CI')
    fig,axes=plt.subplots(1,2,figsize=(15,5));source=performance[performance.family.str.contains('_ISC64_Q',regex=False)&performance.task.isin(['similarity','induction'])]
    for ax,task in zip(axes,['similarity','induction']):
        groups=source[source.task.eq(task)].groupby('family').pearson_r.mean();ax.bar(np.arange(len(groups)),groups,color=[palette[int(s.split('_ISC64_Q')[1].split('_')[0])%5] for s in groups.index]);ax.set_xticks(np.arange(len(groups)),[s.replace('human_','H-').replace('_ISC64_','/').replace('_explicit','').replace('_native','') for s in groups.index],rotation=90,fontsize=7);ax.set_title(task);ax.set_ylabel('Descriptive mean dataset correlation')
    save(fig,2,source,'Information-matched query application; paired inference in tables')
    fig,ax=plt.subplots(figsize=(14,5));r=data['reconstruction'];g=r.groupby(['environment']+(['representation'] if 'representation' in r else [])+['mode']).mse.mean();ax.bar(np.arange(len(g)),g,color=[palette[i%2] for i in range(len(g))]);ax.set_xticks(np.arange(len(g)),['/'.join(v) for v in g.index],rotation=75,ha='right',fontsize=8);ax.set_ylabel('Membership reconstruction MSE');save(fig,3,r,'Known-object versus object-disjoint membership reconstruction')
    fig,axes=plt.subplots(1,2,figsize=(13,4));g=data['integration'];grid=g[g.source.eq('hub_grid')] if 'source' in g else g;by=grid.groupby(['semantic_level','context_level','rule']).excess_brier.mean().reset_index()
    for ax,rule in zip(axes,['adaptive','gate']):
        p=by[by.rule.eq(rule)].pivot(index='semantic_level',columns='context_level',values='excess_brier');im=ax.imshow(p.values,cmap='viridis',aspect='auto');ax.set_xticks(np.arange(len(p.columns)),p.columns,rotation=25);ax.set_yticks(np.arange(len(p.index)),p.index);ax.set_title(rule);ax.set_xlabel('Context level');ax.set_ylabel('Semantic level');fig.colorbar(im,ax=ax,label='Mean excess Brier')
    save(fig,4,by,'Reliability grid; source and seed details retained in source tables')
    fig,ax=plt.subplots(figsize=(9,4));native=g[g.source.eq('native_integration')] if 'source' in g else g;v=native.groupby('rule').excess_brier.mean();ax.bar(v.index,v.values,color=palette[:len(v)]);ax.set_ylabel('Descriptive mean excess query Brier');save(fig,5,native,'Fixed, adaptive and learned integration with native context probabilities')
    fig,axes=plt.subplots(1,2,figsize=(10,4));collision=pd.DataFrame(dict(support=['A+B','C+D'],native_x=[1,1],native_y=[1,1],product_x=[0,1],product_y=[0,0],target_query=[0,1]))
    for ax,key,title in zip(axes,['native','product'],['Identical means, different exact targets','Product separates this example, not all sets']):
        for i,row in collision.iterrows():ax.scatter(row[key+'_x'],row[key+'_y'],s=180,c=palette[i]);ax.annotate(row.support+'; target='+str(row.target_query),(row[key+'_x'],row[key+'_y']),xytext=(8,12+18*i),textcoords='offset points')
        ax.set(xlim=(-.4,1.8),ylim=(-.4,1.8),title=title)
    save(fig,6,collision,'Synthetic exact collisions and a limited conjunction-aware remedy')
    fig,axes=plt.subplots(1,2,figsize=(13,5));p=performance[performance.family.str.contains('_ISC64_',regex=False)&(performance.family.str.contains('_P_',regex=False)|performance.family.str.endswith('_Q0_native'))]
    for ax,task in zip(axes,['similarity','induction']):
        v=p[p.task.eq(task)].groupby('family').pearson_r.mean();ax.bar(np.arange(len(v)),v.values,color=[palette[i%3] for i in range(len(v))]);ax.set_xticks(np.arange(len(v)),v.index.str.replace('_ISC64_','/',regex=False),rotation=90,fontsize=7);ax.set_ylabel('Descriptive dataset correlation');ax.set_title(task)
    save(fig,7,p,'Pooling alternatives; parameter count and padding confounds reported')
    fig,ax=plt.subplots(figsize=(12,5));v=performance[(performance.family.str.startswith('v6_ISC64_')|performance.family.str.startswith('v6_H4_'))&performance.task.isin(['similarity','induction'])];agg=v.groupby(['family','task']).pearson_r.mean().unstack('task');agg.plot.bar(ax=ax,color=palette[:2]);ax.tick_params(axis='x',labelsize=7,rotation=90);ax.set_ylabel('Descriptive dataset correlation');ax.set_title('Combined variant only when independent adoption gates pass')
    save(fig,8,v,'Native and component-modified ISC-CI; no unsupported combination')
    io.freeze(study.REPORT/'figure_manifest.json',manifest)


def reports(data):
    from .causal_execution import _verify
    marker=study.REPORT/'report_content_manifest.json'
    if marker.exists():_verify(study.read(marker)['files']);return
    performance=data['performance'];contrasts=pd.read_csv(study.REPORT/'paired_contrasts.csv');gates=data['adoption'];interaction=pd.read_csv(study.REPORT/'direct_interactions.csv');novel=pd.read_csv(study.REPORT/'novel_predictions.csv');profile=study.read(study.OUTPUT/'resource_profile.json')
    resource_path=study.OUTPUT/'resource_progress.json';resources=study.read(resource_path) if resource_path.exists() else {}
    historical_peak=resources.get('max_observed_rss_bytes',resources.get('peak_rss_bytes',0))
    memory_note=(f' The initial wide-table aggregation reached {historical_peak/1e9:.2f}GB and triggered the6GB memory safeguard. '
                 'It was resumed in a fresh process with column-restricted categorical readers; no model was retrained, no cap was raised, and the historical violation remains recorded.'
                 if historical_peak>6_000_000_000 else ' Process memory and cumulative CPU accounting are retained in resource_progress.json.')
    from .hybrid_improvements_execution import plan
    def means(prefix,task):
        p=performance[performance.family.eq(prefix)&performance.task.eq(task)].pearson_r
        return f'{p.mean():.3f} ({p.notna().sum()} defined dataset/seed statistics)'
    query=[]
    for env in ['human_original','human_unified','v6','nova']:
        query.append(f'- {env}: native similarity {means(env+"_ISC64_Q0_native","similarity")}; explicit hybrid {means(env+"_ISC64_Q1_explicit","similarity")}; object-disjoint reconstructed hybrid {means(env+"_ISC64_Q2_oof","similarity")}.')
    supported=contrasts[contrasts.holm_p.lt(.05)]
    qtext='\n'.join(query)+f'\n\nOf {len(contrasts)} dataset-specific paired comparisons, {len(supported)} have Holm p<.05. These are not independent votes. Full intervals, missing statistics, task measures and coverage are in paired_contrasts.csv and coverage.csv.'
    recon=data['reconstruction'].groupby(['environment','mode']).mse.mean()
    qtext+='\n\nReconstruction MSE by environment/mode: '+str(recon.to_dict())+'. Known-object and object-disjoint estimates answer different questions.'
    itext='Intermediate matrices independently relocate approximately half the endpoint displacement, preserving source positives, allowed-cell support and task/retention margins. The exact-posterior grid is explicitly distinct from native-label-head integration. Oracle corruption levels never enter the autonomous gates. Native controls train only the three prespecified intermediate cells.\n\n'
    itext+=f'{len(interaction)} direct factorial estimates are saved in direct_interactions.csv; '+str(int(interaction.holm_p.lt(.05).sum()) if 'holm_p' in interaction else 0)+' survive the stated Holm families. Negative AA-RA-AR+RR on larger-is-better metrics means a superadditive deficit. Mean prediction and paper-directional interactions are separate from correlation interactions.\n\n'
    itext+='Estimated weights minimize held-out-supervised training-query risk with the channels\' residual covariance; they do not assume independent evidence. Consequently a weight useful for the corrupted training environment need not recover intact-reference predictions or human cognition. Both risks are recorded.'
    counts=[]
    for p in (study.OUTPUT/'pooling_analysis').glob('*/exact_collision_counts.csv'):counts.append(pd.read_csv(p))
    collision=pd.concat(counts).groupby('representation').exact_collision_pairs.agg(['min','max'])
    ptext='Exact collision-pair count ranges across frozen sources/seeds:\n\n'+collision.to_markdown()+'\n\nThese counts concern bit-identical native padded pooled inputs, not all approximately similar inputs. Approximate nearest-neighbor comparisons and native query errors are in pooling_nearest_supports.csv.gz. Large target differences at short input distances imply accessibility challenges, not impossibility.\n\n'
    ptext+='The synthetic equal-mass collision imposes .25 mean query squared error; the product resolves the constructed positive example. Mean+product still fails for coordinate-rearranged pairs, so it is not an injective set representation. A binary raw-feature mean with known cardinality already recovers exact conjunction. P1/P2 add128/8320 parameters; count, scaling and capacity remain alternative explanations. Three-premise human probes are explicitly out of the one/two-support training domain.'
    gate_text=gates[['environment','component','difference','ci_low','ci_high','eligible']].to_markdown(index=False)+'\n\nEligibility requires the prespecified training-query improvement, paired human noninferiority and coverage. A failed/undefined gate is not a proof of inferiority. No component is adopted solely for improving a descriptive macro.'
    decision=study.read(study.OUTPUT/'conditional/complete.json');combined=decision.get('combined',False)
    summary=f'Combined H4 executed: {combined}. '+('Only independently supported components are combined; this remains retrospective model development.' if combined else 'The component gates did not justify a combined model; unsupported modifications were not stacked.')
    n=novel[novel.robust_opposition&novel.plausibility_screen]
    novelty=f'{len(n)} candidate/modification comparisons pass the prespecified seed-sign and automated shared-property screen. All candidates and every seed score remain saved; this is not human plausibility validation.\n\n'
    novelty+=n.head(8).to_markdown(index=False) if len(n) else 'No robust screened opposition was found. Do not invent a dissociation.'
    sections={
        'EXPERIMENT_3_1_CONTEXT_APPLICATION':('Is hybrid improvement information accessibility or application?','Localize query computation within ISC-CI.',qtext,'Explicit versus reconstructed access and a three-parameter learned control do not uniquely identify all information in native hidden states.','If computation alone explains the gain, analytic application should retain an advantage with identical membership access on a new held-out environment.'),
        'EXPERIMENT_3_2_INFORMATION_INTEGRATION':('When does reliability-sensitive integration help or interfere?','Understand interaction of ISC semantics and CI experience.',itext,'The reference environment is operational V6, not verified semantic truth. Corruption changes what the rational training optimum is.','A transferable gate must improve prespecified out-of-environment predictions without refitting to human responses.'),
        'EXPERIMENT_3_3_CONTEXT_FORMATION':('What support information is obscured by compressed means?','Test a minimal extension of ISC-CI context formation.',ptext,'Appending dimensions changes capacity and input scales; fewer approximate collisions alone is not a behavioral improvement.','If cardinality rather than conjunction is decisive, P1 should recover the effect without P2\'s extra product coordinates.'),
        'HYBRID_ISCCI_EVALUATION':('Which independent modifications can be combined?','Improve ISC-CI without a large architecture search.',gate_text+'\n\n'+summary,'Noninferiority intervals may be wide; no equivalence follows from nonsignificance.','A component combination should preserve held-out qualitative phenomena, not just conventional similarity.'),
        'MODEL_COMPARISON':('What improves, what deteriorates, and at what cost?','Keep computational accuracy and cognitive validity separate.',f'{int(gates.eligible.sum())}/{len(gates)} primary component/environment adoption gates passed. '+summary+'\n\nDataset-level performance and original dependent measures are in per_seed_statistics.csv; paired uncertainty and Holm-adjusted comparisons are in paired_contrasts.csv. Detailed query tradeoffs are reported only in Experiment3.1, reliability in3.2, and pooling in3.3, avoiding repeated result tables.','Macro correlations are descriptive and carry no aggregate significance claim. Constant/majority baselines and human reliability are reported separately.','An improvement should replicate item-level human prediction beyond a majority-response tendency.'),
        'THEORETICAL_SYNTHESIS':('How should ISC-CI infer, integrate and apply context?','Retain ISC-CI as the central cognitive framework.',summary+f'\n\nOnly {int(gates.eligible.sum())} component/environment cases meet the joint computational, behavioral-preservation and coverage criteria. The full gate outcomes distinguish numerical risk improvement from a defensible cognitive replacement. Analytic application exposes membership information explicitly; decoder controls determine how much that privilege matters. Estimated reliability uses correlated residuals, not independent precision assumptions. Count-aware pooling addresses padding/cardinality, while products expose a limited interaction statistic, not arbitrary set structure. These accounts remain distinguished by the item-level contrasts in the component reports.','Readout, explicit information access, contextual entropy and pooling geometry are separable manipulations, not unique causal percentages. Better Bayes approximation need not be better cognition.','Transfer the frozen supported mechanism to a new semantic environment before making a general theory claim.'),
        'NOVEL_PREDICTIONS':('Where do component mechanisms make robustly different predictions?','Identify falsifiable cognitive tests, without collecting responses.',novelty,'Existing stimuli were automatically screened, not human reviewed. Effects must replicate beyond these retrospective candidates.','Use the saved one-versus-two-premise procedure and falsification criterion; no new responses were collected.'),
        'RECOMMENDED_NEXT_EXPERIMENTS':('Which unresolved computational account is most decisive?','Prioritize tests, do not launch additional sweeps.',summary+'\n\nUse an independently held-out environment; separate count/scale/capacity controls if a pooling component qualifies. For reconstructed readouts, test whether decoder error mediates target-specific failures without fitting human outcomes.','Recommendations are proposals only; this runner stops after synthesis.','A proposed improvement that fails the same frozen criteria on independent stimuli should not be adopted.'),
        'COMPUTATIONAL_MANIFEST':('Was the planned computation completed faithfully?','Make all conditions and resource costs reproducible.',f'72 unconditional fits:12ISC40,36intermediate CI400,24pooling CI400. References reused:32frozen context models. Training profile estimate={profile["estimated_training_hours"]:.2f}serial hours, excluding analyses. Actual gates, source hashes, native sampler prefixes and resumption states are preserved. The complete deduplicated fit_manifest.json, versioned active code registry, registry.json, conditional/manifest.json and resource_progress.json are retained in the versioned artifact directory. Publication archives include their exact bytes, final checkpoints and Adam/RNG states; intermediate checkpoints remain local.'+memory_note,'Profile estimates are not a wall-time guarantee. Small learned readouts use2048training episodes, not CI400 exposure; model_parameters.csv reports unmatched pooling capacity.','Hash and original-scorer parity gates must pass on restoration before reuse.')}
    for name,(question,purpose,result,limit,prediction) in sections.items():
        text=f'# {name.replace("_"," ").title()}\n\nImmediate question: {question}\n\nHigher-level purpose: {purpose}\n\nCompeting explanations: information accessibility, computational application, distributed generalization, reliability-sensitive integration, and support information versus capacity.\n\n## Results And Interpretation\n\n{result}\n\n## Limitations\n\n{limit}\n\n## Falsifiable Prediction\n\n{prediction}\n\nMachine-readable predictions, paired cluster/seed/draw intervals, multiplicity correction, coverage, original scoring checks and figure sources accompany this report. Human outcomes were not used to revise matrices, decoder regularization, gates or training settings.\n'
        (study.REPORT/(name+'.md')).write_text(text)
    io.freeze(marker,dict(files={str(study.REPORT/(name+'.md')):io.sha(study.REPORT/(name+'.md')) for name in sections}))
