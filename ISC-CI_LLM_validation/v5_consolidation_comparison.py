#!/usr/bin/env python3
"""Full-domain participant-aware, qualifier-safe consolidation comparison."""
import argparse
from contextlib import ExitStack
from functools import lru_cache
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import sys
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist,squareform
from scipy.stats import spearmanr,pearsonr

ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
sys.path.insert(0,str(PROJECT));sys.path.append('/private/tmp/iscci-v5-deps-20261207')
from iscci_validation import consolidation as original
from leuven_expansion import stage1_collection as io
from v5_semantic_feasibility import guard_flags,text_signature

CONFIG=ROOT/'configs/v5_consolidation_comparison.json'
GEN=PROJECT/'artifacts/isc_stage1_luna_automated_20261123_v2/finalized/generate'
EXTRA_QUALIFIERS=set('could many few several nearly almost approximately about must able capable typically'.split())


def config():return json.loads(CONFIG.read_text())


def locations():
    c=config();return ROOT/c['output_directory'],ROOT/c['report_directory']


@lru_cache(maxsize=300000)
def safe_pair(a,b):
    if any(guard_flags(a,b).values()):return False
    ta=text_signature(a)[0];tb=text_signature(b)[0]
    if (ta&EXTRA_QUALIFIERS)!=(tb&EXTRA_QUALIFIERS):return False
    if not original.embedding_merge_eligible(a) or not original.embedding_merge_eligible(b):return False
    return not original.adds_substantive_qualifier(a,b)


def repair_groups(groups,phrases):
    result=[]
    for members in groups:
        pieces=[]
        for i in members:
            for piece in pieces:
                if all(safe_pair(phrases[i],phrases[j]) for j in piece):piece.append(i);break
            else:pieces.append([i])
        result.extend(pieces)
    return sorted(result,key=lambda x:x[0])


def nli_accept(ab,ba,threshold):
    ab=np.asarray(ab);ba=np.asarray(ba)
    return bool(ab[1]>=threshold and ba[1]>=threshold and ab.argmax()==1 and ba.argmax()==1)


def complete_link_clusters(phrases,embeddings,profiles,edges,embedding_threshold,profile_threshold,nli=None):
    uf=original.UnionFind(len(phrases))
    for _,a,b in edges:
        left=uf.find(a);right=uf.find(b)
        if left==right:continue
        lm=uf.members[left];rm=uf.members[right]
        if not all(safe_pair(phrases[i],phrases[j]) for i in lm for j in rm):continue
        if not original._all_cross_pairs_pass(lm,rm,phrases,embeddings,profiles,embedding_threshold,profile_threshold):continue
        if nli is not None and not all(nli.get((min(i,j),max(i,j)),False) for i in lm for j in rm):continue
        uf.union(left,right)
    return sorted([sorted(g) for g in uf.members.values()],key=lambda x:x[0])


def aggregate(long_data,assignments,objects):
    counts,_=original.build_cluster_counts(long_data,assignments,objects)
    mapped=long_data.merge(assignments[['feature_text_normalized','cluster_id']],on='feature_text_normalized',how='left',validate='many_to_one')
    if mapped.cluster_id.isna().any():raise ValueError('Unassigned response mention')
    mapped['counted_once']=~mapped.duplicated(['participant_id','word_normalized','cluster_id'])
    independently=mapped[mapped.counted_once].groupby(['word_normalized','cluster_id']).size().unstack(fill_value=0).reindex(index=objects,columns=counts.columns,fill_value=0)
    if not np.array_equal(counts.values,independently.values):raise ValueError('Response and participant counting disagree')
    if counts.values.max()>20:raise ValueError('Participant counted multiple times')
    return counts,mapped


def load_data():
    cfg=config();catalog=pd.read_csv(ROOT/cfg['feature_inventory']).fillna('')
    catalog['analysis_phrase']=catalog.description.map(original.normalize_phrase)
    if catalog.analysis_phrase.duplicated().any():raise ValueError('Normalized phrase collisions require explicit adaptation')
    order=np.argsort(catalog.analysis_phrase.to_numpy(),kind='stable');catalog=catalog.iloc[order].reset_index(drop=True)
    embeddings=np.load(ROOT/cfg['embedding_cache']/'sentence_embeddings.npy')[order].copy()
    phrases=catalog.analysis_phrase.tolist();raw=catalog.description.tolist()
    long=pd.read_csv(GEN/'generated_features_long.csv');long=long[long.version.eq('v3.1')&long.prompt_variant.eq('B')].copy()
    responses=pd.read_csv(GEN/'feature_generations.csv',usecols=['unit_id','object_id','version','prompt_variant','replicate_id','model'])
    responses=responses[responses.version.eq('v3.1')&responses.prompt_variant.eq('B')].copy()
    if len(responses)!=7000 or responses.unit_id.duplicated().any() or responses.object_id.nunique()!=350:raise ValueError('Expected350x20 original responses')
    if not responses.groupby('object_id').replicate_id.apply(lambda v:set(v)==set(range(20))).all():raise ValueError('Missing participant slots')
    responses['participant_id']=responses.apply(lambda r:f'{r.model}:{r.version}:{r.prompt_variant}:{r.replicate_id}',axis=1)
    long=long.merge(responses[['unit_id','object_id','participant_id','replicate_id','model']],on=['unit_id','object_id'],how='left',validate='many_to_one')
    if long.participant_id.isna().any():raise ValueError('Response provenance missing')
    phrase_by_id=dict(zip(catalog.feature_id,catalog.analysis_phrase));long['feature_text_normalized']=long.feature_id.map(phrase_by_id)
    if long.feature_text_normalized.isna().any():raise ValueError('Unknown feature ID')
    long['response_id']=long.unit_id;long['word_normalized']=long.object_id
    metadata=pd.read_csv(io.ASSETS/'objects_template.csv');objects=metadata.object_id.tolist()
    profiles=original.build_phrase_profiles(long,phrases,objects)
    identity=pd.DataFrame(dict(feature_text_normalized=phrases,cluster_id=catalog.feature_id))
    baseline,_=aggregate(long,identity,objects)
    existing=pd.read_csv(GEN/'v3_1_B_counts.csv',index_col=0).reindex(index=objects,columns=baseline.columns)
    if not np.array_equal(existing.values,baseline.values):raise ValueError('Adapted counts do not reconstruct existing full inventory')
    source=pd.read_csv(GEN/'v3_1_B_source_only.csv',index_col=0).reindex(index=objects,columns=baseline.columns)
    if not np.array_equal(existing.gt(0),source):raise ValueError('Primary participant cutoff changed source feature judgments')
    frequency=long.drop_duplicates(['response_id','word_normalized','feature_text_normalized']).groupby('feature_text_normalized').size()
    return catalog,embeddings,profiles,long,objects,frequency,metadata


def human_reference(objects,metadata):
    from semantic_retraining.original_isc import original_dataset
    source=ROOT/'upstream/IntegratedSemanticsControl'
    data=original_dataset(source,corrected=True)
    if data.values.shape!=(350,2896) or data.object_ids!=metadata.original_name.tolist():raise ValueError('Original full-human object order differs')
    human=np.asarray(data.values[:,:2541],dtype=np.float32)
    if int(human.sum())!=37683:raise ValueError('Full human2541-feature target mismatch')
    return pdist(human,'cosine')


def matrix_metrics(counts,human_distances,label,participant_cutoff=0):
    matrix=counts.gt(participant_cutoff).astype(np.int8);matrix=matrix.loc[:,matrix.sum(0).gt(0)]
    x=matrix.to_numpy(dtype=np.float64);prevalence=x.sum(0)
    distances=pdist(x,'cosine');valid=np.isfinite(distances)&np.isfinite(human_distances)
    overlap=x@x.T;row=x.sum(1);den=row[:,None]+row[None,:]-overlap
    upper=np.triu_indices(len(x),1);union=den[upper];intersection=overlap[upper]
    jaccard=np.divide(intersection,union,out=np.full(len(union),np.nan),where=union>0)
    return dict(condition=label,participant_cutoff_strictly_greater_than=participant_cutoff,
        feature_count=x.shape[1],singleton_features=int((prevalence==1).sum()),singleton_fraction=float((prevalence==1).mean()) if len(prevalence) else np.nan,
        features_ge2=int((prevalence>=2).sum()),features_ge3=int((prevalence>=3).sum()),features_ge4=int((prevalence>=4).sum()),
        positive_object_feature_cells=int(x.sum()),density=float(x.mean()) if x.shape[1] else np.nan,
        mean_objects_per_feature=float(prevalence.mean()) if len(prevalence) else np.nan,
        mean_shared_features_per_object_pair=float(intersection.mean()),fraction_object_pairs_sharing_a_feature=float((intersection>0).mean()),
        mean_object_jaccard=float(np.nanmean(jaccard)),empty_objects=int((row==0).sum()),
        human_rdm_spearman=float(spearmanr(distances[valid],human_distances[valid]).statistic),
        human_rdm_pearson=float(pearsonr(distances[valid],human_distances[valid]).statistic),human_rdm_valid_pairs=int(valid.sum()))


def nli_scores(catalog,embeddings,output):
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    cfg=config();directory=ROOT/cfg['nli_directory'];folder=output/'nli';folder.mkdir(exist_ok=True)
    files=sorted(p for p in directory.iterdir() if p.is_file());model_hashes={p.name:io.sha(p) for p in files}
    tokenizer=AutoTokenizer.from_pretrained(directory,local_files_only=True,use_fast=True)
    model=AutoModelForSequenceClassification.from_pretrained(directory,local_files_only=True,use_safetensors=True).eval()
    if model.config.id2label!={0:'contradiction',1:'entailment',2:'neutral'}:raise ValueError('NLI class order unverified')
    torch.set_num_threads(cfg['torch_threads'])
    # Same raw descriptions as the cached embeddings; no added template/scope.
    raw=catalog.description.tolist();phrases=catalog.analysis_phrase.tolist()
    pairs=pd.DataFrame(dict(np.load(ROOT/cfg['candidate_cache'],allow_pickle=False)))
    old=pd.read_csv(ROOT/cfg['feature_inventory']);lookup={f:i for i,f in enumerate(catalog.feature_id)}
    old_to_new=np.array([lookup[f] for f in old.feature_id]);pairs=pairs[pairs.cosine.ge(cfg['nli_candidate_threshold'])].copy()
    a=old_to_new[pairs.a];b=old_to_new[pairs.b];pairs['a']=np.minimum(a,b);pairs['b']=np.maximum(a,b)
    pairs=pairs[['a','b','cosine']].sort_values(['a','b']).reset_index(drop=True)
    pairs['guard_pass']=[safe_pair(phrases[i],phrases[j]) for i,j in pairs[['a','b']].itertuples(index=False,name=None)]
    eligible=pairs[pairs.guard_pass].copy();inputs=[]
    for i,j in eligible[['a','b']].itertuples(index=False,name=None):inputs.extend([(raw[i],raw[j]),(raw[j],raw[i])])
    all_files={str(ROOT/cfg['embedding_cache']/'sentence_embeddings.npy'):io.sha(ROOT/cfg['embedding_cache']/'sentence_embeddings.npy')}
    spec=dict(model=cfg['nli_model'],revision=cfg['nli_revision'],files=model_hashes,
        inputs_sha256=__import__('hashlib').sha256(json.dumps(inputs,ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),
        entailment_threshold=cfg['nli_entailment_threshold'],class_order={str(k):v for k,v in model.config.id2label.items()},device='cpu',dtype='float32',batch_size=cfg['nli_batch_size'],threads=cfg['torch_threads'])
    io.freeze(folder/'protocol.json',spec)
    probabilities=[];started=time.perf_counter();chunk_size=256
    for start in range(0,len(inputs),chunk_size):
        path=folder/f'probabilities_{start:06d}.npy';stamp=path.with_suffix('.json')
        if stamp.exists():
            if io.sha(path)!=json.loads(stamp.read_text())['sha256']:raise ValueError('NLI cache changed')
            values=np.load(path)
        else:
            rows=[]
            for begin in range(start,min(start+chunk_size,len(inputs)),cfg['nli_batch_size']):
                part=inputs[begin:begin+cfg['nli_batch_size']];left,right=zip(*part)
                encoded=tokenizer(list(left),list(right),padding=True,truncation=False,return_tensors='pt')
                if encoded.input_ids.shape[1]>model.config.max_position_embeddings:raise ValueError('Refuse NLI text truncation')
                with torch.inference_mode():rows.append(model(**encoded).logits.softmax(-1).numpy())
            values=np.concatenate(rows);np.save(path,values);io.freeze(stamp,dict(sha256=io.sha(path),start=start,rows=len(values)))
        probabilities.append(values)
        if start==0 and not (folder/'profile.json').exists():
            seconds=time.perf_counter()-started
            io.freeze(folder/'profile.json',dict(first_chunk_seconds=seconds,first_chunk_directions=len(values),total_directions=len(inputs),
                extrapolated_seconds=seconds/len(values)*len(inputs),process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)))
        print(json.dumps(dict(stage='nli',directions_done=min(start+chunk_size,len(inputs)),directions_total=len(inputs),elapsed_seconds=time.perf_counter()-started)),flush=True)
        io.atomic_json(folder/'status.json',dict(complete=min(start+chunk_size,len(inputs))==len(inputs),directions_done=min(start+chunk_size,len(inputs)),directions_total=len(inputs)))
    probabilities=np.concatenate(probabilities).reshape(-1,2,3)
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(-1),1,atol=1e-6):raise ValueError('Invalid NLI probabilities')
    for direction,index in [('ab',0),('ba',1)]:
        for name,k in [('contradiction',0),('entailment',1),('neutral',2)]:eligible[f'{name}_{direction}']=probabilities[:,index,k]
    eligible['nli_accept']=[nli_accept(p[0],p[1],cfg['nli_entailment_threshold']) for p in probabilities]
    score_columns=[c for c in eligible if c not in ['a','b','cosine','guard_pass']]
    pairs=pairs.merge(eligible[['a','b',*score_columns]],on=['a','b'],how='left',validate='one_to_one')
    pairs['nli_accept']=pairs.nli_accept.fillna(False).astype(bool)
    pairs['verification_status']=np.where(pairs.guard_pass,'evaluated','guard_rejected_not_evaluated')
    pairs['profile_cosine']=np.nan
    pairs.to_csv(folder/'pair_scores.csv.gz',index=False)
    return pairs


def export_condition(label,groups,catalog,embeddings,profiles,long,objects,frequency,human_distances,output,report):
    directory=output/label;directory.mkdir(exist_ok=True)
    marker=directory/'complete.json';cluster_path=report/f'{label}_clusters.csv.gz'
    if marker.exists():
        old=json.loads(marker.read_text())
        for name,h in old['files'].items():
            if io.sha(directory/name)!=h:raise ValueError('Completed condition changed')
        if io.sha(cluster_path)!=old['cluster_report_sha256']:raise ValueError('Cluster report changed')
        counts=pd.read_csv(directory/'participant_counts.csv',index_col=0)
        return [matrix_metrics(counts,human_distances,label,c) for c in [0,3]],pd.read_csv(cluster_path)
    phrases=catalog.analysis_phrase.tolist()
    assignments=original.make_assignments('B',phrases,groups,embeddings,profiles,frequency)
    mapping=dict(zip(catalog.analysis_phrase,catalog.feature_id));raw=dict(zip(catalog.analysis_phrase,catalog.description))
    assignments['original_feature_id']=assignments.feature_text_normalized.map(mapping)
    assignments['original_description']=assignments.feature_text_normalized.map(raw)
    assignments['canonical_original_description']=assignments.canonical_feature.map(raw)
    if label=='unchanged':assignments['cluster_id']=assignments.original_feature_id
    assignments.to_csv(directory/'assignments.csv',index=False)
    counts,mapped=aggregate(long,assignments,objects)
    counts.index.name='object_id';counts.to_csv(directory/'participant_counts.csv',chunksize=len(counts))
    binary=counts.gt(0).astype(np.int8);binary.to_csv(directory/'presence_matrix.csv',chunksize=len(binary))
    mapped.to_csv(directory/'response_provenance.csv.gz',index=False)
    secondary=original.retained_training_matrix(counts,3,3)
    secondary.to_csv(directory/'original_cutoffs_sensitivity.csv',chunksize=len(secondary))
    summaries=[]
    for cutoff in [0,3]:summaries.append(matrix_metrics(counts,human_distances,label,cutoff))
    summary=summaries[0];rows=[];source_prevalence=catalog.set_index('feature_id').v3_prevalence
    for cluster,part in assignments.groupby('cluster_id',sort=True):
        cols=counts[cluster].gt(0);members=part.original_feature_id.tolist()
        rows.append(dict(condition=label,cluster_id=cluster,canonical=part.canonical_original_description.iloc[0],members=len(part),
            positive_objects=int(cols.sum()),singletons_in_source=int(source_prevalence.reindex(members).eq(1).sum()),
            minimum_cosine=float(part.within_cluster_embedding_min.iloc[0]),minimum_profile=float(part.within_cluster_profile_min.iloc[0]),
            source_feature_ids=' | '.join(members),raw_descriptions=' || '.join(part.original_description),positive_object_ids=' | '.join(counts.index[cols])))
    clusters=pd.DataFrame(rows);clusters.to_csv(cluster_path,index=False)
    prevalence=binary.sum(0).value_counts().sort_index().rename_axis('positive_objects').rename('features').reset_index();prevalence['condition']=label
    prevalence.to_csv(report/f'{label}_prevalence.csv',index=False)
    io.freeze(marker,dict(complete=True,provisional=True,no_training=True,primary=summary,cluster_report_sha256=io.sha(cluster_path),
        original_cutoff_sensitivity_features=secondary.shape[1],all_raw_mentions=len(mapped),unique_participant_contributions=int(mapped.counted_once.sum()),
        files={p.name:io.sha(p) for p in directory.iterdir() if p.is_file()}))
    return summaries,clusters


def render_and_report(metrics,clusters,gate_diagnostics,output,report):
    sys.path.append(str(ROOT/'artifacts/isc_cleanroom_20261122_v1/venv/lib/python3.11/site-packages'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    frame=metrics[metrics.participant_cutoff_strictly_greater_than.eq(0)]
    fig,axes=plt.subplots(2,2,figsize=(15,11),layout='constrained')
    labels=frame.condition.str.replace('_',' ',regex=False).tolist();x=np.arange(len(frame))
    for ax,key,title in zip(axes.flat,['feature_count','singleton_fraction','human_rdm_spearman','fraction_object_pairs_sharing_a_feature'],
        ['Retained feature dimensions','Singleton fraction','Full350 human feature-RDM agreement','Object pairs sharing any feature']):
        ax.barh(x,frame[key],color=['#666666' if c=='unchanged' else '#387a92' if c.startswith('embedding') else '#a55c43' if c.startswith('original') else '#438767' for c in frame.condition])
        ax.set(yticks=x,yticklabels=labels,title=title);ax.invert_yaxis()
        if key in ['singleton_fraction','fraction_object_pairs_sharing_a_feature']:ax.set_xlim(0,1)
    for ext in ['png','pdf']:fig.savefig(report/f'comparison.{ext}',dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(13,6),layout='constrained')
    for label in frame.condition:
        p=pd.read_csv(report/f'{label}_prevalence.csv');ax.plot(p.positive_objects,p.features/p.features.sum(),marker='.',label=label)
    ax.set(xscale='log',yscale='log',xlabel='Positive original objects per feature',ylabel='Fraction of features',title='Full-domain prevalence distributions');ax.legend(fontsize=8)
    for ext in ['png','pdf']:fig.savefig(report/f'prevalence.{ext}',dpi=180)
    plt.close(fig)
    lines=['# Provisional V5: Automated Full-Domain Consolidation Comparison','',
        '350 objects,7000 V3.1-B responses,20 replicate slots/object. All source data and previous results unchanged. No paid APIs, human review or ISC training. New matrices are provisional experimental outputs, not production feature norms.',
        '## Original Code Audit','',
        'Reused iscci_validation/consolidation.py without editing it: phrase profiles, nearest-neighbor edges(k128), UnionFind, pairwise complete-link tests, assignments, cluster counts and original-cutoff sensitivity. All15145 cached MiniLM embeddings reused in phrase-sorted order.',
        'Original lexical_signature strips modality/frequency and unconditionally unions lexical matches, bypassing embedding/profile/all-pair checks. Raw literal proposals are preserved for audit, NOT exported as a safe training matrix. The original_procedure_safe condition automatically splits proposals failing the common polarity/modality/qualifier/quantity/part-scope/substantive-qualifier checks. This necessary adaptation is not exact literal-release behavior.',
        'strict_profile_085_050 additionally enforces cosine>=.85 and profile>=.50 for EVERY member pair, without the original lexical exception. Compare it with embedding_085 to isolate the profile constraint. Embedding-only ablations enforce all-pair cosine plus the same conservative guards; no profile requirement or unconditional lexical unions. NLI candidates use cosine>=.80; all member pairs must independently pass both-direction entailment>=.90 and guards. No transitive chaining or unchecked cluster extension.',
        '', '## Primary Presence-Matrix Results','',
        '| Condition | Features | Singleton fraction | Density | Cross-object shared-pair fraction | Human350 RDM Spearman |',
        '|---|---:|---:|---:|---:|---:|']
    for r in frame.itertuples():lines.append(f'| {r.condition} | {r.feature_count:,} | {r.singleton_fraction:.1%} | {r.density:.4f} | {r.fraction_object_pairs_sharing_a_feature:.1%} | {r.human_rdm_spearman:.3f} |')
    lines += ['', 'Primary matrices use any participant mention (count>0), matching the existing full-domain inventory; no prevalence cutoff is applied. Secondary count>3 participant metrics and count>3/object>3 original-filter matrices are separate and never selected using human agreement.',
        '', '## Profile-Gate Hypothesis','',json.dumps(gate_diagnostics,indent=2),
        'These are model-verified pair opportunities, not human-validated equivalence labels. Whole-matrix differences must be read alongside the pair evidence; greedy complete-link competition and original lexical exceptions affect which clusters form.',
        '', '## Representative Merged Clusters','']
    for label,table in clusters.items():
        lines += [f'### {label}','']
        chosen=table[table.members.gt(1)].sort_values(['positive_objects','members','cluster_id'],ascending=[False,False,True]).head(5)
        for r in chosen.itertuples():lines.append(f'- {r.canonical}: {r.members} descriptions /{r.positive_objects} objects; '+r.raw_descriptions[:500])
        lines.append('')
    lines += ['## Provenance and Limitations','',
        'Participant counts use the original response/object/cluster deduplication routine and are independently cross-checked by participant-slot/object/cluster. Every raw mention is retained with its original unit_id, feature_id, text, replicate/model and counted_once indicator. Replicate slots are simulated participant identifiers, not evidence of persistent human-like agents across objects. No new applicability judgments are invented.',
        'The human reference is the original350x2541 binary semantic matrix reconstructed with the existing approved full-target parser; auxiliary dimensions are excluded. Object identities/order are checked exactly. This is raw feature-RDM agreement, not trained semantic activations, ISC-CI behavior or new human similarity ratings. Descriptive correlations are not statistical equivalence or causal improvement; larger/shared inventories can alter geometry mechanically.',
        'NLI uses the pinned cross-encoder/nli-deberta-v3-small model with explicit softmax over contradiction/entailment/neutral. A one-time public model download was explicitly authorized; all inference is local/offline with no training. Raw fragmentary feature descriptions remain out-of-domain for sentence NLI; automated entailment and lexical guards are imperfect and may under/overmerge. Embedding-only outputs remain heuristic ablations, not verified equivalences. All thresholds were fixed before human RDM scoring.',
        'Model source: https://huggingface.co/cross-encoder/nli-deberta-v3-small . Frozen model hashes, bidirectional probabilities, guard-rejected candidates and decisions are saved under nli/. No human-review dependency or automatic downstream training.',
        '', 'Reproduce: `.venv/bin/python ISC-CI_LLM_validation/v5_consolidation_comparison.py`']
    (report/'RESULTS.md').write_text('\n'.join(lines)+'\n')


def run():
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    import torch
    cfg=config();output,report=locations();torch.set_num_threads(cfg['torch_threads'])
    marker=report/'manifest.json'
    if marker.exists():
        record=json.loads(marker.read_text())
        for p,h in {**record['sources'],**record['files']}.items():
            if io.sha(Path(p))!=h:raise ValueError('Completed comparison source/output changed')
        print('Verified complete comparison:',report);return
    output.mkdir(parents=True,exist_ok=True);report.mkdir(parents=True,exist_ok=True)
    sources=[CONFIG,Path(__file__),Path(original.__file__),ROOT/'v5_semantic_feasibility.py',
        ROOT/cfg['feature_inventory'],ROOT/cfg['embedding_cache']/'sentence_embeddings.npy',ROOT/cfg['embedding_cache']/'embedding_manifest.json',
        GEN/'generated_features_long.csv',GEN/'feature_generations.csv',GEN/'v3_1_B_counts.csv',GEN/'v3_1_B_source_only.csv',io.ASSETS/'objects_template.csv',
        ROOT/'semantic_retraining/original_isc.py',ROOT/'upstream/IntegratedSemanticsControl/data/leuven_rum_nozeroes.ex',ROOT/'upstream/IntegratedSemanticsControl/data/object_features_in_context.pkl']
    sources += [p for p in (ROOT/cfg['nli_directory']).iterdir() if p.is_file()]
    hashes={str(p):io.sha(p) for p in sources};io.freeze(output/'source_hashes.json',hashes);io.freeze(output/'protocol.json',cfg)
    catalog,e,profiles,long,objects,frequency,metadata=load_data();phrases=catalog.analysis_phrase.tolist()
    catalog.to_csv(output/'feature_inventory.csv',index=False);np.save(output/'participant_weighted_profiles.npy',profiles)
    human=human_reference(objects,metadata);np.save(output/'human350_semantic_rdm.npy',human)
    edges=original.nearest_neighbor_edges(e,min(cfg['embedding_thresholds']),cfg['nearest_neighbors'])
    np.savez_compressed(output/'candidate_edges.npz',score=[r[0] for r in edges],a=[r[1] for r in edges],b=[r[2] for r in edges])
    cached_signature=lru_cache(maxsize=None)(original.lexical_signature)
    results=[];clusters={};condition_groups={}
    with patch.object(original,'lexical_signature',cached_signature):
        literal=original.consolidate_phrase_types(phrases,e,profiles,.85,.5,cfg['nearest_neighbors'])
        io.freeze(output/'literal_original_proposals.json',dict(audit_only=True,not_a_safe_feature_matrix=True,groups=literal,
            raw_clusters=len(literal),repaired_clusters=len(repair_groups(literal,phrases))))
        condition_groups['unchanged']=[[i] for i in range(len(phrases))]
        condition_groups['original_procedure_safe']=repair_groups(literal,phrases)
        condition_groups['strict_profile_085_050']=complete_link_clusters(phrases,e,profiles,edges,.85,.5)
        for threshold in cfg['embedding_thresholds']:
            subset=[r for r in edges if r[0]>=threshold]
            condition_groups[f'embedding_{int(round(threshold*100)):03d}']=complete_link_clusters(phrases,e,profiles,subset,threshold,0.)
        for label,groups in condition_groups.items():
            print(json.dumps(dict(stage='export',condition=label,features=len(groups))),flush=True)
            summaries,table=export_condition(label,groups,catalog,e,profiles,long,objects,frequency,human,output,report)
            results.extend(summaries);clusters[label]=table
        pairs=nli_scores(catalog,e,output)
        accepted={(int(r.a),int(r.b)):bool(r.nli_accept) for r in pairs.itertuples()}
        groups=complete_link_clusters(phrases,e,profiles,edges,cfg['nli_candidate_threshold'],0.,accepted)
        summaries,table=export_condition('bidirectional_nli',groups,catalog,e,profiles,long,objects,frequency,human,output,report)
        results.extend(summaries);clusters['bidirectional_nli']=table
        condition_groups['bidirectional_nli']=groups
    pairs['profile_cosine']=[float(profiles[i]@profiles[j]) for i,j in pairs[['a','b']].itertuples(index=False,name=None)]
    pairs['same_original_lexical_signature']=[cached_signature(phrases[i])==cached_signature(phrases[j]) for i,j in pairs[['a','b']].itertuples(index=False,name=None)]
    pairs.to_csv(report/'profile_gate_pair_diagnostics.csv.gz',index=False)
    relevant=pairs[pairs.nli_accept &pairs.cosine.ge(.85)]
    nonlex=relevant[~relevant.same_original_lexical_signature]
    diagnostics=dict(nli_accepted_embedding085_pairs=len(relevant),
        nli_accepted_below_profile050=int(relevant.profile_cosine.lt(.5).sum()),nli_accepted_zero_profile=int(relevant.profile_cosine.eq(0).sum()),
        nonlexical_nli_pairs=len(nonlex),nonlexical_nli_below_profile050=int(nonlex.profile_cosine.lt(.5).sum()),
        nonlexical_nli_zero_profile=int(nonlex.profile_cosine.eq(0).sum()))
    io.freeze(report/'profile_gate_summary.json',diagnostics)
    metrics=pd.DataFrame(results);metrics.to_csv(report/'metrics.csv',index=False)
    render_and_report(metrics,clusters,diagnostics,output,report)
    for p,h in hashes.items():
        if io.sha(Path(p))!=h:raise ValueError('Protected input changed')
    io.freeze(marker,dict(complete=True,no_paid_calls=True,no_human_review=True,no_isc_training=True,sources=hashes,
        files={str(p):io.sha(p) for base in [output,report] for p in base.rglob('*') if p.is_file()}))
    io.atomic_json(output/'status.json',dict(complete=True,conditions=len(clusters),report=str(report)))
    print('Completed:',report,flush=True)


if __name__=='__main__':run()
