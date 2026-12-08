#!/usr/bin/env python3
"""Offline, hash-cached retrieval and conditional consolidation feasibility."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from leuven_expansion import stage1_collection as io
from leuven_expansion.hosted_support.clients import build_payload
from leuven_expansion.hosted_support.token_accounting import count_payload
from leuven_expansion.hosted_support.io import canonical

ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent
CONFIG=ROOT/'configs/v5_semantic_feasibility.json'
PROMPT=ROOT/'configs/v5_equivalence_prompt.txt'
ADJUDICATION=ROOT/'configs/v5_equivalence_adjudication_prompt.txt'
GEN=PROJECT/'artifacts/isc_stage1_luna_automated_20261123_v2/finalized/generate/v3_1_B_source_only.csv'
FINAL=PROJECT/'artifacts/luna_v4_source_only_v3_1_ABC_20261202_v2/finalized'
QUALIFIERS={'some','all','most','only','always','usually','often','sometimes','rarely','occasionally','typically','may','might','can','very','slightly','mostly','mainly','generally','commonly'}
OPPOSITES=[('long','short'),('large','small'),('big','small'),('hard','soft'),('hot','cold'),('warm','cold'),('wet','dry'),('heavy','light'),('alive','dead'),('edible','inedible'),('rough','smooth'),('flexible','rigid')]
NUMBERS=set('one two three four five six seven eight nine ten twelve'.split())
PARTS=set('handle handles head tail leg legs eye eyes wing wings mouth body surface shell skin'.split())
FLAGS=['negation_mismatch','qualifier_mismatch','potential_opposition','quantity_mismatch','part_scope_mismatch']
SCHEMA=dict(type='object',additionalProperties=False,required=['decision','confidence','differences','reason'],properties=dict(
    decision=dict(type='string',enum=['equivalent','not_equivalent','contradictory','uncertain']),
    confidence=dict(type='string',enum=['high','medium','low']),
    differences=dict(type='array',maxItems=6,items=dict(type='string',enum=['negation','qualifier','specificity','scope','property','none'])),
    reason=dict(type='string',maxLength=240)))


def config():return json.loads(CONFIG.read_text())


def locations():
    c=config();return ROOT/c['output_directory'],ROOT/c['report_directory']


def ledger_snapshot(path):
    path=Path(path).resolve()
    if not path.is_file():raise ValueError('Existing ledger required; never create one')
    with sqlite3.connect(f'file:{path}?mode=ro',uri=True,timeout=5) as db:
        db.execute('PRAGMA query_only=ON')
        cap=int(db.execute("SELECT value FROM metadata WHERE key='cap'").fetchone()[0])
        jobs,cost,held=db.execute('SELECT COUNT(*),COALESCE(SUM(cost),0),COALESCE(SUM(CASE WHEN cost IS NULL THEN bound ELSE 0 END),0) FROM jobs').fetchone()
        states=dict(db.execute('SELECT state,COUNT(*) FROM jobs GROUP BY state'))
    return dict(cap_units=cap,settled_units=cost,reserved_units=held,jobs=jobs,states=states,
        cap_usd=cap/1e12,settled_usd=cost/1e12,reserved_usd=held/1e12,remaining_usd=(cap-cost-held)/1e12,scale=10**12)


def inventory():
    generated=pd.read_csv(GEN,index_col=0).astype(np.int8)
    judged=pd.read_csv(FINAL/'v4_source_v3_1_B_locked.csv',index_col=0).astype(np.int8)
    if generated.shape!=(350,15145) or not generated.index.equals(judged.index) or not generated.columns.equals(judged.columns):raise ValueError('Full original350-object inventories required')
    if not np.isin(generated.values,[0,1]).all() or not np.isin(judged.values,[0,1]).all() or np.any(judged.values>generated.values):raise ValueError('Source-only binary provenance invalid')
    descriptions=pd.read_csv(FINAL/'source_resolutions.csv',usecols=['candidate_id','feature_text'])
    if descriptions.groupby('candidate_id').feature_text.nunique().gt(1).any():raise ValueError('Feature ID has conflicting text')
    text=descriptions.drop_duplicates('candidate_id').set_index('candidate_id').feature_text.reindex(generated.columns)
    if text.isna().any() or text.nunique()!=len(text):raise ValueError('Expected complete unique exact feature descriptions; do not silently merge IDs')
    catalog=pd.DataFrame(dict(feature_id=generated.columns,description=text.values,
        v3_prevalence=generated.sum(0).to_numpy(int),v4_prevalence=judged.sum(0).to_numpy(int)))
    names=pd.read_csv(io.ASSETS/'objects_template.csv').set_index('object_id').original_name.reindex(generated.index)
    if names.isna().any():raise ValueError('Original object name missing; do not infer replacements')
    for label,matrix in [('v3',generated),('v4',judged)]:
        catalog[label+'_objects']=[' | '.join(names[matrix.iloc[:,i].gt(0)]) for i in range(len(catalog))]
    return catalog,generated,judged


def embeddings(catalog,output):
    cfg=config();os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    sys.path.append(cfg['local_dependency_directory'])
    import torch
    from sentence_transformers import SentenceTransformer
    snapshot=Path(cfg['local_snapshot']).expanduser()
    paths=sorted(p for p in snapshot.rglob('*') if p.is_file())
    if not paths:raise ValueError('Pinned model must already exist locally; no downloads')
    versions={name:importlib.metadata.version(name) for name in ['torch','numpy','sentence-transformers','transformers','tokenizers','safetensors']}
    spec=dict(model=cfg['model_id'],revision=cfg['revision'],weights={str(p.relative_to(snapshot)):io.sha(p) for p in paths},
        texts_sha256=hashlib.sha256(canonical(catalog.description.tolist()).encode()).hexdigest(),
        versions=versions,dtype='float32',normalize_embeddings=True,device='cpu',batch_size=cfg['embedding_batch_size'],torch_threads=1)
    marker=output/'embedding_manifest.json';dest=output/'sentence_embeddings.npy'
    if marker.exists():
        record=json.loads(marker.read_text())
        if record['config']!=spec or io.sha(dest)!=record['sha256']:raise ValueError('Embedding cache identity/hash mismatch')
        return np.load(dest)
    torch.set_num_threads(1);torch.manual_seed(cfg['seed'])
    model=SentenceTransformer(str(snapshot),device='cpu',local_files_only=True)
    texts=catalog.description.tolist()
    lengths=[len(ids) for ids in model.tokenizer(texts,add_special_tokens=True,truncation=False)['input_ids']]
    if max(lengths)>model.max_seq_length:raise ValueError('Would truncate meaningful feature text; stop rather than discard qualifiers')
    start=time.perf_counter();chunks=[];folder=output/'embedding_chunks';folder.mkdir(exist_ok=True)
    for start_index in range(0,len(texts),512):
        path=folder/f'{start_index:06d}.npy';chunk_text=texts[start_index:start_index+512]
        key=hashlib.sha256(canonical(dict(spec=spec,offset=start_index,text=chunk_text)).encode()).hexdigest()
        stamp=path.with_suffix('.json')
        if stamp.exists():
            old=json.loads(stamp.read_text())
            if old['key']!=key or io.sha(path)!=old['sha256']:raise ValueError('Embedding chunk changed')
            values=np.load(path)
        else:
            values=model.encode(chunk_text,batch_size=cfg['embedding_batch_size'],convert_to_numpy=True,normalize_embeddings=True,show_progress_bar=False)
            np.save(path,values);io.freeze(stamp,dict(key=key,sha256=io.sha(path)))
        chunks.append(values)
        print(json.dumps(dict(stage='embedding',completed=min(start_index+512,len(texts)),total=len(texts))),flush=True)
    values=np.concatenate(chunks).astype(np.float32)
    if values.shape!=(len(texts),384) or not np.isfinite(values).all():raise ValueError('Invalid model embeddings')
    np.save(dest,values)
    io.freeze(marker,dict(config=spec,sha256=io.sha(dest),shape=list(values.shape),max_wordpiece_tokens=max(lengths),max_model_tokens=model.max_seq_length,
        seconds=time.perf_counter()-start,no_truncation=True,no_network=True))
    return values


def retrieve(values,minimum=.6,k=20,block_size=256):
    """All upper-triangle threshold pairs + symmetric-union exact kNN pairs."""
    e=np.asarray(values,dtype=np.float64);norm=np.linalg.norm(e,axis=1)
    if np.any(norm==0) or not np.isfinite(e).all():raise ValueError('Finite nonzero embeddings required')
    e=e/norm[:,None];n=len(e);k=min(k,n-1);parts=[];nearest={}
    for start in range(0,n,block_size):
        scores=np.clip(e[start:start+block_size]@e.T,-1,1)
        for local,row in enumerate(scores):
            i=start+local;row[i]=-np.inf
            js=np.flatnonzero((row>=minimum)&(np.arange(n)>i))
            if len(js):parts.append(pd.DataFrame(dict(a=np.full(len(js),i,dtype=np.int32),b=js.astype(np.int32),cosine=row[js])))
            cutoff=np.partition(row,n-k)[n-k]
            candidates=np.flatnonzero(row>=cutoff)
            ordered=candidates[np.lexsort((candidates,-row[candidates]))][:k]
            for rank,j in enumerate(ordered,1):
                key=(min(i,int(j)),max(i,int(j)))
                old=nearest.get(key)
                if old is None or rank<old[0]:nearest[key]=(rank,float(row[j]))
    threshold=pd.concat(parts,ignore_index=True) if parts else pd.DataFrame(columns=['a','b','cosine'])
    nn=pd.DataFrame([dict(a=a,b=b,cosine=s,min_rank=r) for (a,b),(r,s) in nearest.items()])
    frame=threshold.merge(nn.drop(columns='cosine'),on=['a','b'],how='outer')
    missing=frame.cosine.isna()
    if missing.any():
        a=frame.loc[missing,'a'].to_numpy(int);b=frame.loc[missing,'b'].to_numpy(int)
        frame.loc[missing,'cosine']=np.clip(np.einsum('ij,ij->i',e[a],e[b]),-1,1)
    frame['min_rank']=frame.min_rank.fillna(k+1).astype(np.int16)
    frame['a']=frame.a.astype(np.int32);frame['b']=frame.b.astype(np.int32)
    return frame.sort_values(['a','b']).reset_index(drop=True)


def text_signature(text):
    tokens=set(re.findall(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?",text.lower().replace('\u2019',"'")))
    negative=bool(tokens&{'not','no','never','without','lack','lacks','lacking','cannot'} or any(t.endswith("n't") for t in tokens))
    return tokens,negative,tokens&QUALIFIERS


def guard_flags(a,b):
    ta,na,qa=text_signature(a);tb,nb,qb=text_signature(b)
    opposition=any((x in ta and y in tb and y not in ta and x not in tb) or (y in ta and x in tb and x not in ta and y not in tb) for x,y in OPPOSITES)
    numbers=lambda t:(t&NUMBERS)|{v for v in t if v[0].isdigit()}
    return dict(negation_mismatch=na!=nb,qualifier_mismatch=qa!=qb,potential_opposition=opposition,
        quantity_mismatch=numbers(ta)!=numbers(tb),part_scope_mismatch=(ta&PARTS)!=(tb&PARTS))


def coverage_opportunities(matrix,pairs):
    """Nontransitive conditional pair opportunities only; never modify labels."""
    x=np.asarray(matrix,dtype=bool);counts=x.sum(0);single=counts==1;n=x.shape[1]
    seen=np.zeros(n,dtype=bool);maximum=counts.copy();sole=x.argmax(0)
    a=pairs.a.to_numpy(int);b=pairs.b.to_numpy(int)
    for first,second in [(a,b),(b,a)]:
        mask=single[first];i=first[mask];j=second[mask]
        union=1+counts[j]-x[sole[i],j].astype(int)
        seen[i[union>1]]=True;np.maximum.at(maximum,i,union)
    return dict(singletons_with_cross_object_candidate=int(seen.sum()),singletons_pair_union_ge2=int((single&(maximum>=2)).sum()),
        singletons_pair_union_ge3=int((single&(maximum>=3)).sum()),singletons_pair_union_ge4=int((single&(maximum>=4)).sum()))


def payload(a,b,cfg,adjudicate=False,evidence=None):
    prompt=PROMPT.read_text()
    if adjudicate:prompt+='\n'+ADJUDICATION.read_text()
    user=dict(A=a,B=b)
    if adjudicate:user['prior_judgments']=evidence or []
    settings={**cfg,'max_output_tokens':config()['adjudication_output_cap'] if adjudicate else config()['primary_output_cap'],
        'supports_structured_outputs':True}
    body=build_payload(settings,system=prompt,user=canonical(user),schema=SCHEMA);body['service_tier']='default'
    return body


def request_accounting(a,b,cfg):
    body=payload(a,b,cfg);count=count_payload(body,cfg)
    return dict(input_bound=count['input_token_bound'],payload_bytes=count['payload_bytes'],exact_provider_count=count['exact_provider_count'])


def cost_vectors(catalog,pairs,cfg,output):
    """Exact byte bounds for every actual payload; offline BPE surrogate only."""
    sys.path.append(config()['local_dependency_directory'])
    from transformers import AutoTokenizer
    path=Path(config()['surrogate_tokenizer']).expanduser()
    tokenizer=AutoTokenizer.from_pretrained(str(path),local_files_only=True)
    texts=catalog.description.tolist();framing=cfg['token_counting']['framing_margin_tokens']
    # Text is JSON quoted twice: in user JSON and again in the Responses payload.
    fragments=[canonical(canonical(t))[1:-1] for t in texts]
    empty=canonical(canonical(''))[1:-1]
    sizes=np.array([len(v.encode())-len(empty.encode()) for v in fragments],dtype=np.int64)
    tokens=np.array([len(tokenizer.encode(v,add_special_tokens=False))-len(tokenizer.encode(empty,add_special_tokens=False)) for v in fragments],dtype=np.int64)
    base=payload('','',cfg);base_bytes=len(canonical(base).encode());base_tokens=len(tokenizer.encode(canonical(base),add_special_tokens=False))
    # Longest possible schema-compliant prior response by bytes; output cap still applies.
    evidence=dict(decision='not_equivalent',confidence='medium',differences=['specificity']*6,reason='\x00'*240)
    adj=payload('','',cfg,True,[evidence]);adj3=payload('','',cfg,True,[evidence]*3)
    a=pairs.a.to_numpy(int);b=pairs.b.to_numpy(int);extra=sizes[a]+sizes[b]
    pairs['input_bound']=base_bytes+framing+extra
    pairs['surrogate_input']=base_tokens+tokens[a]+tokens[b]+framing
    pairs['adjudication_input_bound']=len(canonical(adj).encode())+framing+extra
    pairs['panel_adjudication_input_bound']=len(canonical(adj3).encode())+framing+extra
    checks=[]
    for index in np.random.default_rng(config()['seed']).choice(len(pairs),size=min(256,len(pairs)),replace=False):
        row=pairs.iloc[index];body=payload(texts[int(row.a)],texts[int(row.b)],cfg)
        direct=count_payload(body,cfg)
        if direct['input_token_bound']!=row.input_bound:raise ValueError('Analytical payload byte count mismatch')
        actual=len(tokenizer.encode(canonical(body),add_special_tokens=False))+framing
        checks.append(dict(a=int(row.a),b=int(row.b),actual_payload_bytes=direct['payload_bytes'],byte_bound=direct['input_token_bound'],
            surrogate_serialized_payload_tokens=actual,additive_surrogate_error=int(row.surrogate_input-actual)))
    pd.DataFrame(checks).to_csv(output/'token_count_validation.csv',index=False)
    io.freeze(output/'token_counting.json',dict(primary_payload_example=payload(texts[0],texts[1],cfg),response_schema=SCHEMA,
        provider_count_available=False,exact_luna_token_counts=False,offline_surrogate='Cached GPT2 tokenizer; not Luna tokenizer; additive text estimate validated on256 full actual payloads',
        tokenizer_files={p.name:io.sha(p) for p in path.iterdir() if p.is_file() and p.name in ['tokenizer.json','tokenizer_config.json','vocab.json','merges.txt','config.json']},
        budget_bound='Existing count_payload policy: actual UTF8 serialized Responses payload bytes plus256 framing tokens; no cache discount',
        adjudication_bound='Actual adjudication prompt plus schema-bounded maximum-length prior judgments; not observed V5 responses',
        planning_output='160 primary/200 adjudication tokens are assumptions, not measured usage; upper caps512/700 include reasoning'))
    return pairs


def forecast(part,cfg,budget):
    c=config();prices=cfg['prices'];rate=prices['accounted_input_upper_rate_per_million'];out=prices['output_per_million']
    n=len(part);base=float(part.input_bound.sum())*rate/1e6
    surrogate=float(part.surrogate_input.sum())*rate/1e6
    first=base+n*c['primary_output_cap']*out/1e6
    adj=float(part.adjudication_input_bound.sum())*rate/1e6+n*c['adjudication_output_cap']*out/1e6
    panel_adj=float(part.panel_adjudication_input_bound.sum())*rate/1e6+n*c['adjudication_output_cap']*out/1e6
    expected=surrogate+n*c['scenario_primary_output_tokens']*out/1e6
    # Adjudication input is conservatively bounded even in the planning scenario.
    expected_adj=float(part.adjudication_input_bound.sum())*rate/1e6+n*c['scenario_adjudication_output_tokens']*out/1e6
    expected_panel_adj=float(part.panel_adjudication_input_bound.sum())*rate/1e6+n*c['scenario_adjudication_output_tokens']*out/1e6
    planning=(expected+c['expected_escalation_fraction']*expected_adj)*(1+c['expected_retry_fraction'])
    return dict(candidate_pairs=n,primary_input_surrogate_tokens=int(part.surrogate_input.sum()),primary_input_byte_bound_tokens=int(part.input_bound.sum()),
        one_pass_scenario_usd=expected,one_pass_reservation_bound_usd=first,
        single_plus20pct_adjudication_2pct_retry_scenario_usd=planning,
        single_all_adjudicated_all_retried_bound_usd=2*(first+adj),
        three_judge_plus20pct_adjudication_2pct_retry_scenario_usd=(3*expected+.2*expected_panel_adj)*1.02,
        three_judge_all_adjudicated_all_retried_bound_usd=2*(3*first+panel_adj),
        one_pass_bound_fits_existing_remaining=first<=budget['remaining_usd'],
        worst_case_single_fits_existing_remaining=2*(first+adj)<=budget['remaining_usd'])


def add_flags(pairs,texts):
    signatures=[text_signature(t) for t in texts];a=pairs.a.to_numpy(int);b=pairs.b.to_numpy(int)
    flags=[]
    for i,j in zip(a,b):
        ta,na,qa=signatures[i];tb,nb,qb=signatures[j]
        qa_numbers=(ta&NUMBERS)|{v for v in ta if v[0].isdigit()};qb_numbers=(tb&NUMBERS)|{v for v in tb if v[0].isdigit()}
        flags.append((na!=nb,qa!=qb,any((x in ta and y in tb and y not in ta and x not in tb) or (y in ta and x in tb and x not in ta and y not in tb) for x,y in OPPOSITES),qa_numbers!=qb_numbers,(ta&PARTS)!=(tb&PARTS)))
    pairs[FLAGS]=np.asarray(flags,dtype=bool)
    pairs['screened_proxy']=pairs.cosine.ge(config()['screen_cosine'])&~pairs[FLAGS].any(axis=1)
    return pairs


def examples(pairs,catalog,destination,scope):
    chosen=[];bins=[.6,.7,.75,.8,.85,.9,.95,1.000001]
    for lo,hi in zip(bins[:-1],bins[1:]):
        group=pairs[pairs.cosine.ge(lo)&pairs.cosine.lt(hi)]
        for tag,subset in [('random',group),('potential_negation',group[group.negation_mismatch]),
                           ('potential_opposition',group[group.potential_opposition]),('qualifier_difference',group[group.qualifier_mismatch]),
                           ('screened_proxy',group[group.screened_proxy])]:
            if len(subset):
                frame=subset.sample(min(5,len(subset)),random_state=config()['seed']).copy();frame['sample_stratum']=f'{lo:.2f}-{hi:.2f}:{tag}';chosen.append(frame)
    sample=pd.concat(chosen,ignore_index=True)
    for side in ['a','b']:
        sample[f'{side}_feature_id']=catalog.feature_id.iloc[sample[side]].to_numpy()
        sample[f'{side}_description']=catalog.description.iloc[sample[side]].to_numpy()
        sample[f'{side}_v3_objects']=catalog.v3_objects.iloc[sample[side]].to_numpy()
        sample[f'{side}_v4_objects']=catalog.v4_objects.iloc[sample[side]].to_numpy()
    sample.to_csv(destination/f'{scope}_candidate_examples.csv',index=False)
    return sample


def conditional_matching(matrix,pairs):
    """Disjoint one-edge illustration, NOT transitive semantic clustering."""
    used=set();counts=np.asarray(matrix).sum(0);rows=[]
    for a,b,cos in pairs[['a','b','cosine']].sort_values(['cosine','a','b'],ascending=[False,True,True]).itertuples(index=False,name=None):
        if a in used or b in used:continue
        used.update([a,b]);union=int(np.count_nonzero(matrix[:,a]|matrix[:,b]))
        rows.append(dict(a=a,b=b,cosine=cos,prevalence_a=int(counts[a]),prevalence_b=int(counts[b]),hypothetical_union_objects=union))
    return pd.DataFrame(rows,columns=['a','b','cosine','prevalence_a','prevalence_b','hypothetical_union_objects'])


def analyze(catalog,generated,judged,values,output,report,cfg,budget):
    scopes={'v3_1_B_full':np.ones(len(catalog),dtype=bool),
        'v4_B_full_inventory':np.ones(len(catalog),dtype=bool),'v4_B_active':catalog.v4_prevalence.gt(0).to_numpy()}
    results=[];opportunities=[];all_examples=[];c=config()
    for scope,active in scopes.items():
        indices=np.flatnonzero(active);folder=output/scope;folder.mkdir(exist_ok=True)
        pairfile=folder/'candidate_pairs.npz'
        # Full inventory shares retrieval; V4's active-only kNN is recomputed correctly.
        previous=output/'v3_1_B_full/candidate_pairs.npz'
        if pairfile.exists():pairs=pd.DataFrame(dict(np.load(pairfile,allow_pickle=False)))
        elif scope=='v4_B_full_inventory':pairs=pd.DataFrame(dict(np.load(previous,allow_pickle=False)))
        else:
            start=time.perf_counter();pairs=retrieve(values[active],minimum=min(c['thresholds']),k=max(c['nearest_neighbors']),block_size=c['block_size'])
            pairs['a']=indices[pairs.a.to_numpy(int)];pairs['b']=indices[pairs.b.to_numpy(int)]
            pairs=add_flags(pairs,catalog.description.tolist());pairs=cost_vectors(catalog,pairs,cfg,folder)
            io.freeze(folder/'retrieval_timing.json',dict(seconds=time.perf_counter()-start,features=len(indices),all_unique_pairs=len(indices)*(len(indices)-1)//2,block_size=c['block_size'],dense_similarity_matrix_retained=False))
        np.savez_compressed(pairfile,**{col:pairs[col].to_numpy() for col in pairs})
        matrix=generated.to_numpy(dtype=np.int8) if scope.startswith('v3') else judged.to_numpy(dtype=np.int8)
        samples=examples(pairs,catalog,report,scope);samples['scope']=scope;all_examples.append(samples)
        configs=[('threshold',0,t) for t in c['thresholds']]
        configs += [('knn',k,None) for k in c['nearest_neighbors']]
        configs += [('knn_threshold',k,t) for k in c['nearest_neighbors'] for t in c['thresholds']]
        for method,k,threshold in configs:
            mask=np.ones(len(pairs),dtype=bool)
            if k:mask &= pairs.min_rank.le(k).to_numpy()
            if threshold is not None:mask &= pairs.cosine.ge(threshold).to_numpy()
            part=pairs.loc[mask]
            row=dict(scope=scope,method=method,k=k,threshold=threshold,features=len(indices),**forecast(part,cfg,budget))
            row['screened_pairs']=int(part.screened_proxy.sum());results.append(row)
            screened=part[part.screened_proxy]
            # Coverage opportunities are one-hop envelopes, not predicted merge counts.
            raw=coverage_opportunities(matrix,part);screen=coverage_opportunities(matrix,screened)
            opportunities.append(dict(scope=scope,method=method,k=k,threshold=threshold,singleton_features=int((matrix.sum(0)==1).sum()),
                **{'retrieval_'+key:value for key,value in raw.items()},**{'screened_'+key:value for key,value in screen.items()}))
        screened=pairs[pairs.screened_proxy]
        match=conditional_matching(matrix,screened)
        match.to_csv(report/f'{scope}_conditional_disjoint_pairs.csv.gz',index=False)
        io.freeze(report/f'{scope}_conditional_scenario.json',dict(unverified=True,no_actual_merges=True,
            scenario='IF every selected screened edge were adjudicated equivalent; disjoint greedy pairs, no transitive closure',
            disjoint_pairs=len(match),hypothetical_feature_count_reduction=len(match),
            pairs_touching_singleton=int((match.prevalence_a.eq(1)|match.prevalence_b.eq(1)).sum()),
            pairs_union_ge4=int(match.hypothetical_union_objects.ge(4).sum())))
        print(json.dumps(dict(stage='retrieval_complete',scope=scope,cached_pairs=len(pairs))),flush=True)
    pd.DataFrame(results).to_csv(report/'retrieval_costs.csv',index=False)
    pd.DataFrame(opportunities).to_csv(report/'singleton_coverage_opportunities.csv',index=False)
    pd.concat(all_examples,ignore_index=True).to_csv(report/'candidate_examples_all.csv',index=False)


def report_results(report,output,budget,cfg):
    sys.path.append(str(ROOT/'artifacts/isc_cleanroom_20261122_v1/venv/lib/python3.11/site-packages'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=pd.read_csv(report/'retrieval_costs.csv');op=pd.read_csv(report/'singleton_coverage_opportunities.csv')
    full=rows[(rows.scope=='v3_1_B_full')&(rows.method=='threshold')]
    fig,axes=plt.subplots(1,3,figsize=(17,5),layout='constrained')
    for scope,color in [('v3_1_B_full','#367cad'),('v4_B_active','#2c876a')]:
        f=rows[(rows.scope==scope)&(rows.method=='threshold')]
        axes[0].plot(f.threshold,f.candidate_pairs,'o-',label=scope,color=color)
        axes[1].plot(f.threshold,f.one_pass_reservation_bound_usd,'o-',label=scope,color=color)
        p=op[(op.scope==scope)&(op.method=='threshold')]
        axes[2].plot(p.threshold,p.screened_singletons_with_cross_object_candidate,'o-',label=scope,color=color)
    axes[0].set(yscale='log',title='Exhaustive retrieval candidates',xlabel='Cosine threshold',ylabel='Unique unordered pairs')
    axes[1].set(yscale='log',title='One-pass conservative cost bound',xlabel='Cosine threshold',ylabel='USD (recorded rates)')
    axes[1].axhline(budget['remaining_usd'],color='#b85b3e',linestyle='--',label='Existing uncommitted ledger balance')
    axes[2].set(title='Conditional cross-object opportunities',xlabel='Retrieval threshold',ylabel='Screened singleton features (NOT verified matches)')
    for ax in axes:ax.legend(fontsize=8)
    for ext in ['png','pdf']:fig.savefig(report/f'feasibility.{ext}',dpi=180)
    plt.close(fig)
    lines=['# Provisional V5: Offline Semantic Consolidation Feasibility','',
        'Full350-object Luna V3.1-B and V4-B inventories. No paid calls, merges, matrix edits or ISC retraining. Candidate retrieval is NOT semantic-equivalence adjudication.',
        '## Scope and Model','',
        '15,145 exact unique descriptions are shared by the full inventories; V4 has14,737 active columns and408 zero-positive columns after source-only judging. All columns are included in full-inventory counts; active-only V4 is separately recomputed, including its own nearest neighbors.',
        'Cached local all-MiniLM-L6-v2 revision c9745ed1d9f207416be6d2e6f8de32d1f16199bf,384D,float32,L2 normalized,CPU. Exact model/tokenizer hashes and library versions are in embedding_manifest.json. No text truncated; raw descriptions/negation/qualifiers preserved. Dependencies recovered from existing cached wheels with no downloads.',
        'All upper-triangle cosine comparisons computed in bounded blocks; no self or reciprocal duplicates. kNN uses symmetric union, NOT mutual-only retrieval. Threshold comparisons are>=; ties in nearest rank break by feature index. Full below-.60 non-neighbor pairs need not be stored to recover any requested count.',
        '', '## Exhaustive Candidate Counts','', '| Cosine >= | Unique pairs | One-pass scenario USD | One-pass byte-bound USD |','|---:|---:|---:|---:|']
    for r in full.itertuples():lines.append(f'| {r.threshold:.2f} | {r.candidate_pairs:,} | {r.one_pass_scenario_usd:.2f} | {r.one_pass_reservation_bound_usd:.2f} |')
    lines += ['', 'All k3/5/10/20 counts, threshold intersections, selective adjudication/retry scenarios, optional three-judge scenarios and worst-case bounds are in retrieval_costs.csv. Each config has its own pair membership recoverable from cached pair tables (a,b,cosine,min_rank).',
        '', '## Budget and Token Qualifications','',
        f'Existing ledger: cap${budget["cap_usd"]:.8f}, settled${budget["settled_usd"]:.8f}, uncertain reservations${budget["reserved_usd"]:.8f}, uncommitted${budget["remaining_usd"]:.8f}. Ledger read-only before/after; no releases, new authorization or spending. Feasibility is not permission to spend even when a scenario fits.',
        'Actual proposed prompts/schema and example Responses payload are saved. Budget bounds use the existing conservative UTF8-payload-bytes+256 framing policy for every actual candidate. Cached GPT2 BPE supplies ONLY an offline surrogate token estimate; it is NOT Luna tokenization. Exact provider input counts cannot be obtained offline.256 actual full-payload tokenization checks validate the additive estimate; errors are exported. Paid execution would still require the original provider-count reservation controls.',
        f'Recorded rates (not live-verified): input upper${cfg["prices"]["accounted_input_upper_rate_per_million"]}/million, output${cfg["prices"]["output_per_million"]}/million. No cache discounts. Planning assumptions:160/200 output tokens,20% escalation,2% retries; these are NOT measured V5 usage. Strict bounds use512/700 output caps, schema-bounded prior responses, all pairs escalated and both stages retried once. Output caps include reasoning; no double counting.',
        '', '## Singletons and Hypothetical Gains','',
        'Raw retrieval counts report singleton features with partners covering another original object. The conservative proxy requires cosine>=.90 and no detected polarity, qualifier, opposition, number or part-term mismatch. It STILL cannot verify equivalent scope/specificity. Rule flags are lexical screening signals, not complete contradiction detection or final decisions.',
        'singleton_coverage_opportunities.csv gives one-edge union opportunities (>=2,>=3,>=4 objects). They are conditional upper opportunities, NOT predicted true equivalence counts. True gains may be zero. No automatic transitive closure is used. Conditional disjoint-pair scenarios illustrate inventory reduction IF every selected edge were confirmed; no matrix is created and no feature is merged.',
        'Remaining ambiguities require an independently evaluated semantic-equivalence judge. Preserve negation, qualifiers, part/whole scope, quantity and specificity; do not merge merely because descriptions are topically close or apply to the same object. Human behavioral outcomes never choose retrieval thresholds.',
        '', '## Reproduction','', '`.venv/bin/python ISC-CI_LLM_validation/v5_semantic_feasibility.py`',
        'Requires the locally cached model snapshot and offline dependencies listed in dependency_versions.json. The program exposes no paid execution stage. Embeddings and pairs are cached and hash recorded; all original input hashes checked after analysis.']
    (report/'RESULTS.md').write_text('\n'.join(lines)+'\n')


def main():
    cfg=config();output,report=locations();output.mkdir(parents=True,exist_ok=True);report.mkdir(parents=True,exist_ok=True)
    marker=report/'manifest.json'
    if marker.exists():
        old=json.loads(marker.read_text())
        for p,h in old['sources'].items():
            if io.sha(Path(p))!=h:raise ValueError('Protected source changed')
        for p,h in old['files'].items():
            if io.sha(Path(p))!=h:raise ValueError('Completed feasibility output changed')
        print('Verified completed offline analysis:',report);return
    price_path=PROJECT/cfg['cost_source'];price_cfg=json.loads(price_path.read_text())
    sources={str(p):io.sha(p) for p in [CONFIG,PROMPT,ADJUDICATION,Path(__file__),GEN,FINAL/'v4_source_v3_1_B_locked.csv',FINAL/'source_resolutions.csv',price_path,
        io.ASSETS/'objects_template.csv',PROJECT/'leuven_expansion/hosted_support/clients.py',PROJECT/'leuven_expansion/hosted_support/token_accounting.py']}
    before_path=output/'ledger_before.json'
    budget=ledger_snapshot(PROJECT/price_cfg['budget_ledger'])
    if before_path.exists():
        if json.loads(before_path.read_text())!=budget:raise ValueError('Ledger changed since partial analysis; investigate rather than overwrite')
    else:io.freeze(before_path,budget)
    io.freeze(output/'protocol.json',dict(config=cfg,no_paid_stage=True,price_config=price_cfg['prices'],paid_calls=0))
    catalog,g,j=inventory();catalog.to_csv(output/'feature_inventory.csv',index=False)
    cache=ROOT/cfg.get('embedding_cache_directory',cfg['output_directory']);cache.mkdir(parents=True,exist_ok=True)
    values=embeddings(catalog,cache)
    io.freeze(output/'embedding_manifest.json',json.loads((cache/'embedding_manifest.json').read_text()))
    sources.update({str(p):io.sha(p) for p in [cache/'sentence_embeddings.npy',cache/'embedding_manifest.json']})
    io.freeze(output/'analysis_signature.json',dict(code_sha256=io.sha(Path(__file__)),
        prompt_sha256=io.sha(PROMPT),adjudication_sha256=io.sha(ADJUDICATION),
        embedding_manifest_sha256=io.sha(output/'embedding_manifest.json'),configuration=cfg))
    # The persistent plotting environment is reused; numeric pair caches use NPZ.
    sys.path.append(str(ROOT/'artifacts/isc_cleanroom_20261122_v1/venv/lib/python3.11/site-packages'))
    analyze(catalog,g,j,values,output,report,price_cfg,budget)
    report_results(report,output,budget,price_cfg)
    after=ledger_snapshot(PROJECT/price_cfg['budget_ledger']);io.freeze(output/'ledger_after.json',after)
    if after!=budget:raise ValueError('Ledger changed during offline analysis; no unchanged-ledger claim permitted')
    for p,h in sources.items():
        if io.sha(Path(p))!=h:raise ValueError('Original input/source changed')
    versions={d.metadata['Name']:d.version for d in importlib.metadata.distributions(path=[cfg['local_dependency_directory']])}
    io.freeze(output/'dependency_versions.json',versions)
    io.freeze(marker,dict(complete=True,no_paid_calls=True,no_merges=True,ledger_logically_unchanged=True,sources=sources,
        files={str(p):io.sha(p) for base in [output,report] for p in base.rglob('*') if p.is_file()}))
    print('Completed:',report,flush=True)


if __name__=='__main__':main()
