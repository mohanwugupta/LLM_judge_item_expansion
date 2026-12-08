#!/usr/bin/env python3
"""Read-only prevalence, applicability PCA and lexical exploration of Luna V4-B."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA,TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from leuven_expansion import stage1_collection as io
from leuven_expansion import luna_automated as auto

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
PARENT=ROOT/'artifacts/semantic_retraining_no_prevalence_20261207_v1'
FINAL=PROJECT/'artifacts/luna_v4_source_only_v3_1_ABC_20261202_v2/finalized'
GENERATED=PROJECT/'artifacts/isc_stage1_luna_automated_20261123_v2/finalized/generate/v3_1_B_source_only.csv'
HUMAN=ROOT/'upstream/IntegratedSemanticsControlContextInference/data/leuven_dataset/leuven_combined_features_consolidated.csv'
SEED=20261207
COLORS=['#b85b3e','#367cad','#2c876a']


def _binary(matrix):
    if not matrix.columns.is_unique or not matrix.index.is_unique or not np.isin(matrix.values,[0,1]).all():
        raise ValueError('Unique binary object-feature matrix required')


def prevalence_table(matrix,condition):
    _binary(matrix);counts=matrix.sum(0).astype(int)
    rows=[]
    for n in range(1,len(matrix)+1):
        number=int(counts.eq(n).sum())
        rows.append(dict(condition=condition,prevalence=n,features=number,positive_cells=n*number,
            retained_at_least=int(counts.ge(n).sum()),fraction=number/max(1,int(counts.gt(0).sum())),
            objects=len(matrix),zero_columns=int(counts.eq(0).sum())))
    return pd.DataFrame(rows)


def pattern_groups(matrix):
    _binary(matrix)
    packed=np.packbits(matrix.T.to_numpy(dtype=np.uint8),axis=1)
    _,ids,counts=np.unique(packed,axis=0,return_inverse=True,return_counts=True)
    return ids,counts


def feature_pca(matrix,components=10):
    _binary(matrix)
    x=matrix.T.to_numpy(dtype=np.float64)
    if not np.var(x,axis=0).sum():raise ValueError('No between-feature variation for PCA')
    # Features are observations; object columns are centered, never z-scored.
    model=PCA(n_components=min(components,len(x)-1,x.shape[1]),svd_solver='full')
    return model.fit_transform(x),model


def feature_catalog(matrix,descriptions):
    _binary(matrix)
    if descriptions.feature_text.isna().any():raise ValueError('Missing feature description')
    if descriptions.groupby('candidate_id').feature_text.nunique().gt(1).any():raise ValueError('Conflicting description for same ID')
    mapping=descriptions.drop_duplicates('candidate_id').set_index('candidate_id').feature_text
    texts=mapping.reindex(matrix.columns)
    if texts.isna().any():raise ValueError('Unmapped feature IDs')
    ids,counts=pattern_groups(matrix)
    return pd.DataFrame(dict(feature_id=matrix.columns,feature_text=texts.values,
        prevalence=matrix.sum(0).to_numpy(int),pattern_id=ids,pattern_multiplicity=counts[ids],
        positive_objects=[' | '.join(matrix.index[matrix.iloc[:,j].gt(0)].astype(str)) for j in range(matrix.shape[1])]))


def lexical_projection(texts,clusters=12,min_df=2):
    # Remove grammatical boilerplate, but preserve negation such as 'not'/'no'.
    stops=['a','an','and','are','be','can','has','have','is','it','its','of','the','to']
    vectorizer=TfidfVectorizer(lowercase=True,ngram_range=(1,2),min_df=min_df,max_df=.98,
        sublinear_tf=True,stop_words=stops)
    x=vectorizer.fit_transform(texts)
    valid=np.asarray(x.getnnz(axis=1)).ravel()>0
    svd=TruncatedSVD(n_components=min(50,x.shape[1]-1,int(valid.sum())-1),random_state=SEED)
    values=svd.fit_transform(x[valid]);vectors=normalize(values)
    km=KMeans(n_clusters=min(clusters,len(values)),random_state=SEED,n_init=10)
    local=km.fit_predict(vectors);labels=np.full(len(texts),-1,dtype=int);labels[valid]=local
    coordinates=np.full((len(texts),2),np.nan);coordinates[valid]=values[:,:2]
    rows=[];terms=vectorizer.get_feature_names_out()
    for label in range(km.n_clusters):
        indices=np.flatnonzero(labels==label)
        scores=np.asarray(x[indices].mean(axis=0)).ravel()
        local_indices=np.flatnonzero(local==label)
        distances=np.linalg.norm(vectors[local_indices]-km.cluster_centers_[label],axis=1)
        representative_indices=indices[np.argsort(distances,kind='stable')[:5]].tolist()
        rows.append(dict(cluster=label,features=len(indices),top_terms=terms[np.argsort(-scores,kind='stable')[:8]].tolist(),representative_indices=representative_indices))
    return dict(coordinates=coordinates,labels=labels,clusters=rows,terms=terms,
        explained_variance=svd.explained_variance_ratio_,svd_components=svd.components_,centers=km.cluster_centers_,
        parameters=vectorizer.get_params(),valid=valid)


def _save(fig,destination,name):
    for extension in ['png','pdf']:fig.savefig(destination/f'{name}.{extension}',dpi=180)


def render(destination,matrix,catalog,tables,pca_all,pca_shared,lexical):
    sys.path.append(str(ROOT/'artifacts/isc_cleanroom_20261122_v1/venv/lib/python3.11/site-packages'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    primary=tables[tables.condition=='V4-B / 293 rows'];positive=primary[primary.features.gt(0)]
    fig,axes=plt.subplots(2,2,figsize=(15,11),layout='constrained')
    ax=axes[0,0];ax.bar(positive.prevalence,positive.features,color='#367cad')
    ax.set(yscale='log',xlabel='Positive object rows per feature',ylabel='Number of features (log scale)',title='V4-B: the complete nonempty inventory')
    ax.axvline(3.5,color='#b85b3e',linestyle='--',label='Original cutoff: at least 4');ax.legend()
    ax.annotate(f"{int(primary.iloc[0].features):,} singleton features",xy=(1,primary.iloc[0].features),xytext=(9,primary.iloc[0].features),arrowprops=dict(arrowstyle='->'),fontsize=10)
    ax=axes[0,1];groups=[('1',1,1),('2-3',2,3),('4-7',4,7),('8+',8,350)]
    conditions=tables.condition.unique();palette=['#8671a2','#427da5','#b85b3e','#2c876a','#777777']
    for j,condition in enumerate(conditions):
        part=tables[tables.condition==condition]
        y=[part.loc[part.prevalence.between(lo,hi),'fraction'].sum()*100 for _,lo,hi in groups]
        ax.bar(np.arange(4)+(j-(len(conditions)-1)/2)*.15,y,width=.14,label=condition,color=palette[j])
    ax.set(xticks=range(4),xticklabels=[v[0] for v in groups],ylabel='Percent of nonempty features',xlabel='Positive object rows per feature',title='Is the skew already present before ISC-CI?')
    ax.legend(fontsize=8,loc='upper right')
    ax=axes[1,0];part=primary[primary.prevalence.le(30)&primary.retained_at_least.gt(0)]
    ax.plot(part.prevalence,part.retained_at_least,color='#2c876a')
    for threshold in [1,2,3,4]:
        value=int(primary.loc[primary.prevalence.eq(threshold),'retained_at_least'].iloc[0])
        ax.scatter(threshold,value,color='#b85b3e');ax.annotate(f'{threshold}: {value:,}',(threshold,value),xytext=(8,7),textcoords='offset points',fontsize=9)
    ax.set(yscale='log',xlabel='Minimum positive object rows required',ylabel='Retained features (log scale)',title='Feature inventory retained by each possible cutoff')
    ax=axes[1,1];single=matrix.loc[:,catalog.prevalence.eq(1).values].sum(1).sort_values(ascending=False).head(12).sort_values()
    ax.barh(single.index,single.values,color='#b85b3e');ax.set(xlabel='Singleton feature descriptions',title='Objects with the most singleton features')
    fig.suptitle('Luna V4-B (>0): recorded feature coverage, not verified absence elsewhere')
    _save(fig,destination,'01_feature_prevalence');plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(19,6),layout='constrained')
    for ax,(frame,(scores,model)),title in zip(axes[:2],[(catalog,pca_all),(catalog[catalog.prevalence.ge(4)].copy(),pca_shared)],['All 12,434 features','Original-cutoff features only; PCA refitted']):
        first=~frame.pattern_id.duplicated();frame=frame.loc[first];scores=scores[first.to_numpy()]
        for lo,hi,color,label in [(4,293,COLORS[2],'4+ objects'),(2,3,COLORS[1],'2-3 objects'),(1,1,COLORS[0],'1 object')]:
            mask=frame.prevalence.between(lo,hi)
            if not mask.any():continue
            ax.scatter(scores[mask,0],scores[mask,1],s=7+7*np.sqrt(frame.loc[mask,'pattern_multiplicity']),c=color,alpha=.65,label=label,linewidths=0)
        ax.set(title=title,xlabel=f'PC1 ({model.explained_variance_ratio_[0]:.2%} variance)',ylabel=f'PC2 ({model.explained_variance_ratio_[1]:.2%} variance)')
        ax.legend(fontsize=8,loc='lower left' if frame.prevalence.eq(1).any() else 'upper right');ax.axhline(0,color='.85',linewidth=.6);ax.axvline(0,color='.85',linewidth=.6)
        mask=frame.prevalence.eq(1)
        if mask.any():
            inset=ax.inset_axes([.53,.53,.43,.35])
            inset.scatter(scores[mask,0],scores[mask,1],s=8+3*np.sqrt(frame.loc[mask,'pattern_multiplicity']),color=COLORS[0],alpha=.6,linewidths=0)
            inset.set_title('Singleton patterns (zoom)',fontsize=8);inset.tick_params(labelsize=7)
    ax=axes[2]
    for (_,model),label,color in [(pca_all,'All features',COLORS[1]),(pca_shared,'At least 4 objects',COLORS[2])]:
        ax.plot(np.arange(len(model.explained_variance_ratio_))+1,model.explained_variance_ratio_*100,'o-',label=label,color=color)
    ax.set(xlabel='Principal component',ylabel='Explained variance (%)',title='How much does a two-dimensional map retain?');ax.legend()
    fig.suptitle('Applicability PCA: each point is a distinct object-membership pattern; size reflects feature count')
    _save(fig,destination,'02_applicability_pca');plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(17,8),layout='constrained');palette=plt.get_cmap('tab20')
    cluster_colors=[palette(i) for i in [0,2,4,6,8,10,12,14,16,18,1,3]]
    for group in lexical['clusters']:
        k=group['cluster'];mask=catalog.lexical_cluster.eq(k);coords=lexical['coordinates'][mask]
        axes[0].scatter(coords[:,0],coords[:,1],s=8,alpha=.3,color=cluster_colors[k],linewidths=0)
    axes[0].set(title='Description wording map (TF-IDF + LSA, not neural embeddings)',xlabel=f'LSA1 ({lexical["explained_variance"][0]:.2%} variance)',ylabel=f'LSA2 ({lexical["explained_variance"][1]:.2%} variance)')
    axes[0].legend(handles=[Line2D([0],[0],marker='o',linestyle='none',color=cluster_colors[g['cluster']],label=f'C{g["cluster"]+1}') for g in lexical['clusters']],
        loc='upper center',bbox_to_anchor=(.5,-.07),ncol=6,fontsize=8,title='Lexical group',title_fontsize=9)
    names=[]
    for i,group in enumerate(lexical['clusters']):
        part=catalog[catalog.lexical_cluster.eq(group['cluster'])];left=0
        for lo,hi,color in [(1,1,COLORS[0]),(2,3,COLORS[1]),(4,293,COLORS[2])]:
            value=part.prevalence.between(lo,hi).mean()*100;axes[1].barh(i,value,left=left,color=color);left+=value
        names.append(f'C{i+1}: '+', '.join(group['top_terms'][:3]))
    axes[1].set(yticks=range(len(names)),yticklabels=names,xlim=(0,100),xlabel='Percent of features in lexical cluster',title='Do wording groups contain shared features?');axes[1].invert_yaxis()
    axes[1].legend(handles=[Line2D([0],[0],color=c,lw=7,label=l) for c,l in zip(COLORS,['1 object','2-3 objects','4+ objects'])],loc='upper center',bbox_to_anchor=(.5,-.07),ncol=3,fontsize=9)
    fig.suptitle('Twelve descriptive clusters fitted in 50-D lexical space; 2-D layout is only a projection')
    _save(fig,destination,'03_description_lexical_map');plt.close(fig)


def run(version='v3'):
    destination=ROOT/f'reports/semantic_retraining_feature_inventory_20261207_{version}'
    marker=destination/'manifest.json'
    if destination.exists():
        if not marker.exists():raise ValueError('Partial report exists; preserve it and choose a new version')
        old=json.loads(marker.read_text())
        if any(io.sha(Path(p))!=h for p,h in old['sources'].items()):raise ValueError('Report source changed')
        if any(io.sha(destination/p)!=h for p,h in old['files'].items()):raise ValueError('Report output changed')
        return destination
    matrix_path=PARENT/'data_matrices/v4_source_v3_1_B_locked.csv'
    source_path=FINAL/'v4_source_v3_1_B_locked.csv';text_path=FINAL/'source_resolutions.csv'
    projection_path=PARENT/'release_projection.csv'
    sources={str(p):io.sha(p) for p in [Path(__file__),matrix_path,source_path,text_path,GENERATED,HUMAN,projection_path,auto.task.ASSETS/'objects_template.csv']}
    matrix=pd.read_csv(matrix_path,index_col=0).astype(np.int8)
    if matrix.shape!=(293,12434):raise ValueError('Wrong current V4-B inventory')
    descriptions=pd.read_csv(text_path,usecols=['candidate_id','feature_text'])
    catalog=feature_catalog(matrix,descriptions)
    source=pd.read_csv(source_path,index_col=0).astype(np.int8);generated=pd.read_csv(GENERATED,index_col=0).astype(np.int8)
    projection=pd.read_csv(projection_path);indices=projection.original_index.to_numpy(int)
    projected=source.iloc[indices].copy();projected.index=matrix.index
    if not projected.loc[:,matrix.columns].equals(matrix):raise ValueError('Projected membership differs from trained matrix')
    catalog['prevalence_original_350']=source.sum(0).reindex(matrix.columns).to_numpy(int)
    unique=projected.iloc[np.flatnonzero(~projection.original_index.duplicated())]
    human=pd.read_csv(HUMAN,index_col=0,encoding='ISO-8859-1').gt(3).astype(np.int8)
    matrices={'V3.1-B / 350 objects':generated,'V4-B / 350 objects':source,
        'V4-B / 293 rows':matrix,'V4-B / 280 unique sources':unique,'Human / 293 rows':human}
    tables=pd.concat([prevalence_table(x,c) for c,x in matrices.items()],ignore_index=True)
    objects=auto.canonical_objects();categories=[objects[i]['category'] for i in indices]
    catalog['positive_source_categories']=[' | '.join(sorted(set(np.asarray(categories)[matrix.iloc[:,j].gt(0).to_numpy()]))) for j in range(matrix.shape[1])]
    all_pca=feature_pca(matrix);shared_matrix=matrix.loc[:,catalog.prevalence.ge(4).values];shared_pca=feature_pca(shared_matrix)
    for i in range(all_pca[0].shape[1]):catalog[f'PC{i+1}']=all_pca[0][:,i]
    lexical=lexical_projection(catalog.feature_text.tolist());catalog['lexical_cluster']=lexical['labels']
    catalog['LSA1']=lexical['coordinates'][:,0];catalog['LSA2']=lexical['coordinates'][:,1]
    destination.mkdir(parents=True)
    catalog.to_csv(destination/'feature_catalog.csv.gz',index=False);tables.to_csv(destination/'prevalence_histograms.csv',index=False)
    pd.DataFrame(shared_pca[0],index=shared_matrix.columns,columns=[f'PC{i+1}' for i in range(shared_pca[0].shape[1])]).to_csv(destination/'shared_feature_pca.csv')
    for name,(scores,model) in [('all',all_pca),('shared',shared_pca)]:
        pd.DataFrame(model.components_.T,index=matrix.index,columns=[f'PC{i+1}' for i in range(len(model.components_))]).to_csv(destination/f'pca_{name}_object_loadings.csv')
    np.savez_compressed(destination/'projection_parameters.npz',pca_all_components=all_pca[1].components_,pca_all_mean=all_pca[1].mean_,
        pca_shared_components=shared_pca[1].components_,pca_shared_mean=shared_pca[1].mean_,
        svd_components=lexical['svd_components'],lexical_centers=lexical['centers'],vocabulary=lexical['terms'])
    io.freeze(destination/'lexical_parameters.json',dict(method='TF-IDF words+bigrams,min_df2,sublinear TF,L2;50D truncated SVD;L2 renormalization;KMeans12,n_init10',
        stop_words=lexical['parameters']['stop_words'],random_seed=SEED,valid_texts=int(lexical['valid'].sum()),
        empty_tfidf_texts=int((~lexical['valid']).sum()),display_variance=lexical['explained_variance'][:2].tolist()))
    object_rows=[]
    for i,name in enumerate(matrix.index):
        object_rows.append(dict(object=name,source_index=int(indices[i]),source_name=objects[indices[i]]['original_name'],source_category=categories[i],
            singleton_features=int(matrix.iloc[i,catalog.prevalence.eq(1).values].sum()),all_features=int(matrix.iloc[i].sum())))
    pd.DataFrame(object_rows).sort_values('singleton_features',ascending=False).to_csv(destination/'singleton_features_by_object.csv',index=False)
    clusters=[];examples=[];lines=['# Lexical Cluster Examples','', 'Representative descriptions are closest to each fitted50D centroid; these are NOT human-validated semantic classes.','']
    for group in lexical['clusters']:
        k=group['cluster'];part=catalog[catalog.lexical_cluster.eq(k)]
        clusters.append(dict(cluster=k,features=len(part),singleton_features=int(part.prevalence.eq(1).sum()),singleton_fraction=float(part.prevalence.eq(1).mean()),terms=' | '.join(group['top_terms'])))
        lines += [f'## C{k+1}: '+', '.join(group['top_terms'][:4]),'',f'{len(part)} features; {part.prevalence.eq(1).mean():.1%} singletons.','']
        for index in group['representative_indices']:
            row=catalog.iloc[index];lines.append(f'- {row.feature_text} ({row.prevalence} positive rows: {row.positive_objects})')
        singleton=part[part.prevalence.eq(1)]
        if len(singleton):examples.append(singleton.sample(n=min(5,len(singleton)),random_state=SEED))
        lines.append('')
    pd.DataFrame(clusters).to_csv(destination/'lexical_clusters.csv',index=False)
    pd.concat(examples).to_csv(destination/'singleton_examples_stratified.csv',index=False)
    (destination/'CLUSTER_EXAMPLES.md').write_text('\n'.join(lines)+'\n')
    render(destination,matrix,catalog,tables,all_pca,shared_pca,lexical)
    groups=pattern_groups(matrix)[1];single=catalog[catalog.prevalence.eq(1)]
    stats=dict(features=len(catalog),positive_cells=int(catalog.prevalence.sum()),singletons=len(single),
        singleton_patterns=int(single.pattern_id.nunique()),all_patterns=len(groups),
        singletons_also_singleton_at350=int(single.prevalence_original_350.eq(1).sum()),
        singletons_with_more_positives_at350=int(single.prevalence_original_350.gt(1).sum()),
        all_pca_2d_variance=float(all_pca[1].explained_variance_ratio_[:2].sum()),shared_pca_2d_variance=float(shared_pca[1].explained_variance_ratio_[:2].sum()))
    io.freeze(destination/'summary.json',stats)
    singleton350=int(source.sum(0).eq(1).sum());active350=int(source.sum(0).gt(0).sum())
    report=['# V4-B Feature Inventory: Prevalence and Structure','',
        f'Current ISC-CI matrix:293 rows,{len(catalog):,} features,{stats["positive_cells"]:,} positive cells. {len(single):,} features ({len(single)/len(catalog):.1%}) have exactly one positive row.',
        f'The original350-object judged source already contains{singleton350:,}/{active350:,} nonempty singleton columns ({singleton350/active350:.1%}). Stage2 projection is not the sole source of the skew.',
        f'{stats["singletons_with_more_positives_at350"]:,} current singletons had more than one positive at350 objects; the remaining{stats["singletons_also_singleton_at350"]:,} were already singletons. Raw-generation, judged, projected, unique-source and human distributions are exported separately.',
        '', '## What the Maps Mean','',
        f'Applicability PCA treats features as observations and object membership as the293 variables. Columns are centered but not standardized. All{len(single):,} singleton feature descriptions occupy just{stats["singleton_patterns"]} distinct applicability patterns. That collapse is algebraic, NOT proof that their meanings are synonymous.',
        f'Across the full inventory there are{stats["all_patterns"]:,} distinct applicability patterns. The first two PCs retain{stats["all_pca_2d_variance"]:.1%} of full-inventory variance; the shared-only refit retains{stats["shared_pca_2d_variance"]:.1%}. Two-dimensional proximity is an incomplete summary, not a cluster-validity test. The two PCA panels are separate fits and have noncomparable axes.',
        'Point sizes reflect how many descriptions have exactly the same recorded membership. Lexical clusters instead use description wording (TF-IDF/50D LSA/KMeans12). The12 groups are a descriptive choice, not discovered ground-truth categories; the2D lexical display is not the full clustering space. This is not a neural semantic embedding. No concept merges or feature labels are inferred or changed.',
        '', '## Limitations','',
        'Source-only operational zeros include unjudged cells; singleton coverage is not verified biological/physical uniqueness. The inherited293-row projection reuses13 of280 source rows and has previously documented unverified aliases. A280-unique-source distribution is included, but displayed object names and categories do not repair those mappings.',
        'Human comparison: original293-object counts thresholded at>3 human raters, BEFORE its feature-prevalence cutoff; nonempty features only. This differs from LLM free generation/judging and is a descriptive comparison, not a matched sampling experiment.',
        'No paid calls, feature collection, training, behavioral evaluation, threshold optimization or changes to previous results were performed.',
        '', '## Outputs','',
        '- 01_feature_prevalence.png/pdf: exact prevalence, source/projection comparison, cutoff survival and per-object singleton counts.',
        '- 02_applicability_pca.png/pdf: all-feature and original-cutoff PCA plus variance spectra.',
        '- 03_description_lexical_map.png/pdf: text-based descriptive clusters and singleton proportions.',
        '- feature_catalog.csv.gz: ALL feature descriptions, positive rows, categories, memberships, pattern counts and projections.',
        '- CLUSTER_EXAMPLES.md and singleton_examples_stratified.csv: centroid examples and seeded within-cluster singleton samples.',
        '', 'Reproduce from repository root:',f'`.venv/bin/python ISC-CI_LLM_validation/plot_feature_inventory.py --version {version}`']
    (destination/'RESULTS.md').write_text('\n\n'.join(report)+'\n')
    for p,h in sources.items():
        if io.sha(Path(p))!=h:raise ValueError('Protected input changed during analysis')
    io.freeze(marker,dict(complete=True,read_only_analysis=True,sources=sources,
        files={str(p.relative_to(destination)):io.sha(p) for p in destination.rglob('*') if p.is_file()}))
    print(json.dumps(dict(report=str(destination),**stats)),flush=True)
    return destination


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--version',default='v3')
    args=parser.parse_args();run(args.version)
