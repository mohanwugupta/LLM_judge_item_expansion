import numpy as np
import pandas as pd
import pytest

from plot_feature_inventory import prevalence_table,pattern_groups,feature_pca,feature_catalog,lexical_projection


def test_prevalence_counts_exclude_empty_columns_and_preserve_cells():
    x=pd.DataFrame({'empty':[0,0,0,0],'one':[1,0,0,0],'two':[1,1,0,0],'four':[1,1,1,1]},dtype=np.int8)
    table=prevalence_table(x,'test')
    assert table.features.sum()==3 and table.positive_cells.sum()==7
    assert table.loc[table.prevalence==1,'retained_at_least'].iloc[0]==3
    assert table.loc[table.prevalence==3,'retained_at_least'].iloc[0]==1
    with pytest.raises(ValueError):prevalence_table(x.astype(float).replace(1,.5),'bad')


def test_same_applicability_pattern_is_not_mistaken_for_distinct_geometry():
    x=pd.DataFrame({'a':[1,0,0,0],'b':[1,0,0,0],'c':[0,1,0,0],'d':[1,1,1,1]},dtype=np.int8)
    ids,counts=pattern_groups(x)
    assert ids[0]==ids[1] and counts[ids[0]]==2 and len(counts)==3
    scores,model=feature_pca(x,3)
    np.testing.assert_allclose(scores[0],scores[1],atol=1e-12)
    assert scores.shape==(4,3) and model.components_.shape==(3,4)
    centered=x.T.values-x.T.values.mean(0)
    np.testing.assert_allclose(scores@model.components_,centered,atol=1e-12)


def test_feature_text_mapping_preserves_every_id_and_rejects_conflicts():
    x=pd.DataFrame({'f1':[1,0],'f2':[1,1]},index=['A','B'],dtype=np.int8)
    text=pd.DataFrame({'candidate_id':['f2','f1','f1'],'feature_text':['not edible','has a roof','has a roof']})
    catalog=feature_catalog(x,text)
    assert catalog.feature_id.tolist()==['f1','f2']
    assert catalog.feature_text.tolist()==['has a roof','not edible']
    assert catalog.positive_objects.tolist()==['A','A | B']
    with pytest.raises(ValueError):feature_catalog(x,text.iloc[:1])
    with pytest.raises(ValueError):feature_catalog(x,pd.concat([text,pd.DataFrame({'candidate_id':['f1'],'feature_text':['different']})]))


def test_lexical_projection_is_repeatable_and_preserves_negation():
    text=['has large wheels','has small wheels','has a roof','has a metal roof','is edible','is not edible']
    a=lexical_projection(text,clusters=2,min_df=1)
    b=lexical_projection(text,clusters=2,min_df=1)
    np.testing.assert_allclose(a['coordinates'],b['coordinates'])
    np.testing.assert_array_equal(a['labels'],b['labels'])
    assert 'not' in a['terms'] and len(a['labels'])==len(text)
