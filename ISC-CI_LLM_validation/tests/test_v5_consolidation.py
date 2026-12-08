import numpy as np
import pandas as pd

from v5_consolidation_comparison import safe_pair,complete_link_clusters,repair_groups,nli_accept,aggregate


def test_modality_frequency_negation_and_specificity_are_not_erased():
    assert not safe_pair('can swim','swim')
    assert not safe_pair('usually wooden','wooden')
    assert not safe_pair('has a tail','has no tail')
    assert not safe_pair('has legs','has four legs')
    assert not safe_pair('has a tail','has a long tail')
    assert safe_pair('has a bib front','a bib front')


def test_profile_gate_blocks_disjoint_paraphrases_and_removal_allows_them():
    phrases=['furry','hairy'];e=np.array([[1.,0.],[.95,np.sqrt(1-.95**2)]],dtype=np.float32)
    profiles=np.eye(2,dtype=np.float32);edges=[(.95,0,1)]
    a=complete_link_clusters(phrases,e,profiles,edges,.85,.5)
    b=complete_link_clusters(phrases,e,profiles,edges,.85,0.)
    assert a==[[0],[1]] and b==[[0,1]]


def test_complete_link_prevents_transitive_chaining():
    phrases=['alpha','beta','gamma'];e=np.array([[1.,0.],[.9,np.sqrt(1-.9**2)],[.62,np.sqrt(1-.62**2)]],dtype=np.float32)
    edges=[(.9,0,1),(.899,1,2)]
    clusters=complete_link_clusters(phrases,e,e,edges,.8,0.)
    assert clusters==[[0,1],[2]]


def test_unsafe_original_lexical_groups_are_split_without_human_review():
    assert repair_groups([[0,1]],['can swim','swim'])==[[0],[1]]


def test_nli_requires_entailment_in_both_directions():
    assert nli_accept([.01,.98,.01],[.02,.96,.02],.9)
    assert not nli_accept([.01,.98,.01],[.01,.1,.89],.9)
    assert not nli_accept([.95,.04,.01],[.95,.04,.01],.9)


def test_aggregation_counts_each_participant_once_per_object_and_preserves_mentions():
    rows=pd.DataFrame(dict(response_id=['p0_A','p0_A','p1_A','p0_B'],word_normalized=['A','A','A','B'],
        participant_id=['p0','p0','p1','p0'],feature_text_normalized=['furry','hairy','furry','hairy'],raw_text=['furry','hairy','furry','hairy']))
    assignments=pd.DataFrame(dict(feature_text_normalized=['furry','hairy'],cluster_id=['C','C']))
    counts,mapped=aggregate(rows,assignments,['A','B'])
    assert counts.loc['A','C']==2 and counts.loc['B','C']==1
    assert len(mapped)==4 and mapped.counted_once.sum()==3
