import pandas as pd
import pytest

from summarize_full_domain40 import overview,phenomena_by_model


def test_overview_averages_datasets_not_mixed_tasks():
    rows=[dict(condition='a',task='induction',metric='pearson_r',dataset=str(i),mean=v) for i,v in enumerate([.2,.6])]
    rows += [dict(condition='a',task='similarity',metric='pearson_r',dataset='x',mean=.9)]
    rows += [dict(condition='a',task=t,metric='directional_agreement',dataset=t,mean=.7)
             for t in ['asymmetry','context','thematic','nonmonotonicity']]
    result=overview(pd.DataFrame(rows)).iloc[0]
    assert result.induction_macro_r==pytest.approx(.4)
    assert result.similarity_macro_r==pytest.approx(.9)
    assert result.nonmonotonicity_agreement==pytest.approx(.7)


def test_qualitative_effects_never_pool_conditions_or_seeds():
    rows=[]
    for condition,sign in [('a',1),('b',-1)]:
        for seed in [0,1]:
            for item in range(3):
                for group,value in [('High',.5+sign*.1),('Low',.5-sign*.1)]:
                    rows.append(dict(condition=condition,seed=seed,Phenomenon='Monotonicity',
                        **{'Argument Group':group,'Premise 1':f'p{item}','Conclusion':f'c{item}','prediction':value+item*.01}))
    result=phenomena_by_model(pd.DataFrame(rows))
    assert len(result)==4
    assert set(result[result.condition=='a'].difference.round(2))=={.2}
    assert set(result[result.condition=='b'].difference.round(2))=={-.2}
    assert not result.observed_human_judgments_available.any()
