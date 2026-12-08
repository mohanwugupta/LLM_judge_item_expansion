import pandas as pd
from semantic_retraining.v6_training_report import descriptive_changes


def test_changes_use_human_agreement_not_argument2_preference():
    fields=['induction_macro_r','similarity_macro_r','asymmetry_agreement','context_agreement','thematic_agreement','nonmonotonicity_agreement']
    records=[]
    for name,value in [('v5_nli_min4',.4),('v6_k10_min4',.5),('v6_k10_random_min4',.45)]:
        records.append(dict(condition=name,**{f:value for f in fields}))
    table=descriptive_changes(pd.DataFrame(records),4)
    assert set(table.comparison)=={'completion_vs_consolidation','completion_vs_random'}
    assert table[table.comparison.eq('completion_vs_consolidation')].difference.round(6).eq(.1).all()
    assert not any('argument2' in s for s in table.metric)
