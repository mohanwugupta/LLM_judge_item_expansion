import numpy as np
import pandas as pd
from semantic_retraining.v6_followup_evaluation import factorial_effects


def test_factorial_bootstrap_keeps_paired_items_seeds_and_effect_signs():
    cells = ['00', '01', '10', '11']
    rows = []
    for cell, predictions in zip(cells, [[1, -1], [1, -1], [1, 1], [1, 1]]):
        for seed in [0, 1]:
            for item, prediction in enumerate(predictions):
                rows.append(dict(condition=cell, seed=seed, task='thematic', dataset='fixture',
                    item_id=str(item), cluster_id=str(item), human=.9, prediction=prediction,
                    paper_selected=True, cv_prediction=.9))
    full = factorial_effects(pd.DataFrame(rows), cells, repetitions=20)
    assert {'paper_statistic', 'directional_agreement'} <= set(full.metric)
    result = full[full.metric.eq('paper_statistic')].set_index('effect')
    assert result.loc['encoder', 'mean'] == .5
    assert result.loc['context', 'mean'] == 0
    assert result.loc['interaction', 'mean'] == 0
    assert (result.ci_low <= result.ci_high).all()
