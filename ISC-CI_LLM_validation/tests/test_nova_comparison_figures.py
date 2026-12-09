import pandas as pd
import pytest
from semantic_retraining.nova_comparison_figures import behavioral_overview, directional_baselines


def test_overview_averages_datasets_within_seed_not_human_trial_pool():
    frame = pd.DataFrame(dict(condition=['nova_min4']*4, seed=[0, 0, 1, 1],
        task=['similarity']*4, paper_statistic=[.2, .8, .4, .6]))
    result = behavioral_overview(frame)
    assert result.iloc[0]['similarity_mean'] == .5
    assert result.iloc[0]['similarity_seed_sd'] == 0


def test_directional_baseline_exposes_imbalanced_choices_without_relabeling_preference():
    frame = pd.DataFrame(dict(condition=['nova_min4']*3, seed=[0]*3, task=['thematic']*3,
        item_id=['a', 'b', 'c'], human=[.9, .8, .4]))
    result = directional_baselines(frame).iloc[0]
    assert result['always_positive_directional_agreement'] == 2/3
    assert result['human_mean_argument2_rate'] == pytest.approx(.7)
