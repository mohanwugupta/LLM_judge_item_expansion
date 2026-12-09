import pandas as pd
from semantic_retraining.unified_reporting import metric_panel


def test_figures_use_existing_pearson_r_field_not_invented_metric_name():
    data = pd.DataFrame(dict(condition=['a', 'a', 'b'], seed=[0, 1, 0], task=['similarity']*3,
        dataset=['animals']*3, pearson_r=[.2, .4, .5]))
    panel = metric_panel(data, 'pearson_r')
    assert abs(panel.loc['a', ('similarity', 'animals')]-.3) < 1e-12
    assert panel.loc['b', ('similarity', 'animals')] == .5
