import pandas as pd
from review_v6_feasibility import neighbor_curve_rows


def test_neighbor_curve_does_not_connect_pilot_to_full_inventory():
    data = pd.DataFrame(dict(method=['A','A','A','B'], feature_scope=['neighbor_pool','pilot100','neighbor_pool','all'],
                            embedding_view=['name_category','name_category','name_only','not_used']))
    assert neighbor_curve_rows(data).index.tolist() == [0]
