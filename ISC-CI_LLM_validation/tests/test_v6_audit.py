import pandas as pd
import pytest
from audit_v6_feasibility import expanded_tokens, verify_packed


def test_expanded_token_totals_reproduce_expected_cost():
    frame = pd.DataFrame(dict(judges=[3], base_input_tokens=[300], base_output_tokens=[150],
        expected_adjudication_input_tokens=[100], expected_adjudication_output_tokens=[50],
        input_token_bound=[1200], output_token_cap_total=[600], upper_adjudication_usd=[.0002]))
    result = expanded_tokens(frame, .125, .5, .02)
    assert result.expected_total_input_tokens.iloc[0] == pytest.approx(408)
    assert result.expected_total_output_tokens.iloc[0] == pytest.approx(204)
    assert result.upper_adjudication_input_tokens.iloc[0] == 800
    assert result.upper_total_input_tokens.iloc[0] == 4000
    assert result.upper_total_output_tokens.iloc[0] == 1600


def test_packed_candidate_padding_never_counts_as_an_extra_feature():
    import numpy as np
    packed = np.packbits(np.array([[1,0,1],[0,1,0]], dtype=bool), axis=1)
    mask = verify_packed(packed, (2,3), 3)
    assert mask.shape == (2,3)
    with pytest.raises(ValueError): verify_packed(packed, (2,3), 4)
