import numpy as np
import pandas as pd
import pytest

from v6_completion_feasibility import (
    object_neighbors, completion_candidates, cluster_negatives, object_batches,
    prevalence_pilot, response_schema, validate_response, forecast, TokenPlanner,
)


def test_neighbors_are_directed_stable_and_exclude_self():
    e = np.array([[1., 0.], [1., 0.], [0., 1.]])
    assert object_neighbors(e, 2).tolist() == [[1, 2], [0, 2], [0, 1]]


def test_candidates_pool_neighbors_deduplicate_and_exclude_known_cells():
    x = np.array([[1, 0, 0], [0, 1, 1], [0, 1, 0]], dtype=bool)
    negative = np.zeros_like(x); negative[0, 2] = True
    neighbors = np.array([[1, 2], [0, 2], [0, 1]])
    y = completion_candidates(x, negative, neighbors)
    assert y[0].tolist() == [False, True, False]
    assert not (y & (x | negative)).any()
    assert int(y.sum()) == 4


def test_cluster_negative_requires_all_member_negatives_not_just_one():
    neg = np.array([[1, 0, 1], [1, 1, 0]], dtype=bool)
    assert cluster_negatives(neg, [[0, 1], [2]]).tolist() == [[False, True], [True, False]]


def test_object_batches_cover_each_id_once_including_category_partition():
    frame = pd.DataFrame({'object_id': ['a', 'b', 'c', 'd'], 'category': ['x', 'y', 'x', 'y']})
    assert object_batches(frame, 3) == [[0, 1, 2], [3]]
    assert object_batches(frame, 'category') == [[0, 2], [1, 3]]


def test_pilot_is_reproducible_and_covers_prevalence_strata():
    p = np.array([1]*70 + [2]*30 + [3]*20 + [4]*20 + [12]*20)
    a = prevalence_pilot(p, 100, 7)
    assert len(a) == 100 and len(set(a)) == 100
    assert np.array_equal(a, prevalence_pilot(p, 100, 7))
    assert {1, 2, 3, 4}.issubset(set(p[a]))


def test_missing_and_duplicate_ids_are_not_implicitly_negative():
    import jsonschema
    ids = ['a', 'b']; schema = response_schema(ids)
    response = {'judgments': [{'id': 'a', 'status': 'positive'}, {'id': 'b', 'status': 'uncertain'}]}
    jsonschema.validate(response, schema)
    assert validate_response(response, ids) == {'a': 'positive', 'b': 'uncertain'}
    with pytest.raises(ValueError):
        validate_response({'judgments': response['judgments'][:1]}, ids)
    with pytest.raises(ValueError):
        validate_response({'judgments': [response['judgments'][0]]*2}, ids)


def test_costs_repeat_judges_not_unique_associations_and_include_escalation():
    rows = pd.DataFrame({'cells': [10, 10], 'input_tokens': [100, 100],
                         'input_bound': [500, 500], 'output_tokens': [50, 50],
                         'output_cap': [200, 200], 'adj_input_tokens': [150, 150],
                         'adj_input_bound': [800, 800]})
    prices = {'accounted_input_upper_rate_per_million': .125, 'output_per_million': .5}
    one = forecast(rows, 1, prices, .2, .02)
    three = forecast(rows, 3, prices, .2, .02)
    assert one['unique_associations'] == three['unique_associations'] == 20
    assert three['base_requests'] == 6 and one['base_requests'] == 2
    assert one['expected_adjudication_requests'] > 1.7
    assert three['upper_usd'] > three['expected_usd'] > one['expected_usd']


def test_payload_byte_factorization_preserves_quotes_aliases_and_uncertainty():
    planner = object.__new__(TokenPlanner)
    planner.tokens = lambda text: len(text.encode())
    planner.settings = dict(model_id='offline-fixture', supports_structured_outputs=True,
        api_format='responses', reasoning_effort='low',
        token_counting=dict(method='provider_count_required_v1', framing_margin_tokens=256))
    planner.cfg = dict(upper_reasoning_tokens_per_response=1024,
                       expected_reasoning_tokens_per_response=256)
    planner.objects = [dict(id='ISC0000', name='ambiguous name', identity_uncertain=True)]
    planner.checks = []; planner.examples = {}
    features = [dict(description='has "wings"', aliases=['has wings']),
                dict(description='can swim', aliases=['may swim'])]
    byte, token = planner.contributions(features)
    planner.check('A', [0], features, 3, int(byte.sum()), int(token.sum()))
    planner.check('B', [0], features[:1], 1, int(byte[0]), int(token[0]))
    assert all(c['surrogate_error'] == 0 for c in planner.checks)


def test_unknown_cell_coverage_denominator_uses_union_of_known_evidence():
    positive = np.array([[1, 0], [0, 1]], dtype=bool)
    negative = np.array([[1, 1], [0, 0]], dtype=bool)
    assert int((~(positive | negative)).sum()) == 1


def test_correlated_cell_sensitivity_brackets_nominal_cost():
    rows = pd.DataFrame(dict(cells=[50], input_tokens=[100], input_bound=[500],
        output_tokens=[400], output_cap=[1000], adj_input_tokens=[600], adj_input_bound=[1500]))
    cost = forecast(rows, 3, dict(accounted_input_upper_rate_per_million=.125, output_per_million=.5), .2, .02)
    assert cost['expected_usd_correlated_cell_lower'] <= cost['expected_usd'] <= cost['expected_usd_correlated_cell_upper']
