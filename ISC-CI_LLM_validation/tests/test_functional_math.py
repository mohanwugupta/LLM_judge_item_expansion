import numpy as np
import pytest


def test_query_error_decomposition_is_exact_and_keeps_cancellation():
    from semantic_retraining.functional_math import error_decomposition
    x = np.array([[1., 0., 1.], [0., 1., 0.]])
    z = np.array([[.8, .1, .9], [.2, .8, .2]])
    p = np.array([[.2, .5, .3], [.7, .1, .2]])
    exact = np.array([[.3, .4, .3], [.6, .2, .2]])
    r = error_decomposition(p, exact, x, z)
    assert np.allclose(r['total'], p@z.T-exact@x.T)
    assert np.allclose(r['total'], r['context']+r['membership'])
    assert np.allclose(r['squared'], r['context_squared']+r['membership_squared']+r['cross'])
    assert (r['cross'] < 0).any()


def test_bias_covariance_identity_and_low_rank_diagonal_prediction():
    from semantic_retraining.functional_math import error_moments, weighted_error_prediction
    e = np.array([[.1, -.3, .4], [-.2, .2, -.1], [.1, .2, -.2], [.2, -.1, .3]])
    p = np.array([[.2, .5, .3], [.1, .2, .7]])
    moments = error_moments(e, rank=3, shrinkage=1.)
    predicted = weighted_error_prediction(p, moments)
    assert np.allclose(predicted, np.mean((p@e.T)**2, axis=1), atol=1e-12)
    assert moments['factor'].shape[0] == 3
    assert 'covariance' not in moments


def test_weighted_conditional_error_moments_match_exact_second_moment():
    from semantic_retraining.functional_math import error_moments, weighted_error_prediction
    e=np.array([[.2,-.1],[.1,.3],[-.2,.4]])
    w=np.array([.1,.7,.2]); p=np.array([[.6,.4]])
    m=error_moments(e,rank=2,shrinkage=1.,weights=w)
    assert weighted_error_prediction(p,m)[0]==pytest.approx((((p@e.T)**2)@w).item())


def test_prospective_error_moments_never_receive_heldout_query_truth():
    from semantic_retraining.functional_math import training_error_moments, weighted_error_prediction
    x = np.eye(10); z = .8*x+.02; p = np.full((2, 10), .1)
    a = training_error_moments(x, z, [0, 1, 2, 3], rank=2)
    changed = x.copy(); changed[4:] = 1-changed[4:]
    b = training_error_moments(changed, z, [0, 1, 2, 3], rank=2)
    assert np.array_equal(weighted_error_prediction(p, a), weighted_error_prediction(p, b))
    assert a['training_query_count'] == 4


def test_task_metrics_separate_retrieval_from_trivial_suppression():
    from semantic_retraining.functional_math import control_metrics
    target = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.]])
    tasks = np.array([0, 0, 1, 1]); cues = np.array([0, 0])
    zero = control_metrics(np.zeros_like(target), target, tasks, cues)
    good = control_metrics(target, target, tasks, cues)
    assert zero['relevant_positive_recall'] == 0 and zero['irrelevant_false_activation'] == 0
    assert zero['trivial_suppression'] and zero['retrieval_suppression_score'] == 0
    assert good['relevant_positive_recall'] == 1 and good['retrieval_suppression_score'] == 1


def test_object_task_split_preserves_object_and_task_training_coverage():
    from semantic_retraining.functional_math import pair_holdout
    pairs = np.array([(i, t) for i in range(12) for t in range(4)])
    a = pair_holdout(pairs, .2, 10); b = pair_holdout(pairs, .2, 10)
    assert a == b and set(a['train']).isdisjoint(a['test'])
    assert set(a['train']) | set(a['test']) == set(range(len(pairs)))
    assert set(pairs[a['train'], 0]) == set(pairs[:, 0])
    assert set(pairs[a['train'], 1]) == set(pairs[:, 1])
    assert len(a['test']) == round(.2*len(pairs))


def test_sampler_premise_extension_covariance_includes_cardinality_masses():
    from semantic_retraining.functional_math import premise_extension
    from semantic_retraining.experience_math import Experience
    x = np.array([[1., 1., 1.], [0., 1., 1.], [0., 0., 1.], [0., 0., 0.]])
    r = premise_extension(x, 0, 1, 2)
    experience = Experience(x)
    a = experience.infer([0])['posterior']@x[2]
    b = experience.infer([0, 1])['posterior']@x[2]
    assert r['difference'] == pytest.approx(b-a)
    assert r['difference'] == pytest.approx(r['covariance']/r['mean_reweighting'])
    assert r['singleton_only_contexts_removed'] == 1
    assert r['status'] == 'defined'
    assert premise_extension(np.eye(3), 0, 1, 2)['status'] == 'zero_joint_evidence'
    with pytest.raises(ValueError):
        premise_extension(x, 0, 0, 2)
