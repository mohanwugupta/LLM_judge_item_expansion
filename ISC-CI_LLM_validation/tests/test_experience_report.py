import numpy as np
from semantic_retraining.experience_report import paired_interval, publication_member, crossed_interval


def test_paired_uncertainty_retains_pairing_not_independent_marginals():
    result=paired_interval(np.arange(30),np.arange(30)+2,100,3)
    assert result['difference']==-2
    assert result['ci_low']==-2 and result['ci_high']==-2


def test_publication_excludes_locks_not_scientific_outputs():
    assert publication_member('neural/model/neural_probabilities.npz')
    assert not publication_member('analysis_lock')
    assert not publication_member('.env')
    assert not publication_member('budget.sqlite')


def test_crossed_probe_seed_interval_keeps_constant_effect_exact():
    result=crossed_interval(np.full((4,10),.125),200,7)
    assert result['mean']==.125
    assert result['ci_low']==.125 and result['ci_high']==.125
