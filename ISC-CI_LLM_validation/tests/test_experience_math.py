import itertools
import numpy as np
import pandas as pd
import pytest
from semantic_retraining.experience_math import Experience, InferenceAdapter


def test_small_exact_enumeration_capping_order_and_duplicate_labels():
    x = np.array([[1, 1, 1], [0, 1, 1], [0, 0, 1]])
    e = Experience(x, prior=[.2, .3, .5])
    mass = {}
    for c, n in enumerate(x.sum(0)):
        for r in [1, 2]:
            t = int(min(r, n)); pos = np.flatnonzero(x[:, c])
            for s in itertools.permutations(pos, t):
                mass[s] = mass.get(s, 0)+e.prior[c]*.5/len(list(itertools.permutations(pos, t)))
    assert sum(mass.values()) == pytest.approx(1)
    for s, p in mass.items(): assert e.infer(s)['evidence'] == pytest.approx(p)
    from semantic_retraining.experience_math import entropy
    gain=sum(p*e.infer(s)['information_gain_bits'] for s,p in mass.items())
    expected_entropy=sum(p*e.infer(s)['entropy_bits'] for s,p in mass.items())
    assert gain==pytest.approx(entropy(e.prior)-expected_entropy)
    assert e.infer([0])['posterior'][0] == pytest.approx(.2/(.2+.3/4+.5/6))
    assert e.infer([0, 1])['posterior'] == pytest.approx(e.infer([1, 0])['posterior'])
    assert e.infer([0, 0])['status'] == 'duplicate_support'
    assert e.infer([0, 1, 2])['status'] == 'unsupported_support_size'
    duplicate = Experience(np.array([[1, 1], [1, 1], [0, 0]]), prior=[.25, .75])
    assert duplicate.infer([0])['posterior'].tolist() == pytest.approx([.25, .75])


def test_padding_queries_and_exposure_normalization():
    e = Experience(np.array([[1, 1], [0, 1], [0, 0]]))
    result = e.infer([0, 3]); assert result['effective_size'] == 1
    assert e.membership(result['posterior'], [3]).item() == 0
    moments = e.moments()
    assert moments['support_one'].sum() + moments['support_pair'].sum() == pytest.approx(1)
    assert moments['support_inclusion'].sum() == pytest.approx(1.25)
    assert moments['query_padding'] == pytest.approx(1.25)
    assert moments['support_padding'] == pytest.approx(.75)
    assert moments['positive_query']+moments['negative_query'] == pytest.approx(1-moments['support_inclusion'])
    assert e.membership(result['posterior'], [0]).item() == pytest.approx(1)


def test_zero_compatible_is_not_uniform_and_noisy_is_named_sensitivity():
    e = Experience(np.eye(3))
    assert e.infer([0, 1])['status'] == 'zero_likelihood'
    assert np.isnan(e.infer([0, 1])['posterior']).all()
    # Every context is singleton: effective two-shot remains impossible even under noise.
    assert e.infer([0, 1], 'noisy')['status'] == 'zero_likelihood'
    f = Experience(np.array([[1, 0], [1, 0], [0, 1], [0, 1]]))
    assert f.infer([0, 2])['status'] == 'zero_likelihood'
    assert f.infer([0, 2], 'noisy')['status'] == 'defined'
    assert f.infer([0, 2], 'uniform')['status'] == 'zero_likelihood'


def test_manuscript_balanced_query_optimum_differs_from_membership():
    x = np.array([[1,1],[1,1],[1,0],[0,1],[0,1],[0,0]])
    e = Experience(x)
    result = e.infer([0, 1], 'manuscript')
    p = e.membership(result['posterior'], [2]).item()
    optimal = e.manuscript_query(result['posterior'], [0, 1], [2]).item()
    assert optimal != pytest.approx(p)
    # Enumerate context, ordered supports, query class and eligible query identity.
    positive_mass=negative_mass=0.
    for c in range(x.shape[1]):
        pos=np.flatnonzero(x[:,c]);neg=np.flatnonzero(1-x[:,c])
        for support in itertools.permutations(pos,2):
            if support!=(0,1):continue
            mass=e.prior[c]/(len(pos)*(len(pos)-1))
            for q in pos:
                if q==2 and q not in support:positive_mass+=mass*.5/(len(pos)-2)
            for q in neg:
                if q==2:negative_mass+=mass*.5/len(neg)
    assert optimal==pytest.approx(positive_mass/(positive_mass+negative_mass))
    assert e.infer([0], 'manuscript')['status'] == 'unsupported_support_size'
    assert np.isnan(e.manuscript_query(result['posterior'], [0, 1], [0])).all()


def test_independent_parity_and_pairwise_populations_normalize():
    cells = np.array(list(itertools.product([0, 1], repeat=3)))
    for x in [cells, cells[cells.sum(1)%2 == 0], np.repeat(cells, 1+cells[:,0]*cells[:,1],axis=0)]:
        e = Experience(x)
        total = sum(e.infer([i])['evidence'] for i in range(len(x)))
        total += sum(e.infer([i,j])['evidence'] for i in range(len(x)) for j in range(len(x)) if i!=j)
        assert total == pytest.approx(1)
        assert np.trace(e.moments()['support_pair']) == 0


def test_adapter_reuses_original_argument_scorer_without_changing_padding():
    from iscci_validation.simulations import score_arguments
    e = Experience(np.array([[1,1],[1,0],[0,1]]))
    adapter = InferenceAdapter(e, 'actual')
    args = pd.DataFrame({'Premise 1':['a'], 'Premise 2':[np.nan], 'Conclusion':['b']})
    before = e.x.copy(); score = score_arguments(adapter,args,['a','b','c'])[0]
    p=e.membership(e.infer([0])['posterior'],[1]).item()
    assert score == pytest.approx(np.log(p/(1-p)),abs=1e-6)
    assert np.array_equal(before,e.x)


def test_analytic_item_scoring_preserves_native_parity_and_undefined_coverage():
    from iscci_validation.behavior import predict_task
    from semantic_retraining.experience_evaluation import analytic_items
    e=Experience(np.array([[1,1],[1,0],[0,1]]));adapter=InferenceAdapter(e,'actual')
    data=pd.DataFrame({'source_row':['0'],'Dataset':['test'],'Premise 1':['a'],
        'Premise 2':[np.nan],'Premise 3':[np.nan],'Conclusion':['b'],'Human':[.6]})
    native=predict_task('induction',data,adapter,['a','b','c'],19)[0]
    analytic=analytic_items('induction',data,adapter,['a','b','c'])
    assert native.prediction.to_numpy()==pytest.approx(analytic.prediction.to_numpy())
    data['Premise 2']='b';data['Premise 3']='c'
    undefined=analytic_items('induction',data,adapter,['a','b','c'])
    assert undefined.prediction.isna().all()
    assert undefined.argument_status.iloc[0]=='unsupported_support_size'


def test_unordered_evidence_and_noisy_iid_duplicates_follow_named_protocols():
    e=Experience(np.array([[1,0],[1,0],[0,1],[0,1]]))
    assert e.support_probability([0,1],ordered=False)==pytest.approx(2*e.support_probability([0,1]))
    assert e.infer([0,0])['status']=='duplicate_support'
    assert e.infer([0,0],'noisy')['status']=='defined'
    assert e.positive_draws([0,0])==0


def test_membership_roundoff_cannot_make_binary_entropy_or_logloss_undefined():
    from semantic_retraining.experience_math import entropy
    e=Experience(np.ones((3,2)))
    p=e.membership(np.array([.5,.5+2e-16]),[0,1])
    assert (p<=1).all()
    assert np.isfinite(entropy(np.column_stack([p,1-p]))).all()
    with pytest.raises(ValueError):e.membership(e.prior,[4])
