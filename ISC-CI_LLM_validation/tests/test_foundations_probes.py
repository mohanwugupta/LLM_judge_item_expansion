import numpy as np
from semantic_retraining.foundations_probes import strict_pair_split,nested_readout


def test_similarity_pairs_have_no_shared_objects_between_train_and_test():
    pairs=np.array([[0,1],[1,2],[2,3],[0,3],[4,5]])
    train,test=strict_pair_split(pairs,[0,1,2],[3,4,5])
    assert train.tolist()==[0,1] and test.tolist()==[4]
    assert not set(pairs[train].ravel())&set(pairs[test].ravel())


def test_nested_probe_returns_only_out_of_fold_predictions():
    x=np.random.default_rng(7).normal(size=(20,4));y=x[:,[0]]
    p,fold,alpha=nested_readout(x,y,folds=5)
    assert np.isfinite(p).all() and set(fold)==set(range(5))
    assert alpha.shape==(5,1) and np.mean((p-y)**2)<.01
