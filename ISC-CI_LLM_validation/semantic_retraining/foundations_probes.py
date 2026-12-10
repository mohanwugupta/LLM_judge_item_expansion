"""Object-disjoint nested linear readouts; fitted statistics use train rows only."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from .foundations_math import object_folds

ALPHAS=(.01,.1,1.,10.,100.)


def strict_pair_split(pairs,train_objects,test_objects):
    pairs=np.asarray(pairs,int)
    if set(train_objects)&set(test_objects):raise ValueError('Overlapping object split')
    return np.flatnonzero(np.isin(pairs,train_objects).all(1)),np.flatnonzero(np.isin(pairs,test_objects).all(1))


def strict_similarity_readout(values,pairs,human,seed=20261210):
    values=np.asarray(values,float);pairs=np.asarray(pairs,int);human=np.asarray(human,float)
    features=np.column_stack([abs(values[pairs[:,0]]-values[pairs[:,1]]),values[pairs[:,0]]*values[pairs[:,1]]])
    prediction=np.full(len(pairs),np.nan);fold_ids=np.full(len(pairs),-1)
    for fold,(train_objects,test_objects) in enumerate(object_folds(len(values),5,seed)):
        train,test=strict_pair_split(pairs,train_objects,test_objects)
        if not len(test) or len(train)<3:continue
        error=np.zeros(len(ALPHAS));counts=0
        for a,b in object_folds(len(train_objects),3,seed+fold):
            ia,ib=strict_pair_split(pairs,train_objects[a],train_objects[b])
            if len(ia)<3 or not len(ib):continue
            scaler=StandardScaler().fit(features[ia]);xa=scaler.transform(features[ia]);xb=scaler.transform(features[ib])
            for j,alpha in enumerate(ALPHAS):error[j]+=np.mean((Ridge(alpha=alpha,solver='lsqr').fit(xa,human[ia]).predict(xb)-human[ib])**2)
            counts+=1
        if not counts:continue
        scaler=StandardScaler().fit(features[train]);prediction[test]=Ridge(alpha=ALPHAS[int(error.argmin())],solver='lsqr').fit(scaler.transform(features[train]),human[train]).predict(scaler.transform(features[test]));fold_ids[test]=fold
    return prediction,fold_ids


def nested_readout(x,y,seed=20261210,folds=5):
    x=np.asarray(x,float);y=np.asarray(y,float)
    if y.ndim==1:y=y[:,None]
    prediction=np.full_like(y,np.nan);fold_ids=np.full(len(y),-1);selected=[]
    for fold,(train,test) in enumerate(object_folds(len(x),folds,seed)):
        error=np.zeros((len(ALPHAS),y.shape[1]))
        for inner_train,inner_test in object_folds(len(train),3,seed+fold):
            a,b=train[inner_train],train[inner_test];scaler=StandardScaler().fit(x[a]);xa=scaler.transform(x[a]);xb=scaler.transform(x[b])
            for j,alpha in enumerate(ALPHAS):
                estimate=Ridge(alpha=alpha,solver='lsqr',tol=1e-6).fit(xa,y[a]).predict(xb).reshape(len(b),-1)
                error[j]+=np.mean((estimate-y[b])**2,axis=0)
        choice=error.argmin(0);scaler=StandardScaler().fit(x[train]);xa=scaler.transform(x[train]);xb=scaler.transform(x[test])
        for j,alpha in enumerate(ALPHAS):
            targets=np.flatnonzero(choice==j)
            if len(targets):prediction[np.ix_(test,targets)]=Ridge(alpha=alpha,solver='lsqr',tol=1e-6).fit(xa,y[train][:,targets]).predict(xb).reshape(len(test),len(targets))
        fold_ids[test]=fold;selected.append([ALPHAS[j] for j in choice])
    return prediction,fold_ids,np.array(selected)
