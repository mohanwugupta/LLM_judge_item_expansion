"""Experiment3.3: exhaustive support inputs, exact targets and collision controls."""
import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from leuven_expansion import stage1_collection as io
from . import hybrid_improvements_study as study
from .hybrid_improvements_math import pooled_input,collision_bound
from .hybrid_improvements_readouts import exact_probabilities,probabilities


class PaddingRescaleProbe:
    """OOD input-only control: unchanged weights/queries, masked mean without count."""
    def __init__(self,network):self.network=network
    def eval(self):self.network.eval();return self
    def get_context_rep(self,support):
        value=pooled_input(self.network.input_to_independent.weight,support,'cardinality')[:,:-1]
        return self.network.nonlinearity(self.network.independent_to_context(value))
    def get_ft_output(self,query,context):return self.network.get_ft_output(query,context)


def synthetic():
    folder=study.OUTPUT/'synthetic_pooling'
    if study.done(folder):return
    # Both pairs mean(1,1), but different elementwise products and query targets.
    e=torch.tensor([[0.,0.],[2.,2.],[1.,0.],[1.,2.],[.5,.25],[.25,.5],[0.,0.]])
    s=torch.tensor([[0,1],[2,3]]);native=pooled_input(e,s,'native');product=pooled_input(e,s,'product')
    matrix=np.array([[1,0],[1,0],[0,1],[0,1],[0,1],[1,0]],float)
    posterior=exact_probabilities(matrix,s.numpy());y=(posterior@matrix.T)[:,[4,5]]
    if not torch.equal(native[0],native[1]) or torch.equal(product[0],product[1]):raise ValueError('Synthetic collision control failed')
    b=collision_bound(y[0],y[1]);masked=pooled_input(torch.tensor([[1.,1.],[.5,.5],[0.,0.]]),torch.tensor([[0,2],[1,1]]),'cardinality')
    pd.DataFrame(dict(support=['0,1','2,3'],target_0=y[:,0],target_1=y[:,1],native_x=native[:,0],native_y=native[:,1],product_x=product[:,2],product_y=product[:,3])).to_csv(folder/'collision_examples.csv',index=False)
    io.freeze(folder/'validation.json',dict(exact_collision=True,equal_mass_brier_lower_bound=b,product_separates=True,
        explicit_memberships=matrix.tolist(),exact_posteriors=posterior.tolist(),
        native_empirical_minimum_error=float(np.mean((y-y.mean(0))**2)),
        product_linear_readout_error=float(np.mean((np.column_stack([np.ones(2),product.numpy()])@np.linalg.lstsq(np.column_stack([np.ones(2),product.numpy()]),y,rcond=None)[0]-y)**2)),
        masked_mean_plus_count_separates_padding_collision=not torch.equal(masked[0],masked[1]),binary_known_cardinality_conjunction='mean==1',
        elementwise_statistics_not_injective='(0,0)+(2,2) and (0,2)+(2,0) share mean AND product; cross-coordinate assignments can remain lost',
        approximate_collisions_do_not_imply_impossibility=True,product_dispersion_equivalence='a*b=mean**2-abs(a-b)**2/4'))
    study.finish(folder,passed=True)


def supports(n):
    a,b=np.triu_indices(n,1)
    return np.vstack([np.column_stack([np.arange(n),np.full(n,n)]),np.column_stack([a,b])])


def realistic():
    from iscci_validation.training import load_trained_model
    from . import foundations_study as previous
    from .foundations_training import plan as existing_plan
    from .hybrid_improvements_execution import budget
    references=[j for j in study.prepare()['references'] if j['representation']=='ISC64' and j['environment']!='nova']
    environments={e['id']:e for e in previous.prepare()['environments']};all_existing=existing_plan()['jobs']
    for job in references:
        folder=study.OUTPUT/'pooling_analysis'/job['id']
        if study.done(folder):continue
        budget();matrix=pd.read_csv(job['matrix'],index_col=0);n=len(matrix);sx=supports(n);network,_=load_trained_model(__import__('pathlib').Path(job['checkpoint']));network.eval();torch.set_num_threads(1)
        targets=study.OUTPUT/'pooling_targets'/job['environment'];targets.mkdir(parents=True,exist_ok=True)
        if not (targets/'complete.json').exists():
            posterior=np.lib.format.open_memmap(targets/'posterior.npy',mode='w+',dtype='float32',shape=(len(sx),matrix.shape[1]));truth=np.lib.format.open_memmap(targets/'query.npy',mode='w+',dtype='float32',shape=(len(sx),n))
            for start in range(0,len(sx),128):
                p=exact_probabilities(matrix.values,sx[start:start+128]);posterior[start:start+len(p)]=p;truth[start:start+len(p)]=p@matrix.values.T
            posterior.flush();truth.flush();del posterior,truth;np.save(targets/'support.npy',sx);study.finish(targets,undefined_supports_preserved=True)
        posterior=np.load(targets/'posterior.npy',mmap_mode='r');truth=np.load(targets/'query.npy',mmap_mode='r');vectors={'ISC64':network.input_to_independent.weight.detach().clone()};source='human350' if job['environment'].startswith('human') else 'v6277';e=environments[source];z=np.load(previous.OUTPUT/'representations'/source/'representations.npz')
        for label in ['PCA64','SVD64']:
            from .foundations_math import match_moments
            value=match_moments(z[label],z[f"ISC64_seed{job['seed']}"])[e['common_indices']];vectors[label]=torch.cat([torch.tensor(value,dtype=torch.float32),torch.zeros(1,64)])
        _,_,native=probabilities(network,sx,matrix.values);np.save(folder/'native_query.npy',native);rows=[];examples=[];groups=[]
        masked=native.copy();probe=PaddingRescaleProbe(network)
        with torch.no_grad():
            for start in range(0,n,32):
                s=torch.tensor(sx[start:min(start+32,n)]);c=probe.get_context_rep(s);masked[start:start+len(s)]=torch.sigmoid(probe.get_ft_output(torch.arange(n).expand(len(s),-1),c).squeeze(-1)).numpy()
        np.save(folder/'mask_only_OOD_queries.npy',masked)
        native_error=(native-truth)**2;masked_error=(masked-truth)**2
        for error in [native_error,masked_error]:
            error[np.arange(len(sx)),sx[:,0]]=np.nan;pair=sx[:,1]<n;error[np.flatnonzero(pair),sx[pair,1]]=np.nan
        pd.DataFrame(dict(support_index=np.arange(len(sx)),support_count=(sx<n).sum(1),native_to_masked_mse=np.mean((masked-native)**2,1),
                          native_brier=np.nanmean(native_error,1),mask_only_brier=np.nanmean(masked_error,1),
                          interpretation='Input-only OOD rescaling; pairs identical, no explicit cardinality supplied')).to_csv(folder/'padding_rescale_diagnostic.csv.gz',index=False)
        from .causal_study import sources
        categories=sources()['categories']
        for name,embedding in vectors.items():
            pool=pooled_input(embedding,torch.tensor(sx),'native').numpy();np.save(folder/(name+'_native_pooled.npy'),pool)
            _,counts=np.unique(pool,axis=0,return_counts=True);groups.append(dict(representation=name,exact_collision_groups=int((counts>1).sum()),exact_collision_pairs=int(np.sum(counts*(counts-1)//2)),supports=len(sx),unique_inputs=len(counts)))
            dist,neighbors=cKDTree(pool).query(pool,k=3,workers=1);nearest=np.array([next(int(k) for k in row if k!=i) for i,row in enumerate(neighbors)]);distance=np.linalg.norm(pool-pool[nearest],axis=1)
            for i,j in enumerate(nearest):
                if i>j:continue
                mask=np.ones(n,bool);mask[sx[i][sx[i]<n]]=False;mask[sx[j][sx[j]<n]]=False
                valid=np.isfinite(truth[i]).all() and np.isfinite(truth[j]).all();difference=float(np.mean((truth[i,mask]-truth[j,mask])**2)) if valid else np.nan
                record=dict(representation=name,support_i=i,support_j=int(j),distance=float(distance[i]),exact_input_collision=bool(np.array_equal(pool[i],pool[j])),
                            support_count_i=int((sx[i]<n).sum()),support_count_j=int((sx[j]<n).sum()),query_target_mse=difference,
                            equal_mass_collision_bound=difference/4 if np.array_equal(pool[i],pool[j]) else np.nan,
                            native_prediction_mse=float(np.mean((native[i,mask]-native[j,mask])**2)),exact_defined=valid)
                record.update(cross_category_i=len(set(categories[sx[i][sx[i]<n]]))>1,cross_category_j=len(set(categories[sx[j][sx[j]<n]]))>1)
                if valid:
                    a=posterior[i];b=posterior[j];record.update(posterior_total_variation=float(np.abs(a-b).sum()/2),compatible_i=int((a>0).sum()),compatible_j=int((b>0).sum()),rare_context_mass_i=float(a[matrix.sum(0).values<=7].sum()),rare_context_mass_j=float(b[matrix.sum(0).values<=7].sum()))
                rows.append(record)
            candidates=[r for r in rows if r['representation']==name and r['exact_defined']]
            candidates=sorted(candidates,key=lambda r:-r['query_target_mse']/max(r['distance'],1e-8))[:10]
            for r in candidates:
                examples.append(dict(**r,objects_i=';'.join(matrix.index[sx[r['support_i']][sx[r['support_i']]<n]]),objects_j=';'.join(matrix.index[sx[r['support_j']][sx[r['support_j']]<n]]),selection='target disagreement / input distance, no human outcomes'))
        pd.DataFrame(rows).to_csv(folder/'nearest_support_comparisons.csv.gz',index=False);pd.DataFrame(examples).to_csv(folder/'examples.csv',index=False);pd.DataFrame(groups).to_csv(folder/'exact_collision_counts.csv',index=False);study.finish(folder,supports=len(sx),native_checkpoint_sha256=io.sha(__import__('pathlib').Path(job['checkpoint'])))


if __name__=='__main__':synthetic();realistic()
