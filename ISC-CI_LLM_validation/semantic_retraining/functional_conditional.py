"""Prespecified, conditional native-query analysis without new neural fitting."""
from pathlib import Path
import numpy as np
import pandas as pd
from leuven_expansion import stage1_collection as io
from . import functional_study as study, functional_inference as inference
from .environment_interactions_controls import bootstrap_summary


def native_query_trigger(frame):
    return bool(len(frame)==2 and set(frame.environment)=={'human_unified','v6'} and
                (frame.difference<=-.01).all() and (frame.ci_high<0).all())


def run(allow_training=False):
    folder=study.OUTPUT/'D'
    if study.done(folder): return study.read(folder/'result.json')
    table=pd.read_csv(study.REPORT/'B/observed_inference_risks.csv'); results=[]
    anchors=table[(table.kind=='actual')&(table.condition=='R0')&(table.scope=='heldout_query')]
    for (env,mechanism),g in anchors[anchors.mechanism.isin(['M3_learned','M4_corrected'])].groupby(['environment','mechanism']):
        native=anchors[(anchors.environment==env)&(anchors.mechanism=='M0_native')].sort_values('seed')
        alternative=g.sort_values('seed'); difference=native.excess_brier.to_numpy()-alternative.excess_brier.to_numpy()
        samples=[]; rng=np.random.default_rng(20261214); item_differences=[]
        for seed in range(4):
            path=study.OUTPUT/'B/cases'/f'B_actual_{env}_R0_seed{seed}'/'evaluation/paired_item_risk_bootstraps_draw0.npz'
            with np.load(path) as boot:
                item_differences.append(boot['M0_native']-boot[mechanism])
        item_differences=np.asarray(item_differences)
        for i in range(study.config()['bootstrap_draws']):
            samples.append(float(item_differences[rng.integers(4,size=4),i].mean()))
        results.append(dict(environment=env,mechanism=mechanism,difference=float(difference.mean()),**bootstrap_summary(float(difference.mean()),samples)))
    contrasts=pd.DataFrame(results); contrasts.to_csv(folder/'native_query_trigger_contrasts.csv',index=False)
    triggered=all(native_query_trigger(contrasts[contrasts.mechanism==m]) for m in ['M3_learned','M4_corrected'])
    result=dict(complete=True,triggered=triggered,status='targeted_known_head_diagnostic' if triggered else 'scientifically_deferred_no_registered_native_query_advantage',
        no_activation_search=True,new_fits=0,
        semantic_controller_advantage_alone_not_attributed_to_CI_query=True,
        causal_unique_mechanism_identified=False)
    if triggered:
        import torch
        from iscci_validation.training import load_trained_model
        from .mechanistic_context import recover_context
        rows=[]
        for env in study.config()['primary_environments']:
            for seed in range(4):
                ref=inference.reference(env,seed); model,_=load_trained_model(Path(ref['checkpoint'])); model.eval()
                with np.load(inference.bank(ref)) as b:
                    p=b['test_cp']; hidden=b['test_hidden']; native=b['test_native']
                    h,info=recover_context(model.context_to_task_output.weight.detach().numpy(),model.context_to_task_output.bias.detach().numpy(),p)
                    predictions=[]
                    with torch.no_grad():
                        for start in range(0,len(h),16):
                            query=torch.arange(native.shape[1])[None].repeat(min(16,len(h)-start),1)
                            predictions.append(model.get_ft_output(query,torch.tensor(h[start:start+16],dtype=torch.float32)).squeeze(-1).sigmoid().numpy())
                    prediction=np.concatenate(predictions)
                    rows.append(dict(environment=env,seed=seed,context_rmse=float(np.sqrt(np.mean((h-hidden)**2))),
                        query_rmse=float(np.sqrt(np.mean((prediction-native)**2))),query_max_error=float(abs(prediction-native).max()),**info))
                    np.savez_compressed(folder/f'{env}_seed{seed}_recovered_query.npz',prediction=prediction)
        pd.DataFrame(rows).to_csv(folder/'known_head_recovery.csv',index=False)
        result['interpretation']='Within-model recoverability is privileged and numerical, not evidence that an independent readout can learn the inverse or that Z contains all native query information.'
    io.freeze(folder/'result.json',result); study.finish(folder); return result
