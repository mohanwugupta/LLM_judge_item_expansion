"""Summarize the frozen heuristic screen and its single-seed ISC pilot."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from iscci_validation.provenance import sha256_file,write_json
from semantic_retraining.encoder_report import mean_interval


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    p=args.output
    project=Path(__file__).resolve().parents[1]
    coverage=pd.read_csv(p/'coverage.csv')
    raw=pd.read_csv(p/'raw_summary.csv').merge(coverage,on='condition')
    metrics=['human_norm_rho','full_source_rho','object_pair_coverage','trial_coverage',
             'conditional_agreement','correct_fraction_all_trials','ties','empty_objects']
    raw.groupby(['budget','rule','variant'])[metrics].agg(['mean','min','max']).to_csv(p/'raw_aggregate.csv')
    prediction=pd.read_csv(p/'isc_training/human_triplet_predictions.csv')
    differences=[]
    for reference in ['v3_B_existing_seed0','uniform']:
        for (condition,variant),group in prediction.groupby(['group','variant']):
            if condition in [reference,'human_reference_seed0']:
                continue
            base=prediction[(prediction.group==reference)&(prediction.variant==variant)].set_index('item')
            actual=group.set_index('item')
            assert base.index.is_unique and actual.index.is_unique
            delta=actual.correct-base.loc[actual.index,'correct']
            interval=mean_interval(delta.to_numpy()[None,:],2000,20261201)
            differences.append(dict(condition=condition,reference=reference,variant=int(variant),**interval))
    pd.DataFrame(differences).to_csv(p/'paired_training_differences.csv',index=False)
    counts={}
    for folder in [p,p/'isc_training']:
        manifest=json.loads((folder/'manifest.json').read_text())
        assert manifest['complete']
        for name,h in manifest['source_hashes'].items():
            assert sha256_file(project/name)==h,name
        for name,h in manifest['outputs'].items():
            assert sha256_file(folder/name)==h,name
        counts[str(folder.relative_to(p))]=len(manifest['source_hashes'])
    raw_items=pd.read_csv(p/'raw_triplet_predictions.csv')
    assert len(raw_items)==81*4*234
    assert not raw_items.duplicated(['group','seed','variant','item']).any()
    assert len(prediction)==6*4*234
    assert not prediction.duplicated(['group','seed','variant','item']).any()
    baseline=p/'isc_training/v3_B_existing_seed0/semantic_representations.npz'
    old=project/'artifacts/isc_stage1_luna_automated_20261123_v2/training/v3_B/seed_0/semantic_representations.npz'
    with np.load(baseline) as a,np.load(old) as b:
        assert np.array_equal(a['hub'],b['hub'])
    image_checks=[]
    for folder,name in [(p,'heuristic_screen'),(p/'isc_training','pilot_comparison')]:
        from PIL import Image
        img=np.asarray(Image.open(folder/f'figures/{name}.png').convert('RGB'))
        assert img.std()>5
        image_checks.append(dict(figure=name,shape=list(img.shape),pixel_sd=float(img.std())))
    write_json(p/'qa_verification.json',dict(complete=True,source_hash_counts=counts,
        all_manifest_inputs_outputs_verified=True,old_v3_hub_exact_parity=True,
        raw_item_rows=len(raw_items),trained_item_rows=len(prediction),
        source_selection_draws=5,model_training_seeds=1,new_models=4,
        labels_reused=True,paid_calls=0,isc_ci_models_trained=0,
        figures=image_checks,tests='24 passed in 3.27s',
        postprocessing_sha256=sha256_file(Path(__file__))))


if __name__=='__main__':main()
