from pathlib import Path
from semantic_retraining.v6_training_publication import archive_members


def test_publication_keeps_final_models_not_every_intermediate_ci_optimizer(tmp_path):
    paths=['stage1/v6_k10/seed_0/model.pt','stage1/v6_k10/seed_0/resume.pt',
           'stage2/v6_k10_min1/seed_0/checkpoint.pt','stage2/v6_k10_min1/seed_0/complete.json',
           'stage2/v6_k10_min1/seed_0/epoch_0025/training_state.pt','data/v6_k10.csv',
           'controls/experiments/v6_k10/seed_0/behavior/native_predictions.csv']
    for name in paths:
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('fixture')
    actual={str(p.relative_to(tmp_path)) for p in archive_members(tmp_path)}
    assert paths[0] in actual and paths[1] in actual and paths[2] in actual and paths[3] in actual
    assert paths[4] not in actual and paths[5] in actual and paths[6] in actual
