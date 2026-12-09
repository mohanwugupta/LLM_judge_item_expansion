import numpy as np
import pandas as pd
import torch
import pytest
from semantic_retraining.nova_training import fit_semantic, require_labels
from semantic_retraining.nova_matched import matched_dataset


def fixture():
    objects = pd.DataFrame(dict(object_id=['a', 'b', 'c'], category=['bird', 'tool', 'instrument'], size=[0, 1, 0]))
    matrix = pd.DataFrame([[1, 0], [0, 1], [1, 1]], index=objects.object_id, columns=['f', 'g'])
    return matched_dataset(matrix, {'f': 0, 'g': 1}, objects)


def test_variable_object_native_training_and_optimizer_rng_resume_are_exact(tmp_path):
    dataset = fixture()
    first, _ = fit_semantic(dataset, 2, epochs=2, directory=tmp_path, milestones=(2,))
    assert first.item_input_to_hub_weights.in_features == 3
    assert first.hub_to_output_weights.out_features == 10
    resumed, _ = fit_semantic(dataset, 2, epochs=3, directory=tmp_path, milestones=(2, 3))
    fresh, _ = fit_semantic(dataset, 2, epochs=3)
    assert all(torch.equal(v, fresh.state_dict()[k]) for k, v in resumed.state_dict().items())
    from leuven_expansion.luna_automated_training import original_models
    models = original_models(); torch.manual_seed(2); np.random.seed(2)
    native = models.ISCModel(num_objects=3, num_output=10, device='cpu'); native.metrics = []
    native.train(dataset.inputs(np.arange(len(dataset))), dataset.targets(np.arange(len(dataset))), epochs=3, batch_size=64)
    assert all(torch.equal(v, native.state_dict()[k]) for k, v in fresh.state_dict().items())
    assert (tmp_path/'epoch_002/resume.pt').exists()


def test_missing_nova_task_labels_block_all_training_before_model_construction(tmp_path, monkeypatch):
    from semantic_retraining import nova_training
    monkeypatch.setattr(nova_training.study, 'locations', lambda: (tmp_path, tmp_path))
    with pytest.raises(ValueError, match='NOVA.*classification'): require_labels()


def test_complete_handoff_accepts_legacy_index_header_without_changing_source_files(tmp_path, monkeypatch):
    import json
    from semantic_retraining import nova_training
    output = tmp_path
    (output/'labels/final').mkdir(parents=True)
    (output/'stage1_matrices').mkdir()
    catalog = pd.DataFrame(dict(feature_id=['N1'], description=['has a tail']))
    catalog.to_csv(output/'nova_feature_inventory.csv', index=False)
    final = catalog.assign(task_id=6, uncertain=True, out_of_inventory=False,
                           automated=True, human_validated=False)
    final.to_csv(output/'labels/final/nova.csv', index=False)
    (output/'labels/final/manifest.json').write_text(json.dumps(dict(complete=True,
        file_sha256=nova_training.study.previous.io.sha(output/'labels/final/nova.csv'))))
    catalog.assign(task_id=6, reuse_status='exact_reuse', uncertain=True,
        out_of_inventory=False).to_csv(output/'labels/nova_reuse_audit.csv', index=False)
    for condition in ['human', 'v5', 'v6', 'v6_random', 'nova']:
        feature = 'N1' if condition == 'nova' else 'f'
        pd.DataFrame([[1]], index=['object'], columns=[feature]).to_csv(output/'stage1_matrices'/f'{condition}.csv')
        if condition != 'nova':
            header = 'feature_id' if condition == 'human' else 'index'
            pd.DataFrame({header: [feature], 'task_id': [6], 'canonical_uncertain': [True],
                'canonical_original_feature_id': ['different_original_id']}).to_csv(output/'labels'/f'{condition}.csv', index=False)
    paths = list(output.rglob('*.csv'))
    before = {p: p.read_bytes() for p in paths}
    monkeypatch.setattr(nova_training.study, 'locations', lambda: (output, output))
    labels = require_labels()
    assert labels['v5'].feature_id.tolist() == ['f']
    assert labels['v5'].canonical_uncertain.all()
    assert labels['nova'].uncertain.all()
    assert before == {p: p.read_bytes() for p in paths}
    broken = pd.read_csv(output/'labels/v5.csv'); broken.loc[0, 'index'] = 'wrong'
    broken.to_csv(output/'labels/v5.csv', index=False)
    with pytest.raises(ValueError, match='assignments.*v5'): require_labels()
