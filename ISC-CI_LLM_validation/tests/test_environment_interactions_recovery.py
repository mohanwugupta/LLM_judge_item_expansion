from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import torch
from leuven_expansion import stage1_collection as io
from semantic_retraining import environment_interactions_study as study
from semantic_retraining import environment_interactions_crosscategory as cross


def test_defined_context_preserves_original_item_index(monkeypatch):
    from iscci_validation import simulations
    observed = []
    monkeypatch.setattr(simulations, 'model_similarity_context_predictions',
                        lambda row, *args: observed.append(row.name) or {'model_effect': .1})
    row = pd.Series(dict(zip(['Premise 1', 'Conclusion 1', 'Conclusion 2',
                              'Distractor 1', 'Distractor 2'], list('abcde'))), name=37)
    adapter = SimpleNamespace(experience=SimpleNamespace(infer=lambda _: {'status': 'defined'}))
    assert cross.exact_context_item(row, adapter, list('abcde'))['model_effect'] == .1
    assert observed == [37]


def test_context_evaluation_passes_named_series_not_anonymous_records(monkeypatch, tmp_path):
    from semantic_retraining import unified_evaluation, hybrid_improvements_application
    from iscci_validation import behavior
    x = pd.DataFrame(np.ones((5, 1)), index=list('abcde'))
    item = pd.DataFrame([dict(zip(['Premise 1', 'Conclusion 1', 'Conclusion 2',
                                  'Distractor 1', 'Distractor 2'], list('abcde')))], index=[37])
    item['Participant Group'] = 'Distractor 1'
    keys = item.columns.tolist()
    item['task'] = 'context'
    monkeypatch.setattr(unified_evaluation, '_tasks', lambda _: {'context': item})
    monkeypatch.setattr(behavior, 'item_table', lambda *args: (item.copy(), keys))
    def predict(row, *args):
        assert isinstance(row, pd.Series) and row.name == 37
        return dict(model_effect=.1, prediction_status='defined')
    monkeypatch.setattr(cross, 'exact_context_item', predict)
    monkeypatch.setattr(hybrid_improvements_application, 'scorer_parity',
                        lambda *args: pd.DataFrame({'passed': [True]}))
    monkeypatch.setattr(cross, '_study', lambda: SimpleNamespace(done=lambda _: False,
                        budget=lambda: None, finish=lambda *args, **kwargs: None))
    cross.behavior_items(cross.InferenceAdapter(cross.Experience(x.values), 'actual'), x,
                         ['x']*5, tmp_path, dict(environment='x', family='D0',
                         variant='intact', draw=0, id='test'), -1, 'exact')


def test_rowwise_inference_is_batch_invariant_and_does_not_change_weights():
    from semantic_retraining.environment_interactions_recovery import RowwiseInference
    class BatchSensitive:
        def eval(self):
            return self
        def get_context_rep(self, support):
            return support.float() + (1e-4 if len(support) > 1 else 0)
        def get_ft_output(self, query, context):
            return (context[:, :1] + query + (1e-4 if len(query) > 1 else 0)).unsqueeze(-1)
    original = BatchSensitive()
    adapter = RowwiseInference(original)
    support = torch.arange(18).reshape(9, 2)
    query = torch.ones((9, 1), dtype=torch.long)
    context = adapter.get_context_rep(support)
    result = adapter.get_ft_output(query, context)
    reference = torch.cat([original.get_ft_output(query[i:i+1],
                        original.get_context_rep(support[i:i+1])) for i in range(9)])
    assert torch.equal(result, reference)
    assert torch.equal(torch.cat([adapter.get_ft_output(query[i:i+3], context[i:i+3])
                                 for i in range(0, 9, 3)]), result)
    assert adapter.wrapped is original
    assert adapter.get_context_rep(support[:0]).shape == (0, 2)


def _registry_fixture(monkeypatch, tmp_path):
    root = tmp_path/'root'; output = root/'artifacts'; report = root/'reports'
    output.mkdir(parents=True); report.mkdir()
    monkeypatch.setattr(study, 'ROOT', root)
    monkeypatch.setattr(study, 'OUTPUT', output)
    monkeypatch.setattr(study, 'REPORT', report)
    source = root/'source.py'; source.write_text('original')
    io.freeze(output/'source_registry.json', {'sources': {}})
    io.freeze(output/'dependency_registry.json', {'sources': {}, 'reports': {}})
    io.freeze(output/'code_registry.json', dict(files={str(source): io.sha(source)},
              source_registry_sha256=io.sha(output/'source_registry.json'),
              dependency_registry_sha256=io.sha(output/'dependency_registry.json')))
    result = output/'A/fit'; result.mkdir(parents=True)
    (result/'checkpoint.pt').write_bytes(b'unchanged weights')
    study.finish(result)
    return source, output, result


def test_recovery_snapshot_and_successor_preserve_original_registry_and_outputs(monkeypatch, tmp_path):
    from semantic_retraining import environment_interactions_recovery as recovery
    source, output, result = _registry_fixture(monkeypatch, tmp_path)
    original = io.sha(output/'code_registry.json')
    snapshot = recovery.snapshot()
    assert snapshot['retained_completed_output_hashes'][str(result/'checkpoint.pt')] == io.sha(result/'checkpoint.pt')
    source.write_text('audited successor')
    gate = dict(passed=True, validation_source_hashes={str(source): io.sha(source)})
    io.atomic_json(output/'preflight.json', gate)
    recovery.activate()
    study.verify()
    assert io.sha(output/'code_registry.json') == original
    assert study.active_code_registry_path() != output/'code_registry.json'
    assert study.freeze_code()['engineering_revision'] == recovery.REVISION
    registry = study.read(study.active_code_registry_path())
    assert Path(registry['validation_record_path']).exists()
    assert io.sha(Path(registry['validation_record_path'])) == registry['preflight_sha256']
    io.atomic_json(output/'preflight.json', dict(gate, stdout='later identical-source test run'))
    study.verify()
    (result/'checkpoint.pt').write_bytes(b'changed')
    with pytest.raises(ValueError):
        study.verify()


def test_recovery_requires_unchanged_snapshot_and_passed_current_preflight(monkeypatch, tmp_path):
    from semantic_retraining import environment_interactions_recovery as recovery
    source, output, _ = _registry_fixture(monkeypatch, tmp_path)
    recovery.snapshot()
    io.atomic_json(output/'preflight.json', {'passed': False})
    with pytest.raises(ValueError, match='preflight'):
        recovery.activate()
    io.atomic_json(output/'preflight.json', dict(passed=True,
                   validation_source_hashes={str(source): io.sha(source)}))
    source.write_text('unvalidated edit')
    with pytest.raises(ValueError):
        recovery.activate()


def test_preparation_source_hash_can_resolve_only_to_verified_archived_code(monkeypatch, tmp_path):
    from semantic_retraining import environment_interactions_recovery as recovery
    source, output, _ = _registry_fixture(monkeypatch, tmp_path)
    digest = io.sha(source)
    recovery.snapshot()
    source.write_text('audited successor')
    io.atomic_json(output/'preflight.json', dict(passed=True,
                   validation_source_hashes={str(source): io.sha(source)}))
    recovery.activate()
    study.verify_recorded_sources({str(source): digest})
    cross._verify({str(source): digest})
    data = output/'unregistered.csv'; data.write_text('changed data')
    with pytest.raises(ValueError):
        study.verify_recorded_sources({str(data): digest})
    with pytest.raises(ValueError):
        study.verify_recorded_sources({str(source): 'not the registered original'})
    source.write_text('unvalidated successor edit')
    with pytest.raises(ValueError):
        study.verify_recorded_sources({str(source): digest})


def test_successor_chain_preserves_previous_registry_and_archives(monkeypatch, tmp_path):
    from semantic_retraining import environment_interactions_recovery as recovery
    source, output, _ = _registry_fixture(monkeypatch, tmp_path)
    recovery.snapshot()
    io.atomic_json(output/'preflight.json', dict(passed=True,
                   validation_source_hashes={str(source): io.sha(source)}))
    recovery.activate()
    previous = study.active_code_registry_path(); digest = io.sha(previous)
    monkeypatch.setattr(recovery, 'REVISION', 'next_evaluation_repair')
    recovery.snapshot()
    source.write_text('second reviewed engineering change')
    io.atomic_json(output/'preflight.json', dict(passed=True,
                   validation_source_hashes={str(source): io.sha(source)}))
    recovery.activate()
    study.verify()
    current = study.read(study.active_code_registry_path())
    assert current['parent_active_registry_path'] == str(previous)
    assert current['parent_active_registry_sha256'] == io.sha(previous) == digest
