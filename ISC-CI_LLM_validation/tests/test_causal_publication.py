from pathlib import Path
from semantic_retraining.causal_publication import include_member, direct_report


def test_publish_final_checkpoints_and_resume_states_not_intermediate_caches():
    prefix='artifacts/causal_environments_20261210_v1/'
    assert include_member(Path(prefix+'models/B1_ISC_seed0/epoch_040/model.pt'))
    assert include_member(Path(prefix+'models/B1_ISC_seed0/epoch_040/resume.pt'))
    assert include_member(Path(prefix+'models/A0_context_seed0/epoch_0400/training_state.pt'))
    assert not include_member(Path(prefix+'models/A0_context_seed0/epoch_0100/training_state.pt'))
    assert not include_member(Path(prefix+'models/B1_ISC_seed0/epoch_001/model.pt'))
    assert not include_member(Path(prefix+'coordinator_pid.json'))
    assert not include_member(Path(prefix+'logs/run.log'))
    assert not include_member(Path(prefix+'.env'))
    assert not include_member(Path('artifacts/another_study/model.pt'))


def test_direct_reports_keep_figures_and_summary_tables_not_large_item_caches():
    assert direct_report(Path('EXPERIMENT_A_RESULTS.md'))
    assert direct_report(Path('paired_hierarchical_contrasts.csv'))
    assert direct_report(Path('figures/environment_mechanism.png'))
    assert not direct_report(Path('all_items.csv.gz'))
    assert not direct_report(Path('neural/A0/items.csv.gz'))
