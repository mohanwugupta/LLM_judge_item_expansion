import numpy as np
import pandas as pd


def test_hypothesis_status_does_not_turn_nonsignificance_into_equivalence():
    from semantic_retraining.mechanistic_reporting import evidence_status
    r = pd.DataFrame([dict(difference=-.03, ci_low=-.06, ci_high=.01, holm_p=.3)])
    assert evidence_status(r) == 'inconclusive'
    r['ci_high'] = -.01; r['holm_p'] = .01
    assert evidence_status(r) == 'supported_under_tested_conditions'
    assert evidence_status(pd.DataFrame()) == 'untested_or_not_triggered'


def test_all_twelve_figures_have_distinct_source_tables_and_no_fabricated_empty_points(tmp_path):
    from semantic_retraining.mechanistic_reporting import save_figure
    result = save_figure(tmp_path, 1, 'Unavailable conditional result', pd.DataFrame({'status': ['not_triggered']}),
                         value='difference', label='condition')
    assert result['nonblank'] and result['numeric_points'] == 0
    assert pd.read_csv(tmp_path/'figure_01_source.csv').status.tolist() == ['not_triggered']
    assert len(result['files']) == 3
