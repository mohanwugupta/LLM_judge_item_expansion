from semantic_retraining.v6_training_evaluation import historical_label,primary_pairs


def test_historical_labels_separate_cutoffs_without_duplication_of_released_reference():
    assert historical_label('human',4)=='historical_human_min4'
    assert historical_label('human',1)=='historical_human_min1'
    assert historical_label('released',4)=='released'
    assert historical_label('original_reconstructed',1)=='original_reconstructed'


def test_primary_contrasts_are_matched_and_include_completion_density_and_cutoff():
    pairs=primary_pairs()
    assert ('v6_k10_min4','v5_nli_min4') in pairs
    assert ('v6_k10_min1','v6_k10_random_min1') in pairs
    assert ('v6_k10_min1','v6_k10_min4') in pairs
    assert ('v6_k10_min4','historical_human_min4') in pairs
    assert ('v6_k10_min1','historical_v3_1_B_min1') in pairs
    assert len(pairs)==len(set(pairs))
