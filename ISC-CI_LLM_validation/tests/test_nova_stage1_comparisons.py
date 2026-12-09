from semantic_retraining.nova_stage1_comparisons import matched_triplets


def test_triplets_require_all_three_original_objects_and_remap_without_synonyms():
    trials = [dict(tname='yes', head='a', O1='b', O2='c'), dict(tname='no', head='a', O1='b', O2='d')]
    variants = {'0': dict(label='original', indices={'a': 9, 'b': 5, 'c': 7, 'd': 10})}
    selected, mapping, excluded = matched_triplets(trials, variants, [5, 7, 9])
    assert [r['tname'] for r in selected['0']] == ['yes']
    assert mapping['0']['indices'] == {'a': 2, 'b': 0, 'c': 1}
    assert excluded[0]['item'] == 'no' and excluded[0]['missing_stimuli'] == ['d']
    assert variants['0']['indices']['a'] == 9
