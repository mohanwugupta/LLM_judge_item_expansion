from semantic_retraining.nova_pipeline import primary_jobs, training_phases


def test_primary_job_plan_is_paired_one_to_one_and_complete():
    jobs = primary_jobs(['human', 'v5', 'v6', 'v6_random', 'nova'], range(4))
    assert len(jobs['stage1']) == 20 and len(jobs['stage2']) == 40
    assert len(set(jobs['stage1'])) == 20 and len(set(jobs['stage2'])) == 40
    assert ('stage2', 'nova', 3, 1) in jobs['stage2']
    assert all(seed in range(4) and minimum in [1, 4] for _, _, seed, minimum in jobs['stage2'])


def test_all_source_seed0_and_scorer_gate_precede_remaining_seeds():
    phases = training_phases(['human', 'v5', 'v6', 'v6_random', 'nova'])
    assert [name for name, _ in phases] == ['seed0_stage1', 'seed0_stage2', 'smoke_gate', 'remaining_stage1', 'remaining_stage2']
    assert all(job[2] == 0 for _, jobs in phases[:2] for job in jobs)
    assert phases[2][1] == [('smoke', None, None, None)]
    assert all(job[2] in [1, 2, 3] for _, jobs in phases[3:] for job in jobs)
