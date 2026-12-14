# RED/GREEN Evidence

Reference 1cf236d8f3b02710b29d891a09b840e0de352468. [Frozen configuration](../../configs/functional_predictive_foundations.json). Historical artifacts unchanged; four paired neural seeds are not four environments. No paid calls, new labels, human responses or encoder/context training.

Observed RED executions before their implementations: math6missing-module failures; controller4; prediction3; external3; validation4; statistics3; gates3. Later targeted RED checks: weighted conditional moments1TypeError; independent-coverage1ImportError; workbook sentinel1ImportError; item-risk bootstrap1ImportError. The original native replay then exposed ISCModel.eval()->train(False) incompatibility; fixed by explicit nn.Module mode switching without changing source scientific code. A test-fixture missing import was repaired without weakening assertions. Raw initial math RED log is archived; other RED outputs were observed in the implementation tool transcript and summarized here, not fabricated as raw logs.

A broad `pytest tests -k functional` attempt collected unrelated legacy consolidation modules and stopped with seven collection errors (missing nltk/pyarrow). No legacy tests or code were weakened. The required regression below is the previous matched mechanistic suite plus all new functional tests, not a claim that every historical test in the repository ran.

Final source-bound regression:

```text
........................................................................ [ 16%]
........................................................................ [ 33%]
........................................................................ [ 49%]
........................................................................ [ 66%]
........................................................................ [ 82%]
........................................................................ [ 99%]
..                                                                       [100%]
=============================== warnings summary ===============================
ISC-CI_LLM_validation/tests/test_hybrid_improvements_pipeline.py::test_adapter_parity_uses_original_helper_not_native_architecture_constructor
  /Users/mg9965/Library/CloudStorage/Box-Box/ResearchProjects/FalseMemoryISC-CI/LLM_judge_item_expansion/ISC-CI_LLM_validation/upstream/IntegratedSemanticsControlContextInference/analysis.py:48: SettingWithCopyWarning: 
  A value is trying to be set on a copy of a slice from a DataFrame.
  Try using .loc[row_indexer,col_indexer] = value instead
  
  See the caveats in the documentation: https://pandas.pydata.org/pandas-docs/stable/user_guide/indexing.html#returning-a-view-versus-a-copy
    single_premise_arguments["ISC-CI"] = (

ISC-CI_LLM_validation/tests/test_hybrid_improvements_pipeline.py::test_adapter_parity_uses_original_helper_not_native_architecture_constructor
  /Users/mg9965/Library/CloudStorage/Box-Box/ResearchProjects/FalseMemoryISC-CI/LLM_judge_item_expansion/ISC-CI_LLM_validation/upstream/IntegratedSemanticsControlContextInference/analysis.py:71: SettingWithCopyWarning: 
  A value is trying to be set on a copy of a slice from a DataFrame.
  Try using .loc[row_indexer,col_indexer] = value instead
  
  See the caveats in the documentation: https://pandas.pydata.org/pandas-docs/stable/user_guide/indexing.html#returning-a-view-versus-a-copy
    two_premise_arugments["ISC-CI"] = (

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
434 passed, 2 warnings in 48.56s


```

Tests cover native byte-exact prediction/checkpoint preservation, same-width frozen readouts, resume-prefix parity, target masks, crossed uncertainty, error identities, matching, train-query isolation, prediction freezes, source/coverage gates and report interpretation. Reproduce: `.venv/bin/python ISC-CI_LLM_validation/run_functional_predictive_foundations.py --stage preflight`.
