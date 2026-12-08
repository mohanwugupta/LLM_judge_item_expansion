"""Worst-case outcome bounds for the explicitly incomplete feature-first pilot."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from . import v6_followup as study


def recall_bounds(frame, neighborhood):
    positive = frame.final_status.eq('positive')
    unknown = frame.final_status.isin(['uncertain', 'missing'])
    retained = frame.source_positive | frame[neighborhood]
    total = float((frame.weight * positive).sum())
    numerator = float((frame.weight * positive * retained).sum())
    inside = float((frame.weight * unknown * retained).sum())
    outside = float((frame.weight * unknown * ~retained).sum())
    return dict(neighborhood=neighborhood, known_positive_recall=numerator/total if total else np.nan,
        all_unknown_outcomes_lower=numerator/(total+outside) if total+outside else np.nan,
        all_unknown_outcomes_upper=(numerator+inside)/(total+inside) if total+inside else np.nan,
        weighted_known_positives=total, weighted_unresolved_inside=inside, weighted_unresolved_outside=outside)


def run():
    directory = study.REPORT / 'experiment7_missingness_sensitivity'
    if study.complete(directory): return
    source = study.OUTPUT / 'feature_first_collection/main_predictions.csv.gz'
    main = pd.read_csv(source)
    plan = study.REPORT / 'experiment7_plan_only/sampled_association_regions.csv.gz'
    frame = main.merge(pd.read_csv(plan), on=['feature_id', 'object_id'], validate='one_to_one')
    frame['weight'] = 1/frame.inclusion_probability
    bounds = pd.DataFrame([recall_bounds(frame, k) for k in ['k10', 'k20']])
    bounds.to_csv(directory / 'unknown_outcome_recall_bounds.csv', index=False)
    main[main.final_status.eq('missing')].to_csv(directory / 'missing_cells.csv', index=False)
    (directory / 'RESULTS.md').write_text('# Pilot Unknown-Outcome Sensitivity\n\n' + bounds.to_markdown(index=False) + '\n\n'
        'Known-positive recall is conditional on explicit positive responses, not verified total recall. '
        'Worst-case bounds allow every uncertain/missing outcome to take either binary value; these are outcome-sensitivity bounds, not sampling confidence intervals. '
        'The separate stratified feature-cluster intervals address sampling conditional on known judgments. '
        'Neither analysis supplies independent human ground truth. Six failed batches/300 cells remain missing after bounded network attempts; no extra requests, matrix edits or model fits.\n')
    study.save_manifest(directory, [source, plan, Path(__file__)])


if __name__ == '__main__':
    run()
