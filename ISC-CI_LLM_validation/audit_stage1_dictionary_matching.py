"""Recover feature-name candidates by exact applicability, without editing inputs."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from leuven_expansion.luna_dictionary_audit import match_applicability_columns
from semantic_retraining.original_isc import original_dataset

CATEGORIES = dict(Birds="bird", Clothing="clothing", Fish="fish", Fruit="fruit",
                  Insects="insect", KitchenUtensils="kitchen", Mammals="mammal",
                  MusicalInstruments="instrument", Reptiles="reptile", Tools="tool",
                  Vegetables="vegetable", Vehicles="vehicle", Weapons="weapon")


def normalized_name(text):
    return " ".join(str(text).replace("_", " ").casefold().split())


def load_leuven_profiles(archive, metadata, minimum_votes=None):
    import xlrd

    lookup = {(r.category, normalized_name(r['name'])): i for i, r in metadata.iterrows()}
    if len(lookup) != len(metadata):
        raise ValueError("Original identities are not unique after normalization")
    values, seen, conflicts, catalog = {}, set(), set(), {}
    matched_objects = set()
    skipped_columns = []
    with zipfile.ZipFile(archive) as z:
        for title, category in CATEGORIES.items():
            suffix = "exemplar" + title + "DiagonalMatrices.xls"
            paths = [n for n in z.namelist() if '/TypeI_' in n and n.endswith(suffix)]
            if len(paths) != 1:
                raise ValueError("Missing or duplicate source workbook: " + suffix)
            name = paths[0]
            book = xlrd.open_workbook(file_contents=z.read(name))
            raters = [s for s in book.sheets() if s.name.startswith('participant ')]
            sheet = book.sheet_by_name('sum')
            if not raters:
                raise ValueError("No participant sheets")
            counts = Counter(normalized_name(sheet.cell_value(0, j)) for j in range(3, sheet.ncols))
            columns = {}
            for j in range(3, sheet.ncols):
                raw_name = str(sheet.cell_value(0, j))
                key = (category, normalized_name(raw_name))
                if counts[key[1]] != 1 or key not in lookup:
                    skipped_columns.append(dict(workbook=name, raw_name=raw_name,
                                                reason='ambiguous_or_unmatched_object'))
                    continue
                columns[j] = lookup[key]
                matched_objects.add(lookup[key])
            for row in range(2, sheet.nrows):
                dutch, english = str(sheet.cell_value(row, 0)).strip(), str(sheet.cell_value(row, 1)).strip()
                key = 'RF' + hashlib.sha256(json.dumps([dutch, english], ensure_ascii=True).encode()).hexdigest()
                if key not in values:
                    values[key] = np.full(len(metadata), np.nan)
                    catalog[key] = dict(english=english, dutch=dutch, sources=[])
                catalog[key]['sources'].append(dict(workbook=name, excel_row=row + 1))
                for col, obj in columns.items():
                    votes = sheet.cell_value(row, col)
                    if (not isinstance(votes, (int, float))
                            or not 0 <= votes <= len(raters) or votes != int(votes)):
                        continue
                    value = int(votes > len(raters) / 2) if minimum_votes is None else int(votes >= minimum_votes)
                    cell = (key, obj)
                    if cell in conflicts:
                        continue
                    if cell in seen and values[key][obj] != value:
                        values[key][obj] = np.nan
                        conflicts.add(cell)
                    else:
                        values[key][obj] = value
                        seen.add(cell)
    return pd.DataFrame(values, index=metadata['name']), catalog, dict(
        exact_named_object_matches=len(matched_objects),
        unmatched_original_objects=[metadata.iloc[i]['name'] for i in range(len(metadata)) if i not in matched_objects],
        skipped_source_columns=skipped_columns,
        conflicting_duplicate_cells=len(conflicts),
        unobserved_cells='NaN; never zero-filled',
        binary_rule=('more than half of participant sheets; sum sheet is not a rater'
                     if minimum_votes is None else f'forensic hypothesis: votes >= {minimum_votes}'),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dependency-dir', type=Path)
    parser.add_argument('--minimum-votes', type=int, choices=[1,2,3,4],
                        help='Forensic comparison only; default is the paper majority rule')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.dependency_dir:
        sys.path.insert(0, str(args.dependency_dir))
    source = ROOT / 'ISC-CI_LLM_validation/upstream/IntegratedSemanticsControl'
    archive = ROOT / 'ISC-CI_LLM_validation/upstream/BRM2008_LeuvenConceptData.zip'
    if args.output_dir.exists():
        raise ValueError('Use a new output directory; no old audit is overwritten')
    metadata = pd.read_csv(source / 'data/leuven_size.csv')
    dataset = original_dataset(source, corrected=True)
    assert metadata['name'].tolist() == dataset.object_ids
    reference = pd.DataFrame(dataset.values[:, :2541], index=dataset.object_ids,
                             columns=list(map(str, range(2541))))
    raw, catalog, coverage = load_leuven_profiles(archive, metadata, args.minimum_votes)
    matches = match_applicability_columns(reference, raw)
    rows = []
    for fid, match in matches.items():
        candidates = [dict(source_id=sid, **catalog[sid], matched_objects=n)
                      for sid, n in zip(match['candidate_ids'], match['matching_object_counts'])]
        rows.append(dict(original_feature_id=int(fid), original_task_id=int(dataset.feature_tasks[int(fid)]),
                         status=match['status'], candidate_count=len(candidates),
                         candidate_descriptions=json.dumps(candidates, ensure_ascii=True),
                         historical_id_verified=False))
    args.output_dir.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(args.output_dir/'feature_name_candidates.csv', index=False)
    counts = dict(Counter(r['status'] for r in rows))
    result = dict(status_counts=counts, original_features=2541, raw_feature_keys=len(catalog),
                  **coverage, complete_historical_dictionary=False, paid_model_calls=0,
                  input_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in [archive, source/'data/leuven_rum_nozeroes.ex',
                                          source/'data/leuven_size.csv']})
    (args.output_dir/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['skipped_source_columns','input_hashes']}, indent=2))


if __name__ == '__main__':
    main()
