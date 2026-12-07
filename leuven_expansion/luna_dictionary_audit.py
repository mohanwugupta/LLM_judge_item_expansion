"""Offline, evidence-only search for the original ISC feature dictionary."""

import csv
from pathlib import Path
import re


def match_applicability_columns(reference, source):
    """Return exact profile candidates, retaining ambiguity and missing cells.

    Rows are explicit object identities; columns are original IDs/source labels.
    NaN in source means unobserved, never a negative. Even a unique complete
    profile match is reconstruction evidence, not an explicit historical ID map.
    """
    import numpy as np

    if (not reference.index.is_unique or not source.index.is_unique
            or not reference.columns.is_unique or not source.columns.is_unique):
        raise ValueError("Unique object and feature identities required")
    if not np.isin(reference.to_numpy(), [0, 1]).all():
        raise ValueError("Reference must be binary")
    raw = source.to_numpy(dtype=float)
    if not np.isin(raw[~np.isnan(raw)], [0, 1]).all():
        raise ValueError("Source must be binary or explicitly missing")
    common = reference.index.intersection(source.index, sort=False)
    if not len(common):
        raise ValueError("No explicitly aligned objects")
    ref = reference.loc[common].to_numpy(dtype=np.uint8)
    raw = source.loc[common].to_numpy(dtype=float)
    hits = {fid: [] for fid in reference.columns}
    caches = {}
    for i, sid in enumerate(source.columns):
        known = ~np.isnan(raw[:, i])
        if not known.any() or not np.any(raw[known, i] == 1):
            continue
        mask = known.tobytes()
        if mask not in caches:
            patterns = np.packbits(ref[known].T, axis=1)
            lookup = {}
            for fid, pattern in zip(reference.columns, patterns):
                lookup.setdefault(pattern.tobytes(), []).append(fid)
            caches[mask] = lookup
        key = np.packbits(raw[known, i].astype(np.uint8)).tobytes()
        matches = caches[mask].get(key, [])
        for fid in matches:
            hits[fid].append((sid, int(known.sum()), len(matches)))
    result = {}
    for fid, candidates in hits.items():
        if not candidates:
            status = "unmatched"
        elif len(candidates) > 1 or candidates[0][2] > 1:
            status = "ambiguous"
        elif candidates[0][1] == len(reference):
            status = "unique_full_profile_candidate"
        else:
            status = "unique_partial_profile_candidate"
        result[fid] = dict(
            candidate_ids=[c[0] for c in candidates],
            matching_object_counts=[c[1] for c in candidates],
            status=status, historical_id_verified=False,
        )
    return result


def inspect_csv(path, *, slots):
    mapping = {}
    conflicts = set()
    count = 0
    with Path(path).open(newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        identity = next(
            (c for c in ("original_feature_id", "feature_id") if c in columns), None
        )
        text = next(
            (
                c
                for c in ("feature_text", "feature_description", "description")
                if c in columns
            ),
            None,
        )
        if identity and text:
            for row in reader:
                raw, value = row[identity], row[text].strip()
                if not raw.isdigit() or not 0 <= int(raw) < slots or not value:
                    continue
                fid = str(int(raw))
                count += 1
                if fid in mapping and mapping[fid] != value:
                    conflicts.add(fid)
                mapping[fid] = value
    return dict(
        columns=columns,
        explicit_id_text_rows=count,
        conflicting_ids=sorted(conflicts),
        candidate_mapping=mapping,
        complete_dictionary=len(mapping) == slots and not conflicts,
    )


def inspect_sources(source, expected_hashes, task):
    source = Path(source)
    examined = []
    candidates = []
    for path in sorted((source / "data").glob("*")):
        if path.suffix not in {".csv", ".ex", ".pkl"}:
            continue
        record = dict(path=str(path), sha256=task.sha(path), kind=path.suffix)
        if path.suffix == ".csv":
            record.update(inspect_csv(path, slots=2541))
            candidates.extend(
                dict(
                    source=str(path),
                    original_feature_id=k,
                    description=v,
                    verified=False,
                    evidence="explicit numeric ID and text; dataset identity still requires verification",
                )
                for k, v in record["candidate_mapping"].items()
            )
        elif path.suffix == ".ex":
            rows = 0
            ids = set()
            bad = 0
            with path.open() as file:
                for line in file:
                    rows += 1
                    match = re.search(r"\bt:\s*(.*?)\s*;\s*$", line)
                    if not match or any(not x.isdigit() for x in match[1].split()):
                        bad += 1
                    else:
                        ids.update(int(x) for x in match[1].split())
            record.update(
                rows=rows,
                numeric_output_ids=len(ids),
                non_numeric_rows=bad,
                descriptions_present=False,
            )
        else:
            # Only deserialize the hash-pinned, already trusted original release.
            relative = str(path.relative_to(source))
            if expected_hashes.get(relative) == record["sha256"]:
                import pickle
                import numpy as np

                with path.open("rb") as file:
                    value = pickle.load(file)
                record.update(
                    python_type=type(value).__name__,
                    entries=len(value),
                    entry_types=sorted({type(x).__name__ for x in value}),
                    numeric_arrays_only=all(
                        isinstance(x, np.ndarray) and x.dtype.kind in "biuf"
                        for x in value
                    ),
                    entry_shapes=[
                        list(x.shape) if isinstance(x, np.ndarray) else None
                        for x in value
                    ],
                )
            else:
                record["inspection"] = (
                    "not deserialized: no matching trusted source hash"
                )
        examined.append(record)
    return examined, candidates
