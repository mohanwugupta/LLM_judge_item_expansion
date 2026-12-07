"""Original 350-object environment, with explicit historical/corrected targets."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn, optim

from .training_adapter import TaskDataset, parse_output_ids

ORIGINAL_PROTOCOL = "isc-original-36-legacy-loader-v1"
CORRECTED_PROTOCOL = "isc-original-36-corrected-loader-v1"


def upstream_symbols(path, names):
    """Load selected unmodified definitions, without importing optional UI modules."""
    namespace = {
        "np": np,
        "pd": pd,
        "torch": torch,
        "nn": nn,
        "optim": optim,
        "utils": SimpleNamespace(set_torch_device=lambda: "cpu"),
        "set_torch_device": lambda: "cpu",
        "BCEMetric": lambda: None,
        "TPRMetric": lambda: None,
        "norm": np.linalg.norm,
    }
    tree = ast.parse(Path(path).read_text())
    definitions = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
    ]
    if {node.name for node in definitions} != set(names):
        raise ValueError("Required released definitions are unavailable")
    if any(
        isinstance(node, ast.FunctionDef) and node.decorator_list
        for node in definitions
    ):
        import numba

        namespace.update(njit=numba.njit, prange=numba.prange)
    exec(
        compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"),
        namespace,
    )
    return namespace


class OriginalDataset(TaskDataset):
    def exposure(self):
        record = super().exposure()
        record.update(
            pair_policy="unedited released row selection/order including empty legacy targets",
            target_policy=self.target_policy,
            auxiliary_tasks=[33, 34, 35],
            zero_target_patterns=sum(
                not self.values[obj, self.feature_tasks == task].any()
                for obj, task in self.pairs
            ),
        )
        return record


def original_dataset(source, corrected=False):
    source = Path(source)
    objects = pd.read_csv(source / "data/leuven_size.csv")
    names = objects["name"].tolist()
    if len(names) != 350 or len(set(names)) != 350 or "viger" in names:
        raise ValueError("Original ISC object ordering changed")
    index = {name: i for i, name in enumerate(names)}
    values = np.zeros((350, 2896), dtype=np.int8)
    tasks = np.full(2896, -1, dtype=np.int64)
    patterns = {name: [] for name in names}
    for line in (source / "data/leuven_rum_nozeroes.ex").read_text().splitlines():
        text, _ = line.split(" i: ", 1)
        name, context = text.split()[1].rsplit("C", 1)
        task = int(context) - 1
        if not 0 <= task < 33:
            raise ValueError("Unexpected original semantic pattern")
        full = parse_output_ids(line)
        if any(tasks[f] not in {-1, task} for f in full):
            raise ValueError(
                "A released semantic feature has multiple task assignments"
            )
        tasks[full] = task
        if name == "viger":
            continue
        if name not in index:
            raise ValueError("Unknown original object")
        selected = (
            full
            if corrected
            else [int(x) for x in line.split("t:")[1].strip().split()[:-1]]
        )
        values[index[name], selected] = 1
        patterns[name].append((index[name], task))
    category_map = {"bird": 0, "fish": 0, "mammal": 0, "reptile": 0, "instrument": 1}
    for obj, row in objects.iterrows():
        values[
            obj, 2542 if bool(int(row["size_for_animal_instrument_dataset"])) else 2541
        ] = 1
        values[obj, 2543 + category_map.get(row["category"], 2)] = 1
        values[obj, 2546 + obj] = 1
        patterns[row["name"]].extend([(obj, 33), (obj, 34), (obj, 35)])
    tasks[2541:2543], tasks[2543:2546], tasks[2546:] = 33, 34, 35
    if (tasks < 0).any():
        raise ValueError("Incomplete original feature-task inventory")
    features = [str(i) for i in range(2896)]
    dataset = OriginalDataset(
        pd.DataFrame(values, index=names, columns=features),
        dict(zip(features, map(int, tasks))),
        36,
    )
    dataset.pairs = np.asarray(
        [pair for name in names for pair in patterns[name]], dtype=np.int64
    )
    dataset.pairs.flags.writeable = False
    dataset.target_policy = (
        "corrected attached-semicolon targets"
        if corrected
        else "literal released last-token dropping; historical replication ONLY"
    )
    if len(dataset) != 7057:
        raise ValueError("Original training pattern count changed")
    return dataset
