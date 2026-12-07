"""One documented10-epoch alternative to the released comparison loader's30."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import chdir
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .isc_paper import SOURCE, OUTPUT, SEED, seed_all, source_modules, verify
from .original_isc import upstream_symbols
from .provenance import atomic_json, run_lock
from .inventory import sha256

DIRECTORY = OUTPUT / "comparison_declared10"


def job(seed):
    verify()
    analysis, data, models = source_modules()
    functions = upstream_symbols(
        SOURCE / "data.py",
        [
            "load_leuven",
            "make_ohe",
            "make_input_comparison",
            "make_training_data_comparison",
        ],
    )
    with chdir(SOURCE):
        x, y = functions["make_training_data_comparison"](device="cpu")
        indices = [
            data.get_item_indices_by_category_and_size(c, size)
            for c in [["bird", "fish", "mammal", "reptile"], ["instrument"]]
            for size in ["small", "large"]
        ]
    directory = DIRECTORY / f"seed_{seed}"
    with run_lock(directory):
        seed_all(SEED + seed)
        model = models.ISCModel(
            device="cpu",
            num_objects=700,
            num_hub_hidden_units=64,
            num_context_dependent_hidden_units=128,
            biases=False,
        )
        model.train(x, y, epochs=10, batch_size=64)
        torch.save(model.state_dict(), directory / "checkpoint.pt")
        with torch.no_grad():
            rep = model.get_context_dependent_reps()[-3]
        a, b = analysis.cosine_splithalf_paired(
            *(rep[i] for i in indices), *(rep[i + 350] for i in indices), n_sims=10000
        )
        np.savez_compressed(directory / "angles.npz", within=a, across=b)
        record = dict(
            seed=seed,
            epochs=10,
            within=float(a.mean()),
            across=float(b.mean()),
            directional_p=float((a - b > 0).mean()),
            outputs={n: sha256(directory / n) for n in ["checkpoint.pt", "angles.npz"]},
        )
        atomic_json(directory / "complete.json", record)
        print(f"Declared10 comparison seed{seed} complete", flush=True)
        return record


def main():
    DIRECTORY.mkdir(exist_ok=True)
    protocol = dict(
        source_sha256=sha256(Path(__file__)),
        epochs=10,
        seeds=list(range(10)),
        seed_offset=SEED,
        why="Simulations.ipynb cell0 declares10; cell15 omits it and loader defaults30",
        policy="Separate source-grounded diagnostic; do not replace primary30-epoch outputs",
    )
    atomic_json(DIRECTORY / "protocol.json", protocol)
    with ProcessPoolExecutor(
        max_workers=4, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        records = list(pool.map(job, range(10)))
    atomic_json(DIRECTORY / "summary.json", records)
    pd.DataFrame(
        [{k: v for k, v in r.items() if k != "outputs"} for r in records]
    ).to_csv(DIRECTORY / "summary.csv", index=False)


if __name__ == "__main__":
    main()
