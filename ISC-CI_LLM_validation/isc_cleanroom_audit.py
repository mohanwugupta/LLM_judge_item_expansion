"""Direct-import ISC notebook execution and adapter parity, isolated from old outputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "upstream/IntegratedSemanticsControl"
OUTPUT = ROOT / "artifacts/isc_cleanroom_20261122_v2"
SEED = 20261122


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def file_hashes(folder):
    return {
        str(p.relative_to(folder)): sha(p)
        for p in sorted(Path(folder).rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def compatibility_cell(source):
    return source.replace("device='mps'", "device='cpu'")


def prepare():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        source_sha256=file_hashes(SOURCE),
        runner_sha256=sha(__file__),
        seed=SEED,
        literal_fallback_policy="Allow original fallback only in disposable literal checkout",
        replay_policy="Direct original imports; map checkpoint storage to CPU; explicit MPS constructor CPU; pandas1 numeric mean compatibility",
        historical_environment_known=False,
        alternate_feature_training=False,
    )
    path = OUTPUT / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("Audit protocol changed; choose a new version")
    save(path, protocol)
    for case in ["literal", "cpu_replay"]:
        destination = OUTPUT / case / "release"
        if not destination.exists():
            shutil.copytree(
                SOURCE, destination, ignore=shutil.ignore_patterns("__pycache__")
            )
        elif not (OUTPUT / case / "execution_started.json").exists():
            if file_hashes(destination) != protocol["source_sha256"]:
                raise ValueError(f"Unverified release copy: {case}")
    freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        capture_output=True,
        text=True,
        check=True,
    )
    save(
        OUTPUT / "environment.json",
        dict(
            executable=sys.executable,
            prefix=sys.prefix,
            base_prefix=sys.base_prefix,
            isolated=sys.flags.isolated,
            sys_path=sys.path,
            requirements=freeze.stdout.splitlines(),
        ),
    )


def verify():
    protocol = json.loads((OUTPUT / "protocol.json").read_text())
    if protocol["source_sha256"] != file_hashes(SOURCE) or protocol[
        "runner_sha256"
    ] != sha(__file__):
        raise ValueError("Clean-room inputs changed")
    return protocol


def observers(index, destination):
    folder = str(destination)
    if index in [6, 11, 13, 16, 19]:
        names = {
            6: ["independent_correlations", "dependent_correlations"],
            11: ["within_corrs", "across_corrs"],
            13: ["within_angles", "across_angles"],
            16: ["within_angles", "across_angles"],
            19: ["correlation", "null_correlations"],
        }[index]
        arguments = ", ".join(f"{name}={name}" for name in names)
        return (
            f"np.savez_compressed({folder!r}+'/cell_{index}_arrays.npz', {arguments})"
        )
    if index == 1:
        return (
            f"np.savez_compressed({folder!r}+'/original_representations.npz', "
            "hub=context_independent_reps, task=task_context_reps, dependent=context_dependent_reps)\n"
            f"import json as _audit_json\nopen({folder!r}+'/import_paths.json','w').write(_audit_json.dumps("
            "{m:__import__(m).__file__ for m in ['models','data','analysis','utils']},indent=2))"
        )
    if index == 25:
        return (
            f"pd.concat([pd.DataFrame(v).assign(kind=k,seed=i) for k,vs in "
            f"[('blocked',angles_blocked),('interleaved',angles_interleaved)] for i,v in enumerate(vs)]).to_csv({folder!r}+'/a5_curves.csv',index=False)"
        )
    if index in [28, 29]:
        return (
            f"error_data.to_csv({folder!r}+'/cell_{index}_generated.csv',index=False)"
        )
    return ""


def notebook(case):
    verify()
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager

    folder = OUTPUT / case
    if (folder / "execution_summary.json").exists():
        raise ValueError("Completed notebook audit is immutable; inspect saved outputs")
    release = folder / "release"
    before = file_hashes(release)
    save(folder / "execution_started.json", dict(before=before, seed=SEED))
    kernel_parent = OUTPUT / "kernels"
    kernel = kernel_parent / "isc-cleanroom"
    save(
        kernel / "kernel.json",
        dict(
            argv=[
                sys.executable,
                "-I",
                "-m",
                "ipykernel_launcher",
                "-f",
                "{connection_file}",
            ],
            display_name="Isolated original ISC",
            language="python",
        ),
    )
    raw = nbformat.read(release / "Simulations.ipynb", as_version=4)
    prelude = f"""import os, sys, torch, numpy as np, numba
sys.path.insert(0, {str(release)!r})
torch.set_num_threads(1)
torch.manual_seed({SEED})
np.random.seed({SEED})
numba.set_num_threads(1)
@numba.njit
def _audit_seed_numba(s):
    np.random.seed(s)
_audit_seed_numba({SEED})
"""
    if case == "cpu_replay":
        prelude += """import pandas as pd
import utils
utils.set_torch_device = lambda: torch.device('cpu')
_audit_original_load = torch.load
def _audit_cpu_load(*args, **kwargs):
    kwargs.setdefault('map_location', 'cpu')
    return _audit_original_load(*args, **kwargs)
torch.load = _audit_cpu_load
from pandas.core.groupby.generic import DataFrameGroupBy
_audit_original_mean = DataFrameGroupBy.mean
def _audit_numeric_mean(self, *args, **kwargs):
    if not args:
        kwargs.setdefault('numeric_only', True)
    return _audit_original_mean(self, *args, **kwargs)
DataFrameGroupBy.mean = _audit_numeric_mean
"""
    cells = [nbformat.v4.new_code_cell(prelude, metadata={"audit_prelude": True})]
    changes = []
    for i, cell in enumerate(raw.cells):
        cell = dict(cell)
        cell["metadata"] = dict(cell.get("metadata", {}), original_cell=i)
        if cell["cell_type"] == "code":
            cell["outputs"], cell["execution_count"] = [], None
            old = cell["source"]
            cell["source"] = compatibility_cell(old) if case == "cpu_replay" else old
            if old != cell["source"]:
                changes.append(dict(cell=i, before=old, after=cell["source"]))
        cells.append(nbformat.from_dict(cell))
        observe = observers(i, folder) if cell["cell_type"] == "code" else ""
        if observe:
            cells.append(
                nbformat.v4.new_code_cell(observe, metadata={"audit_observer_after": i})
            )
    run = nbformat.v4.new_notebook(cells=cells)
    save(
        folder / "compatibility_changes.json",
        dict(case=case, prelude=prelude, scientific_cell_changes=changes),
    )
    manager = KernelManager(
        kernel_name="isc-cleanroom",
        kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_parent)]),
    )

    def completed(cell, cell_index, **kwargs):
        if "original_cell" in cell.metadata and cell.cell_type == "code":
            print(
                f"{case}: original cell {cell.metadata.original_cell} finished",
                flush=True,
            )

    client = NotebookClient(
        run,
        km=manager,
        timeout=1800,
        allow_errors=case == "cpu_replay",
        resources={"metadata": {"path": str(release)}},
        on_cell_executed=completed,
    )
    started = time.monotonic()
    failure = None
    try:
        client.execute(cwd=str(release))
    except Exception as error:
        failure = dict(type=type(error).__name__, message=str(error))
    finally:
        nbformat.write(run, folder / "executed.ipynb")
    errors, streams = [], []
    executed = []
    for cell in run.cells:
        if cell.cell_type != "code":
            continue
        index = cell.metadata.get(
            "original_cell", cell.metadata.get("audit_observer_after", "prelude")
        )
        if cell.execution_count is not None and "original_cell" in cell.metadata:
            executed.append(index)
        for block in cell.outputs:
            if block.output_type == "error":
                errors.append(dict(cell=index, name=block.ename, value=block.evalue))
            elif block.output_type == "stream":
                streams.append(dict(cell=index, name=block.name, text=block.text))
    after = file_hashes(release)
    changed = [p for p, h in before.items() if after.get(p) != h]
    scientific_changes = [p for p in changed if not p.startswith("models/")]
    if scientific_changes:
        raise ValueError(f"Original scientific code/data mutated: {scientific_changes}")
    save(folder / "stdout.json", streams)
    save(
        folder / "execution_summary.json",
        dict(
            case=case,
            elapsed=time.monotonic() - started,
            executed_original_cells=executed,
            errors=errors,
            terminal_failure=failure,
            changed_model_files=changed,
            scientific_code_and_data_unchanged=True,
            kernel_executable=sys.executable,
        ),
    )
    print(
        json.dumps(
            dict(
                case=case,
                errors=errors,
                changed_model_files=len(changed),
                failure=failure,
            ),
            indent=2,
        ),
        flush=True,
    )


def parity():
    """Only this diagnostic imports our adapter; notebook runs never do."""
    verify()
    import numpy as np
    import torch
    import importlib

    torch.set_num_threads(1)
    source = OUTPUT / "cpu_replay/release"
    sys.path.insert(0, str(source))
    os.chdir(source)
    models = importlib.import_module("models")
    data = importlib.import_module("data")
    direct_x, direct_y = data.make_training_data(device="cpu")
    comparison_x, comparison_y = data.make_training_data_comparison(device="cpu")
    sys.path.append(str(ROOT))
    from semantic_retraining.original_isc import upstream_symbols, original_dataset
    from semantic_retraining.native_isc import original_patterns
    from semantic_retraining.isc_paper import source_modules

    ast_x, ast_y, _ = original_patterns()
    adapter = original_dataset(source)
    adapted_x = adapter.inputs(np.arange(len(adapter)))
    adapted_y = adapter.targets(np.arange(len(adapter)))
    print("Loaded direct and adapter targets", flush=True)
    comparisons = {}

    def equal(name, a, b):
        error = float((a - b).abs().max())
        comparisons[name] = dict(
            exact=bool(torch.equal(a, b)), max_absolute_error=error
        )
        if not torch.equal(a, b):
            raise ValueError(f"Parity failed: {name}, error {error}")

    for name, values in [("AST", (ast_x, ast_y)), ("adapter", (adapted_x, adapted_y))]:
        x, y = values
        for j in range(2):
            equal(f"{name}_input_{j}", direct_x[j], x[j])
        equal(f"{name}_targets", direct_y, y)
    funcs = upstream_symbols(
        source / "data.py",
        [
            "load_leuven",
            "make_ohe",
            "make_input_comparison",
            "make_training_data_comparison",
        ],
    )
    cx, cy = funcs["make_training_data_comparison"](device="cpu")
    for j in range(2):
        equal(f"comparison_input_{j}", comparison_x[j], cx[j])
    equal("comparison_targets", comparison_y, cy)
    _, _, ast_models = source_modules()
    for comparison in [False, True]:
        seed = 101
        torch.manual_seed(seed)
        left = models.ISCModel(
            device="cpu", num_objects=700 if comparison else 350, biases=not comparison
        )
        torch.manual_seed(seed)
        right = ast_models.ISCModel(
            device="cpu", num_objects=700 if comparison else 350, biases=not comparison
        )
        x, y = (comparison_x, comparison_y) if comparison else (direct_x, direct_y)
        prefix = "comparison" if comparison else "main"
        for n, v in left.state_dict().items():
            equal(f"{prefix}_initial_{n}", v, right.state_dict()[n])
        for step in range(3):
            idx = np.random.default_rng(900 + step).permutation(len(y))[:64]
            batches = [v[idx] for v in x]
            for model in [left, right]:
                model.optimizer.zero_grad()
            a, b = left(batches, take_sigmoid=False), right(batches, take_sigmoid=False)
            equal(f"{prefix}_step{step}_logits", a, b)
            la, lb = left.loss_fn(a, y[idx]), right.loss_fn(b, y[idx])
            equal(f"{prefix}_step{step}_loss", la, lb)
            la.backward()
            lb.backward()
            for (n, p), (n2, q) in zip(
                left.named_parameters(), right.named_parameters()
            ):
                assert n == n2
                equal(f"{prefix}_step{step}_gradient_{n}", p.grad, q.grad)
            left.optimizer.step()
            right.optimizer.step()
            for n, v in left.state_dict().items():
                equal(f"{prefix}_step{step}_updated_{n}", v, right.state_dict()[n])
            for parameter_index, (p, q) in enumerate(
                zip(left.parameters(), right.parameters())
            ):
                for name in left.optimizer.state[p]:
                    equal(
                        f"{prefix}_step{step}_Adam_{parameter_index}_{name}",
                        left.optimizer.state[p][name],
                        right.optimizer.state[q][name],
                    )
        np.random.seed(999)
        left.train(x, y, epochs=1, batch_size=64)
        np.random.seed(999)
        right.train(x, y, epochs=1, batch_size=64)
        for n, v in left.state_dict().items():
            equal(f"{prefix}_one_epoch_{n}", v, right.state_dict()[n])
    save(
        OUTPUT / "parity.json",
        dict(
            passed=True,
            checks=comparisons,
            checks_count=len(comparisons),
            data_shape=list(direct_y.shape),
            comparison_shape=list(comparison_y.shape),
            direct_modules={
                m: sys.modules[m].__file__
                for m in ["models", "data", "analysis", "utils"]
            },
        ),
    )
    print("Direct-import/adapter parity: exact", flush=True)


def fresh():
    verify()
    import torch
    import numpy as np
    import importlib
    import numba

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    numba.set_num_threads(1)
    source = OUTPUT / "cpu_replay/release"
    sys.path.insert(0, str(source))
    os.chdir(source)
    import utils

    utils.set_torch_device = lambda: torch.device("cpu")
    models = importlib.import_module("models")
    data = importlib.import_module("data")
    analysis = importlib.import_module("analysis")
    folder = OUTPUT / "fresh"
    folder.mkdir(exist_ok=True)
    if (folder / "complete.json").exists():
        raise ValueError("Fresh clean-room run already complete")
    original_save = torch.save

    def logged_save(value, path, *args, **kwargs):
        result = original_save(value, path, *args, **kwargs)
        print(f"Fresh original loader saved {Path(path).name}", flush=True)
        return result

    torch.save = logged_save
    save(
        folder / "started.json",
        dict(
            seed=SEED,
            seed_policy="one sequential global stream, as original loaders",
            epochs=30,
        ),
    )
    base = models.load_isc_models(
        10,
        retrain_models=True,
        num_training_epochs=30,
        model_path=str(folder),
        device="cpu",
    )
    comparison = models.load_comparison_models(
        10,
        retrain_models=True,
        num_training_epochs=30,
        model_path=str(folder),
        device="cpu",
    )
    features = data.load_feature_reps()
    feature_sim = analysis.calculate_similarity_matrix(features, method="correlation")
    contexts, objects, lengths = analysis.filter_nan_similarity(
        features[:-1], feature_sim[:-1]
    )
    hubs, independent, dependent = [], [], []
    for model in base:
        h = model.get_context_independent_reps()
        hubs.append(h)
        independent.append(analysis.calculate_similarity_matrix(h))
        dependent.append(
            analysis.calculate_similarity_matrix(model.get_context_dependent_reps())
        )
    a, b = analysis.fast_rsa_bootstrap(
        feature_sim[contexts],
        np.repeat(np.mean(independent, axis=0)[None, :], len(contexts), axis=0),
        np.mean(dependent, axis=0)[contexts],
        objects,
        lengths,
        n_sims=10000,
    )
    np.savez_compressed(
        folder / "rsa_and_hubs.npz", independent=a, dependent=b, hubs=hubs
    )
    indices = [
        data.get_item_indices_by_category_and_size(c, s)
        for c in [["bird", "fish", "mammal", "reptile"], ["instrument"]]
        for s in ["small", "large"]
    ]
    controls = []
    for i, model in enumerate(comparison):
        reps = model.get_context_dependent_reps()[33]
        within, across = analysis.cosine_splithalf_paired(
            *(reps[j] for j in indices), *(reps[j + 350] for j in indices), n_sims=10000
        )
        np.savez_compressed(
            folder / f"comparison_{i}_angles.npz", within=within, across=across
        )
        controls.append(
            dict(
                model=i,
                within=float(within.mean()),
                across=float(across.mean()),
                tail=float((within > across).mean()),
            )
        )
    save(
        folder / "complete.json",
        dict(
            models=20,
            original_code_unchanged=True,
            independent_r=float(a.mean()),
            dependent_r=float(b.mean()),
            comparison=controls,
            outputs=file_hashes(folder),
        ),
    )
    print("Original direct-loader fresh run complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["prepare", "literal", "cpu_replay", "parity", "fresh"],
        required=True,
    )
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "parity":
        parity()
    elif args.stage == "fresh":
        fresh()
    else:
        notebook(args.stage)


if __name__ == "__main__":
    main()
