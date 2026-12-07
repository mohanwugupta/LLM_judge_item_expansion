"""Validated automatic annotations handed directly to the original ISC trainer."""

from contextlib import chdir
import importlib
import json
from pathlib import Path
import sys
import time

from . import luna_automated as auto

HUMAN_CONDITION = "human_stage1_350_original_tasks_fulltargets"


def corrected_human_dataset():
    validation = auto.ROOT / "ISC-CI_LLM_validation"
    if str(validation) not in sys.path:
        sys.path.insert(0, str(validation))
    from semantic_retraining.original_isc import original_dataset

    data = original_dataset(auto.ROOT / auto.config()["original_isc_source"], corrected=True)
    objects = auto.canonical_objects()
    if (data.object_ids != [o["original_name"] for o in objects]
            or data.values.shape != (350, 2896) or len(data) != 7057
            or int(data.values[:, :2541].sum()) != 37683):
        raise ValueError("Full original-human environment changed")
    return data


def training_conditions(manifest):
    return [HUMAN_CONDITION, *manifest["conditions"]]


def native_learning_curves(model):
    curves = {metric.name: [float(v) for v in metric.values] for metric in model.metrics}
    if len(curves["bce"]) != len(curves["tpr"]):
        raise ValueError("Original training metric histories differ in length")
    return dict(
        epochs=list(range(len(curves["bce"]))),
        released_logged_bce_reversed_arguments=curves["bce"],
        all_output_positive_recall_at_0_5=curves["tpr"],
    )


def original_models():
    cfg = auto.config()
    source = (auto.ROOT / cfg["original_isc_source"]).resolve()
    for name, expected in cfg["original_isc_sha256"].items():
        if auto.task.sha(source / name) != expected:
            raise ValueError("Original ISC source changed: " + name)
    sys.path.insert(0, str(source))
    for name in ("utils", "data", "analysis", "models"):
        existing = sys.modules.get(name)
        if existing is not None and Path(existing.__file__).resolve() != source / (
            name + ".py"
        ):
            raise ValueError(
                "Original ISC import shadowed; use a fresh CLI process: " + name
            )
        module = importlib.import_module(name)
        if Path(module.__file__).resolve() != source / (name + ".py"):
            raise ValueError("Wrong ISC module: " + name)
    return sys.modules["models"]


def dataset(semantic, assignments, objects):
    import numpy as np
    import pandas as pd

    validation = auto.ROOT / "ISC-CI_LLM_validation"
    if str(validation) not in sys.path:
        sys.path.insert(0, str(validation))
    from semantic_retraining.training_adapter import TaskDataset

    if list(semantic.index) != [o["object_id"] for o in objects] or len(objects) != 350:
        raise ValueError("All original 350 object identities/order required")
    aux = np.zeros((350, 355), dtype=np.int8)
    for i, obj in enumerate(objects):
        aux[i, int(bool(int(obj["size"])))] = 1
        category = (
            "animal"
            if obj["category"] in {"bird", "fish", "mammal", "reptile"}
            else "instrument" if obj["category"] == "instrument" else "other"
        )
        aux[i, 2 + ["animal", "instrument", "other"].index(category)] = 1
        aux[i, 5 + i] = 1
    fields = ["AUX:size:" + str(i) for i in range(2)]
    fields += ["AUX:category:" + str(i) for i in range(3)]
    fields += ["AUX:name:" + o["object_id"] for o in objects]
    matrix = pd.concat(
        [semantic, pd.DataFrame(aux, index=semantic.index, columns=fields)], axis=1
    )
    tasks = dict(assignments)
    tasks.update(dict(zip(fields, [33] * 2 + [34] * 3 + [35] * 350)))
    return TaskDataset(matrix, tasks, 36)


def verify_inputs(output):
    output = Path(output)
    qc = auto.quality_control(output)
    path = output / "semantic_matrices_manifest.json"
    if not qc["training_ready"] or not path.exists():
        raise ValueError(
            "Complete validated generation, classification and matrix manifest required"
        )
    manifest = json.loads(path.read_text())
    if (
        not manifest["complete"]
        or manifest["human_validated"]
        or not manifest["automated"]
    ):
        raise ValueError("Automatic provenance changed")
    for name, expected in manifest["files"].items():
        if auto.task.sha(output / name) != expected:
            raise ValueError("Matrix handoff changed: " + name)
    return manifest


def train_all(output):
    with auto.task.lock(Path(output) / "training"):
        return _train_all(output)


def _train_all(output):
    import numpy as np
    import pandas as pd
    import torch

    output = Path(output)
    manifest = verify_inputs(output)
    models = original_models()
    recipe = auto.config()["training_recipe"]
    expected = dict(
        epochs=30,
        batch_size=64,
        learning_rate=0.05,
        biases=True,
        hub=64,
        task=16,
        dependent=128,
        seeds=[0, 1, 2, 3],
    )
    if recipe != expected or manifest["training_recipe"] != expected:
        raise ValueError("Frozen original ISC training procedure changed")
    labels = auto.task.read_csv(output / "finalized/classify/task_labels.csv")
    assignments = {r["feature_id"]: int(r["task_id"]) for r in labels}
    objects = auto.canonical_objects()
    torch.set_num_threads(1)
    results = []
    for condition in training_conditions(manifest):
        human = condition == HUMAN_CONDITION
        if human:
            data = corrected_human_dataset()
        else:
            semantic = pd.read_csv(
                output / f"finalized/generate/{condition}_source_only.csv",
                index_col="object_id",
            )
            data = dataset(semantic, {f: assignments[f] for f in semantic.columns}, objects)
        x = data.inputs(np.arange(len(data)))
        y = data.targets(np.arange(len(data)))
        for seed in recipe["seeds"]:
            folder = output / "training" / condition / f"seed_{seed}"
            signature = dict(
                recipe=recipe,
                seed=seed,
                condition=condition,
                matrix_manifest_sha256=auto.task.sha(
                    output / "semantic_matrices_manifest.json"
                ),
                original_source_sha256=auto.config()["original_isc_sha256"],
                adapter_sha256=auto.task.sha(Path(__file__)),
                full_target_adapter_sha256=auto.task.sha(
                    auto.ROOT
                    / "ISC-CI_LLM_validation/semantic_retraining/training_adapter.py"
                ),
                original_human_adapter_sha256=auto.task.sha(
                    auto.ROOT / "ISC-CI_LLM_validation/semantic_retraining/original_isc.py"
                ) if human else None,
                targets=("full original features and original row order; terminal-ID drop corrected"
                         if human else "approved full features, positive object-task pairs; legacy terminal-ID drop corrected"),
                automated_task_labels=not human,
                human_validated=human,
            )
            auto.task.freeze(folder / "protocol.json", signature)
            result_path = folder / "complete.json"
            if result_path.exists():
                result = json.loads(result_path.read_text())
                for name, h in result["files"].items():
                    if auto.task.sha(folder / name) != h:
                        raise ValueError(
                            "Completed training artifact changed: " + str(folder / name)
                        )
                results.append(result)
                continue
            if any(
                (folder / name).exists()
                for name in ("model.pt", "semantic_representations.npz")
            ):
                raise ValueError(
                    "Interrupted training export retained; use a new training namespace"
                )
            torch.manual_seed(seed)
            np.random.seed(seed)
            started = time.monotonic()
            print(json.dumps(dict(stage="isc_train", condition=condition, seed=seed,
                                  status="started", patterns=len(data), outputs=y.shape[1])), flush=True)
            model = models.ISCModel(
                num_objects=350,
                num_output=y.shape[1],
                num_tasks=36,
                num_hub_hidden_units=64,
                num_task_context_units=16,
                num_context_dependent_hidden_units=128,
                biases=True,
                lr=0.05,
                device="cpu",
            )
            # The released train method, including its sampler, optimizer and loss.
            with chdir(auto.ROOT / auto.config()["original_isc_source"]):
                model.train(x, y, epochs=30, batch_size=64)
                hub = model.get_context_independent_reps()
            if hub.shape != (350, 64) or not np.isfinite(hub).all():
                raise ValueError("Invalid semantic representation export")
            auto.task.freeze(folder / "learning_curves.json", native_learning_curves(model))
            torch.save(model.state_dict(), folder / "model.pt")
            np.savez_compressed(
                folder / "semantic_representations.npz",
                hub=hub,
                object_ids=np.array([o["object_id"] for o in objects]),
                original_names=np.array([o["original_name"] for o in objects]),
            )
            result = dict(
                condition=condition,
                seed=seed,
                complete=True,
                automated_task_labels=not human,
                human_validated=human,
                elapsed_seconds=time.monotonic() - started,
                exposure=data.exposure(),
                final_bce=float(
                    model.loss_fn(model(x, take_sigmoid=False), y).detach()
                ),
                files={
                    n: auto.task.sha(folder / n)
                    for n in ("model.pt", "semantic_representations.npz", "learning_curves.json")
                },
            )
            auto.task.freeze(result_path, result)
            print(json.dumps(dict(stage="isc_train", condition=condition, seed=seed,
                                  status="complete", final_bce=result["final_bce"],
                                  elapsed_seconds=result["elapsed_seconds"])), flush=True)
            results.append(result)
    auto.task.atomic_json(output / "training/summary.json", results)
    return dict(complete=True, models=len(results), human_validated=False)
