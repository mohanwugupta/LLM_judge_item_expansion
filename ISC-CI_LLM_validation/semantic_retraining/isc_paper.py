"""Reproduce released ISC analyses; separate source replay from paper-method gaps."""

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
from contextlib import chdir, redirect_stdout
from functools import lru_cache
import io
import json
import multiprocessing
from pathlib import Path
import pickle
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import cosine, pdist, squareform
from scipy.stats import t, ttest_rel, binomtest, pearsonr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, adjusted_rand_score
from sklearn.model_selection import train_test_split
import torch

from .original_isc import upstream_symbols
from .inventory import sha256
from .provenance import atomic_json, run_lock

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "upstream/IntegratedSemanticsControl"
OUTPUT = ROOT / "artifacts/semantic_retraining_isc_paper_20261122"
BASE = ROOT / "artifacts/semantic_retraining_isc_native_20261122_v2"
SEED = 20261122


@lru_cache(None)
def source_modules():
    import numba

    numba.set_num_threads(1)

    def definitions(path):
        return [
            n.name
            for n in ast.parse(path.read_text()).body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))
        ]

    a = upstream_symbols(SOURCE / "analysis.py", definitions(SOURCE / "analysis.py"))
    a.update(cosine=cosine, train_test_split=train_test_split)
    d = upstream_symbols(SOURCE / "data.py", definitions(SOURCE / "data.py"))
    d.update(pickle=pickle, t=t)
    m = upstream_symbols(
        SOURCE / "models.py",
        ["BCEMetric", "TPRMetric", "SizeOrthogonalityMetric", "ISCModel"],
    )
    m.update(data=SimpleNamespace(**d), analysis=SimpleNamespace(**a))
    return SimpleNamespace(**a), SimpleNamespace(**d), SimpleNamespace(**m)


def execute_cell(source, namespace):
    # pandas1 silently excluded nonnumeric payload columns; pandas2 requires this explicitly.
    class Compatibility(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "mean"
                and isinstance(node.func.value, ast.Call)
                and isinstance(node.func.value.func, ast.Attribute)
                and node.func.value.func.attr == "groupby"
                and not node.args
                and not node.keywords
            ):
                node.keywords.append(
                    ast.keyword(arg="numeric_only", value=ast.Constant(True))
                )
            return node

    tree = ast.fix_missing_locations(Compatibility().visit(ast.parse(source)))
    exec(compile(tree, str(SOURCE / "Simulations.ipynb"), "exec"), namespace)


def exact_object_mapping(original, requested):
    normalize = lambda s: str(s).strip().lower().replace("_", " ")
    lookup = {normalize(s): i for i, s in enumerate(original)}
    if len(lookup) != len(original):
        raise ValueError("Ambiguous normalized original names")
    return (
        {s: lookup[normalize(s)] for s in requested if normalize(s) in lookup},
        sorted(s for s in requested if normalize(s) not in lookup),
    )


def classical_mds(distance):
    n = len(distance)
    j = np.eye(n) - np.ones((n, n)) / n
    values, vectors = np.linalg.eigh(-0.5 * j @ (distance**2) @ j)
    order = np.argsort(values)[::-1][:2]
    return vectors[:, order] * np.sqrt(np.maximum(values[order], 0))


def verify(output=OUTPUT):
    record = json.loads((Path(output) / "protocol.json").read_text())
    for p, h in record["sources"].items():
        if sha256(Path(p)) != h:
            raise ValueError(f"Frozen ISC replication input changed: {p}")
    return record


def prepare():
    sources = [
        p
        for p in SOURCE.rglob("*")
        if p.is_file()
        and (p.suffix in {".py", ".csv", ".ex", ".pkl", ".torch", ".ipynb"})
    ]
    sources += [
        BASE / "models/original_human" / f"seed_{i}/checkpoint.pt" for i in range(10)
    ]
    sources += [Path(__file__), ROOT / "semantic_retraining/original_isc.py"]
    record = dict(
        version="isc-all-released-experiments-1",
        seed=SEED,
        bootstrap=10000,
        task_tuning_seeds=list(range(10)),
        comparison_epochs=30,
        literal_control_epochs=5,
        literal_behavior_threshold=0.18,
        sources={str(p): sha256(p) for p in sources},
        policy="Original human/reference only; no alternative-feature or downstream runs",
        gaps_policy="Document absent provenance; never invent mappings/noise or claim full reproduction",
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != record:
        raise ValueError("ISC replication protocol changed; use a new namespace")
    atomic_json(path, record)
    for name in ["tree", "initial_tree", "commits", "branches", "tags"]:
        source = Path(f"/private/tmp/isc_remote_{name}.json")
        if source.exists():
            shutil.copy2(source, OUTPUT / f"github_{name}.json")
    paper = Path("/private/tmp/original_isc_paper.pdf")
    if paper.exists():
        shutil.copy2(paper, OUTPUT / "original_isc_paper.pdf")
    return record


def load_base(group, seed=0):
    _, _, modules = source_modules()
    model = modules.ISCModel(device="cpu")
    path = (
        SOURCE / "models" / f"csc_model_{seed}.torch"
        if group == "released"
        else BASE / "models/original_human" / f"seed_{seed}/checkpoint.pt"
    )
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(saved.get("state_dict", saved))
    return model


def seed_all(value):
    torch.set_num_threads(1)
    torch.manual_seed(value)
    np.random.seed(value)


def seed_numba(value):
    import numba

    @numba.njit
    def seed(s):
        np.random.seed(s)

    seed(value)


def representations():
    verify()
    analysis, data, _ = source_modules()
    with chdir(SOURCE):
        features = data.load_feature_reps()
        indices = [
            data.get_item_indices_by_category_and_size(c, size)
            for c in [["bird", "fish", "mammal", "reptile"], ["instrument"]]
            for size in ["small", "large"]
        ]
        raw = data.get_raw_feature_values().sum(0)
        animals = data.get_item_indices_by_category(
            ["bird", "fish", "mammal", "reptile"]
        )
        instruments = data.get_item_indices_by_category(["instrument"])
    feature_sim = analysis.calculate_similarity_matrix(features, method="correlation")
    contexts, objects, lengths = analysis.filter_nan_similarity(
        features[:-1], feature_sim[:-1]
    )
    rows = []
    for group in ["released", "fresh"]:
        hubs, tasks, size_reps, category_reps = [], [], [], []
        for seed in range(10):
            seed_all(SEED + seed)
            model = load_base(group, seed)
            with torch.no_grad():
                hub = model.get_context_independent_reps()
                task = model.get_task_context_reps()
                controlled = model.get_context_dependent_reps()
            hubs.append(analysis.calculate_similarity_matrix(hub))
            tasks.append(analysis.calculate_similarity_matrix(task))
            size_reps.append(controlled[33])
            category_reps.append(controlled[34])
            a, b = analysis.cosine_splithalf(
                *(controlled[33][i] for i in indices), n_sims=10000
            )
            np.savez_compressed(
                OUTPUT / f"size_angles_{group}_{seed}.npz", within=a, across=b
            )
            rows.append(
                dict(
                    analysis="size_geometry",
                    group=group,
                    seed=seed,
                    within=float(a.mean()),
                    across=float(b.mean()),
                    directional_p=float((a - b > 0).mean()),
                )
            )
        hub_sim, task_sim = np.mean(hubs, 0), np.mean(tasks, 0)
        np.savez_compressed(
            OUTPUT / f"ensemble_geometry_{group}.npz",
            hub=hub_sim,
            task=task_sim,
            size_rdm=np.mean([squareform(pdist(x, "cosine")) for x in size_reps], 0),
            category_rdm=np.mean(
                [squareform(pdist(x, "cosine")) for x in category_reps], 0
            ),
        )
        feature_tasks = analysis.calculate_task_similarity_matrix(
            feature_sim, contexts, objects, lengths
        )
        vector = task_sim[contexts][:, contexts][np.triu_indices(len(contexts), 1)]
        seed_numba(SEED)
        correlation, null = analysis.fast_correlation_vec_vec_bootstrap(
            feature_tasks, vector, 10000
        )
        np.savez_compressed(
            OUTPUT / f"task_rsa_{group}.npz",
            reference=feature_tasks,
            predicted=vector,
            null=null,
        )
        rows.append(
            dict(
                analysis="task_rsa",
                group=group,
                seed=-1,
                correlation=float(correlation),
                null_mean=float(null.mean()),
                directional_p=float((null > correlation).mean()),
            )
        )
        meta = pd.read_csv(SOURCE / "data/leuven_size.csv")
        distance = -hub_sim
        clusters = fcluster(
            linkage(squareform(distance, checks=False), method="ward"),
            13,
            criterion="maxclust",
        )
        rows.append(
            dict(
                analysis="category_clustering",
                group=group,
                seed=-1,
                adjusted_rand=float(adjusted_rand_score(meta.category, clusters)),
            )
        )
        # Paper-described MDS/regressions, not a recovered unpublished plotting script.
        for context, array in [("size", size_reps), ("category", category_reps)]:
            coords = classical_mds(
                np.mean([squareform(pdist(x, "cosine")) for x in array], 0)
            )
            domain = meta.category.isin(
                ["bird", "fish", "mammal", "reptile", "insect"]
            ).astype(int)
            rows.append(
                dict(
                    analysis="paper_mds_reconstruction",
                    group=group,
                    context=context,
                    size_abs_r=abs(
                        float(pearsonr(coords[:, 0], meta.size_7_rank).statistic)
                    ),
                    domain_auc=float(
                        roc_auc_score(
                            domain,
                            LogisticRegression()
                            .fit(coords[:, :1], domain)
                            .predict_proba(coords[:, :1])[:, 1],
                        )
                    ),
                )
            )
            pd.DataFrame(dict(object=meta.name, x=coords[:, 0], y=coords[:, 1])).to_csv(
                OUTPUT / f"mds_{group}_{context}.csv", index=False
            )
    mask = (raw[animals].sum(0) > 0) | (raw[instruments].sum(0) > 0)
    seed_numba(SEED)
    a, b = analysis.fast_correlation_splithalf(
        raw[animals, 2541],
        raw[animals][:, mask],
        raw[instruments, 2541],
        raw[instruments][:, mask],
        10000,
        replace_nan=0,
    )
    np.savez_compressed(OUTPUT / "feature_size_splithalf.npz", within=a, across=b)
    rows.append(
        dict(
            analysis="feature_size_covariance",
            group="data",
            within=float(a.mean()),
            across=float(b.mean()),
            directional_p=float((b > a).mean()),
        )
    )
    pd.DataFrame(rows).to_csv(OUTPUT / "representation_statistics.csv", index=False)
    return rows


def human_experiments():
    verify()
    import pingouin as pg

    analysis, data, _ = source_modules()
    notebook = json.loads((SOURCE / "Simulations.ipynb").read_text())
    tables, checks = [], []
    namespace = dict(pd=pd, np=np, data=data, pg=pg, ttest_rel=ttest_rel)
    for index in [31, 32, 33, 35, 36, 37, 44]:
        tables.clear()
        namespace["display"] = lambda table: tables.append(table.copy())
        text = io.StringIO()
        with chdir(SOURCE), redirect_stdout(text):
            execute_cell("".join(notebook["cells"][index]["source"]), namespace)
        (OUTPUT / f"cell_{index}_stdout.txt").write_text(text.getvalue())
        expected = [
            pd.read_html(io.StringIO("".join(o["data"]["text/html"])), index_col=0)[0]
            for o in notebook["cells"][index].get("outputs", [])
            if "text/html" in o.get("data", {})
        ]
        for i, table in enumerate(tables):
            table.to_csv(OUTPUT / f"cell_{index}_anova_{i}.csv", index=False)
            reference = expected[i]
            for field in ["F", "p-unc", "SS", "n2"]:
                actual = pd.to_numeric(table[field], errors="coerce").to_numpy()
                saved = pd.to_numeric(reference[field], errors="coerce").to_numpy()
                valid = np.isfinite(actual) & np.isfinite(saved)
                checks.append(
                    dict(
                        cell=index,
                        table=i,
                        metric=field,
                        max_abs_error=float(np.abs(actual[valid] - saved[valid]).max()),
                        passed=bool(
                            np.allclose(
                                actual[valid], saved[valid], atol=1e-5, rtol=1e-5
                            )
                        ),
                    )
                )
    pd.DataFrame(checks).to_csv(OUTPUT / "notebook_statistic_parity.csv", index=False)
    triplets = pd.read_csv(SOURCE / "data/leuven_triplets_meanagree.csv")
    names = pd.read_csv(SOURCE / "data/leuven_size.csv").name.tolist()
    mapping, missing = exact_object_mapping(
        names, set(triplets[["head", "O1", "O2"]].values.flatten())
    )
    pd.DataFrame(dict(unmapped_object=missing)).to_csv(
        OUTPUT / "triplet_mapping_gaps.csv", index=False
    )
    pd.DataFrame(
        [
            dict(
                group=k,
                items=len(v),
                saved_model_correct=int(v.modAcc.sum()),
                saved_model_agreement=float(v.modAcc.mean()),
                human_majority_agreement=float(v.pMaj.mean()),
                binomial_greater_p=float(
                    binomtest(
                        int(v.modAcc.sum()),
                        len(v),
                        v.pMaj.mean(),
                        alternative="greater",
                    ).pvalue
                ),
            )
            for k, v in [("all", triplets), *list(triplets.groupby("ttype"))]
        ]
    ).to_csv(OUTPUT / "triplet_saved_predictions.csv", index=False)
    for group in ["released", "fresh"]:
        with np.load(OUTPUT / f"ensemble_geometry_{group}.npz") as z:
            sim = z["hub"]
        rows = []
        for _, row in triplets.iterrows():
            valid = all(row[k] in mapping for k in ["head", "O1", "O2"])
            result = dict(
                item=row.tname,
                head=row["head"],
                O1=row.O1,
                O2=row.O2,
                observed_O1=row.pChoseO1,
                majority=row.Winner,
                complete_mapping=valid,
                saved_prediction=row.ircosPred,
            )
            if valid:
                margin = (
                    sim[mapping[row["head"]], mapping[row.O1]]
                    - sim[mapping[row["head"]], mapping[row.O2]]
                )
                result.update(
                    margin=float(margin), prediction=row.O1 if margin > 0 else row.O2
                )
            rows.append(result)
        pd.DataFrame(rows).to_csv(
            OUTPUT / f"triplet_predictions_{group}.csv", index=False
        )
    round_data = pd.read_csv(SOURCE / "data/rt_rotated_2D_embeddings_and_metadata.csv")
    human = []
    for name, first in [("kind", "knd1"), ("size", "sz1")]:
        x = round_data[[first]].values
        y = (round_data.Domain == "Plant").astype(int)
        human.append(
            dict(
                context=name,
                objects=len(round_data),
                size_abs_r=abs(
                    float(pearsonr(x[:, 0], np.log(round_data.MnDiam)).statistic)
                ),
                domain_auc=float(
                    roc_auc_score(
                        y, LogisticRegression().fit(x, y).predict_proba(x)[:, 1]
                    )
                ),
            )
        )
    pd.DataFrame(human).to_csv(OUTPUT / "round_things_human_geometry.csv", index=False)
    return checks


def experiment_job(kind, group, seed):
    seed_all(SEED + seed)
    verify()
    analysis, data, models = source_modules()
    directory = OUTPUT / "experiments" / kind / group / f"seed_{seed}"
    with run_lock(directory):
        done = directory / "complete.json"
        if done.exists():
            record = json.loads(done.read_text())
            for name, h in record["outputs"].items():
                if sha256(directory / name) != h:
                    raise ValueError("Changed experiment artifact")
            return record
        if kind == "comparison":
            model = models.ISCModel(
                device="cpu",
                num_objects=700,
                num_hub_hidden_units=64,
                num_context_dependent_hidden_units=128,
                biases=False,
            )
            if group == "released":
                model.load_state_dict(
                    torch.load(
                        SOURCE
                        / "models"
                        / f"comparison_model_{seed}-128hidden_nobias.torch",
                        map_location="cpu",
                        weights_only=True,
                    )
                )
            else:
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
                model.train(x, y, epochs=30, batch_size=64)
                torch.save(model.state_dict(), directory / "checkpoint.pt")
            with chdir(SOURCE):
                idx = [
                    data.get_item_indices_by_category_and_size(c, s)
                    for c in [["bird", "fish", "mammal", "reptile"], ["instrument"]]
                    for s in ["small", "large"]
                ]
            with torch.no_grad():
                rep = model.get_context_dependent_reps()[-3]
            a, b = analysis.cosine_splithalf_paired(
                *(rep[i] for i in idx), *(rep[i + 350] for i in idx), n_sims=10000
            )
            np.savez_compressed(directory / "angles.npz", within=a, across=b)
            record = dict(
                kind=kind,
                group=group,
                seed=seed,
                within=float(a.mean()),
                across=float(b.mean()),
                directional_p=float((a - b > 0).mean()),
            )
        else:
            task_count = 5 if kind == "behavior" else 2
            model = models.ISCModel(
                device="cpu",
                num_tasks=task_count,
                num_task_context_units=16,
                num_context_dependent_hidden_units=128,
            )
            model.load_old_model_weights(
                load_base(group, 0).state_dict(), use_old_size_starting_point=True
            )
            before = {
                k: v.clone()
                for k, v in model.state_dict().items()
                if not k.startswith("context_input")
            }
            with chdir(SOURCE):
                if kind == "behavior":
                    x, y, sizes, categories, random, blocks = (
                        data.make_behavioral_experiment_training_data(
                            distractor_strength=0.975
                        )
                    )
                else:
                    x, y, *_ = data.make_full_distractor_training_data()
                    if kind == "interleaved":
                        x[1][:, 0] = 0
                        x[1][:, 1] = 1
            if kind == "behavior":
                epochs = 0
                with torch.no_grad():
                    errors = (model(x) - y)[:, [2541, 2542]].abs().mean(-1)
                while float(errors.mean()) > 0.18:
                    if epochs >= 1000:
                        raise ValueError(
                            "Safety cap; original .18 criterion not reached"
                        )
                    model.train(x, y, epochs=1)
                    epochs += 1
                    with torch.no_grad():
                        errors = (model(x) - y)[:, [2541, 2542]].abs().mean(-1)
                with torch.no_grad():
                    correct = (
                        ((model(x)[:, 2541] > model(x)[:, 2542]) == y[:, 2541])
                        .float()
                        .numpy()
                    )
                pd.DataFrame(
                    dict(
                        rt=errors.numpy(),
                        error=1 - correct,
                        size_condition=sizes,
                        cat_condition=categories,
                        rand_condition=random,
                        block_type=blocks,
                    )
                ).to_csv(directory / "item_predictions.csv", index=False)
                record = dict(
                    kind=kind,
                    group=group,
                    seed=seed,
                    epochs=epochs,
                    mean_size_error=float(errors.mean()),
                    note="Literal cell28, not regeneration of noisy71-run CSV at .20",
                )
            else:
                with chdir(SOURCE):
                    model.metrics.append(models.SizeOrthogonalityMetric())
                for _ in range(5):
                    with chdir(SOURCE):
                        model.train(x, y, epochs=1)
                frame = pd.DataFrame(model.metrics[2].values)
                frame.to_csv(directory / "learning_curve.csv", index=False)
                record = dict(
                    kind=kind,
                    group=group,
                    seed=seed,
                    epochs=5,
                    within_start=float(
                        frame[(frame.x == 0) & (frame.color == "within")].y.iloc[0]
                    ),
                    within_end=float(
                        frame[(frame.x == 9) & (frame.color == "within")].y.iloc[0]
                    ),
                    across_start=float(
                        frame[(frame.x == 0) & (frame.color == "across")].y.iloc[0]
                    ),
                    across_end=float(
                        frame[(frame.x == 9) & (frame.color == "across")].y.iloc[0]
                    ),
                )
            record["non_task_parameter_tensors_changed"] = sum(
                not torch.equal(v, model.state_dict()[k]) for k, v in before.items()
            )
            record["live_parameter_freeze_in_original_loader"] = False
            torch.save(model.state_dict(), directory / "checkpoint.pt")
        record["outputs"] = {
            p.name: sha256(p)
            for p in directory.iterdir()
            if p.is_file() and p.name not in [".run.lock", "complete.json"]
        }
        atomic_json(done, record)
        print(f"ISC {kind} {group} seed{seed} complete", flush=True)
        return record


def experiments(workers=4):
    jobs = [("comparison", g, s) for g in ["released", "fresh"] for s in range(10)]
    jobs += [
        (k, g, s)
        for k in ["blocked", "interleaved"]
        for g in ["released", "fresh"]
        for s in range(10)
    ]
    jobs += [("behavior", g, 0) for g in ["released", "fresh"]]
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = list(pool.map(run_job, jobs))
    atomic_json(OUTPUT / "experiment_summary.json", results)


def run_job(job):
    return experiment_job(*job)


def require_full_replication(output=OUTPUT):
    record = json.loads((Path(output) / "full_replication_gate.json").read_text())
    if not record.get("passed"):
        raise ValueError(
            "Full original ISC replication is unfinished; see ISC_PAPER_REPLICATION.md. No further alternative-feature training."
        )
    verify(output)
    return record


def report():
    verify()
    checks = pd.read_csv(OUTPUT / "notebook_statistic_parity.csv")
    representations = pd.read_csv(OUTPUT / "representation_statistics.csv")
    records = json.loads((OUTPUT / "experiment_summary.json").read_text())
    pd.DataFrame(
        [{k: v for k, v in r.items() if k != "outputs"} for r in records]
    ).to_csv(OUTPUT / "experiment_statistics.csv", index=False)
    gaps = [
        "Experiment1:42 renamed object labels lack an explicit released350-object crosswalk; no semantic guesses made.",
        "Experiment1: released CSV has170/234 correct, paper reports178/234; source versions not interchangeable.",
        "Experiment3: literal training cell uses .18 and one model; analyzed CSV uses .20 and71 noisy runs; noise generation/calibration recipe not found.",
        "Paper describes frozen pretrained weights for control; original load_old_model_weights leaves all live parameters trainable.",
        "Paper baseline describes fixed hidden biases/max-error stopping; released checkpoint/default training code differs.",
        "Original GPT3/GloVe input embeddings and unpublished plotting/MDS choices are not supplied by this repository.",
    ]
    gate = dict(
        passed=False,
        scope="Full original ISC paper",
        available_anova_replay_passed=bool(checks.passed.all()),
        gaps=gaps,
        alternative_training_authorized=False,
        policy="Documented gaps are not silently treated as successful regeneration; investigator can review source limitations",
    )
    atomic_json(OUTPUT / "full_replication_gate.json", gate)
    human = pd.read_csv(OUTPUT / "round_things_human_geometry.csv")
    triplets = pd.read_csv(OUTPUT / "triplet_saved_predictions.csv")
    control = pd.DataFrame(
        [r for r in records if r["kind"] in ["blocked", "interleaved"]]
    )
    control_summary = control.groupby(["kind", "group"])[
        [
            "within_start",
            "within_end",
            "across_start",
            "across_end",
            "non_task_parameter_tensors_changed",
        ]
    ].mean()
    control_summary.to_csv(OUTPUT / "control_summary.csv")
    comparison = (
        pd.DataFrame([r for r in records if r["kind"] == "comparison"])
        .groupby("group")[["within", "across", "directional_p"]]
        .mean()
    )
    text = (
        f"""# Original ISC Paper Replication

Scope: original ISC only. No new alternative-feature or downstream models were run.
Full replication status: **not established**. Available results were reproduced
or reconstructed separately; source discrepancies remain explicit.

## Sources Checked

Live GitHub tree matches pinned4ecc76d4817fb927d2ad79dfbe1ff44ea72affc0,
is not truncated; one public main branch, no tags. Two public commits: initial
README only, followed by the current upload. All notebook code/output cells,
Python functions, data files, model dictionaries and original paper links were
inspected. Missing means not found in this inspected release, not never existed.
Paper: https://princetonuniversity.github.io/NEU-PSY-502/_static/pdf/Class%2017/isc.pdf

## Why Retraining Differs

The released original model files do not store initial RNG states. Our ten
baseline fits use explicit seeds0-9, not known historical seeds. Original
sequential training consumes an unrecorded global NumPy/Torch stream. Original
weights have MPS storage provenance; current fits use CPU. Library versions and
stochastic bootstrap draws also differ. These explain possible variation, not
proof that every observed difference is harmless. No seed was selected to match
human results. Fresh/released conditions are evaluated using the same procedures.

## Original Core RSA

Previously verified original10,000-draw Analysis2: released.376618/.523999;
fresh.367443/.507949. The fixed.05criterion passes, but does not establish the
other experiments or resolve paper/code differences.

## Representations and Abstract Dimensions

{representations.to_markdown(index=False)}

Original analysis functions and10,000draws are used for size/cross-task analyses.
Ward clustering and MDS/PC1 regressions are explicit paper-method reconstructions,
not recovered plotting scripts. Distances average within-model RDMs; hidden
coordinates across networks are never averaged or aligned. No mapping is tuned
against human outcomes. Model domain uses animals/insects as animate; human
Round Things uses the released Plant/Artifact labels. These are different studies.

## Experiment1

{triplets.to_markdown(index=False)}

All234 released rows are retained. Fresh/released item predictions have an
explicit mapping-completeness flag; incomplete rows are not silently scored as
fully replicated. `triplet_mapping_gaps.csv` records unresolved names. Saved
prediction reanalysis is not regeneration from a checkpoint. Original participant
trial data needed for resampling individuals is not supplied in this aggregate CSV.

## Experiment2: Released Human Embeddings

{human.to_markdown(index=False)}

These use supplied rotated axes and mean diameters, not a newly fitted human
embedding or replacement benchmark. Raw judgments/kernel training are not supplied.
The regression/AUC analyses are in-sample descriptive source-method replications,
not held-out predictive scale mappings.

## Analysis3 Complement Control

{comparison.to_markdown()}

Ten released comparison checkpoints and ten new native comparison fits; exact
original700-object complement construction, no-hidden-bias graph,30epochs.
The notebook variable suggesting10comparison epochs is unused by its loader.

## Analysis5 Literal Source Replay

{control_summary.to_markdown()}

Ten task-learning seeds for each group/condition, always starting from that
group's semantic model0, as in the notebook. Five calls to native train(epochs=1)
produce ten metric entries, including repeated pre-training measurements. Preserve
that indexing rather than calling the final metric 'epoch9'. The source method
does not freeze live pretrained weights; changed non-task tensors are reported.
This is literal code replication, not certification of the paper's frozen-weight
claim. MPS device literals are replaced only by explicit CPU execution.

## Experiment3 and Response-Set Control

Executed original cells31-37 and44 using released trial data, preprocessing,
participant exclusions, log RT, repeated-measures ANOVA and paired t tests.
Saved ANOVA numeric fields match within1e-5: **{bool(checks.passed.all())}**.
Tables/logs retain every test, including response-set control. Pandas compatibility
only makes the original numeric-column aggregation explicit.

Literal cell28 is separately fit/evaluated on all1,140 original trials for released
and fresh semantic model0, retaining .975 distractor strength and .18 stopping.
It does not regenerate the noisy71-run CSV used by the published ANOVAs.
No missing noise levels were calibrated against human behavior.

## Remaining Gaps

"""
        + "\n".join("- " + g for g in gaps)
        + """

All original/previous artifacts remain unchanged. New outputs live in this new
versioned study directory. Full-paper status is not promoted from the core-RSA
pass. Further default alternative-feature training is blocked pending review of
these replication results and source limitations.
"""
    )
    (OUTPUT / "ISC_PAPER_REPLICATION.md").write_text(text)
    return gate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["prepare", "representations", "human", "experiments", "report", "all"],
        default="all",
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("Positive worker count required")
    if args.stage in ["prepare", "all"]:
        prepare()
    if args.stage in ["representations", "all"]:
        representations()
    if args.stage in ["human", "all"]:
        human_experiments()
    if args.stage in ["experiments", "all"]:
        experiments(args.workers)
    if args.stage in ["report", "all"]:
        report()
    return 0
