import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semantic_retraining import luna_stage1_figures as figures


def test_original_human_trials_are_data_rows_not_header_inclusive_line_count():
    trials = figures.original_trials(figures.SOURCE / "data/leuven_triplets_meanagree.csv")
    assert len(trials) == 234
    assert trials.groupby("ttype").size().tolist() == [39] * 6


def test_human_geometry_uses_other_seeds_not_itself():
    human = {0: np.array([.1, .8, .4]), 1: np.array([.9, .5, .2])}
    rdms = {figures.HUMAN: human, figures.RELEASED: human}
    result = figures.geometry_scores(rdms, np.array([.2, .4, .8]))
    row = result[(result.condition == figures.HUMAN) & (result.seed == 0)].iloc[0]
    assert row.human_hub_rho == pytest.approx(-.5)
    assert row.released_hub_rho == pytest.approx(.5)
    assert row.object_pairs == 3


def test_seed_ensembles_average_distances_not_hidden_units():
    rdms = {0: np.array([.2, .8, .7]), 1: np.array([.3, .6, .9])}
    np.testing.assert_allclose(figures.reference_rdm(rdms), [.25, .7, .8])
    np.testing.assert_array_equal(figures.reference_rdm(rdms, omit=0), rdms[1])
    with pytest.raises(ValueError, match="other seed"):
        figures.reference_rdm({0: rdms[0]}, omit=0)


def test_export_is_bound_to_checkpoint_and_canonical_order(tmp_path):
    state = {
        "item_input_to_hub_weights.weight": torch.arange(192.).reshape(64, 3) / 100,
        "item_input_to_hub_weights.bias": torch.zeros(64),
    }
    hub = figures.checkpoint_hub(state)
    path = tmp_path / "representations.npz"
    ids, names = ["ISC0000", "ISC0001", "ISC0002"], ["a", "b", "c"]
    np.savez(path, hub=hub, object_ids=ids, original_names=names)
    np.testing.assert_array_equal(figures.verified_hub(path, state, ids, names), hub)
    with pytest.raises(ValueError, match="order"):
        figures.verified_hub(path, state, ids[::-1], names)
    np.savez(path, hub=hub + .01, object_ids=ids, original_names=names)
    with pytest.raises(ValueError, match="checkpoint"):
        figures.verified_hub(path, state, ids, names)


def test_binary_matrix_reorders_by_identity_and_rejects_missing_objects(tmp_path):
    path = tmp_path / "matrix.csv"
    pd.DataFrame([[1, 0], [0, 1]], index=["b", "a"], columns=["f", "g"]).to_csv(path)
    matrix = figures.binary_matrix(path, ["a", "b"])
    np.testing.assert_array_equal(matrix, [[0, 1], [1, 0]])
    with pytest.raises(ValueError):
        figures.binary_matrix(path, ["a", "c"])


def test_trial_scoring_is_identical_to_existing_scorer_including_ties():
    from isc_cleanroom_independent_scoring import score_trials

    trials = [dict(tname="a_b_c", ttype="CC", head="a", O1="b", O2="c",
                   pChoseO1=".7", Winner="b")]
    variants = {"0": dict(indices=dict(a=0, b=1, c=2), label="fixed")}
    sim = np.eye(3)
    assert figures.trial_predictions(sim, trials, variants, "test", 2) == score_trials(
        sim, trials, variants, "test", 2)
    assert figures.trial_predictions(sim, trials, variants, "test", 2)[0]["prediction"] == "c"


def test_bootstrap_preserves_item_and_seed_pairing_without_fake_raw_seeds():
    rows = []
    for seed in range(4):
        for item in range(6):
            rows.append(dict(group="x", seed=seed, variant=0, item=str(item),
                             correct=int(item % 2 == 0), margin=(-1.) ** item,
                             observed_O1=.9 if item % 2 == 0 else .1,
                             prediction="b" if item % 2 == 0 else "c", O1="b"))
    summary = figures.summarize_trials(pd.DataFrame(rows), repetitions=100)
    assert summary.iloc[0].agreement == .5
    assert summary.iloc[0].seed_count == 4
    assert summary.iloc[0]["items"] == 6
    assert summary.iloc[0].margin_pearson_r == pytest.approx(1)
    raw = figures.summarize_trials(pd.DataFrame(rows[:6]), repetitions=100)
    assert raw.iloc[0].seed_count == 1
    missing = pd.DataFrame(rows).iloc[:-1]
    with pytest.raises(ValueError, match="identical"):
        figures.summarize_trials(missing, repetitions=10)


def test_source_preservation_gate_detects_changed_file(tmp_path):
    path = tmp_path / "model.pt"
    path.write_bytes(b"unchanged")
    sources = {str(path): figures.sha256(path)}
    figures.verify_hashes(sources)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        figures.verify_hashes(sources)


def test_legend_is_outside_axes_not_covering_predictions():
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="Mapping variant 0")
    legend = figures.external_legend(ax)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert not legend.get_window_extent(renderer).overlaps(ax.get_window_extent(renderer))
    plt.close(fig)
