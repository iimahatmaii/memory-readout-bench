"""Tests for Figure 14 stacking counts, labels equivalence, and fig12 match."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from mrb.measurement import degrade_binary_channels

REPO = Path(__file__).resolve().parents[1]
FIG12_SCORES = REPO / "results" / "fig12_scores.csv"
PN_NPZ = REPO / "data" / "hemibrain_pn_kc.npz"
MBON_NPZ = REPO / "data" / "hemibrain_kc_mbon.npz"


def _load_fig14():
    path = REPO / "scripts" / "fig14_stacking_diagnostic.py"
    spec = importlib.util.spec_from_file_location("fig14_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_hit_counts_exact_powers_for_each_eta():
    """W = W0 * (1-eta)^n recovers n in {0,1,2,3}, including eta=0.95."""
    fig14 = _load_fig14()
    W0 = np.array([[2.0, 3.0, 4.0, 5.0]], dtype=float)
    for eta in (0.6, 0.8, 0.95):
        factors = np.array([(1.0 - eta) ** n for n in (0, 1, 2, 3)], dtype=float)
        W = W0 * factors
        counts = fig14.depression_hit_counts(W, W0, eta)
        assert counts.shape == W0.shape
        assert counts.tolist() == [[0, 1, 2, 3]]


def test_binomial_weakened_set_matches_continuous_and_labels():
    """For each eta, continuous and labels-only share the binomial weakened mask."""
    fig14 = _load_fig14()
    W0 = np.array([[1.0, 2.0, 0.0, 3.0], [0.0, 4.0, 5.0, 0.0]], dtype=float)
    for eta in (0.6, 0.8, 0.95):
        # Mix of naive, single, and stacked depression on anatomical contacts.
        W = W0.copy()
        W[0, 0] *= 1.0 - eta
        W[0, 1] *= (1.0 - eta) ** 2
        W[1, 1] *= (1.0 - eta) ** 3
        # W[0, 3] and W[1, 2] stay naive.
        W_lab = degrade_binary_channels(
            W,
            W0,
            rng=np.random.default_rng(0),
            sigma=0.0,
            ratio=1.0 - eta,
            dropout=0.0,
        )
        connected = W0 > 0.0
        weak_c = (W < 0.5 * W0) & connected
        weak_l = (W_lab < 0.5 * W0) & connected
        assert np.array_equal(weak_c, weak_l)
        # Sanity: at least one contact is weakened for every eta >= 0.6.
        assert np.any(weak_c)


@pytest.mark.skipif(
    not FIG12_SCORES.is_file(),
    reason="results/fig12_scores.csv missing; skip fig12 identity check",
)
def test_eta08_continuous_b0_matches_fig12_s0_seed4000_k80():
    """Fig14 eta=0.8 continuous/b0 overall AUC matches fig12 s0 for seed 4000."""
    fig14 = _load_fig14()
    from mrb.realmbon import load_kc_mbon_channels
    from mrb.realwiring import load_pn_types, pn_glomeruli

    fig12_auc: dict[str, float] = {}
    for decoder in ("fractional", "binomial"):
        kinds: list[str] = []
        scores: list[float] = []
        with FIG12_SCORES.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if (
                    int(row["seed"]) == 4000
                    and int(row["K"]) == 80
                    and row["cond"] == "s0"
                    and row["decoder"] == decoder
                ):
                    kinds.append(row["kind"])
                    scores.append(float(row["score"]))
        assert len(kinds) == 160
        y = np.array([1 if k == "trained" else 0 for k in kinds], dtype=int)
        s = np.asarray(scores, dtype=float)
        fig12_auc[decoder] = fig14.roc_auc(y, s)

    J, kc_ids = fig14.load_real_min3(PN_NPZ)
    W0, _names, _cov = load_kc_mbon_channels(MBON_NPZ, kc_ids)
    glomeruli = pn_glomeruli(load_pn_types(PN_NPZ))
    auc_rows, _stack = fig14.run_one_seed(
        J,
        W0,
        glomeruli,
        seed=4000,
        k_values=[80],
        etas=(0.8,),
        normalize=fig14.NORMALIZE_DEGREE,
    )
    for decoder in ("fractional", "binomial"):
        overall = next(
            r
            for r in auc_rows
            if r["decoder"] == decoder
            and r["readout"] == "continuous"
            and r["baseline"] == "b0"
            and int(r["channel"]) == -1
            and abs(float(r["eta"]) - 0.8) < 1e-12
        )
        assert float(overall["auc"]) == pytest.approx(
            fig12_auc[decoder], rel=0, abs=0
        )


def test_resume_complete_seed_detection(tmp_path: Path):
    fig14 = _load_fig14()
    path = tmp_path / "auc.csv"
    keys = fig14.expected_overall_keys([80], (0.8,))
    rows = []
    for K, eta, readout, baseline, decoder in sorted(keys):
        rows.append(
            {
                "seed": 1,
                "K": K,
                "eta": eta,
                "readout": readout,
                "baseline": baseline,
                "decoder": decoder,
                "channel": -1,
                "n_trained": 80,
                "auc": 0.5,
            }
        )
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fig14.AUC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    assert fig14.load_complete_seeds(path, [80], (0.8,)) == {1}
    assert fig14.load_complete_seeds(path, [80, 160], (0.8,)) == set()
