"""Tests for Figure 13 unknown-baseline construction and fig12 identity."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
FIG12_SCORES = REPO / "results" / "fig12_scores.csv"
PN_NPZ = REPO / "data" / "hemibrain_pn_kc.npz"
MBON_NPZ = REPO / "data" / "hemibrain_kc_mbon.npz"


def _load_fig13():
    path = REPO / "scripts" / "fig13_unknown_baseline.py"
    spec = importlib.util.spec_from_file_location("fig13_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_w0_hat_zeros_match_w0_for_every_baseline():
    fig13 = _load_fig13()
    rng = np.random.default_rng(0)
    W0 = rng.random((4, 20))
    W0[W0 < 0.3] = 0.0
    W_obs = W0 * 0.5
    W_obs = W_obs + rng.random(W_obs.shape) * 0.01
    W_obs[W0 == 0.0] = 0.0
    for baseline_index, baseline in enumerate(fig13.BASELINES):
        W0_hat = fig13.make_W0_hat(
            baseline, baseline_index, W0, W_obs, seed=7, K=80
        )
        assert np.all(W0_hat[W0 == 0.0] == 0.0)


def test_med_is_constant_per_channel_on_anatomy():
    fig13 = _load_fig13()
    W0 = np.array([[2.0, 3.0, 0.0, 4.0], [0.0, 5.0, 6.0, 0.0]], dtype=float)
    W_obs = np.array([[1.0, 3.0, 0.0, 5.0], [0.0, 2.0, 8.0, 0.0]], dtype=float)
    W0_hat = fig13.make_W0_hat("med", 4, W0, W_obs, seed=0, K=80)
    # Channel 0 anatomical median of {1,3,5} = 3; channel 1 of {2,8} = 5.
    assert np.allclose(W0_hat[0], [3.0, 3.0, 0.0, 3.0])
    assert np.allclose(W0_hat[1], [0.0, 5.0, 5.0, 0.0])
    for m in range(2):
        vals = W0_hat[m, W0[m] > 0]
        assert np.all(vals == vals[0])


def test_individual_variation_log_ratio_median_near_zero():
    fig13 = _load_fig13()
    rng = np.random.default_rng(1)
    W0 = rng.random((8, 500)) + 0.1
    W0_hat = fig13.make_W0_hat("i0.25", 1, W0, W0, seed=123, K=80)
    connected = W0 > 0.0
    log_ratio = np.log(W0_hat[connected] / W0[connected])
    assert abs(float(np.median(log_ratio))) < 0.05


@pytest.mark.skipif(not FIG12_SCORES.is_file(), reason="fig12_scores.csv missing")
def test_b0_matches_fig12_s0_and_s1_seed4000_k80():
    fig13 = _load_fig13()
    from mrb.realmbon import load_kc_mbon_channels
    from mrb.realwiring import load_pn_types, pn_glomeruli

    J, kc_ids = fig13.load_real_min3(PN_NPZ)
    W0, _names, _cov = load_kc_mbon_channels(MBON_NPZ, kc_ids)
    glomeruli = pn_glomeruli(load_pn_types(PN_NPZ))
    rows = fig13.run_one(
        J,
        W0,
        glomeruli,
        K=80,
        seed=4000,
        normalize=fig13.NORMALIZE_DEGREE,
        microscopes=("s0", "s1"),
        baselines=("b0",),
    )

    fig12_by_cond: dict[str, list[dict[str, str]]] = {"s0": [], "s1": []}
    with FIG12_SCORES.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["seed"]) != 4000 or int(row["K"]) != 80:
                continue
            if row["cond"] in fig12_by_cond:
                fig12_by_cond[row["cond"]].append(row)

    for micro, fig12_cond in (("s0", "s0"), ("s1", "s1")):
        got = [r for r in rows if r["micro"] == micro and r["baseline"] == "b0"]
        want = fig12_by_cond[fig12_cond]
        assert len(got) == len(want) == 320
        by_pair: dict[tuple[str, str], list] = {}
        for r in got:
            by_pair.setdefault((r["decoder"], r["kind"]), []).append(r)
        fig12_pair: dict[tuple[str, str], list] = {}
        for r in want:
            fig12_pair.setdefault((r["decoder"], r["kind"]), []).append(r)
        for pair in by_pair:
            a = by_pair[pair]
            b = fig12_pair[pair]
            assert len(a) == len(b)
            for ra, rb in zip(a, b):
                assert int(ra["true_channel"]) == int(rb["true_channel"])
                assert int(ra["pred_channel"]) == int(rb["pred_channel"])
                assert float(ra["score"]) == pytest.approx(
                    float(rb["score"]), rel=0, abs=0
                )


def test_baseline_stream_independent_of_fig12_microscope():
    """No baseline stream may reuse a Figure 12 microscope stream."""
    fig13 = _load_fig13()
    fig12 = fig13.fig12()
    for seed in (4000, 4001):
        for K in (80, 640):
            for b in range(len(fig13.BASELINES)):
                z_b = fig13.baseline_rng(seed, K, b).standard_normal(5000)
                for c in range(len(fig12.CONDITIONS)):
                    z_m = fig12.measurement_rng(seed, K, c).standard_normal(5000)
                    assert not np.allclose(z_b, z_m)
                    assert abs(np.corrcoef(z_b, z_m)[0, 1]) < 0.1
