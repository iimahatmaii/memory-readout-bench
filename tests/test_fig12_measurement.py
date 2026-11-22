"""Tests for anatomical-channel EM measurement and Figure 12 s0 identity."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from mrb.measurement import degrade_binary, degrade_binary_channels

REPO = Path(__file__).resolve().parents[1]
FIG11_SCORES = REPO / "results" / "fig11_scores.csv"
PN_NPZ = REPO / "data" / "hemibrain_pn_kc.npz"
MBON_NPZ = REPO / "data" / "hemibrain_kc_mbon.npz"


def _load_fig12():
    path = REPO / "scripts" / "fig12_noisy_kc_mbon.py"
    spec = importlib.util.spec_from_file_location("fig12_noisy_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_degrade_binary_untouched_by_channel_helper():
    """Existing toy degrade_binary behaviour stays put."""
    rng = np.random.default_rng(0)
    W = np.array([[1.0, 0.2], [0.2, 1.0]])
    out = degrade_binary(W, rng=rng, sigma=0.0, ratio=0.224, dropout=0.0)
    assert np.allclose(out, [[1.0, 0.224], [0.224, 1.0]])


def test_zero_anatomy_stays_zero_under_every_condition():
    W0 = np.array([[2.0, 0.0, 3.0], [0.0, 4.0, 0.0]], dtype=float)
    W = np.array([[0.4, 0.0, 3.0], [0.0, 0.8, 0.0]], dtype=float)
    fig12 = _load_fig12()
    for cond_index, cond in enumerate(fig12.CONDITIONS):
        W_obs = fig12.observe_W(cond, cond_index, W, W0, seed=1, K=80)
        assert np.all(W_obs[W0 == 0.0] == 0.0)


def test_dropout_one_sigma_zero_restores_W0_on_anatomy():
    rng = np.random.default_rng(0)
    W0 = np.array([[2.0, 0.0, 5.0], [0.0, 3.0, 0.0]], dtype=float)
    W = np.array([[0.4, 0.0, 1.0], [0.0, 0.6, 0.0]], dtype=float)
    W_obs = degrade_binary_channels(
        W, W0, rng=rng, sigma=0.0, ratio=0.2, dropout=1.0
    )
    assert np.allclose(W_obs[W0 > 0], W0[W0 > 0])
    assert np.all(W_obs[W0 == 0] == 0.0)
    assert np.allclose(W_obs, W0)


def test_sigma_zero_dropout_zero_binary_relative_sizes():
    rng = np.random.default_rng(1)
    W0 = np.array([[2.0, 0.0, 5.0], [0.0, 4.0, 1.0]], dtype=float)
    W = np.array([[0.4, 0.0, 5.0], [0.0, 0.8, 1.0]], dtype=float)
    W_obs = degrade_binary_channels(
        W, W0, rng=rng, sigma=0.0, ratio=0.2, dropout=0.0
    )
    # Depressed (W < W0): 0.2 * W0; naive: W0; zeros stay 0.
    assert W_obs[0, 0] == pytest.approx(0.2 * 2.0)
    assert W_obs[0, 1] == 0.0
    assert W_obs[0, 2] == pytest.approx(5.0)
    assert W_obs[1, 0] == 0.0
    assert W_obs[1, 1] == pytest.approx(0.2 * 4.0)
    assert W_obs[1, 2] == pytest.approx(1.0)


@pytest.mark.skipif(not FIG11_SCORES.is_file(), reason="fig11_scores.csv missing")
def test_s0_matches_fig11_seed4000_k80():
    """Identity condition must reproduce Figure 11 scores for the same animal."""
    fig12 = _load_fig12()
    from mrb.realmbon import load_kc_mbon_channels
    from mrb.realwiring import load_pn_types, pn_glomeruli

    J, kc_ids = fig12.load_real_min3(PN_NPZ)
    W0, _names, _cov = load_kc_mbon_channels(MBON_NPZ, kc_ids)
    glomeruli = pn_glomeruli(load_pn_types(PN_NPZ))
    rows = fig12.run_one(
        J,
        W0,
        glomeruli,
        K=80,
        seed=4000,
        normalize=fig12.NORMALIZE_DEGREE,
        conditions=("s0",),
    )
    s0 = [
        r
        for r in rows
        if r["cond"] == "s0"
    ]
    assert len(s0) == 320  # 2 decoders × (80 trained + 80 distractors)

    fig11: list[dict[str, str]] = []
    with FIG11_SCORES.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["seed"]) == 4000 and int(row["K"]) == 80:
                fig11.append(row)
    assert len(fig11) == 320

    def key(r: dict) -> tuple:
        return (
            str(r["decoder"]),
            str(r["kind"]),
            int(r["true_channel"]),
            int(r["pred_channel"]),
            # score compared separately; group by odor order within kind/decoder
        )

    # Rows are emitted in the same order as Figure 11 within each decoder.
    by_dec_kind: dict[tuple[str, str], list] = {}
    for r in s0:
        by_dec_kind.setdefault((r["decoder"], r["kind"]), []).append(r)
    fig11_by: dict[tuple[str, str], list] = {}
    for r in fig11:
        fig11_by.setdefault((r["decoder"], r["kind"]), []).append(r)

    for pair in by_dec_kind:
        a = by_dec_kind[pair]
        b = fig11_by[pair]
        assert len(a) == len(b)
        for ra, rb in zip(a, b):
            assert int(ra["true_channel"]) == int(rb["true_channel"])
            assert int(ra["pred_channel"]) == int(rb["pred_channel"])
            # Scores can differ in the last bit across platforms (BLAS/OS); 1e-12 is far below any meaningful difference.
            assert float(ra["score"]) == pytest.approx(float(rb["score"]), rel=0, abs=1e-12)
