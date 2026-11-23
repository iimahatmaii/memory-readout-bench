"""Tests for Figure 19c real-odor identification under graded EM visibility."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from mrb.circuit import F, n_active_kcs
from mrb.learning import apply_depression_channel, init_W_channels
from mrb.measurement import apply_visibility

REPO = Path(__file__).resolve().parents[1]


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_fig19c():
    return _load_module(
        REPO / "scripts" / "fig19c_y1pedc_visibility.py",
        "fig19c_under_test",
    )


def _load_fig19c_summary():
    return _load_module(
        REPO / "scripts" / "fig19c_summary.py",
        "fig19c_summary_under_test",
    )


def test_hit_count_reconstruction_and_background_stream() -> None:
    """Hit counts recover the trained weights, and stream 1951 matches Figure 19b.

    Biologically: each pairing multiplies the taught channel at the odor's
    Kenyon cells by (1 - eta). Counting those hits must reproduce the
    weights. The unknown background is the same history Figure 19b stored
    before the Experiment 01 pairing (eta 0.8 in that figure).
    """
    fig19c = _load_fig19c()
    f19b = fig19c.fig19b()
    n_kc, n_ch = 8, 3
    W0 = np.array(
        [
            [2.0, 0.0, 3.0, 1.0, 4.0, 0.0, 2.0, 1.0],
            [1.0, 2.0, 0.0, 3.0, 1.0, 2.0, 0.0, 4.0],
            [3.0, 1.0, 2.0, 0.0, 2.0, 1.0, 3.0, 0.0],
        ],
        dtype=float,
    )
    k_a = np.array([1, 1, 0, 0, 1, 0, 0, 0], dtype=float)
    k_b = np.array([1, 0, 1, 0, 0, 1, 0, 0], dtype=float)
    k_trained = np.array([0, 1, 0, 1, 1, 0, 0, 0], dtype=float)
    ch_bg = [0, 0]
    k_bg = np.vstack([k_a, k_b])
    eta = 0.6
    ch = 1
    codes, channels = fig19c._stack_codes_channels(k_bg, ch_bg, k_trained, ch)
    hits = fig19c.hits_from_codes(codes, channels, n_ch, n_kc)
    W = fig19c.train_weights(W0, k_bg, ch_bg, k_trained, ch, eta)
    connected = W0 > 0.0
    expected = W0 * np.power(1.0 - eta, hits.astype(float))
    assert np.allclose(W[connected], expected[connected])
    assert np.array_equal(W[~connected], np.zeros(int(np.sum(~connected))))
    # Two background pairings share channel 0 and Kenyon cell 0: two hits.
    assert int(hits[0, 0]) == 2

    rng = np.random.default_rng(0)
    n_kc_bg, n_pn = 12, 6
    J = (rng.random((n_kc_bg, n_pn)) > 0.4).astype(float)
    J[J.sum(axis=1) == 0, 0] = 1.0
    W0_bg = rng.integers(1, 5, size=(4, n_kc_bg)).astype(float)
    glomeruli = np.array(["A", "A", "B", "B", "C", "C"], dtype=str)
    seed, K = 6000, 3
    n_active = n_active_kcs(n_kc_bg, F)
    k_replay, ch_replay = fig19c.sample_background(
        J, W0_bg, glomeruli, seed, K, "none", n_active
    )
    W_replay = init_W_channels(W0_bg)
    for i, channel in enumerate(ch_replay):
        W_replay = apply_depression_channel(
            W_replay, k_replay[i], channel, eta=f19b.ETA
        )
    W_19b = f19b.train_background(
        J, W0_bg, glomeruli, seed, K, "none", n_active
    )
    assert np.array_equal(W_replay, W_19b)


def test_noise_fields_identical_across_eta_v_routing() -> None:
    """Microscope noise is drawn once per (seed, K), not per cell.

    Biologically: EM size noise and missed contacts are a property of imaging
    this fly. Changing depression strength, how much of the weakening is
    visible, or which compartment was taught must not redraw the microscope.
    """
    fig19c = _load_fig19c()
    f17 = fig19c.fig17()
    rng = np.random.default_rng(1)
    W0 = rng.integers(1, 5, size=(3, 10)).astype(float)
    seed, K = 6000, 160
    sigma, dropout = 0.52, 0.11
    z_a, u_a = fig19c.measurement_fields(W0, seed, K, sigma, dropout)
    z_b, u_b = fig19c.measurement_fields(W0, seed, K, sigma, dropout)
    assert np.array_equal(z_a, z_b)
    assert np.array_equal(u_a, u_b)
    visible = W0 * 0.7
    obs = [
        f17.observe_visible(
            "continuous_noisy", visible, W0, sigma, dropout, z_a, u_a
        )
        for _ in range(3)
    ]
    assert np.array_equal(obs[0], obs[1])
    assert np.array_equal(obs[1], obs[2])
    z_other, u_other = fig19c.measurement_fields(W0, seed + 1, K, sigma, dropout)
    assert not np.array_equal(z_a, z_other) or not np.array_equal(u_a, u_other)


def test_background_identical_across_routings() -> None:
    """Unknown history is the same fly whether shock lands in γ1pedc or not.

    Biologically: routing chooses which compartment receives the trained
    pairing. The K-1 background memories already in the weights do not
    change when that teaching signal is reassigned.
    """
    fig19c = _load_fig19c()
    rng = np.random.default_rng(2)
    n_kc, n_pn = 12, 6
    J = (rng.random((n_kc, n_pn)) > 0.4).astype(float)
    J[J.sum(axis=1) == 0, 0] = 1.0
    W0 = rng.integers(1, 5, size=(4, n_kc)).astype(float)
    glomeruli = np.array(["A", "A", "B", "B", "C", "C"], dtype=str)
    seed, K = 6000, 3
    n_active = n_active_kcs(n_kc, F)
    k_a, ch_a = fig19c.sample_background(
        J, W0, glomeruli, seed, K, "none", n_active
    )
    k_b, ch_b = fig19c.sample_background(
        J, W0, glomeruli, seed, K, "none", n_active
    )
    assert np.array_equal(k_a, k_b)
    assert ch_a == ch_b
    eta = 0.6
    k_trained = k_a[0]
    W_any = fig19c.train_weights(W0, k_a, ch_a, k_trained, 0, eta)
    W_y1 = fig19c.train_weights(W0, k_b, ch_b, k_trained, 2, eta)
    W_bg = init_W_channels(W0)
    for i, channel in enumerate(ch_a):
        W_bg = apply_depression_channel(W_bg, k_a[i], channel, eta=eta)
    # Strip the trained pairing: remaining weights are the shared background.
    # Channel 0 was taught the trained odor in W_any; channel 2 in W_y1.
    # Background-only matrix must match both after undoing that last hit.
    step = 1.0 - eta
    undo_any = W_any.copy()
    active = k_trained > 0.0
    undo_any[0, active] = undo_any[0, active] / step
    undo_y1 = W_y1.copy()
    undo_y1[2, active] = undo_y1[2, active] / step
    assert np.allclose(undo_any, W_bg)
    assert np.allclose(undo_y1, W_bg)
    f19b = fig19c.fig19b()
    ppl1 = np.array([1, 2], dtype=int)
    ch_any = f19b.trained_channel_index(seed, K, "any", ppl1, 1, 4)
    ch_y1 = f19b.trained_channel_index(seed, K, "y1pedc", ppl1, 1, 4)
    assert ch_y1 == 1
    assert 0 <= ch_any < 4


def test_v1_visible_weights_equal_trained() -> None:
    """Full visibility returns the trained matrix, not a recomputed product.

    Biologically: if every pairing's weakening is structurally visible, EM
    sees the trained KC→MBON weights.
    """
    fig19c = _load_fig19c()
    W0 = np.array(
        [[2.0, 1.0, 0.0, 3.0], [1.0, 0.0, 4.0, 2.0]],
        dtype=float,
    )
    k_bg = np.array([[1.0, 1.0, 0.0, 0.0]], dtype=float)
    ch_bg = [0]
    k_trained = np.array([0.0, 1.0, 1.0, 0.0], dtype=float)
    ch = 1
    eta = 0.9
    W = fig19c.train_weights(W0, k_bg, ch_bg, k_trained, ch, eta)
    codes, channels = fig19c._stack_codes_channels(k_bg, ch_bg, k_trained, ch)
    hits = fig19c.hits_from_codes(codes, channels, W0.shape[0], W0.shape[1])
    visible = apply_visibility(
        W, W0, hits, eta=eta, v=1.0, mode="graded"
    )
    assert np.array_equal(visible, W)
    through_helper, observed = fig19c.fig20().visible_and_observed(
        W,
        W0,
        hits,
        eta,
        1.0,
        seed=6000,
        K=2,
        obs="continuous_exact",
        sigma=0.52,
        dropout=0.11,
        z=None,
        u=None,
    )
    assert np.array_equal(through_helper, W)
    assert np.array_equal(observed, W)


def test_grid_constants() -> None:
    """Figure 19c grid: 96 flies, K in {1, 160}, two etas, three visibilities."""
    fig19c = _load_fig19c()
    f20 = fig19c.fig20()
    f19b = fig19c.fig19b()
    assert fig19c.K_VALUES == (1, 160)
    assert fig19c.SEED_START == 6000
    assert fig19c.N_SEEDS == 96
    seeds = f19b.seeds_for_k(1, fig19c.SEED_START, fig19c.N_SEEDS)
    assert seeds == list(range(6000, 6096))
    assert f19b.seeds_for_k(160, fig19c.SEED_START, fig19c.N_SEEDS) == seeds
    assert fig19c.ETAS == (0.6, 0.9)
    assert fig19c.VISIBILITIES == (0.5, 0.75, 1.0)
    assert fig19c.ROUTINGS == ("any", "y1pedc")
    assert fig19c.DECODERS == f20.DECODERS
    assert fig19c.OBS == "continuous_noisy"
    assert fig19c.MODE == "graded"
    assert fig19c.expected_n_rows() == 36


def test_summary_visible_shrink_column() -> None:
    """Summary records the visible shrink 1 - (1 - eta)^v of each cell.

    Biologically: P(correct) is organized by how much of each pairing's
    weakening EM records as a smaller synapse, not by eta or v separately.
    """
    summary = _load_fig19c_summary()
    eta, v = 0.6, 0.5
    rows = summary.summarize(
        [
            {
                "K": "1",
                "eta": str(eta),
                "v": str(v),
                "routing": "y1pedc",
                "decoder": "model_b0",
                "correct_credit": "1.0",
                "rank": "1",
            }
        ]
    )
    assert len(rows) == 1
    expected = 1.0 - (1.0 - eta) ** v
    assert rows[0]["visible_shrink"] == pytest.approx(expected)
    assert rows[0]["p_correct"] == pytest.approx(1.0)
    assert summary.visible_shrink(0.9, 1.0) == pytest.approx(0.9)
