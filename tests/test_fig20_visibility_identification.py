"""Tests for Figure 20 visibility-conditioned 1-of-32 identification."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from mrb.decoders import candidate_odor_decode_channels_known_w0
from mrb.learning import hit_counts_from_memories, train_memories_channels
from mrb.measurement import apply_visibility

REPO = Path(__file__).resolve().parents[1]


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_fig20():
    return _load_module(
        REPO / "scripts" / "fig20_visibility_identification.py",
        "fig20_under_test",
    )


def _load_fig19():
    return _load_module(
        REPO / "scripts" / "fig19_identification.py", "fig19_for_fig20_test"
    )


def _load_fig19_summary():
    return _load_module(
        REPO / "scripts" / "fig19_summary.py", "fig19_summary_for_fig20_test"
    )


def _load_fig20_summary():
    return _load_module(
        REPO / "scripts" / "fig20_summary.py", "fig20_summary_under_test"
    )


def test_v1_visible_weights_equal_trained() -> None:
    """Full visibility returns the trained matrix, not a recomputed product."""
    fig20 = _load_fig20()
    rng = np.random.default_rng(0)
    wiring = (rng.random((25, 6)) > 0.5).astype(float)
    weight0 = rng.integers(0, 4, size=(3, 25)).astype(float)
    trained, memories = train_memories_channels(
        wiring, 8, weight0, rng=np.random.default_rng(3), eta=0.6, f=0.2, normalize="none"
    )
    hits = hit_counts_from_memories(
        wiring, memories, n_channels=3, f=0.2, normalize="none"
    )
    visible = apply_visibility(
        trained, weight0, hits, eta=0.6, v=1.0, mode="graded"
    )
    assert np.array_equal(visible, trained)
    through_helper, observed = fig20.visible_and_observed(
        trained,
        weight0,
        hits,
        0.6,
        1.0,
        seed=0,
        K=8,
        obs="continuous_exact",
        sigma=0.52,
        dropout=0.11,
        z=None,
        u=None,
    )
    assert np.array_equal(through_helper, trained)
    assert np.array_equal(observed, trained)


def test_panel_matches_fig19a() -> None:
    """The 31 untrained odors are Figure 19a's panel at the same (seed, K)."""
    fig20 = _load_fig20()
    fig19 = _load_fig19()
    glomeruli = np.array(["A", "A", "B", "B", "C", "C", "D"])
    for seed, K in ((5000, 1), (5000, 20), (5019, 160), (5099, 640)):
        got = fig20.sample_panel(glomeruli, seed, K)
        expected = fig19.sample_panel(glomeruli, seed, K)
        assert np.array_equal(got, expected)
        assert got.shape == (fig19.N_PANEL, glomeruli.size)


def test_identification_credit_and_bits_match_fig19() -> None:
    """Tie credit and bits are Figure 19a's Experiment 01 scoring."""
    fig20 = _load_fig20()
    fig19 = _load_fig19()
    unique = np.array([3.0, 1.0, 2.0, 0.5])
    assert fig20.identification_credit(unique, 0) == fig19.identification_credit(
        unique, 0
    )
    tied = np.array([5.0, 5.0, 1.0, 5.0])
    credit, rank = fig20.identification_credit(tied, 0)
    credit19, rank19 = fig19.identification_credit(tied, 0)
    assert credit == pytest.approx(credit19) and rank == rank19
    beaten = np.array([2.0, 3.0, 1.0, 0.0])
    assert fig20.identification_credit(beaten, 0) == fig19.identification_credit(
        beaten, 0
    )
    for p in (0.0, 1.0 / 32.0, 0.5, 1.0):
        assert fig20.identification_bits(p) == pytest.approx(
            fig19.identification_bits(p), abs=1e-12
        )


def test_prior_fit_does_not_use_the_candidate_list() -> None:
    """The fitted visible step is a property of the weights, not the catalog.

    Biologically: naive-count and r estimates come from the observed
    KC→MBON synapses. Which odors the decoder is later asked to name cannot
    change that animal-level fit.
    """
    fig20 = _load_fig20()
    f17 = fig20.fig17()
    rng = np.random.default_rng(2)
    n_kc = 60
    n_ch = 2
    weight0 = rng.integers(1, 5, size=(n_ch, n_kc)).astype(float)
    hits = rng.integers(0, 4, size=(n_ch, n_kc))
    observed = weight0 * (0.4 ** hits)
    connected = weight0 > 0.0
    firing = np.full(n_kc, 0.1)

    def _codes(offset: int) -> np.ndarray:
        codes = np.zeros((4, n_kc), dtype=float)
        for i in range(4):
            idx = (np.arange(6) + offset + 7 * i) % n_kc
            codes[i, idx] = 1.0
        return codes

    codes_a = _codes(0)
    codes_b = _codes(13)
    assert not np.array_equal(codes_a, codes_b)

    _sa, _pa, info_a = f17.score_prior(
        observed, connected, codes_a, firing, 0.0, None, None
    )
    _sb, _pb, info_b = f17.score_prior(
        observed, connected, codes_b, firing, 0.0, None, None
    )
    assert float(info_a["r"]) == pytest.approx(float(info_b["r"]), abs=1e-12)
    assert np.allclose(info_a["mu"], info_b["mu"])
    assert np.allclose(info_a["tau"], info_b["tau"])
    assert np.allclose(info_a["lam"], info_b["lam"])

    scored_a_with_b, _pred, _ = f17.score_prior(
        observed, connected, codes_a, firing, 0.0, None, info_b
    )
    scored_a, _pred_a, _ = f17.score_prior(
        observed, connected, codes_a, firing, 0.0, None, None
    )
    assert scored_a_with_b == pytest.approx(scored_a)

    known_a = candidate_odor_decode_channels_known_w0(
        observed,
        weight0,
        codes_a,
        firing,
        sigma=0.0,
        dropout=0.0,
        r_starts=f17.R_STARTS,
    )
    known_b = candidate_odor_decode_channels_known_w0(
        observed,
        weight0,
        codes_b,
        firing,
        sigma=0.0,
        dropout=0.0,
        r_starts=f17.R_STARTS,
    )
    assert float(known_a[2]["r"]) == pytest.approx(float(known_b[2]["r"]), abs=1e-12)


def test_expected_n_rows_uses_sweep_observation() -> None:
    """A finished (seed, K) block counts only OBS_SWEEP, not identity observations."""
    fig20 = _load_fig20()
    assert fig20.OBS_SWEEP == ("continuous_noisy",)
    per_trial = (
        len(fig20.ETAS)
        * len(fig20.VISIBILITIES)
        * len(fig20.OBS_SWEEP)
        * len(fig20.DECODERS)
    )
    assert fig20.expected_n_rows(1) == 1 * per_trial
    assert fig20.expected_n_rows(20) == 20 * per_trial
    assert fig20.expected_n_fit_rows() == (
        len(fig20.ETAS)
        * len(fig20.VISIBILITIES)
        * len(fig20.OBS_SWEEP)
        * len(fig20.FIT_DECODERS)
    )


def test_seeds_for_k1_are_100_flies() -> None:
    """K=1 uses 100 animals starting at 5000; other K use 20."""
    fig20 = _load_fig20()
    assert fig20.seeds_for_k(1, 5000, 20, 100) == list(range(5000, 5100))
    assert fig20.seeds_for_k(20, 5000, 20, 100) == list(range(5000, 5020))
    assert fig20.seeds_for_k(640, 5000, 20, 100) == list(range(5000, 5020))


def test_summary_reuses_fig19_wilson_and_flies() -> None:
    """Wilson intervals and flies_for_p001 are Figure 19's functions."""
    summary = _load_fig20_summary()
    fig19s = _load_fig19_summary()
    assert summary.wilson_interval(10.0, 20) == fig19s.wilson_interval(10.0, 20)
    assert summary.flies_for_p001(1.0) == fig19s.flies_for_p001(1.0) == 2
    assert summary.flies_for_p001(1.0 / 32.0) is None
    rows = summary.summarize(
        [
            {
                "K": "1",
                "eta": "0.6",
                "v": "1.0",
                "obs": "continuous_noisy",
                "decoder": "model_b0",
                "correct_credit": "1.0",
                "rank": "1",
            }
        ]
    )
    assert rows[0]["flies_for_p001"] == 2
    assert rows[0]["p_correct"] == pytest.approx(1.0)
    assert rows[0]["bits"] == pytest.approx(5.0, abs=1e-12)
