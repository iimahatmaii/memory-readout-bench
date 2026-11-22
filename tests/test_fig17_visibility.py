"""Tests for Figure 17 visibility, the known-W0 step, and the EM noise."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def _load_fig17():
    path = REPO / "scripts" / "fig17_visibility.py"
    spec = importlib.util.spec_from_file_location("fig17_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_fig15():
    path = REPO / "scripts" / "fig15_likelihood_decoder.py"
    spec = importlib.util.spec_from_file_location("fig15_for_fig17_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module

from mrb.circuit import encode_odors
from mrb.decoders import (
    candidate_odor_decode_channels,
    candidate_odor_decode_channels_binom,
    candidate_odor_decode_channels_known_w0,
    candidate_odor_decode_channels_likelihood,
    known_w0_r_starts,
    largest_visible_step,
)
from mrb.learning import hit_counts_from_memories, train_memories_channels
from mrb.measurement import (
    apply_degrade_channels,
    apply_visibility,
    degrade_channels,
    draw_degrade_channels,
)


def _midrank_auc(scores: np.ndarray, n_pos: int) -> float:
    """ROC-AUC with midranks. Both classes have ``n_pos`` rows, positives first."""
    values = np.asarray(scores, dtype=float).ravel()
    labels = np.array([1] * n_pos + [0] * n_pos, dtype=int)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=float)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * ((start + 1) + stop)
        start = stop
    sum_pos = float(ranks[labels == 1].sum())
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_pos)


def test_largest_ratio_below_one_is_the_single_hit_step() -> None:
    """A 3-hit synapse is smaller; the extra start is the 1-hit ratio."""
    step = 0.4
    weight0 = np.array([[10.0, 10.0, 10.0, 10.0]])
    hits = np.array([[3, 1, 0, 2]])
    observed = weight0 * step**hits
    # A ratio within 1e-9 of 1 is naive and must not win.
    observed[0, 2] = 10.0 * (1.0 - 1e-12)
    found = largest_visible_step(observed, weight0)
    assert found == pytest.approx(step)
    starts = known_w0_r_starts(observed, weight0, (0.05, 0.3, 0.6, 0.85))
    assert starts[-1] == pytest.approx(step)
    assert 0.4 not in (0.05, 0.3, 0.6, 0.85)


def test_ratio_equal_to_one_is_excluded() -> None:
    """Unhit contacts sit at W0 and do not define a step."""
    weight0 = np.array([[2.0, 2.0]])
    observed = np.array([[2.0, 1.0]])
    assert largest_visible_step(observed, weight0) == pytest.approx(0.5)


def test_v0_weights_match_naive_and_simple_auc_is_chance() -> None:
    """No visible trace: weights are W0, and both simple decoders score chance."""
    rng = np.random.default_rng(0)
    wiring = (rng.random((20, 5)) > 0.4).astype(float)
    weight0 = rng.integers(1, 5, size=(3, 20)).astype(float)
    hits = rng.integers(0, 4, size=weight0.shape)
    trained = weight0 * (0.4 ** hits)
    for mode in ("graded", "all_or_none"):
        visible = apply_visibility(trained, weight0, hits, eta=0.6, v=0.0, mode=mode)
        assert np.array_equal(visible, weight0)
    n_pos = 25
    odors = rng.random((2 * n_pos, wiring.shape[1]))
    codes = encode_odors(wiring, odors, f=0.2, normalize="none")
    fractional, _ = candidate_odor_decode_channels(
        weight0, weight0, wiring, odors, f=0.2, normalize="none"
    )
    binomial, _ = candidate_odor_decode_channels_binom(weight0, weight0, codes)
    assert np.all(fractional == 0.0)
    assert np.all(binomial == 0.0)
    assert _midrank_auc(fractional, n_pos) == pytest.approx(0.5)
    assert _midrank_auc(binomial, n_pos) == pytest.approx(0.5)


def test_noisy_invisible_weights_score_near_chance() -> None:
    """Microscope noise on naive weights does not create a memory."""
    rng = np.random.default_rng(1)
    wiring = (rng.random((30, 6)) > 0.4).astype(float)
    weight0 = rng.integers(1, 6, size=(2, 30)).astype(float)
    observed = degrade_channels(weight0, weight0, np.random.default_rng(2), sigma=0.52, dropout=0.11)
    n_pos = 80
    odors = rng.random((2 * n_pos, wiring.shape[1]))
    codes = encode_odors(wiring, odors, f=0.2, normalize="none")
    fractional, _ = candidate_odor_decode_channels(
        observed, weight0, wiring, odors, f=0.2, normalize="none"
    )
    binomial, _ = candidate_odor_decode_channels_binom(observed, weight0, codes)
    assert abs(_midrank_auc(fractional, n_pos) - 0.5) < 0.05
    assert abs(_midrank_auc(binomial, n_pos) - 0.5) < 0.05


def test_graded_v1_matches_training_bit_for_bit() -> None:
    """Full visibility returns the trained matrix, not a recomputed product."""
    rng = np.random.default_rng(0)
    wiring = (rng.random((25, 6)) > 0.5).astype(float)
    weight0 = rng.integers(0, 4, size=(3, 25)).astype(float)
    trained, memories = train_memories_channels(
        wiring, 8, weight0, rng=np.random.default_rng(3), eta=0.6, f=0.2, normalize="none"
    )
    hits = hit_counts_from_memories(wiring, memories, n_channels=3, f=0.2, normalize="none")
    visible = apply_visibility(trained, weight0, hits, eta=0.6, v=1.0, mode="graded")
    assert np.array_equal(visible, trained)


def test_all_or_none_v1_matches_training_and_does_not_draw() -> None:
    """v = 1 skips the binomial draw and returns the trained matrix."""
    rng = np.random.default_rng(0)
    wiring = (rng.random((25, 6)) > 0.5).astype(float)
    weight0 = rng.integers(0, 4, size=(3, 25)).astype(float)
    train_rng = np.random.default_rng(4)
    trained, memories = train_memories_channels(
        wiring, 8, weight0, rng=train_rng, eta=0.5, f=0.2, normalize="none"
    )
    state = train_rng.bit_generator.state
    hits = hit_counts_from_memories(wiring, memories, n_channels=3, f=0.2, normalize="none")
    vis_rng = np.random.default_rng(8)
    vis_state = vis_rng.bit_generator.state
    visible = apply_visibility(
        trained, weight0, hits, eta=0.5, v=1.0, mode="all_or_none", rng=vis_rng
    )
    assert np.array_equal(visible, trained)
    assert vis_rng.bit_generator.state == vis_state
    assert train_rng.bit_generator.state == state
    replay, _ = train_memories_channels(
        wiring, 8, weight0, rng=np.random.default_rng(4), eta=0.5, f=0.2, normalize="none"
    )
    assert np.array_equal(replay, trained)


def test_graded_formula_and_separate_thinning_rng() -> None:
    """Graded weights follow ((1-eta)^v)^h. Thinning uses only its own generator."""
    weight0 = np.array([[2.0, 3.0, 4.0], [5.0, 6.0, 0.0]])
    hits = np.array([[0, 1, 2], [3, 0, 4]])
    eta, v = 0.6, 0.5
    trained = weight0 * ((1.0 - eta) ** hits)
    graded = apply_visibility(trained, weight0, hits, eta=eta, v=v, mode="graded")
    expected = weight0 * (((1.0 - eta) ** v) ** hits)
    expected[weight0 <= 0.0] = 0.0
    assert graded == pytest.approx(expected)

    train_rng = np.random.default_rng(5)
    before = train_rng.random()
    vis_rng = np.random.default_rng(7)
    thinned = apply_visibility(
        trained, weight0, hits, eta=eta, v=v, mode="all_or_none", rng=vis_rng
    )
    after = train_rng.random()
    twin = np.random.default_rng(5)
    assert twin.random() == pytest.approx(before)
    assert twin.random() == pytest.approx(after)

    replay = np.random.default_rng(7)
    kept = np.zeros(hits.shape, dtype=int)
    mask = (hits > 0) & (weight0 > 0.0)
    kept[mask] = replay.binomial(hits[mask], v)
    manual = weight0 * ((1.0 - eta) ** kept)
    manual[weight0 <= 0.0] = 0.0
    assert thinned == pytest.approx(manual)


def test_hit_counts_follow_stored_odors() -> None:
    """Re-encoding the memory list reproduces the pairings and draws nothing."""
    rng = np.random.default_rng(0)
    wiring = (rng.random((12, 4)) > 0.3).astype(float)
    weight0 = np.ones((2, 12))
    trained_rng = np.random.default_rng(9)
    _, memories = train_memories_channels(
        wiring, 6, weight0, rng=trained_rng, eta=0.7, f=0.25, normalize="none"
    )
    hits = hit_counts_from_memories(wiring, memories, n_channels=2, f=0.25, normalize="none")
    manual = np.zeros((2, 12), dtype=int)
    for odor, channel in memories:
        code = encode_odors(wiring, odor, f=0.25, normalize="none")
        manual[int(channel), code > 0.0] += 1
    assert np.array_equal(hits, manual)


def test_degrade_channels_is_identity_without_noise_and_restores_misses() -> None:
    """sigma = 0 and dropout = 0 copies the input. Misses are replaced by W0."""
    weight0 = np.array([[1.0, 2.0, 0.0], [4.0, 0.0, 5.0]])
    visible = np.array([[0.4, 2.0, 9.0], [1.0, 7.0, 5.0]])
    copied = degrade_channels(visible, weight0, np.random.default_rng(0), sigma=0.0, dropout=0.0)
    assert np.array_equal(copied, visible)

    rng = np.random.default_rng(3)
    missed_out = degrade_channels(visible, weight0, rng, sigma=0.0, dropout=0.11)
    replay = np.random.default_rng(3)
    missed = replay.random(visible.shape) < 0.11
    expected = np.array(visible, dtype=float, copy=True)
    expected[missed] = weight0[missed]
    expected[weight0 <= 0.0] = 0.0
    assert np.array_equal(missed_out, expected)


@pytest.mark.parametrize("r_true", [0.5, 0.8])
def test_exact_known_w0_recovers_visible_step(r_true: float) -> None:
    """Four starts plus the single-hit ratio recover the ladder, including 0.8."""
    rng = np.random.default_rng(1)
    n = 200
    hits = rng.integers(0, 5, size=n)
    hits[0] = 1
    hits[1] = 3
    weight0 = np.full((1, n), 4.0)
    observed = weight0 * (r_true**hits)
    firing = np.full(n, 0.1)
    _, _, info = candidate_odor_decode_channels_known_w0(
        observed,
        weight0,
        np.zeros((2, n)),
        firing,
        sigma=0.0,
        dropout=0.0,
        r_starts=(0.05, 0.3, 0.6, 0.85),
    )
    assert float(info["r"]) == pytest.approx(r_true, abs=1e-5)


def test_precomputed_codes_match_encoding() -> None:
    """Cached KC codes score the same as encoding the odors again."""
    rng = np.random.default_rng(2)
    wiring = (rng.random((18, 5)) > 0.4).astype(float)
    weight0 = rng.integers(1, 4, size=(2, 18)).astype(float)
    odors = rng.random((6, 5))
    codes = encode_odors(wiring, odors, f=0.2, normalize="none")
    observed = weight0 * 0.5
    direct, pred_a = candidate_odor_decode_channels(
        observed, weight0, wiring, odors, f=0.2, normalize="none"
    )
    reused, pred_b = candidate_odor_decode_channels(
        observed, weight0, wiring, odors, f=0.2, normalize="none", k_active=codes
    )
    assert reused == pytest.approx(direct)
    assert np.array_equal(pred_a, pred_b)
    hits_enc = hit_counts_from_memories(
        wiring, [(odors[i], i % 2) for i in range(4)], n_channels=2, f=0.2, normalize="none"
    )
    hits_codes = hit_counts_from_memories(
        wiring,
        [(odors[i], i % 2) for i in range(4)],
        n_channels=2,
        f=0.2,
        normalize="none",
        codes=codes[:4],
    )
    assert np.array_equal(hits_enc, hits_codes)


def test_precomputed_noise_matches_degrade_channels() -> None:
    """One (z, u) draw equals calling degrade_channels with the same generator."""
    weight0 = np.array([[1.0, 2.0, 0.0, 4.0], [3.0, 0.0, 5.0, 6.0]])
    visible = np.array([[0.4, 2.0, 9.0, 1.0], [1.2, 7.0, 5.0, 3.0]])
    sigma, dropout = 0.52, 0.11
    drawn = degrade_channels(
        visible, weight0, np.random.default_rng(11), sigma=sigma, dropout=dropout
    )
    z, u = draw_degrade_channels(visible.shape, np.random.default_rng(11), sigma, dropout)
    applied = apply_degrade_channels(visible, weight0, z, u, sigma, dropout)
    assert applied == pytest.approx(drawn)
    other = visible * 0.25
    other[weight0 <= 0.0] = 0.0
    second = apply_degrade_channels(other, weight0, z, u, sigma, dropout)
    replay = degrade_channels(
        other, weight0, np.random.default_rng(11), sigma=sigma, dropout=dropout
    )
    assert second == pytest.approx(replay)


def test_oracle_v1_matches_ignorant_and_v0_is_zero() -> None:
    """Knowing v = 1 changes nothing. Knowing v = 0 removes the alternative."""
    r_true = 0.5
    weight0 = np.array([[4.0, 4.0, 4.0, 4.0]])
    hits = np.array([[0, 1, 2, 1]])
    observed = weight0 * (r_true**hits)
    firing = np.array([0.2, 0.2, 0.4, 0.4])
    codes = np.array([[0.0, 1.0, 1.0, 0.0]])
    ignorant, _, info = candidate_odor_decode_channels_known_w0(
        observed, weight0, codes, firing, sigma=0.0, dropout=0.0
    )
    certain, _, _ = candidate_odor_decode_channels_known_w0(
        observed,
        weight0,
        codes,
        firing,
        sigma=0.0,
        dropout=0.0,
        hit_visibility=1.0,
        fitted=info,
    )
    hidden, _, _ = candidate_odor_decode_channels_known_w0(
        observed,
        weight0,
        codes,
        firing,
        sigma=0.0,
        dropout=0.0,
        hit_visibility=0.0,
        fitted=info,
    )
    direct, _, _ = candidate_odor_decode_channels_likelihood(
        observed, weight0, codes, kind="continuous", eta=1.0 - float(info["r"]), p=firing
    )
    assert certain == pytest.approx(ignorant)
    assert ignorant == pytest.approx(direct)
    assert hidden == pytest.approx(0.0)


def test_median_baseline_matches_fig13_and_fig15() -> None:
    """med W0_hat is the per-channel median of observed anatomical weights."""
    fig17 = _load_fig17()
    fig15 = _load_fig15()
    weight0 = np.array([[2.0, 3.0, 0.0, 4.0], [0.0, 5.0, 6.0, 0.0]], dtype=float)
    observed = np.array([[1.0, 3.0, 0.0, 5.0], [0.0, 2.0, 8.0, 0.0]], dtype=float)
    got = fig17.median_baseline(observed, weight0)
    # Channel 0 anatomical median of {1, 3, 5} = 3; channel 1 of {2, 8} = 5.
    assert np.allclose(got[0], [3.0, 3.0, 0.0, 3.0])
    assert np.allclose(got[1], [0.0, 5.0, 5.0, 0.0])
    assert got == pytest.approx(fig15.make_W0_hat("med", weight0, observed))


def test_simple_decoders_use_med_not_prior_fit() -> None:
    """Fractional and binomial score b0 and med; they never take prior_fit."""
    fig17 = _load_fig17()
    rows = fig17.cell_decoders(4000, 80, 0.6, "graded")
    assert ("b0", "fractional") in rows
    assert ("b0", "binomial") in rows
    assert ("med", "fractional") in rows
    assert ("med", "binomial") in rows
    assert ("prior_fit", "fractional") not in rows
    assert ("prior_fit", "binomial") not in rows
    assert ("b0", "model") not in rows


def test_model_grid_and_seed_range_unchanged() -> None:
    """Model-based cells keep b0/prior_fit; simple seeds are 4000-4019."""
    fig17 = _load_fig17()
    assert fig17.SEED_START == 4000
    assert fig17.N_SEEDS == 20
    assert fig17.model_k_values(4000, 0.6) == (160, 640)
    assert fig17.model_k_values(4019, 0.6) == (160, 640)
    assert fig17.model_k_values(4020, 0.6) == ()
    assert fig17.model_k_values(4009, 0.5) == (640,)
    assert fig17.model_k_values(4009, 0.7) == (640,)
    assert fig17.model_k_values(4010, 0.5) == ()
    assert fig17.model_k_values(4010, 0.7) == ()
    rows = fig17.cell_decoders(4000, 160, 0.6, "all_or_none")
    assert ("b0", "model") in rows
    assert ("prior_fit", "model") in rows
    assert ("b0", "oracle") in rows
    assert ("prior_fit", "oracle") in rows
    assert ("med", "model") not in rows
    assert len(fig17.required_auc_keys(4000)) == 1200
    assert len(fig17.required_auc_keys(4010)) == 1080


def test_projected_seconds_uses_twenty_simple_seeds() -> None:
    """The full sweep is 20 simple seeds, 20 eta-0.6 model, 10 other-eta model."""
    fig17 = _load_fig17()
    timing = {
        "fractional_binomial_sec": 1.0,
        "model_eta06_sec": 2.0,
        "model_other_sec": 3.0,
    }
    assert fig17.projected_seconds(10.0, timing) == pytest.approx(100.0)


def test_identity_check_is_b0_exact_v1_only() -> None:
    """Figure 16 identity is fractional/binomial, eta 0.6, exact, b0, v = 1."""
    fig17 = _load_fig17()
    fig16 = {(4000, 80, "fractional"): 0.7}
    mismatches: list[str] = []
    fig17.check_identity(
        {
            "seed": 4000,
            "K": 80,
            "eta": 0.6,
            "v": 1.0,
            "mode": "graded",
            "obs": "continuous_exact",
            "baseline": "b0",
            "decoder": "fractional",
            "auc": 0.7,
        },
        fig16,
        mismatches,
    )
    assert mismatches == []
    fig17.check_identity(
        {
            "seed": 4000,
            "K": 80,
            "eta": 0.6,
            "v": 1.0,
            "mode": "graded",
            "obs": "continuous_exact",
            "baseline": "med",
            "decoder": "fractional",
            "auc": 0.1,
        },
        fig16,
        mismatches,
    )
    assert mismatches == []
    fig17.check_identity(
        {
            "seed": 4000,
            "K": 80,
            "eta": 0.6,
            "v": 1.0,
            "mode": "graded",
            "obs": "continuous_exact",
            "baseline": "b0",
            "decoder": "fractional",
            "auc": 0.7 + 2e-9,
        },
        fig16,
        mismatches,
    )
    assert len(mismatches) == 1
