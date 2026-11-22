"""Tests for the Figure 16 baseline prior and per-KC hit rates."""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

from mrb.circuit import F, encode_odors
from mrb.decoders import (
    FIRING_N_ODORS,
    FIRING_SEED,
    LLR_FLOOR,
    candidate_odor_decode_channels,
    candidate_odor_decode_channels_binom,
    candidate_odor_decode_channels_likelihood,
    candidate_odor_decode_channels_likelihood_prior,
    estimate_kc_firing_probability,
)
from mrb.learning import train_memories_channels
from mrb.odors import sample_glomerular_odors
from mrb.realmbon import load_kc_mbon_channels
from mrb.realwiring import load_pn_types, pn_glomeruli

REPO = Path(__file__).resolve().parents[1]


def _load_fig15():
    path = REPO / "scripts" / "fig15_likelihood_decoder.py"
    spec = importlib.util.spec_from_file_location("fig15_for_fig16_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _fit_continuous(r_true: float) -> dict[str, object]:
    """One channel with lognormal naive counts and a known depression step."""
    rng = np.random.default_rng(0)
    n = 2000
    mu, spread, lam = 2.0, 0.30, 0.50
    log_w0 = rng.normal(mu, spread, size=n)
    hits = rng.poisson(lam, size=n)
    y = log_w0 + hits * np.log(r_true)
    observed = np.exp(y)[None, :]
    connected = np.ones_like(observed, dtype=bool)
    _, _, info = candidate_odor_decode_channels_likelihood_prior(
        observed,
        connected,
        np.zeros(n),
        kind="continuous",
        mode="fit",
        rates="channel",
        dropout=0.0,
    )
    return info


@pytest.mark.parametrize("r_true", [0.20, 0.05, 0.40])
def test_synthetic_continuous_recovers_parameters(r_true: float) -> None:
    """Narrow lognormal channel: EM recovers mu, spread, rate, and shared r."""
    info = _fit_continuous(r_true)
    assert abs(float(np.asarray(info["mu"])[0]) - 2.0) < 0.05
    assert abs(float(np.asarray(info["tau"])[0]) - 0.30) < 0.05
    assert abs(float(np.asarray(info["lam"])[0]) - 0.50) < 0.05
    assert abs(float(info["r"]) - r_true) < 0.03


def test_synthetic_labels_recovers_parameters() -> None:
    """Labels with noise and dropout: EM recovers mu, total spread, and rate."""
    rng = np.random.default_rng(0)
    n = 2000
    mu, spread, sigma, dropout, ratio, lam = 2.0, 0.30, 0.40, 0.10, 0.20, 0.40
    log_w0 = rng.normal(mu, spread, size=n)
    hits = rng.poisson(lam, size=n)
    shift = np.where(hits >= 1, np.log(ratio), 0.0)
    dropped = rng.random(n) < dropout
    shift = np.where(dropped, 0.0, shift)
    y = log_w0 + shift + sigma * rng.normal(size=n)
    observed = np.exp(y)[None, :]
    connected = np.ones_like(observed, dtype=bool)
    _, _, info = candidate_odor_decode_channels_likelihood_prior(
        observed,
        connected,
        np.zeros(n),
        kind="labels",
        mode="fit",
        rates="channel",
        dropout=dropout,
        ratio=ratio,
    )
    assert abs(float(np.asarray(info["mu"])[0]) - mu) < 0.05
    assert abs(float(np.asarray(info["tau"])[0]) - np.sqrt(spread**2 + sigma**2)) < 0.05
    assert abs(float(np.asarray(info["lam"])[0]) - lam) < 0.05


def test_point_mass_continuous_matches_figure15_b0() -> None:
    """Zero spread and zero noise on a constant baseline is the Figure 15 score.

    Includes an active Kenyon cell with zero hits, so the H1 floor is used.
    """
    eta = 0.8
    r = 1.0 - eta
    baseline = np.full((1, 6), 4.0)
    hits = np.array([1, 0, 2, 0, 1, 0])
    observed = baseline * (r ** hits)
    codes = np.array([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    connected = np.ones_like(baseline, dtype=bool)
    fig15_scores, fig15_pred, _ = candidate_odor_decode_channels_likelihood(
        observed, baseline, codes, kind="continuous", eta=eta
    )
    scores, pred, _ = candidate_odor_decode_channels_likelihood_prior(
        observed,
        connected,
        codes,
        kind="continuous",
        fixed_mu=np.log(4.0),
        fixed_tau=0.0,
        fixed_lam=0.3,
        fixed_r=r,
    )
    assert scores == pytest.approx(fig15_scores, abs=1e-8)
    assert np.array_equal(pred, fig15_pred)


def test_point_mass_labels_matches_figure15_b0() -> None:
    """Noise-free labels on a constant baseline match the Figure 15 label score."""
    ratio = 0.2
    baseline = np.full((1, 6), 4.0)
    observed = baseline.copy()
    observed[0, :2] = ratio * baseline[0, :2]
    codes = np.array([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    connected = np.ones_like(baseline, dtype=bool)
    fig15_scores, fig15_pred, _ = candidate_odor_decode_channels_likelihood(
        observed,
        baseline,
        codes,
        kind="labels",
        sigma=0.0,
        dropout=0.0,
        ratio=ratio,
    )
    scores, pred, _ = candidate_odor_decode_channels_likelihood_prior(
        observed,
        connected,
        codes,
        kind="labels",
        ratio=ratio,
        dropout=0.0,
        fixed_mu=np.log(4.0),
        fixed_tau=0.0,
        fixed_lam=0.2,
    )
    assert scores == pytest.approx(fig15_scores, abs=1e-8)
    assert np.array_equal(pred, fig15_pred)


def test_equal_firing_probability_matches_figure15() -> None:
    """A constant firing probability is the one-rate Figure 15 decoder."""
    eta = 0.8
    baseline = np.full((1, 6), 4.0)
    hits = np.array([1, 0, 2, 0, 1, 0])
    observed = baseline * ((1.0 - eta) ** hits)
    codes = np.array([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
    firing = np.ones(6)
    without, pred_without, lse_without = candidate_odor_decode_channels_likelihood(
        observed, baseline, codes, kind="continuous", eta=eta
    )
    with_p, pred_with, lse_with = candidate_odor_decode_channels_likelihood(
        observed, baseline, codes, kind="continuous", eta=eta, p=firing
    )
    assert with_p == pytest.approx(without, abs=1e-8)
    assert lse_with == pytest.approx(lse_without, abs=1e-8)
    assert np.array_equal(pred_with, pred_without)

    labels = baseline.copy()
    labels[0, :2] *= 0.2
    without_l, _, lse_l = candidate_odor_decode_channels_likelihood(
        labels, baseline, codes, kind="labels", sigma=0.0, dropout=0.0, ratio=0.2
    )
    with_l, _, lse_lp = candidate_odor_decode_channels_likelihood(
        labels,
        baseline,
        codes,
        kind="labels",
        sigma=0.0,
        dropout=0.0,
        ratio=0.2,
        p=firing,
    )
    assert with_l == pytest.approx(without_l, abs=1e-8)
    assert lse_lp == pytest.approx(lse_l, abs=1e-8)


def test_unequal_rates_match_hand_poisson_llr() -> None:
    """Different firing probabilities use rho = lambda * p / mean(p)."""
    eta = 0.8
    baseline = np.ones((1, 2))
    observed = np.array([[1.0 - eta, 1.0]])
    codes = np.array([[1.0, 1.0]])
    firing = np.array([0.2, 0.8])
    weights = firing / firing.mean()
    lam = 1.0 / weights.sum()
    rho = lam * weights
    hand = -np.log(rho[0]) + (LLR_FLOOR + rho[1])
    scores, _, _ = candidate_odor_decode_channels_likelihood(
        observed, baseline, codes, kind="continuous", eta=eta, p=firing
    )
    assert float(scores[0]) == pytest.approx(hand, abs=1e-8)


def test_hand_llr_three_label_synapses() -> None:
    """Fixed parameters: odor score matches a hand log-likelihood ratio."""
    y = np.array([0.0, -1.0, 0.5])
    observed = np.exp(y)[None, :]
    connected = np.ones_like(observed, dtype=bool)
    codes = np.array([1.0, 1.0, 0.0])
    mu, tau = 0.0, 1.0
    log_ratio = -1.0
    lam = float(np.log(2.0))
    pi0 = float(np.exp(-lam))
    log_py0 = norm.logpdf(y, loc=mu, scale=tau)
    log_py1 = norm.logpdf(y, loc=mu + log_ratio, scale=tau)
    log_h0 = np.logaddexp(np.log(pi0) + log_py0, np.log(1.0 - pi0) + log_py1)
    log_h1 = log_py1
    floor = float(np.log(1e-12))
    log_h0 = np.maximum(log_h0, floor)
    log_h1 = np.maximum(log_h1, floor)
    hand = float((log_h1[0] - log_h0[0]) + (log_h1[1] - log_h0[1]))
    scores, pred, _ = candidate_odor_decode_channels_likelihood_prior(
        observed,
        connected,
        codes,
        kind="labels",
        dropout=0.0,
        ratio=float(np.exp(log_ratio)),
        fixed_mu=mu,
        fixed_tau=tau,
        fixed_lam=lam,
    )
    assert float(scores[0]) == pytest.approx(hand, abs=1e-8)
    assert int(pred[0]) == 0


def test_single_synapse_does_not_move_the_fit() -> None:
    """Fewer than two synapses scores 0 and is left out of the shared step."""
    observed = np.array([[2.0, 5.0]])
    connected = np.array([[True, False]])
    scores, pred, info = candidate_odor_decode_channels_likelihood_prior(
        observed,
        connected,
        np.array([1.0, 1.0]),
        kind="continuous",
    )
    assert float(scores[0]) == 0.0
    assert int(pred[0]) == 0
    assert np.isnan(float(info["r"]))


def test_nonpositive_connected_weight_raises() -> None:
    """A present contact with a nonpositive size is not a usable log observation."""
    with pytest.raises(ValueError, match="positive observed weight"):
        candidate_odor_decode_channels_likelihood_prior(
            np.array([[0.0, 1.0]]),
            np.array([[True, True]]),
            np.array([1.0, 0.0]),
            kind="labels",
        )


def test_firing_probability_is_mean_code_and_ignores_load() -> None:
    """p_i is the fraction of odors that activate each KC, with no K or eta."""
    signature = inspect.signature(estimate_kc_firing_probability)
    assert "K" not in signature.parameters
    assert "eta" not in signature.parameters
    assert FIRING_N_ODORS == 10_000
    assert FIRING_SEED == 16
    rng = np.random.default_rng(0)
    wiring = (rng.random((20, 5)) > 0.3).astype(float)
    glomeruli = np.array(["a", "a", "b", "c", "c"])
    first = estimate_kc_firing_probability(
        wiring,
        glomeruli,
        np.random.default_rng(1),
        n_odors=500,
        f=0.2,
        normalize="none",
    )
    second = estimate_kc_firing_probability(
        wiring,
        glomeruli,
        np.random.default_rng(1),
        n_odors=500,
        f=0.2,
        normalize="none",
    )
    odors = sample_glomerular_odors(500, glomeruli, rng=np.random.default_rng(1))
    codes = encode_odors(wiring, odors, f=0.2, normalize="none")
    assert np.array_equal(first, second)
    assert first == pytest.approx(codes.mean(axis=0))


def test_one_cell_matches_fig15_csv() -> None:
    """Seed 4000, K=80, eta 0.8, continuous s0, b0 matches Figure 15."""
    import csv

    fig15 = _load_fig15()
    auc_path = REPO / "results" / "fig15_auc.csv"
    wanted = {
        "fractional": None,
        "binomial": None,
        "likelihood_oracle": None,
    }
    with auc_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if int(row["seed"]) != 4000 or int(row["K"]) != 80:
                continue
            if abs(float(row["eta"]) - 0.8) > 1e-12:
                continue
            if row["obs"] != "continuous_s0" or row["baseline"] != "b0":
                continue
            if row["decoder"] in wanted:
                wanted[row["decoder"]] = float(row["auc"])
    assert all(value is not None for value in wanted.values())

    seed, memories_n, eta = 4000, 80, 0.8
    wiring, kc_ids = fig15.load_real_min3()
    weights0, _, _ = load_kc_mbon_channels(
        REPO / "data" / "hemibrain_kc_mbon.npz", kc_ids
    )
    glomeruli = pn_glomeruli(load_pn_types(REPO / "data" / "hemibrain_pn_kc.npz"))
    rng = np.random.default_rng(seed)
    trained_w, memories = train_memories_channels(
        wiring,
        n_memories=memories_n,
        W0=weights0,
        rng=rng,
        eta=eta,
        f=F,
        normalize="degree",
        glomeruli=glomeruli,
    )
    trained = np.stack([odor for odor, _ in memories], axis=0)
    true_channels = [int(ch) for _, ch in memories]
    distractors = sample_glomerular_odors(memories_n, glomeruli, rng=rng)
    candidates = np.vstack([trained, distractors])
    observed = fig15.observe(
        "continuous_s0", trained_w, weights0, eta, seed, memories_n
    )
    baseline = fig15.make_W0_hat("b0", weights0, observed)
    codes = encode_odors(wiring, candidates, f=F, normalize="degree")
    frac_scores, frac_pred = candidate_odor_decode_channels(
        observed, baseline, wiring, candidates, f=F, normalize="degree"
    )
    bin_scores, bin_pred = candidate_odor_decode_channels_binom(observed, baseline, codes)
    like_scores, like_pred, _ = fig15.score_likelihood(
        observed, baseline, codes, "continuous_s0", eta, LLR_FLOOR
    )
    pairs = {
        "fractional": (frac_scores, frac_pred),
        "binomial": (bin_scores, bin_pred),
        "likelihood_oracle": (like_scores, like_pred),
    }
    for name, (scores, pred) in pairs.items():
        auc, _ = fig15.auc_and_acc(scores, pred, true_channels, memories_n)
        assert auc == pytest.approx(wanted[name], abs=1e-9)
