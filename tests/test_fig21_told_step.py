"""Tests for Figure 21: identification with a told visible step."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from mrb.decoders import (
    _init_fit_channel,
    candidate_odor_decode_channels_known_w0,
    candidate_odor_decode_channels_likelihood_prior,
)

REPO = Path(__file__).resolve().parents[1]


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_fig21():
    return _load_module(
        REPO / "scripts" / "fig21_told_step.py", "fig21_under_test"
    )


def _load_fig21_summary():
    return _load_module(
        REPO / "scripts" / "fig21_summary.py", "fig21_summary_under_test"
    )


def _load_fig20_summary():
    return _load_module(
        REPO / "scripts" / "fig19_summary.py", "fig19_summary_for_fig21_test"
    )


def _synthetic_noisy(n_kc: int = 80, n_ch: int = 2, sigma: float = 0.25):
    """One small fly: known W0, mixed hits, continuous microscope noise."""
    rng = np.random.default_rng(1)
    weight0 = rng.integers(1, 5, size=(n_ch, n_kc)).astype(float)
    hits = rng.integers(0, 3, size=(n_ch, n_kc))
    z = rng.standard_normal((n_ch, n_kc))
    observed = weight0 * (0.4 ** hits) * np.exp(sigma * z)
    firing = np.full(n_kc, 0.1)
    codes = np.zeros((4, n_kc), dtype=float)
    for i in range(4):
        codes[i, (5 * i) : (5 * i + 6)] = 1.0
    return observed, weight0, codes, firing, sigma


def _info_arrays(info: dict[str, object]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.asarray(info["mu"], dtype=float),
        np.asarray(info["tau"], dtype=float),
        np.asarray(info["lam"], dtype=float),
    )


def test_known_r_none_matches_omitted_argument() -> None:
    """Omitting known_r and passing known_r=None must be the same decoder."""
    observed, weight0, codes, firing, sigma = _synthetic_noisy()
    omitted = candidate_odor_decode_channels_known_w0(
        observed,
        weight0,
        codes,
        firing,
        sigma=sigma,
        dropout=0.0,
        r_starts=(0.05, 0.3, 0.6, 0.85),
    )
    explicit = candidate_odor_decode_channels_known_w0(
        observed,
        weight0,
        codes,
        firing,
        sigma=sigma,
        dropout=0.0,
        r_starts=(0.05, 0.3, 0.6, 0.85),
        known_r=None,
    )
    assert np.array_equal(omitted[0], explicit[0])
    assert np.array_equal(omitted[1], explicit[1])
    assert omitted[2]["r"] == explicit[2]["r"]
    mu_a, tau_a, lam_a = _info_arrays(omitted[2])
    mu_b, tau_b, lam_b = _info_arrays(explicit[2])
    assert np.array_equal(mu_a, mu_b)
    assert np.array_equal(tau_a, tau_b)
    assert np.array_equal(lam_a, lam_b)

    connected = weight0 > 0.0
    prior_omitted = candidate_odor_decode_channels_likelihood_prior(
        observed,
        connected,
        codes,
        kind="continuous",
        mode="fit",
        rates="per_kc",
        p=firing,
        dropout=0.0,
        r_starts=(0.05, 0.3, 0.6, 0.85),
    )
    prior_explicit = candidate_odor_decode_channels_likelihood_prior(
        observed,
        connected,
        codes,
        kind="continuous",
        mode="fit",
        rates="per_kc",
        p=firing,
        dropout=0.0,
        r_starts=(0.05, 0.3, 0.6, 0.85),
        known_r=None,
    )
    assert np.array_equal(prior_omitted[0], prior_explicit[0])
    assert np.array_equal(prior_omitted[1], prior_explicit[1])
    assert prior_omitted[2]["r"] == prior_explicit[2]["r"]
    mu_a, tau_a, lam_a = _info_arrays(prior_omitted[2])
    mu_b, tau_b, lam_b = _info_arrays(prior_explicit[2])
    assert np.array_equal(mu_a, mu_b)
    assert np.array_equal(tau_a, tau_b)
    assert np.array_equal(lam_a, lam_b)


def test_known_r_holds_r_and_still_fits_other_parameters() -> None:
    """A told step is used as r; lambda (and the prior's mu, tau) still move."""
    observed, weight0, codes, firing, sigma = _synthetic_noisy()
    known = 0.3
    _scores, _pred, info = candidate_odor_decode_channels_known_w0(
        observed,
        weight0,
        codes,
        firing,
        sigma=sigma,
        dropout=0.0,
        r_starts=(0.05, 0.3, 0.6, 0.85),
        known_r=known,
    )
    assert info["r"] == known
    lam = np.asarray(info["lam"], dtype=float)
    finite = np.isfinite(lam)
    assert np.any(finite)
    assert np.max(np.abs(lam[finite] - 0.25)) > 1e-6

    connected = weight0 > 0.0
    y = np.log(observed[0, connected[0]])
    mu0, tau0, lam0 = _init_fit_channel(y)
    _ps, _pp, pinfo = candidate_odor_decode_channels_likelihood_prior(
        observed,
        connected,
        codes,
        kind="continuous",
        mode="fit",
        rates="per_kc",
        p=firing,
        dropout=0.0,
        r_starts=(0.05, 0.3, 0.6, 0.85),
        known_r=known,
    )
    assert pinfo["r"] == known
    mu = np.asarray(pinfo["mu"], dtype=float)
    tau = np.asarray(pinfo["tau"], dtype=float)
    lam_p = np.asarray(pinfo["lam"], dtype=float)
    assert abs(float(mu[0]) - mu0) > 1e-6
    assert abs(float(tau[0]) - tau0) > 1e-6
    assert abs(float(lam_p[0]) - lam0) > 1e-6


def test_known_r_below_box_raises() -> None:
    """A told step outside the EM range is rejected, not clipped."""
    observed, weight0, codes, firing, sigma = _synthetic_noisy()
    with pytest.raises(ValueError, match=r"known_r must be in"):
        candidate_odor_decode_channels_known_w0(
            observed,
            weight0,
            codes,
            firing,
            sigma=sigma,
            dropout=0.0,
            known_r=0.01,
        )
    connected = weight0 > 0.0
    with pytest.raises(ValueError, match=r"known_r must be in"):
        candidate_odor_decode_channels_likelihood_prior(
            observed,
            connected,
            codes,
            kind="continuous",
            mode="fit",
            rates="per_kc",
            p=firing,
            dropout=0.0,
            known_r=0.01,
        )


def test_score_prior_told_none_matches_fig17_score_prior() -> None:
    """score_prior_told with known_r=None is Figure 20's unknown-W0 call."""
    fig21 = _load_fig21()
    f17 = fig21.fig17()
    observed, weight0, codes, firing, _sigma = _synthetic_noisy()
    connected = weight0 > 0.0
    told = fig21.score_prior_told(
        observed, connected, codes, firing, 0.0, None
    )
    prior = f17.score_prior(observed, connected, codes, firing, 0.0, None, None)
    assert np.array_equal(told[0], prior[0])
    assert np.array_equal(told[1], prior[1])
    assert told[2]["r"] == prior[2]["r"]
    mu_a, tau_a, lam_a = _info_arrays(told[2])
    mu_b, tau_b, lam_b = _info_arrays(prior[2])
    assert np.array_equal(mu_a, mu_b)
    assert np.array_equal(tau_a, tau_b)
    assert np.array_equal(lam_a, lam_b)


def test_told_true_equals_told_physiology_at_v1() -> None:
    """At full visibility the true visible step is 1-eta."""
    fig21 = _load_fig21()
    for eta in fig21.ETAS:
        true_r = fig21.r_for_source(eta, 1.0, fig21.R_TOLD_TRUE)
        phys_r = fig21.r_for_source(eta, 1.0, fig21.R_TOLD_PHYSIOLOGY)
        assert true_r == phys_r
        assert true_r == 1.0 - float(eta)
        assert fig21.r_for_source(eta, 0.5, fig21.R_TOLD_TRUE) != phys_r
    assert fig21.r_for_source(0.6, 0.5, fig21.R_FITTED) is None


def test_expected_n_rows_and_seeds() -> None:
    """K=1 uses 100 flies; a finished block is eta × v × decoder × r_source."""
    fig21 = _load_fig21()
    per_trial = (
        len(fig21.ETAS)
        * len(fig21.VISIBILITIES)
        * len(fig21.DECODERS)
        * len(fig21.R_SOURCES)
    )
    assert fig21.expected_n_rows(1) == 1 * per_trial
    assert fig21.expected_n_rows(20) == 20 * per_trial
    assert fig21.VISIBILITIES == (0.5, 0.75, 1.0)
    assert fig21.K_VALUES == (1, 20, 160)
    assert fig21.DECODERS == ("model_b0", "model_prior_fit")
    assert fig21.seeds_for_k(1, 5000, 20, 100) == list(range(5000, 5100))
    assert fig21.seeds_for_k(20, 5000, 20, 100) == list(range(5000, 5020))
    assert fig21.seeds_for_k(160, 5000, 20, 100) == list(range(5000, 5020))


def test_identity_ignores_r_used(tmp_path: Path) -> None:
    """Figure 20 identity matches credit and rank, not the extra r_used column."""
    fig21 = _load_fig21()
    fig20_path = tmp_path / "fig20_trials.csv"
    fig20_fields = [
        "seed",
        "K",
        "eta",
        "v",
        "obs",
        "decoder",
        "trial",
        "correct_credit",
        "rank",
    ]
    rows21: list[dict[str, object]] = []
    with fig20_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fig20_fields)
        writer.writeheader()
        for eta in fig21.ETAS:
            for v in fig21.VISIBILITIES:
                for decoder in fig21.DECODERS:
                    for trial in range(fig21.IDENTITY_K):
                        writer.writerow(
                            {
                                "seed": fig21.IDENTITY_SEED,
                                "K": fig21.IDENTITY_K,
                                "eta": eta,
                                "v": v,
                                "obs": "continuous_noisy",
                                "decoder": decoder,
                                "trial": trial,
                                "correct_credit": 1.0,
                                "rank": 1,
                            }
                        )
                        rows21.append(
                            {
                                "seed": fig21.IDENTITY_SEED,
                                "K": fig21.IDENTITY_K,
                                "eta": eta,
                                "v": v,
                                "decoder": decoder,
                                "r_source": fig21.R_FITTED,
                                "trial": trial,
                                "correct_credit": 1.0,
                                "rank": 1,
                                "r_used": repr(0.9),
                            }
                        )
    fig21.check_fig20_fitted_identity(rows21, fig20_path)
    rows21[0]["correct_credit"] = 0.0
    with pytest.raises(AssertionError, match="identity mismatches"):
        fig21.check_fig20_fitted_identity(rows21, fig20_path)


def test_summary_reuses_wilson_and_records_median_r() -> None:
    """Wilson intervals match Figure 19; buckets include median_r_used."""
    summary = _load_fig21_summary()
    fig19s = _load_fig20_summary()
    assert summary.wilson_interval(10.0, 20) == fig19s.wilson_interval(10.0, 20)
    assert summary.flies_for_p001(1.0) == fig19s.flies_for_p001(1.0) == 2
    rows = summary.summarize(
        [
            {
                "K": "1",
                "eta": "0.6",
                "v": "1.0",
                "decoder": "model_b0",
                "r_source": "told_true",
                "correct_credit": "1.0",
                "rank": "1",
                "r_used": "0.4",
            },
            {
                "K": "1",
                "eta": "0.6",
                "v": "1.0",
                "decoder": "model_b0",
                "r_source": "told_true",
                "correct_credit": "0.0",
                "rank": "3",
                "r_used": "0.4",
            },
        ]
    )
    assert len(rows) == 1
    assert rows[0]["r_source"] == "told_true"
    assert rows[0]["n_trials"] == 2
    assert rows[0]["p_correct"] == pytest.approx(0.5)
    assert rows[0]["median_r_used"] == pytest.approx(0.4)
    assert rows[0]["bits"] == pytest.approx(
        summary.identification_bits(0.5), abs=1e-12
    )
