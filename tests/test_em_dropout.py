"""Continuous EM with missed contacts (dropout).

The decoder's own model: each contact's hit count is h ~ Poisson(lam * w);
with probability d the contact is missed and shows no shift; the observed
log size is mu + (1 - D) * h * log(r) plus normal noise. The M-step must use
the posterior moments of the visible count (1 - D) * h for the size mean,
the step and the spread, and those of h for the hit rate. Found by an
outside review (2026-11-24, finding P2-1): before the fix, these tests
failed (one-memory step 0.62 instead of 0.10; the likelihood fell by
about 2.8 during EM).
"""

from __future__ import annotations

import numpy as np
import pytest

from mrb import decoders as D
from mrb.decoders import (
    candidate_odor_decode_channels_known_w0,
    candidate_odor_decode_channels_likelihood_prior,
)


def _prior_one_channel(r_true: float, dropout: float) -> dict[str, object]:
    """One lognormal channel; a fraction ``dropout`` of contacts hides its hits."""
    rng = np.random.default_rng(0)
    n = 2000
    mu, spread, lam = 2.0, 0.30, 0.50
    log_w0 = rng.normal(mu, spread, size=n)
    hits = rng.poisson(lam, size=n)
    missed = rng.random(n) < dropout
    y = log_w0 + np.where(missed, 0.0, hits * np.log(r_true))
    observed = np.exp(y)[None, :]
    connected = np.ones_like(observed, dtype=bool)
    _, _, info = candidate_odor_decode_channels_likelihood_prior(
        observed,
        connected,
        np.zeros(n),
        kind="continuous",
        mode="fit",
        rates="channel",
        dropout=dropout,
    )
    return info


@pytest.mark.parametrize("r_true", [0.20, 0.05, 0.40])
def test_prior_fit_recovers_parameters_with_dropout(r_true: float) -> None:
    """Unknown W0, 11% missed contacts: EM recovers mu, spread, rate and step."""
    info = _prior_one_channel(r_true, dropout=0.11)
    assert abs(float(np.asarray(info["mu"])[0]) - 2.0) < 0.05
    assert abs(float(np.asarray(info["tau"])[0]) - 0.30) < 0.05
    assert abs(float(np.asarray(info["lam"])[0]) - 0.50) < 0.05
    assert abs(float(info["r"]) - r_true) < 0.03


def _known_w0_one_memory(seed: int, r_true: float, dropout: float = 0.11) -> float:
    """36 channels; one memory weakens 40 contacts on channel 0; noisy sizes."""
    rng = np.random.default_rng(seed)
    n_ch, n_kc, n_hit, sigma = 36, 400, 40, 0.52
    W0 = np.exp(rng.normal(2.0, 0.5, size=(n_ch, n_kc)))
    p = np.full(n_kc, 0.05)
    hits = np.zeros((n_ch, n_kc))
    hits[0, :n_hit] = 1.0
    missed = rng.random((n_ch, n_kc)) < dropout
    shrink = np.where(missed, 1.0, r_true ** hits)
    noise = np.exp(sigma * rng.standard_normal((n_ch, n_kc)))
    W_obs = W0 * shrink * noise
    _, _, info = candidate_odor_decode_channels_known_w0(
        W_obs, W0, np.zeros(n_kc), p, sigma=sigma, dropout=dropout
    )
    return float(info["r"])


def test_known_w0_fit_recovers_step_with_dropout() -> None:
    """Known W0, one memory, 11% missed contacts: the fitted step is the true 0.10."""
    r_hat = _known_w0_one_memory(seed=0, r_true=0.10)
    assert abs(r_hat - 0.10) < 0.03


@pytest.mark.parametrize("update_location", [True, False])
def test_em_updates_never_lower_the_likelihood(update_location: bool) -> None:
    """Unequal spreads and dropout: every EM update keeps or raises the likelihood."""
    rng = np.random.default_rng(0)
    dropout = 0.11
    spreads = (0.35, 0.6, 0.9, 1.2)
    usable: list[dict[str, object]] = []
    for m, spread in enumerate(spreads):
        n = 800
        w = rng.uniform(0.02, 0.3, n)
        h = rng.poisson(2.0 * w)
        missed = rng.random(n) < dropout
        base = rng.normal(1.5 + 0.3 * m, spread, n) if update_location else rng.normal(0.0, 0.52, n)
        y = base + np.where(missed, 0.0, h * np.log(0.3))
        usable.append({"m": m, "idx": np.arange(n), "y": y, "w": w, "n": n, "skip": False})
    n_ch = len(spreads)
    if update_location:
        mu = np.array([float(np.median(ch["y"])) for ch in usable])
        tau = np.array([D._init_fit_channel(np.asarray(ch["y"]))[1] for ch in usable])
    else:
        mu = np.zeros(n_ch)
        tau = np.full(n_ch, 0.52)
    lam = np.full(n_ch, 0.25)
    r = 0.6
    cutoff = 12
    ll, packs = D._continuous_estep(usable, mu, tau, lam, r, dropout, cutoff=cutoff)
    for _ in range(40):
        mu, tau, lam, r = D._continuous_mstep(packs, mu, tau, lam, r, update_location)
        new_ll, packs = D._continuous_estep(usable, mu, tau, lam, r, dropout, cutoff=cutoff)
        assert new_ll >= ll - 1e-9
        ll = new_ll
    assert abs(r - 0.3) < 0.05
