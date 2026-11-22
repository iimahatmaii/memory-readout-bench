"""Tests for the Figure 15 Poisson hit-count likelihood decoder."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import gammaln, ndtr

from mrb.decoders import (
    LLR_FLOOR,
    candidate_odor_decode_channels_likelihood,
    continuous_hit_hat,
    estimate_lambda_mle_continuous,
    estimate_lambda_mle_labels,
    label_p_weakened,
    poisson_hmax,
)


def test_poisson_hmax_tail_below_tol():
    """Cutoff leaves less than 1e-6 Poisson mass above H."""
    for lam in (0.2, 1.0, 1.7, 4.0):
        H = poisson_hmax(lam, tol=1e-6)
        # Survival P(X > H) via 1 - sum_{h=0..H} pmf.
        hs = np.arange(H + 1, dtype=float)
        log_pmf = -lam + hs * np.log(lam) - gammaln(hs + 1.0)
        cdf = float(np.exp(log_pmf).sum())
        assert 1.0 - cdf < 1e-6
        if H > 0:
            hs_m = np.arange(H, dtype=float)
            log_pmf_m = -lam + hs_m * np.log(lam) - gammaln(hs_m + 1.0)
            cdf_m = float(np.exp(log_pmf_m).sum())
            assert 1.0 - cdf_m >= 1e-6


def test_label_p_weakened_noise_free():
    """Noise-free labels: naive never weakened, depressed always weakened."""
    p0, p1 = label_p_weakened(sigma=0.0, dropout=0.0, ratio=0.2)
    assert p0 == 0.0
    assert p1 == 1.0
    p0d, p1d = label_p_weakened(sigma=0.0, dropout=0.11, ratio=0.2)
    assert p0d == 0.0
    assert p1d == pytest.approx(0.89)


def test_label_p_weakened_noisy_matches_ndtr():
    """Noisy P(weakened | h) is Phi of the log-threshold, times (1-d)."""
    sigma, dropout, ratio = 0.52, 0.11, 0.2
    p0, p1 = label_p_weakened(sigma, dropout, ratio)
    keep = 1.0 - dropout
    z0 = np.log(0.5) / sigma
    z1 = (np.log(0.5) - np.log(ratio)) / sigma
    assert p0 == pytest.approx(keep * float(ndtr(z0)))
    assert p1 == pytest.approx(keep * float(ndtr(z1)))


def test_labels_mle_equals_minus_log_one_minus_q():
    """Noise-free labels: MLE(lambda) = -log(1-q) within 1e-6."""
    n_conn = 50
    n_weak = 20
    q = n_weak / n_conn
    p0, p1 = label_p_weakened(0.0, 0.0, 0.2)
    lam = estimate_lambda_mle_labels(n_weak, n_conn, p0, p1)
    assert lam == pytest.approx(-np.log(1.0 - q), abs=1e-6)


def test_continuous_mle_equals_mean_hit_count():
    """Noise-free continuous: Poisson MLE is the mean of h_hat."""
    h = np.array([0, 0, 1, 1, 2, 0], dtype=float)
    lam = estimate_lambda_mle_continuous(h)
    assert lam == pytest.approx(float(h.mean()), abs=1e-6)


def test_continuous_hit_hat_recovers_integer_powers():
    W0 = np.array([[2.0, 3.0, 4.0, 0.0]], dtype=float)
    eta = 0.8
    W = W0 * np.array([[(1.0 - eta) ** n for n in (0, 1, 2, 0)]], dtype=float)
    h = continuous_hit_hat(W, W0, eta)
    assert h.tolist() == [[0, 1, 2, 0]]


def test_k1_noise_free_auc_is_one():
    """K=1, continuous noise-free, exact baseline: AUC is 1.0."""
    eta = 0.8
    r = 1.0 - eta
    W0 = np.ones((2, 6), dtype=float)
    W = W0.copy()
    W[0, :3] *= r
    k = np.array(
        [
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        ]
    )
    scores, pred, _lse = candidate_odor_decode_channels_likelihood(
        W, W0, k, kind="continuous", eta=eta
    )
    assert float(scores[0]) > float(scores[1])
    assert int(pred[0]) == 0
    y = np.array([1, 0])
    # Two-point AUC is 1 iff the trained odor ranks above the distractor.
    auc = 1.0 if scores[0] > scores[1] else 0.0
    assert auc == 1.0
    assert y.shape[0] == 2


def test_hand_llr_labels_noise_free():
    """Tiny labels case: odor LLR matches a hand log-likelihood ratio."""
    W0 = np.ones((1, 5), dtype=float)
    W = np.array([[0.2, 0.2, 1.0, 1.0, 1.0]])
    k = np.array([[1.0, 1.0, 0.0, 0.0, 0.0]])
    p0, p1 = label_p_weakened(0.0, 0.0, 0.2)
    lam = estimate_lambda_mle_labels(2, 5, p0, p1)
    q = 2.0 / 5.0
    assert lam == pytest.approx(-np.log(1.0 - q), abs=1e-6)
    # Both active synapses are weakened. P(weak|H1)=1, P(weak|H0)=1-exp(-lam).
    p_w0 = 1.0 - float(np.exp(-lam))
    hand = 2.0 * (0.0 - np.log(p_w0))
    scores, pred, scores_lse = candidate_odor_decode_channels_likelihood(
        W, W0, k, kind="labels", eta=0.8, sigma=0.0, dropout=0.0, ratio=0.2
    )
    assert float(scores[0]) == pytest.approx(hand, abs=1e-10)
    assert float(scores_lse[0]) == pytest.approx(hand, abs=1e-10)
    assert int(pred[0]) == 0


def test_hand_llr_continuous_h0_clamped():
    """Continuous: one hit and one miss; h=0 uses the log(1e-12) floor."""
    eta = 0.8
    r = 1.0 - eta
    W0 = np.ones((1, 4), dtype=float)
    W = np.array([[r, 1.0, 1.0, 1.0]])
    k = np.array([[1.0, 1.0, 0.0, 0.0]])
    h_hat = continuous_hit_hat(W, W0, eta)
    assert h_hat.tolist() == [[1, 0, 0, 0]]
    lam = estimate_lambda_mle_continuous(h_hat[0, W0[0] > 0])
    # h=1: LLR = log(1) - log(lam); h=0: floor - (-lam) = floor + lam.
    hand = (np.log(1.0) - np.log(lam)) + (LLR_FLOOR + lam)
    scores, _, _ = candidate_odor_decode_channels_likelihood(
        W, W0, k, kind="continuous", eta=eta, llr_floor=LLR_FLOOR
    )
    assert float(scores[0]) == pytest.approx(hand, abs=1e-10)


def test_zero_anatomy_does_not_change_scores():
    """W0 == 0 synapses are skipped even if W_obs is nonsense."""
    eta = 0.8
    r = 1.0 - eta
    W0 = np.array([[1.0, 1.0, 0.0]], dtype=float)
    W = np.array([[r, 1.0, 99.0]], dtype=float)
    k = np.array([[1.0, 1.0, 1.0]])
    scores, _, _ = candidate_odor_decode_channels_likelihood(
        W, W0, k, kind="continuous", eta=eta
    )
    W0_no_zero = np.array([[1.0, 1.0]], dtype=float)
    W_no_zero = np.array([[r, 1.0]], dtype=float)
    k_no_zero = np.array([[1.0, 1.0]])
    scores2, _, _ = candidate_odor_decode_channels_likelihood(
        W_no_zero, W0_no_zero, k_no_zero, kind="continuous", eta=eta
    )
    assert float(scores[0]) == pytest.approx(float(scores2[0]), abs=1e-12)


def test_labels_oracle_and_assumed_eta_identical():
    """Eta does not enter label emission, so oracle and assumed-0.8 match."""
    W0 = np.array([[2.0, 3.0, 0.0, 4.0], [0.0, 5.0, 6.0, 1.0]], dtype=float)
    W = W0.copy()
    W[0, 0] *= 0.4
    W[1, 1] *= 0.4
    k = np.array([[1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
    a, pa, la = candidate_odor_decode_channels_likelihood(
        W, W0, k, kind="labels", eta=0.6, sigma=0.0, dropout=0.0, ratio=0.2
    )
    b, pb, lb = candidate_odor_decode_channels_likelihood(
        W, W0, k, kind="labels", eta=0.8, sigma=0.0, dropout=0.0, ratio=0.2
    )
    assert np.allclose(a, b, rtol=0.0, atol=0.0)
    assert np.array_equal(pa, pb)
    assert np.allclose(la, lb, rtol=0.0, atol=0.0)
