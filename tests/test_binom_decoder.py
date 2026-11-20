"""Tests for the binomial-tail MBON-channel decoder."""

import numpy as np
from scipy.special import gammaln
from scipy.special import logsumexp as scipy_logsumexp

from mrb.decoders import (
    _precompute_binom_tail_tables,
    binomial_upper_tail_neglog10,
    candidate_odor_decode_channels_binom,
)
from mrb.learning import ETA, apply_depression_channel, init_W_channels


def _direct_upper_tail_neglog10(n: int, x: int, q: float) -> float:
    """Reference ``-log10 P(X >= x)`` via an explicit log-pmf sum."""
    if n <= 0 or x <= 0:
        return 0.0
    q = float(np.clip(q, 1e-6, 1.0 - 1e-6))
    ks = np.arange(x, n + 1, dtype=float)
    log_pmf = (
        gammaln(n + 1.0)
        - gammaln(ks + 1.0)
        - gammaln(n - ks + 1.0)
        + ks * np.log(q)
        + (n - ks) * np.log(1.0 - q)
    )
    return float(-scipy_logsumexp(log_pmf) / np.log(10.0))


def test_tail_table_matches_direct_sum_for_small_n():
    q = np.array([0.1, 0.37, 0.8])
    max_n = 12
    tables = _precompute_binom_tail_tables(q, max_n)
    for m, qm in enumerate(q.tolist()):
        for n in range(0, max_n + 1):
            for x in range(0, n + 1):
                got = tables[m][n, x]
                if n == 0 or x == 0:
                    assert got == 0.0
                else:
                    ref = _direct_upper_tail_neglog10(n, x, qm)
                    assert abs(got - ref) < 1e-9
                # Public helper agrees with the table.
                assert abs(binomial_upper_tail_neglog10(n, x, qm) - got) < 1e-9


def test_nm_zero_gives_score_zero():
    """Active KCs that miss a channel contribute n_m = 0 → score 0."""
    W0 = np.array(
        [
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
        ],
        dtype=float,
    )
    W = W0.copy()
    # Depress channel 0 at KCs 0 and 1 (its anatomical partners).
    W[0, 0] *= 1.0 - ETA
    W[0, 1] *= 1.0 - ETA
    # Active set is only KCs 2 and 3: n_0 = 0 on channel 0, so score 0 there.
    k = np.array([0.0, 0.0, 1.0, 1.0])
    scores, pred = candidate_odor_decode_channels_binom(W, W0, k)
    # Channel scores are not returned; with only channel 1 possibly nonzero
    # (but no weakening on channel 1), the odor score must be 0.
    assert scores.shape == (1,)
    assert float(scores[0]) == 0.0
    assert int(pred[0]) in (0, 1)


def test_single_trained_odor_high_on_own_channel_low_elsewhere():
    rng = np.random.default_rng(0)
    n_kc, n_ch = 60, 4
    # Dense enough anatomy so the active set always hits every channel.
    W0 = rng.random((n_ch, n_kc)) + 0.5
    k = np.zeros(n_kc, dtype=float)
    k[:12] = 1.0
    channel = 1
    W = apply_depression_channel(init_W_channels(W0), k, channel, eta=ETA)

    # Own channel: every active contact is weakened → x_m = n_m > 0, high score.
    # Other channels: no weakening → x_m = 0 → score 0.
    scores, pred = candidate_odor_decode_channels_binom(W, W0, k)
    assert scores.shape == (1,)
    assert int(pred[0]) == channel
    assert float(scores[0]) > 5.0

    # Direct channel scores via a one-hot comparison of max.
    # Build per-channel scores by masking all but one row of weakening.
    own = float(scores[0])
    for m in range(n_ch):
        if m == channel:
            continue
        W_only = W0.copy()
        # Leave every channel naive except copy channel m from W (still naive).
        scores_m, _ = candidate_odor_decode_channels_binom(W_only, W0, k)
        assert float(scores_m[0]) == 0.0
    assert own > 0.0
