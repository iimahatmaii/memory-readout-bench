"""Candidate-odor and blind memory decoders from connectome (J, W)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, logsumexp, ndtr

from mrb.circuit import F, NORMALIZE_NONE, encode_odors, n_active_kcs
from mrb.learning import APPROACH, AVOID, ETA, PUNISH, REWARD

# Floor and ceiling for the background weakened fraction q_m so log(q) and
# log(1-q) stay finite when a channel is fully naive or fully depressed.
_Q_EPS = 1e-6
_LN10 = float(np.log(10.0))
# Floor for per-synapse log P(obs | hypothesis) when the emission is exactly 0.
LLR_FLOOR = float(np.log(1e-12))
_LAM_LO = 1e-4
_LAM_HI = 10.0
_HMAX_TOL = 1e-6
_KIND_CONTINUOUS = "continuous"
_KIND_LABELS = "labels"


def binomial_upper_tail_neglog10(n: int, x: int, q: float) -> float:
    """``-log10`` of the Binomial(n, q) upper tail ``P(X >= x)``.

    Biologically: under a null where each connected active Kenyon cell is
    weakened independently with probability ``q`` (the channel-wide weakened
    fraction), this is how surprising an observed count of weakened active
    contacts is. Larger values mean a denser footprint than chance.

    Parameters
    ----------
    n : number of active KCs that contact the channel (``n_m``).
    x : number of those that are weakened (``x_m``).
    q : background weakened fraction on the channel, clipped away from 0/1.

    Returns
    -------
    score : ``-log10 P(X >= x)``. Returns 0 when ``n == 0`` or ``x == 0``.
    """
    if n <= 0 or x <= 0:
        return 0.0
    if x > n:
        # Impossible under the binomial support; treat as infinitely surprising.
        return float("inf")
    q = float(np.clip(q, _Q_EPS, 1.0 - _Q_EPS))
    log_q = np.log(q)
    log_1mq = np.log(1.0 - q)
    ks = np.arange(x, n + 1, dtype=float)
    log_pmf = (
        gammaln(n + 1.0)
        - gammaln(ks + 1.0)
        - gammaln(n - ks + 1.0)
        + ks * log_q
        + (n - ks) * log_1mq
    )
    return float(-logsumexp(log_pmf) / _LN10)


def _precompute_binom_tail_tables(
    q: np.ndarray, max_n: int
) -> list[np.ndarray]:
    """Per-channel lookup of ``-log10`` upper tails for ``n, x <= max_n``.

    Biologically: each MBON channel has its own background weakened rate
    ``q_m``. Precomputing every ``(n, x)`` score once lets many odors reuse
    the same null model without summing the binomial series each time.

    Parameters
    ----------
    q : weakened fraction per channel, shape (n_channels,).
    max_n : largest active-connected count that will be looked up.

    Returns
    -------
    tables : list of arrays; ``tables[m][n, x]`` is the channel-``m`` score.
        Entries with ``x == 0`` or ``n == 0`` are 0 by definition.
    """
    if max_n < 0:
        raise ValueError(f"max_n must be >= 0, got {max_n}")
    tables: list[np.ndarray] = []
    # Precompute gammaln(0)..gammaln(max_n+1) once for all channels.
    gl = gammaln(np.arange(max_n + 2, dtype=float))
    for qm in np.asarray(q, dtype=float).ravel():
        qm = float(np.clip(qm, _Q_EPS, 1.0 - _Q_EPS))
        log_q = np.log(qm)
        log_1mq = np.log(1.0 - qm)
        tab = np.zeros((max_n + 1, max_n + 1), dtype=float)
        for n in range(1, max_n + 1):
            ks = np.arange(n + 1, dtype=float)
            log_pmf = (
                gl[n + 1]
                - gl[(ks + 1).astype(int)]
                - gl[(n - ks + 1).astype(int)]
                + ks * log_q
                + (n - ks) * log_1mq
            )
            # Reverse cumulative logsumexp: tail_log[x] = logsumexp(log_pmf[x:]).
            # Stable recurrence: from the right, log(exp(a)+exp(b)).
            tail_log = np.empty(n + 1, dtype=float)
            tail_log[n] = log_pmf[n]
            for x in range(n - 1, -1, -1):
                a = tail_log[x + 1]
                b = log_pmf[x]
                mx = a if a > b else b
                tail_log[x] = mx + np.log(np.exp(a - mx) + np.exp(b - mx))
            # x == 0 stays 0 by definition; x >= 1 uses -log10 of the tail.
            tab[n, 1 : n + 1] = -tail_log[1 : n + 1] / _LN10
        tables.append(tab)
    return tables

# Default k-WTA count at project scale (round(0.05 * 2000) = 100).
_DEFAULT_TOP_K = 100


def top_k_kc_code(J: np.ndarray, odor: np.ndarray, k: int = _DEFAULT_TOP_K) -> np.ndarray:
    """Binary KC code from the top-``k`` KCs by drive, via ``np.argpartition``.

    Biologically: same sparse coding as ``encode_odors`` (APL-like k-WTA), but
    uses argpartition for speed inside peel hill-climbing. For continuous random
    odors ties are negligible, so the active set matches ``encode_odors``.

    Parameters
    ----------
    J : PN→KC connectivity, shape (n_kc, n_pn).
    odor : PN activity pattern, shape (n_pn,).
    k : number of winning KCs (default 100 = round(f · N_KC) at project scale).

    Returns
    -------
    code : binary vector of shape (n_kc,) with exactly ``k`` ones (or fewer if
        ``k > n_kc``).
    """
    odor = np.asarray(odor, dtype=float).ravel()
    drive = J @ odor
    n_kc = drive.shape[0]
    k_eff = min(k, n_kc)
    if k_eff < 1:
        return np.zeros(n_kc, dtype=float)
    # Largest k_eff drives: unsorted indices in the last k_eff positions.
    winners = np.argpartition(drive, -k_eff)[-k_eff:]
    code = np.zeros(n_kc, dtype=float)
    code[winners] = 1.0
    return code


def candidate_odor_decode(
    W: np.ndarray,
    J: np.ndarray,
    candidates: np.ndarray | list[np.ndarray],
    f: float = F,
    normalize: str = NORMALIZE_NONE,
) -> tuple[np.ndarray, list[str]]:
    """Score candidate odors by overlap of their KC codes with depressed synapses.

    Biologically: after dopamine-gated learning, conditioned odors leave a
    footprint as depressed KC→MBON synapses. Given only the connectome (``J``,
    ``W``) and a candidate odor list, we re-encode each odor through ``J``,
    measure how much its KC population overlaps depressed weights in each MBON
    compartment, and treat that drop (vs naive weights of 1) as evidence the
    odor was conditioned. Approach-compartment depression predicts punishment;
    avoid-compartment depression predicts reward.

    Parameters
    ----------
    W : trained KC→MBON weights, shape (2, n_kc). Row 0 = approach, row 1 = avoid.
    J : PN→KC connectivity, shape (n_kc, n_pn).
    candidates : odor PN patterns, shape (n_candidates, n_pn), or a list of
        length-``n_pn`` vectors.
    f : KC coding level passed to ``encode_odors``.
    normalize : KC input normalization passed to ``encode_odors`` (must match
        the scheme used during training).

    Returns
    -------
    scores : array of shape (n_candidates,). Conditioned evidence =
        max(drop_approach, drop_avoid), where drop is the reduction in MBON
        drive relative to naive weights of 1.
    predicted_valences : list of ``"punish"`` or ``"reward"`` per candidate.
        ``"punish"`` if approach drop exceeds avoid drop, else ``"reward"``.
    """
    odors = np.asarray(candidates, dtype=float)
    if odors.ndim == 1:
        odors = odors[np.newaxis, :]
    if odors.ndim != 2:
        raise ValueError(f"candidates must be 1D or 2D, got shape {odors.shape}")

    k = encode_odors(J, odors, f=f, normalize=normalize)  # (n_candidates, n_kc)
    # Drop vs naive W=1: sum_i k_i * (1 - W[row, i]) = ||k||_1 - W[row]·k
    k_sum = k.sum(axis=1)
    drop_approach = k_sum - k @ W[APPROACH]
    drop_avoid = k_sum - k @ W[AVOID]

    scores = np.maximum(drop_approach, drop_avoid)
    predicted_valences = [
        PUNISH if da > dv else REWARD
        for da, dv in zip(drop_approach, drop_avoid)
    ]
    return scores, predicted_valences


def blind_decode(
    W: np.ndarray,
    J: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, np.ndarray | None]:
    """Reconstruct conditioned odor PN patterns from depressed KC→MBON weights.

    Biologically: dopamine-gated learning leaves a footprint as depressed
    synapses onto one MBON compartment. Without candidate odors, we identify
    the depressed Kenyon cells (``W < threshold``) and back-project through
    the PN→KC matrix ``J``: the mean of those KC input rows is an estimate of
    the PN-space odor that drove them. Approach-compartment depression
    (punishment) and avoid-compartment depression (reward) are decoded
    separately.

    Parameters
    ----------
    W : observed KC→MBON weights, shape (2, n_kc). Row 0 = approach, row 1 =
        avoid.
    J : PN→KC connectivity, shape (n_kc, n_pn).
    threshold : synapses below this value are treated as depressed.

    Returns
    -------
    estimates : ``{"punish": array|(None), "reward": array|(None)}``. Each
        estimate is a PN-space vector of shape ``(n_pn,)``, or ``None`` if that
        compartment has no depressed synapses.
    """
    estimates: dict[str, np.ndarray | None] = {}
    for valence, row in ((PUNISH, APPROACH), (REWARD, AVOID)):
        depressed = np.flatnonzero(W[row] < threshold)
        if depressed.size == 0:
            estimates[valence] = None
        else:
            estimates[valence] = J[depressed].mean(axis=0)
    return estimates


def peel_decode(
    W: np.ndarray,
    J: np.ndarray,
    eta: float = ETA,
    threshold: float = 0.5,
    max_memories: int = 20,
    n_starts: int = 6,
    n_iters: int = 400,
    min_score: float = 25.0,
    rng: np.random.Generator | None = None,
) -> dict[str, list[np.ndarray]]:
    """Peel successive odor estimates from a blend of depressed KC→MBON weights.

    Biologically: when several memories depress the same MBON compartment, the
    depressed KC set is a union (blend). Peeling finds one odor whose sparse KC
    code explains the current drop, then undoes one depression event at those
    KCs (``W ← min(W / (1-η), 1)``) and repeats — recovering memories one at a
    time without candidate odors. Approach-row depression → punishment;
    avoid-row → reward. ``W`` is never mutated.

    Parameters
    ----------
    W : observed KC→MBON weights, shape (2, n_kc). Row 0 = approach, row 1 =
        avoid.
    J : PN→KC connectivity, shape (n_kc, n_pn).
    eta : depression strength used during learning (for the peel undo step).
    threshold : synapses below this value count as currently depressed.
    max_memories : maximum peels per compartment.
    n_starts : random restarts of the odor hill-climb per peel.
    n_iters : hill-climb proposals per start.
    min_score : stop peeling a compartment when the best start scores below
        this (``score = drop · k(o)``).
    rng : seeded NumPy Generator; required.

    Returns
    -------
    estimates : ``{"punish": [...], "reward": [...]}``. Each list holds PN-space
        odor estimates of shape ``(n_pn,)`` in peel order.
    """
    if rng is None:
        raise ValueError("rng (np.random.Generator) must be provided explicitly")
    if not (0.0 < eta < 1.0):
        raise ValueError(f"eta must be in (0, 1) for peel undo, got {eta}")

    n_kc, n_pn = J.shape
    top_k = n_active_kcs(n_kc, F)
    n_perturb = max(1, int(round(0.3 * n_pn)))

    out: dict[str, list[np.ndarray]] = {PUNISH: [], REWARD: []}

    for valence, row in ((PUNISH, APPROACH), (REWARD, AVOID)):
        Wr = np.asarray(W[row], dtype=float).copy()
        found: list[np.ndarray] = []

        for _ in range(max_memories):
            depressed = np.flatnonzero(Wr < threshold)
            if depressed.size < 20:
                break

            drop = 1.0 - Wr

            def score(o: np.ndarray) -> float:
                return float(drop @ top_k_kc_code(J, o, k=top_k))

            best_o: np.ndarray | None = None
            best_s = -np.inf

            for _start in range(n_starts):
                n_sample = min(30, depressed.size)
                subset = rng.choice(depressed, size=n_sample, replace=False)
                o = J[subset].mean(axis=0) + rng.normal(0.0, 0.02, size=n_pn)
                o = np.maximum(o, 0.0)
                s = score(o)

                for _it in range(n_iters):
                    o2 = o.copy()
                    idx = rng.choice(n_pn, size=n_perturb, replace=False)
                    o2[idx] += rng.normal(0.0, 0.05, size=n_perturb)
                    o2 = np.maximum(o2, 0.0)
                    s2 = score(o2)
                    if s2 >= s:
                        o = o2
                        s = s2

                if s > best_s:
                    best_s = s
                    best_o = o

            assert best_o is not None
            if best_s < min_score:
                break

            code = top_k_kc_code(J, best_o, k=top_k)
            active = code > 0
            # Undo one multiplicative depression event at the recovered KCs.
            Wr[active] = np.minimum(Wr[active] / (1.0 - eta), 1.0)
            found.append(best_o)

        out[valence] = found

    return out


def candidate_odor_decode_channels(
    W: np.ndarray,
    W0: np.ndarray,
    J: np.ndarray,
    candidates: np.ndarray | list[np.ndarray],
    f: float = F,
    normalize: str = NORMALIZE_NONE,
) -> tuple[np.ndarray, np.ndarray]:
    """Score candidate odors by the largest fractional drop across MBON channels.

    Biologically: a memory depresses one MBON type's synapses at the KCs that
    fired. For channel ``m`` the fractional drop is
    ``1 - (k @ W[m]) / (k @ W0[m])``, the fraction of that channel's naive
    drive that learning removed. If the odor's active KCs have no synapses
    onto the channel (``k @ W0[m] == 0``), the drop is 0. The odor score is
    the max over channels; the predicted channel is the argmax.

    Parameters
    ----------
    W : trained KC→MBON weights, shape (n_channels, n_kc).
    W0 : naive anatomical weights, same shape as ``W``.
    J : PN→KC connectivity, shape (n_kc, n_pn).
    candidates : odor PN patterns, shape (n_candidates, n_pn) or one odor.
    f : KC coding level passed to ``encode_odors``.
    normalize : KC input normalization passed to ``encode_odors``.

    Returns
    -------
    scores : array of shape (n_candidates,). Max fractional drop over channels.
    pred_channel : int array of shape (n_candidates,). Argmax channel index.
    """
    odors = np.asarray(candidates, dtype=float)
    if odors.ndim == 1:
        odors = odors[np.newaxis, :]
    if odors.ndim != 2:
        raise ValueError(f"candidates must be 1D or 2D, got shape {odors.shape}")

    W = np.asarray(W, dtype=float)
    W0 = np.asarray(W0, dtype=float)
    if W.shape != W0.shape or W.ndim != 2:
        raise ValueError(
            f"W and W0 must share shape (n_channels, n_kc), got {W.shape} and {W0.shape}"
        )
    if W.shape[1] != J.shape[0]:
        raise ValueError(
            f"W columns {W.shape[1]} != J rows {J.shape[0]}"
        )

    k = encode_odors(J, odors, f=f, normalize=normalize)  # (n_candidates, n_kc)
    drive = k @ W.T
    drive0 = k @ W0.T
    frac = np.zeros_like(drive)
    connected = drive0 != 0.0
    frac[connected] = 1.0 - drive[connected] / drive0[connected]

    scores = frac.max(axis=1)
    pred_channel = np.argmax(frac, axis=1).astype(int)
    return scores, pred_channel


def candidate_odor_decode_channels_binom(
    W: np.ndarray,
    W0: np.ndarray,
    k_active: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Score KC codes by a binomial-tail enrichment of weakened contacts.

    Biologically: a conditioned odor fires a sparse KC set. On channel ``m``,
    let ``C_m`` be the active KCs that contact the channel (``W0[m, i] > 0``),
    ``n_m = |C_m|``, and ``x_m`` the number of those with
    ``W[m, i] < 0.5 * W0[m, i]`` (weakened by learning). The background rate
    ``q_m`` is the fraction of *all* KCs that contact channel ``m`` and are
    weakened. The channel score is ``-log10 P(Binomial(n_m, q_m) >= x_m)``;
    it is 0 if ``n_m = 0`` or ``x_m = 0``. The odor score is the max over
    channels; the predicted channel is the argmax. Per-channel upper-tail
    tables are precomputed once for ``n, x`` up to the densest active set.

    Parameters
    ----------
    W : trained KC→MBON weights, shape (n_channels, n_kc).
    W0 : naive anatomical weights, same shape as ``W``.
    k_active : binary KC codes, shape (n_kc,) or (n_odors, n_kc).

    Returns
    -------
    scores : array of shape (n_odors,). Max binomial-tail score over channels.
    pred_channel : int array of shape (n_odors,). Argmax channel index.
    """
    W = np.asarray(W, dtype=float)
    W0 = np.asarray(W0, dtype=float)
    if W.shape != W0.shape or W.ndim != 2:
        raise ValueError(
            f"W and W0 must share shape (n_channels, n_kc), got {W.shape} and {W0.shape}"
        )
    k = np.asarray(k_active, dtype=float)
    if k.ndim == 1:
        k = k[np.newaxis, :]
    if k.ndim != 2:
        raise ValueError(f"k_active must be 1D or 2D, got shape {k.shape}")
    n_channels, n_kc = W.shape
    if k.shape[1] != n_kc:
        raise ValueError(f"k_active width {k.shape[1]} != W columns {n_kc}")

    connected = W0 > 0.0
    weakened = (W < 0.5 * W0) & connected
    n_conn = connected.sum(axis=1).astype(float)
    n_weak = weakened.sum(axis=1).astype(float)
    q = np.zeros(n_channels, dtype=float)
    nonzero = n_conn > 0.0
    q[nonzero] = n_weak[nonzero] / n_conn[nonzero]
    q = np.clip(q, _Q_EPS, 1.0 - _Q_EPS)

    active = k > 0.0
    max_n = int(active.sum(axis=1).max()) if active.size else 0
    tables = _precompute_binom_tail_tables(q, max_n)

    n_odors = k.shape[0]
    channel_scores = np.zeros((n_odors, n_channels), dtype=float)
    for m in range(n_channels):
        # Active KCs that anatomically contact this channel.
        in_C = active & connected[m]
        n_m = in_C.sum(axis=1).astype(int)
        x_m = (in_C & weakened[m]).sum(axis=1).astype(int)
        # tables[m][n, 0] and tables[m][0, :] are 0 by construction.
        channel_scores[:, m] = tables[m][n_m, x_m]

    scores = channel_scores.max(axis=1)
    pred_channel = np.argmax(channel_scores, axis=1).astype(int)
    return scores, pred_channel


def poisson_hmax(lam: float, tol: float = _HMAX_TOL) -> int:
    """Smallest ``H`` with Poisson(``lam``) survival ``P(X > H) < tol``.

    Biologically: hit counts on a KC→MBON contact are modeled as Poisson.
    Truncating the support at this ``H`` drops less than ``tol`` of the
    probability mass of background hits.

    Parameters
    ----------
    lam : Poisson mean (expected extra hits on the channel).
    tol : allowed truncated tail probability.

    Returns
    -------
    H : nonnegative integer cutoff.
    """
    lam = float(lam)
    if lam < 0.0:
        raise ValueError(f"lam must be >= 0, got {lam}")
    if tol <= 0.0 or tol >= 1.0:
        raise ValueError(f"tol must be in (0, 1), got {tol}")
    if lam == 0.0:
        return 0
    log_p = -lam
    cdf = float(np.exp(log_p))
    h = 0
    while 1.0 - cdf > tol and h < 1000:
        h += 1
        log_p += np.log(lam) - np.log(h)
        cdf = min(1.0, cdf + float(np.exp(log_p)))
    return h


def label_p_weakened(
    sigma: float,
    dropout: float,
    ratio: float,
) -> tuple[float, float]:
    """P(observed label = weakened | h=0) and P(weakened | h>=1).

    Biologically: the decoder sees only whether a contact looks weakened
    (``W_obs < 0.5 * W0_hat``), not the graded size. Under the Figure 12
    microscope, naive contacts are log-normal around ``W0_hat`` and depressed
    contacts around ``ratio * W0_hat``; dropout restores ``W0_hat`` (never
    weakened relative to itself). ``W0_hat`` cancels, so both probabilities
    are the same for every anatomical synapse.

    Noise-free (``sigma = dropout = 0``, ``ratio < 0.5``): ``(0, 1)``.

    Parameters
    ----------
    sigma : log-normal size-noise scale; 0 is a point mass at the mean size.
    dropout : probability the contact is missed and filled back as ``W0_hat``.
    ratio : depressed-state size relative to ``W0_hat`` (Figure 12 uses 0.2).

    Returns
    -------
    p0, p1 : P(weakened | h=0), P(weakened | h>=1).
    """
    if sigma < 0.0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    if not (0.0 <= dropout <= 1.0):
        raise ValueError(f"dropout must be in [0, 1], got {dropout}")
    if ratio <= 0.0:
        raise ValueError(f"ratio must be > 0, got {ratio}")
    keep = 1.0 - float(dropout)
    if sigma == 0.0:
        # Point mass at W0_hat (h=0) or ratio*W0_hat (h>=1); dropout → W0_hat.
        p0 = 0.0
        p1 = keep if ratio < 0.5 else 0.0
        return p0, p1
    # P(mu * exp(sigma Z) < 0.5 W0_hat) = Phi((log 0.5 - log(mu/W0_hat)) / sigma)
    z0 = float(np.log(0.5)) / float(sigma)
    z1 = float(np.log(0.5) - np.log(ratio)) / float(sigma)
    p0 = keep * float(ndtr(z0))
    p1 = keep * float(ndtr(z1))
    return p0, p1


def _finite_log(p: float, floor: float) -> float:
    """``log(p)`` with a floor when ``p`` is 0 or negative."""
    if p <= 0.0:
        return float(floor)
    return float(np.log(p))


def estimate_lambda_mle_labels(
    n_weak: int,
    n_conn: int,
    p0: float,
    p1: float,
) -> float:
    """MLE of Poisson ``lambda`` from binary weakened labels on a channel.

    Biologically: every anatomical KC→MBON contact is treated as a background
    (H0) draw, including the candidate's own synapses. The emission is the
    label model: each contact is weakened with probability mixing ``p0``
    (h=0) and ``p1`` (h>=1) under ``h ~ Poisson(lambda)``.

    Parameters
    ----------
    n_weak : number of anatomical contacts labeled weakened.
    n_conn : number of anatomical contacts (``W0_hat > 0``).
    p0, p1 : P(weakened | h=0) and P(weakened | h>=1).

    Returns
    -------
    lam : MLE in ``[_LAM_LO, _LAM_HI]``.
    """
    n_weak_i = int(n_weak)
    n_conn_i = int(n_conn)
    if n_conn_i <= 0:
        return _LAM_LO
    n_unweak = n_conn_i - n_weak_i
    if n_unweak < 0:
        raise ValueError("n_weak cannot exceed n_conn")

    def nll(lam: float) -> float:
        lam = float(lam)
        e = float(np.exp(-lam))
        p_w = p0 * e + p1 * (1.0 - e)
        p_u = 1.0 - p_w
        p_w = min(max(p_w, 1e-300), 1.0)
        p_u = min(max(p_u, 1e-300), 1.0)
        return -(n_weak_i * np.log(p_w) + n_unweak * np.log(p_u))

    result = minimize_scalar(
        nll,
        bounds=(_LAM_LO, _LAM_HI),
        method="bounded",
        options={"xatol": 1e-12},
    )
    return float(result.x)


def estimate_lambda_mle_continuous(h_hat: np.ndarray) -> float:
    """MLE of Poisson ``lambda`` from recovered hit counts on a channel.

    Biologically: under continuous noise-free readout the observed size
    identifies the integer hit count ``h``, which is treated as a background
    Poisson draw on every anatomical contact (candidate included).

    Parameters
    ----------
    h_hat : nonnegative integer hit counts, one per anatomical synapse.

    Returns
    -------
    lam : MLE in ``[_LAM_LO, _LAM_HI]``.
    """
    h = np.asarray(h_hat, dtype=float).ravel()
    if h.size == 0:
        return _LAM_LO

    def nll(lam: float) -> float:
        lam = float(lam)
        return float(-np.sum(-lam + h * np.log(lam) - gammaln(h + 1.0)))

    result = minimize_scalar(
        nll,
        bounds=(_LAM_LO, _LAM_HI),
        method="bounded",
        options={"xatol": 1e-12},
    )
    return float(result.x)


def continuous_hit_hat(
    W_obs: np.ndarray,
    W0_hat: np.ndarray,
    eta: float,
) -> np.ndarray:
    """Integer hit counts from ``W_obs / W0_hat ≈ (1-eta)^h``.

    Biologically: each memory multiplies an eligible synapse by ``(1-eta)``.
    With exact sizes the count is recovered by rounding the log ratio.
    Entries with ``W0_hat == 0`` are 0 (they are unused by the decoder).

    Parameters
    ----------
    W_obs : observed weights, same shape as ``W0_hat``.
    W0_hat : decoder's naive baseline.
    eta : assumed depression strength in (0, 1).

    Returns
    -------
    h_hat : nonnegative integers, same shape as ``W_obs``.
    """
    if not (0.0 < eta < 1.0):
        raise ValueError(f"eta must be in (0, 1), got {eta}")
    W_arr = np.asarray(W_obs, dtype=float)
    W0_arr = np.asarray(W0_hat, dtype=float)
    if W_arr.shape != W0_arr.shape:
        raise ValueError("W_obs and W0_hat must share shape")
    connected = W0_arr > 0.0
    h = np.zeros(W_arr.shape, dtype=int)
    if not np.any(connected):
        return h
    ratio = np.clip(W_arr[connected] / W0_arr[connected], 1e-300, None)
    n = np.log(ratio) / np.log(1.0 - eta)
    h[connected] = np.maximum(np.rint(n).astype(int), 0)
    return h


def _log_poisson_pmf(h: np.ndarray, lam: float) -> np.ndarray:
    """Elementwise log Poisson(h; lam). ``h`` may be 0."""
    h = np.asarray(h, dtype=float)
    lam = float(lam)
    return -lam + h * np.log(lam) - gammaln(h + 1.0)


def candidate_odor_decode_channels_likelihood(
    W_obs: np.ndarray,
    W0_hat: np.ndarray,
    k_active: np.ndarray,
    kind: str,
    eta: float = ETA,
    sigma: float = 0.0,
    dropout: float = 0.0,
    ratio: float = 0.2,
    llr_floor: float = LLR_FLOOR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score KC codes by a Poisson hit-count log-likelihood ratio.

    Biologically: each training memory depresses every active KC→MBON contact
    in one channel by ``(1-eta)``. A non-zero synapse then has a hit count
    ``h >= 0`` and true weight ``W0 * (1-eta)^h``. For a candidate odor with
    active KCs ``A`` and channel ``m``:

    * H1 (odor was trained into ``m``): each anatomical synapse in ``A`` has
      ``h = 1 + Poisson(lambda_m)``.
    * H0 (not trained into ``m``): ``h = Poisson(lambda_m)``.

    ``lambda_m`` is the MLE under this emission, using every synapse with
    ``W0_hat > 0`` (candidate included). The observation model is either
    continuous noise-free (``kind='continuous'``: recovered ``h_hat``) or
    binary labels (``kind='labels'``: weakened iff ``W_obs < 0.5 * W0_hat``;
    ``P(weakened | h)`` from the Figure 12 microscope). Synapses with
    ``W0_hat == 0`` contribute nothing. Per-synapse log probabilities that
    would be ``-inf`` are clamped to ``llr_floor``.

    Labels use the exact infinite Poisson mixture (closed form of the sum
    over ``h``). Continuous uses a single ``h`` term, which is the same sum
    because ``P(obs | h)`` is a delta at ``h_hat``. ``poisson_hmax`` is the
    truncation cutoff of the plan; it is not needed once those sums are
    closed-form.

    Parameters
    ----------
    W_obs : observed KC→MBON weights, shape (n_channels, n_kc).
    W0_hat : decoder's naive baseline, same shape.
    k_active : binary KC codes, shape (n_kc,) or (n_odors, n_kc).
    kind : ``'continuous'`` or ``'labels'``.
    eta : assumed depression strength; used only for continuous ``h_hat``.
    sigma, dropout, ratio : Figure 12 microscope parameters for labels.
    llr_floor : clamp for zero-probability log terms (default ``log(1e-12)``).

    Returns
    -------
    scores : max channel LLR, shape (n_odors,).
    pred_channel : argmax channel, shape (n_odors,).
    scores_lse : log-sum-exp over channels, shape (n_odors,).
    """
    if kind not in (_KIND_CONTINUOUS, _KIND_LABELS):
        raise ValueError(f"kind must be 'continuous' or 'labels', got {kind!r}")
    W_arr = np.asarray(W_obs, dtype=float)
    W0_arr = np.asarray(W0_hat, dtype=float)
    if W_arr.shape != W0_arr.shape or W_arr.ndim != 2:
        raise ValueError(
            f"W_obs and W0_hat must share shape (n_channels, n_kc), "
            f"got {W_arr.shape} and {W0_arr.shape}"
        )
    k = np.asarray(k_active, dtype=float)
    if k.ndim == 1:
        k = k[np.newaxis, :]
    if k.ndim != 2:
        raise ValueError(f"k_active must be 1D or 2D, got shape {k.shape}")
    n_channels, n_kc = W_arr.shape
    if k.shape[1] != n_kc:
        raise ValueError(f"k_active width {k.shape[1]} != W columns {n_kc}")

    connected = W0_arr > 0.0
    active = (k > 0.0).astype(float)
    llr = np.zeros((n_channels, n_kc), dtype=float)
    floor = float(llr_floor)

    if kind == _KIND_LABELS:
        p0, p1 = label_p_weakened(sigma, dropout, ratio)
        weakened = (W_arr < 0.5 * W0_arr) & connected
        for m in range(n_channels):
            mask = connected[m]
            n_conn = int(mask.sum())
            if n_conn == 0:
                continue
            n_weak = int(weakened[m, mask].sum())
            lam = estimate_lambda_mle_labels(n_weak, n_conn, p0, p1)
            e = float(np.exp(-lam))
            p_w0 = p0 * e + p1 * (1.0 - e)
            p_u0 = 1.0 - p_w0
            log_w1 = _finite_log(p1, floor)
            log_u1 = _finite_log(1.0 - p1, floor)
            log_w0 = _finite_log(p_w0, floor)
            log_u0 = _finite_log(p_u0, floor)
            llr_w = log_w1 - log_w0
            llr_u = log_u1 - log_u0
            row = np.zeros(n_kc, dtype=float)
            row[mask] = np.where(weakened[m, mask], llr_w, llr_u)
            llr[m] = row
    else:
        h_hat = continuous_hit_hat(W_arr, W0_arr, eta)
        for m in range(n_channels):
            mask = connected[m]
            if not np.any(mask):
                continue
            h_m = h_hat[m, mask]
            lam = estimate_lambda_mle_continuous(h_m)
            log_p0 = _log_poisson_pmf(h_m, lam)
            log_p1 = np.full(h_m.shape, floor, dtype=float)
            pos = h_m >= 1
            if np.any(pos):
                log_p1[pos] = _log_poisson_pmf(h_m[pos] - 1, lam)
            log_p0 = np.where(np.isfinite(log_p0), log_p0, floor)
            log_p1 = np.where(np.isfinite(log_p1), log_p1, floor)
            row = np.zeros(n_kc, dtype=float)
            row[mask] = log_p1 - log_p0
            llr[m] = row

    channel_scores = active @ llr.T
    scores = channel_scores.max(axis=1)
    pred_channel = np.argmax(channel_scores, axis=1).astype(int)
    scores_lse = logsumexp(channel_scores, axis=1)
    return scores, pred_channel, scores_lse

