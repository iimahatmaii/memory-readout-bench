"""Candidate-odor and blind memory decoders from connectome (J, W)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, logsumexp, ndtr

from mrb.circuit import F, NORMALIZE_DEGREE, NORMALIZE_NONE, encode_odors, n_active_kcs
from mrb.learning import APPROACH, AVOID, ETA, PUNISH, REWARD
from mrb.odors import sample_glomerular_odors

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
# Figure 16 firing-rate draw: fixed seed, not a training seed and not K or eta.
FIRING_N_ODORS = 10_000
FIRING_SEED = 16
_PRIOR_MAX_ITER = 40
_PRIOR_LL_TOL = 1e-6
_TAU_LO = 1e-3
_TAU_HI = 5.0
_R_LO = 0.02
_R_HI = 0.98
# One shared start. Starts at 0.05, 0.2, and 0.5 recover the same synthetic
# r, and three starts put one K=640 seed over the 90 s budget (94.5 s).
_R_STARTS = (0.2,)
# Ratios within this relative distance of 1 are treated as an unhit synapse.
_VISIBLE_STEP_TOL = 1e-9
# Log-size residual above this means the trial step is not on the observed ladder.
_STEP_RESID_TOL = 1e-3
_PRIOR_H_TOL = 1e-8
_MIN_SYNAPSES_PRIOR = 2
_SLOPE_DEN_EPS = 1e-8
_MODE_FIT = "fit"
_MODE_REF = "ref"
_RATES_CHANNEL = "channel"
_RATES_KC = "per_kc"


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
    k_active: np.ndarray | None = None,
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
        Ignored when ``k_active`` is given, except for the candidate count.
    f : KC coding level passed to ``encode_odors``.
    normalize : KC input normalization passed to ``encode_odors``.
    k_active : optional precomputed binary KC codes, shape (n_candidates, n_kc)
        or (n_kc,). When given, encoding is skipped. Same codes as
        ``encode_odors`` on these candidates.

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

    if k_active is None:
        k = encode_odors(J, odors, f=f, normalize=normalize)
    else:
        k = np.asarray(k_active, dtype=float)
        if k.ndim == 1:
            k = k[np.newaxis, :]
        if k.shape != (odors.shape[0], W.shape[1]):
            raise ValueError(
                f"k_active must have shape {(odors.shape[0], W.shape[1])}, got {k.shape}"
            )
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


def _log_poisson_pmf_vec(h: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """Log Poisson pmf with a separate rate on each synapse.

    Biologically: Kenyon cells that fire more often collect more background
    hits, so each contact has its own Poisson mean. A rate of 0 can only
    produce ``h = 0``.
    """
    h_arr = np.asarray(h, dtype=float).ravel()
    lam_arr = np.asarray(lam, dtype=float).ravel()
    if h_arr.shape != lam_arr.shape:
        raise ValueError(
            f"h and lam must share shape, got {h_arr.shape} and {lam_arr.shape}"
        )
    out = np.full(h_arr.shape, -np.inf, dtype=float)
    zero = lam_arr <= 0.0
    out[zero & (h_arr == 0.0)] = 0.0
    pos = ~zero
    if np.any(pos):
        out[pos] = (
            -lam_arr[pos]
            + h_arr[pos] * np.log(lam_arr[pos])
            - gammaln(h_arr[pos] + 1.0)
        )
    return out


def _finite_log_arr(p: np.ndarray, floor: float) -> np.ndarray:
    """Elementwise ``log(p)`` with ``floor`` where ``p`` is not positive."""
    arr = np.asarray(p, dtype=float)
    out = np.full(arr.shape, float(floor), dtype=float)
    ok = arr > 0.0
    out[ok] = np.log(arr[ok])
    return out


def _kc_rate_weights(
    p: np.ndarray | None, mask: np.ndarray
) -> tuple[str, np.ndarray | None]:
    """Relative firing weights on one channel's anatomical synapses.

    Biologically: the channel's mean background rate is shared out in
    proportion to how often each Kenyon cell fires. Equal probabilities,
    or no probability vector, keep the Figure 15 one-rate model.

    Returns ``('equal', None)``, ``('skip', None)`` when the mean firing
    probability on this channel is 0, or ``('rates', weights)``.
    """
    if p is None:
        return "equal", None
    pc = np.asarray(p, dtype=float)[mask]
    if pc.size == 0:
        return "equal", None
    pbar = float(pc.mean())
    if not np.isfinite(pbar) or pbar <= 0.0:
        return "skip", None
    weights = pc / pbar
    if np.allclose(weights, 1.0):
        return "equal", None
    return "rates", weights


def estimate_lambda_mle_labels_rates(
    weakened: np.ndarray,
    weights: np.ndarray,
    p0: float,
    p1: float,
) -> float:
    """MLE of the mean Poisson rate when each synapse has its own rate.

    Biologically: a contact on a rarely firing Kenyon cell is weakened less
    often than one on a cell that wins k-WTA often. The mean rate ``lambda``
    is scaled by ``weights`` (mean 1 on this channel) before the label
    emission of Figure 15 is applied.

    Parameters
    ----------
    weakened : boolean label per anatomical synapse.
    weights : nonnegative relative rates, same length. Synapses with weight
        0 are ignored by the likelihood.
    p0, p1 : P(weakened | h=0) and P(weakened | h>=1).

    Returns
    -------
    lam : MLE of the channel-mean rate, in ``[_LAM_LO, _LAM_HI]``.
    """
    weak = np.asarray(weakened, dtype=bool).ravel()
    w = np.asarray(weights, dtype=float).ravel()
    if weak.shape != w.shape:
        raise ValueError(
            f"weakened and weights must share shape, got {weak.shape} and {w.shape}"
        )
    pos = w > 0.0
    if not np.any(pos):
        return _LAM_LO
    weak = weak[pos]
    w = w[pos]

    def nll(lam: float) -> float:
        rho = float(lam) * w
        e = np.exp(-rho)
        p_w = p0 * e + p1 * (1.0 - e)
        p_u = 1.0 - p_w
        p_w = np.clip(p_w, 1e-300, 1.0)
        p_u = np.clip(p_u, 1e-300, 1.0)
        terms = np.where(weak, np.log(p_w), np.log(p_u))
        return -float(np.sum(terms))

    result = minimize_scalar(
        nll,
        bounds=(_LAM_LO, _LAM_HI),
        method="bounded",
        options={"xatol": 1e-12},
    )
    return float(result.x)


def _lambda_from_hit_counts(h: np.ndarray, weights: np.ndarray) -> float:
    """Poisson MLE ``sum(h) / sum(weights)`` clipped to the Figure 15 bounds.

    Biologically: with a separate rate proportional to KC firing, the channel's
    mean rate is still the average hit count when the weights average to 1.
    """
    h_arr = np.asarray(h, dtype=float).ravel()
    w = np.asarray(weights, dtype=float).ravel()
    pos = w > 0.0
    if not np.any(pos):
        return _LAM_LO
    lam = float(np.sum(h_arr[pos]) / np.sum(w[pos]))
    return float(min(max(lam, _LAM_LO), _LAM_HI))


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
    p: np.ndarray | None = None,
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
    p : optional per-KC firing probability, shape (n_kc,). When given, synapse
        ``(i, m)`` has background rate ``lambda_m * p_i / mean(p)`` on that
        channel's anatomical contacts. Omitted ``p``, and a channel whose
        ``p`` values are equal, are the one-rate Figure 15 decoder.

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
    p_arr: np.ndarray | None = None
    if p is not None:
        p_arr = np.asarray(p, dtype=float).ravel()
        if p_arr.shape != (n_kc,):
            raise ValueError(f"p must have shape ({n_kc},), got {p_arr.shape}")
        if not np.all(np.isfinite(p_arr)) or np.any(p_arr < 0.0):
            raise ValueError("p must be finite and nonnegative")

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
            mode_w, weights = _kc_rate_weights(p_arr, mask)
            if mode_w == "skip":
                continue
            row = np.zeros(n_kc, dtype=float)
            if mode_w == "equal":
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
                row[mask] = np.where(weakened[m, mask], llr_w, llr_u)
            else:
                assert weights is not None
                weak_m = weakened[m, mask]
                lam = estimate_lambda_mle_labels_rates(weak_m, weights, p0, p1)
                rho = lam * weights
                e = np.exp(-rho)
                p_w0 = p0 * e + p1 * (1.0 - e)
                p_u0 = 1.0 - p_w0
                log_w1 = _finite_log(p1, floor)
                log_u1 = _finite_log(1.0 - p1, floor)
                log_w0 = _finite_log_arr(p_w0, floor)
                log_u0 = _finite_log_arr(p_u0, floor)
                row[mask] = np.where(weak_m, log_w1 - log_w0, log_u1 - log_u0)
            llr[m] = row
    else:
        h_hat = continuous_hit_hat(W_arr, W0_arr, eta)
        for m in range(n_channels):
            mask = connected[m]
            if not np.any(mask):
                continue
            mode_w, weights = _kc_rate_weights(p_arr, mask)
            if mode_w == "skip":
                continue
            h_m = h_hat[m, mask]
            if mode_w == "equal":
                lam = estimate_lambda_mle_continuous(h_m)
                log_p0 = _log_poisson_pmf(h_m, lam)
                log_p1 = np.full(h_m.shape, floor, dtype=float)
                pos = h_m >= 1
                if np.any(pos):
                    log_p1[pos] = _log_poisson_pmf(h_m[pos] - 1, lam)
            else:
                assert weights is not None
                lam = _lambda_from_hit_counts(h_m, weights)
                rho = lam * weights
                log_p0 = _log_poisson_pmf_vec(h_m, rho)
                log_p1 = np.full(h_m.shape, floor, dtype=float)
                pos = h_m >= 1
                if np.any(pos):
                    log_p1[pos] = _log_poisson_pmf_vec(h_m[pos] - 1.0, rho[pos])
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


def estimate_kc_firing_probability(
    J: np.ndarray,
    glomeruli: np.ndarray,
    rng: np.random.Generator,
    n_odors: int = FIRING_N_ODORS,
    f: float = F,
    normalize: str = NORMALIZE_DEGREE,
) -> np.ndarray:
    """Probability each Kenyon cell wins k-WTA on a random glomerular odor.

    Biologically: background depression lands on cells that fire. ``p_i`` is
    that firing probability under the same odor family and k-WTA rule used
    to store memories. It does not depend on how many memories were stored
    or on the depression strength.

    Parameters
    ----------
    J : PN→KC connectivity, shape (n_kc, n_pn).
    glomeruli : glomerulus label for each PN column.
    rng : Generator for the odor draws. A second Generator with the same
        seed returns the same probabilities. This draw is separate from
        training.
    n_odors : how many odors to average. Figure 16 uses 10,000.
    f : KC coding level passed to ``encode_odors``.
    normalize : KC input normalization passed to ``encode_odors``.

    Returns
    -------
    p : shape (n_kc,). Fraction of the ``n_odors`` draws on which each KC
        was active.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be an np.random.Generator")
    if int(n_odors) < 1:
        raise ValueError(f"n_odors must be >= 1, got {n_odors}")
    odors = sample_glomerular_odors(int(n_odors), glomeruli, rng=rng)
    codes = encode_odors(J, odors, f=f, normalize=normalize)
    return np.asarray(codes, dtype=float).mean(axis=0)


def reference_log_w0(W0: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean and standard deviation of log synapse counts on each channel.

    Biologically: a reference animal tells the decoder how naive KC→MBON
    counts are distributed in a compartment, not the count of each synapse
    in the animal being read. ``mu`` and ``s`` are the mean and standard
    deviation of that channel's positive log counts, dividing by n.

    Parameters
    ----------
    W0 : naive synapse counts, shape (n_channels, n_kc).

    Returns
    -------
    mu, s, n : each shape (n_channels,). Channels with no positive counts
        have ``mu`` and ``s`` set to nan and ``n`` set to 0.
    """
    W = np.asarray(W0, dtype=float)
    if W.ndim != 2:
        raise ValueError(f"W0 must be 2-D, got shape {W.shape}")
    n_channels = W.shape[0]
    mu = np.full(n_channels, np.nan, dtype=float)
    s = np.full(n_channels, np.nan, dtype=float)
    n = np.zeros(n_channels, dtype=int)
    for m in range(n_channels):
        positive = W[m] > 0.0
        count = int(positive.sum())
        n[m] = count
        if count == 0:
            continue
        y = np.log(W[m, positive])
        mu[m] = float(y.mean())
        s[m] = float(y.std(ddof=0))
    return mu, s, n


def _log_normal(y: np.ndarray, mean: np.ndarray | float, tau: float) -> np.ndarray:
    """Log density of a normal with standard deviation ``tau``."""
    scale = float(tau)
    if scale <= 0.0:
        raise ValueError(f"tau must be > 0, got {tau}")
    z = (np.asarray(y, dtype=float) - mean) / scale
    return -0.5 * np.log(2.0 * np.pi) - np.log(scale) - 0.5 * z * z


def _log_poisson_grid(h: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Log Poisson pmf, shape (n_synapses, n_counts).

    Biologically: each contact draws its own background hit count. A rate
    of 0 puts all mass on zero hits.
    """
    counts = np.asarray(h, dtype=float).ravel()
    rates = np.asarray(rho, dtype=float).ravel()
    gl = gammaln(counts + 1.0)
    logp = np.full((rates.size, counts.size), -np.inf, dtype=float)
    if counts.size == 0:
        return logp
    zero = rates <= 0.0
    if np.any(zero) and counts[0] == 0.0:
        logp[zero, 0] = 0.0
    pos = ~zero
    if np.any(pos):
        rp = rates[pos]
        logp[pos, :] = (
            -rp[:, None] + np.log(rp)[:, None] * counts[None, :] - gl[None, :]
        )
    return logp


def _mean_h_at_least_one(rho: np.ndarray) -> np.ndarray:
    """E[h | h >= 1] for a Poisson with mean ``rho``. The limit at 0 is 1."""
    rates = np.asarray(rho, dtype=float)
    out = np.ones(rates.shape, dtype=float)
    pos = rates > 1e-8
    out[pos] = rates[pos] / -np.expm1(-rates[pos])
    return out


def _as_channel_values(
    value: np.ndarray | float | None, n_channels: int, name: str
) -> np.ndarray | None:
    """Broadcast a scalar or a per-channel vector to shape (n_channels,)."""
    if value is None:
        return None
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return np.full(n_channels, float(arr), dtype=float)
    flat = arr.ravel()
    if flat.shape != (n_channels,):
        raise ValueError(
            f"{name} must be a scalar or shape ({n_channels},), got {flat.shape}"
        )
    return flat


def _pack_prior_channels(
    W_obs: np.ndarray,
    connected: np.ndarray,
    p: np.ndarray | None,
    rates: str,
) -> list[dict[str, object] | None]:
    """Log observed size and relative firing weight of each anatomical synapse.

    Biologically: contacts with no anatomy are absent. A channel whose
    Kenyon cells never fire under ``rates='per_kc'`` is marked skip so it
    cannot contribute a hit-rate.
    """
    W = np.asarray(W_obs, dtype=float)
    conn = np.asarray(connected, dtype=bool)
    if W.shape != conn.shape or W.ndim != 2:
        raise ValueError(
            f"W_obs and connected must share shape (n_channels, n_kc), "
            f"got {W.shape} and {conn.shape}"
        )
    if np.any(conn & ~(W > 0.0)):
        raise ValueError("connected synapses must have positive observed weight")
    n_channels, n_kc = W.shape
    p_arr: np.ndarray | None = None
    if rates == _RATES_KC:
        if p is None:
            raise ValueError("per-KC rates require a firing-probability vector")
        p_arr = np.asarray(p, dtype=float).ravel()
        if p_arr.shape != (n_kc,):
            raise ValueError(f"p must have shape ({n_kc},), got {p_arr.shape}")
        if not np.all(np.isfinite(p_arr)) or np.any(p_arr < 0.0):
            raise ValueError("p must be finite and nonnegative")
    elif rates != _RATES_CHANNEL:
        raise ValueError(
            f"rates must be {_RATES_CHANNEL!r} or {_RATES_KC!r}, got {rates!r}"
        )
    packed: list[dict[str, object] | None] = []
    for m in range(n_channels):
        idx = np.flatnonzero(conn[m])
        n = int(idx.size)
        if n == 0:
            packed.append(None)
            continue
        y = np.log(W[m, idx])
        skip = False
        if rates == _RATES_CHANNEL or p_arr is None:
            w = np.ones(n, dtype=float)
        else:
            pc = p_arr[idx]
            pbar = float(pc.mean())
            if not np.isfinite(pbar) or pbar <= 0.0:
                w = np.ones(n, dtype=float)
                skip = True
            else:
                w = pc / pbar
        packed.append({"m": m, "idx": idx, "y": y, "w": w, "n": n, "skip": skip})
    return packed


def _usable_channels(
    packed: list[dict[str, object] | None],
) -> list[dict[str, object]]:
    """Channels with at least two anatomical synapses and a usable rate."""
    out: list[dict[str, object]] = []
    for ch in packed:
        if ch is None or bool(ch["skip"]):
            continue
        if int(ch["n"]) < _MIN_SYNAPSES_PRIOR:
            continue
        out.append(ch)
    return out


def _log_emit_continuous(
    y: np.ndarray,
    counts: np.ndarray,
    mu: float,
    tau: float,
    slope: float,
    dropout: float,
) -> np.ndarray:
    """Log P(y | h) for a continuous readout. Shape (n_synapses, n_counts).

    Biologically: each hit multiplies the naive size by ``r``, which shifts
    log size by ``h * log(r)``. Dropout drops that shift but keeps the
    measurement noise, so both mixture components share ``tau``.
    """
    means = float(mu) + np.asarray(counts, dtype=float) * float(slope)
    kept = _log_normal(y[:, None], means[None, :], tau)
    d = float(dropout)
    if d <= 0.0:
        return kept
    if d >= 1.0:
        return np.broadcast_to(_log_normal(y, mu, tau)[:, None], kept.shape).copy()
    dropped = _log_normal(y, mu, tau)[:, None]
    return np.logaddexp(np.log1p(-d) + kept, np.log(d) + dropped)


def _continuous_loglik_channel(
    y: np.ndarray,
    w: np.ndarray,
    mu: float,
    tau: float,
    lam: float,
    slope: float,
    dropout: float,
    cutoff: int | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Marginal log-likelihood and posterior hit moments on one channel.

    Biologically: under the background hypothesis each contact's hit count
    is Poisson with mean ``lam * weight``, and the observed log size is the
    normal mixture integrating out the unknown naive count. ``cutoff`` fixes
    the highest hit count so two parameter values can be compared on the
    same truncated sum.

    A missed contact (dropout) keeps its hit count but shows no shift, so
    the visible shift is ``(1 - D) * h * slope``. The hit rate needs the
    posterior moments of ``h``; the size mean, the step and the spread need
    those of the visible count ``(1 - D) * h``.

    Returns
    -------
    total, mean_h, mean_h2, mean_vis, mean_vis2
        Log-likelihood; posterior E[h] and E[h^2] per contact; posterior
        E[(1 - D) h] and E[((1 - D) h)^2] per contact.
    """
    rho = float(lam) * np.asarray(w, dtype=float)
    if cutoff is None:
        rho_max = float(np.max(rho)) if rho.size else 0.0
        cutoff = poisson_hmax(max(rho_max, 0.0), tol=_PRIOR_H_TOL)
    counts = np.arange(int(cutoff) + 1, dtype=float)
    log_prior = _log_poisson_grid(counts, rho)
    means = float(mu) + counts * float(slope)
    kept = _log_normal(y[:, None], means[None, :], tau)
    d = float(dropout)
    if d <= 0.0:
        log_vis = kept + log_prior
        log_joint = log_vis
    elif d >= 1.0:
        log_vis = np.full(kept.shape, -np.inf)
        log_joint = _log_normal(y, mu, tau)[:, None] + log_prior
    else:
        log_vis = np.log1p(-d) + kept + log_prior
        log_hid = np.log(d) + _log_normal(y, mu, tau)[:, None] + log_prior
        log_joint = np.logaddexp(log_vis, log_hid)
    row = logsumexp(log_joint, axis=1, keepdims=True)
    total = float(np.sum(row))
    gamma = np.exp(log_joint - row)
    vis = np.exp(log_vis - row)
    counts2 = counts * counts
    return total, gamma @ counts, gamma @ counts2, vis @ counts, vis @ counts2


def _labels_component_logs(
    y: np.ndarray,
    mu: float,
    tau: float,
    log_ratio: float,
    dropout: float,
    rho: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Background log-likelihood and the two posteriors on a labels channel.

    Biologically: a labels microscope puts every hit count of at least one
    at the same depressed size. Dropout moves that observation back to the
    naive log-size, still with measurement noise. ``p_ge1`` is the posterior
    that the contact was hit at least once. ``gamma_d`` is the posterior
    that the observation sits on the depressed size, which is smaller than
    ``p_ge1`` when dropout can hide a hit.

    Returns
    -------
    log_marg, log_py1, p_ge1, gamma_d
    """
    obs = np.asarray(y, dtype=float)
    rates = np.asarray(rho, dtype=float)
    log_phi_n = _log_normal(obs, mu, tau)
    log_phi_d = _log_normal(obs, float(mu) + float(log_ratio), tau)
    d = float(dropout)
    if d <= 0.0:
        log_py1 = log_phi_d
    elif d >= 1.0:
        log_py1 = log_phi_n
    else:
        log_py1 = np.logaddexp(np.log1p(-d) + log_phi_d, np.log(d) + log_phi_n)
    log_py0 = log_phi_n
    log_pi0 = -rates
    log_1mpi0 = np.log(-np.expm1(-rates))
    log_marg = np.logaddexp(log_pi0 + log_py0, log_1mpi0 + log_py1)
    p_ge1 = np.exp(log_1mpi0 + log_py1 - log_marg)
    if d >= 1.0:
        gamma_d = np.zeros(obs.shape, dtype=float)
    else:
        log_b = log_1mpi0 + (0.0 if d <= 0.0 else np.log1p(-d))
        b = np.clip(np.exp(log_b), 0.0, 1.0)
        log_a = np.full(obs.shape, -np.inf, dtype=float)
        alive = b < 1.0
        log_a[alive] = np.log(1.0 - b[alive])
        log_den = np.logaddexp(log_a + log_phi_n, log_b + log_phi_d)
        gamma_d = np.exp(log_b + log_phi_d - log_den)
        gamma_d = np.where(b <= 0.0, 0.0, gamma_d)
    return log_marg, log_py1, p_ge1, gamma_d


def _clip_lam(lam: float) -> float:
    """Keep the mean background hit rate inside the Figure 15 bounds."""
    return float(min(max(lam, _LAM_LO), _LAM_HI))


def _clip_tau(tau: float) -> float:
    """Keep the fitted log-size spread away from 0 and from a huge value."""
    return float(min(max(tau, _TAU_LO), _TAU_HI))


def _clip_r(r: float) -> float:
    """Keep the shared depression multiplier inside (0, 1)."""
    return float(min(max(r, _R_LO), _R_HI))


def _validate_known_r(known_r: float | None) -> None:
    """Reject a told per-hit factor outside the EM box, or accept None."""
    if known_r is None:
        return
    r = float(known_r)
    if not (_R_LO <= r <= _R_HI):
        raise ValueError(f"known_r must be in [{_R_LO}, {_R_HI}], got {r}")


def _init_fit_channel(y: np.ndarray) -> tuple[float, float, float]:
    """Median log size, MAD spread, and a mild starting hit rate."""
    med = float(np.median(y))
    mad = float(np.median(np.abs(y - med)))
    tau = _clip_tau(max(1.4826 * mad, 0.05))
    return med, tau, 0.25


def _empty_params(n_channels: int) -> dict[str, object]:
    """NaN parameters when no channel has enough synapses to fit."""
    return {
        "mu": np.full(n_channels, np.nan, dtype=float),
        "tau": np.full(n_channels, np.nan, dtype=float),
        "lam": np.full(n_channels, np.nan, dtype=float),
        "r": float("nan"),
        "loglik": float("nan"),
    }


def _hit_cutoff(usable: list[dict[str, object]], lam: np.ndarray) -> int:
    """Highest hit count whose Poisson tail is below the truncation tolerance."""
    rho_max = 0.0
    for ch in usable:
        w = np.asarray(ch["w"], dtype=float)
        if w.size == 0:
            continue
        rho_max = max(rho_max, float(lam[int(ch["m"])]) * float(np.max(w)))
    return int(poisson_hmax(max(rho_max, 0.0), tol=_PRIOR_H_TOL))


def _continuous_estep(
    usable: list[dict[str, object]],
    mu: np.ndarray,
    tau: np.ndarray,
    lam: np.ndarray,
    r: float,
    dropout: float,
    cutoff: int | None = None,
) -> tuple[float, list[dict[str, float | np.ndarray]]]:
    """Posterior hit counts and the marginal log-likelihood at these parameters.

    ``s1``/``s2`` are the posterior moments of each contact's hit count
    (used for the hit rate); ``e1``/``e2`` those of its visible count
    ``(1 - D) h`` (used for the size mean, the step and the spread).
    ``Syh`` pairs the observed log sizes with ``e1``.
    """
    slope = float(np.log(r))
    total = 0.0
    packs: list[dict[str, float | np.ndarray]] = []
    for ch in usable:
        m = int(ch["m"])
        y = np.asarray(ch["y"], dtype=float)
        w = np.asarray(ch["w"], dtype=float)
        ll, mean_h, mean_h2, mean_vis, mean_vis2 = _continuous_loglik_channel(
            y,
            w,
            float(mu[m]),
            float(tau[m]),
            float(lam[m]),
            slope,
            dropout,
            cutoff=cutoff,
        )
        total += ll
        packs.append(
            {
                "m": m,
                "y": y,
                "w": w,
                "s1": mean_h,
                "s2": mean_h2,
                "e1": mean_vis,
                "e2": mean_vis2,
                "n": float(y.size),
                "S1": float(mean_h.sum()),
                "S2": float(mean_h2.sum()),
                "E1": float(mean_vis.sum()),
                "E2": float(mean_vis2.sum()),
                "Sy": float(y.sum()),
                "Syh": float(np.dot(y, mean_vis)),
                "wsum": float(w.sum()),
            }
        )
    return total, packs


def _continuous_mstep(
    packs: list[dict[str, float | np.ndarray]],
    mu: np.ndarray,
    tau: np.ndarray,
    lam: np.ndarray,
    r: float,
    update_location: bool,
    hold_r: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """One EM update of the continuous Poisson ladder.

    Biologically: the shared step ``log(r)`` is how much one memory
    multiplies every compartment. Each channel keeps its own naive-size
    mean, spread, and mean hit rate. ``hold_r`` keeps that step fixed
    (a told visible shrink) and still updates the other parameters.

    The step, the means and the spreads use the visible counts
    ``(1 - D) h``, because a missed contact keeps its hit but not its
    shift; the hit rate uses the hit counts. Channels share the step in
    proportion to their precision ``1 / tau**2``, so the step and the
    means are the joint maximum at the current spreads and no update
    lowers the likelihood.
    """
    slope = float(np.log(r))
    num = 0.0
    den = 0.0
    for pack in packs:
        m = int(pack["m"])
        prec = 1.0 / (float(tau[m]) ** 2)
        if update_location:
            e1_sum = float(pack["E1"])
            n = float(pack["n"])
            num += prec * (float(pack["Syh"]) - e1_sum * float(pack["Sy"]) / n)
            den += prec * (float(pack["E2"]) - (e1_sum * e1_sum) / n)
        else:
            y = np.asarray(pack["y"], dtype=float)
            e1 = np.asarray(pack["e1"], dtype=float)
            num += prec * float(np.dot(e1, y - float(mu[m])))
            den += prec * float(pack["E2"])
    new_slope = slope
    if not hold_r:
        if abs(den) >= _SLOPE_DEN_EPS and np.isfinite(num) and np.isfinite(den):
            new_slope = num / den
        new_r = _clip_r(float(np.exp(new_slope)))
        new_slope = float(np.log(new_r))
    else:
        new_r = float(r)
    new_mu = mu.copy()
    new_tau = tau.copy()
    new_lam = lam.copy()
    for pack in packs:
        m = int(pack["m"])
        n = float(pack["n"])
        if update_location:
            y = np.asarray(pack["y"], dtype=float)
            e1 = np.asarray(pack["e1"], dtype=float)
            e2 = np.asarray(pack["e2"], dtype=float)
            new_mu[m] = (float(pack["Sy"]) - float(pack["E1"]) * new_slope) / n
            mu_m = float(new_mu[m])
            resid2 = (y - mu_m) ** 2 - 2.0 * new_slope * (y - mu_m) * e1
            resid2 = resid2 + (new_slope ** 2) * e2
            new_tau[m] = _clip_tau(float(np.sqrt(max(float(np.mean(resid2)), 0.0))))
        wsum = float(pack["wsum"])
        if wsum > 0.0:
            new_lam[m] = _clip_lam(float(pack["S1"]) / wsum)
    return new_mu, new_tau, new_lam, new_r


def _fit_continuous(
    usable: list[dict[str, object]],
    mu0: np.ndarray,
    tau0: np.ndarray,
    lam0: np.ndarray,
    dropout: float,
    update_location: bool,
    r_starts: tuple[float, ...],
    known_r: float | None = None,
) -> dict[str, object]:
    """EM over hit counts, keeping the shared ``r`` with the best likelihood.

    Biologically: one per-hit factor is shared by every compartment. If
    ``known_r`` is set, that factor is held at the told visible step and
    only the other parameters are fitted, from a single start.
    """
    n_syn = sum(int(ch["n"]) for ch in usable)
    best: dict[str, object] | None = None
    best_ll = -np.inf
    starts = r_starts if known_r is None else (float(known_r),)
    hold_r = known_r is not None
    for r0 in starts:
        mu = mu0.copy()
        tau = tau0.copy()
        lam = lam0.copy()
        r = _clip_r(float(r0))
        ll, packs = _continuous_estep(usable, mu, tau, lam, r, dropout)
        for _ in range(_PRIOR_MAX_ITER):
            new_mu, new_tau, new_lam, new_r = _continuous_mstep(
                packs, mu, tau, lam, r, update_location, hold_r=hold_r
            )
            # Same hit-count grid for both likelihoods, so a change in the
            # Poisson cutoff is not mistaken for a worse fit.
            cutoff = max(_hit_cutoff(usable, lam), _hit_cutoff(usable, new_lam))
            old_cut = _hit_cutoff(usable, lam)
            if cutoff != old_cut:
                ll, _ = _continuous_estep(
                    usable, mu, tau, lam, r, dropout, cutoff=cutoff
                )
            new_ll, new_packs = _continuous_estep(
                usable, new_mu, new_tau, new_lam, new_r, dropout, cutoff=cutoff
            )
            if new_ll + 1e-8 < ll:
                break
            mu, tau, lam, r = new_mu, new_tau, new_lam, new_r
            packs = new_packs
            if new_ll - ll < _PRIOR_LL_TOL * max(n_syn, 1):
                ll = new_ll
                break
            ll = new_ll
        if ll > best_ll:
            best_ll = ll
            best = {
                "mu": mu.copy(),
                "tau": tau.copy(),
                "lam": lam.copy(),
                "r": float(r),
                "loglik": float(ll),
            }
    assert best is not None
    return best


def _labels_ll(
    usable: list[dict[str, object]],
    mu: np.ndarray,
    tau: np.ndarray,
    lam: np.ndarray,
    log_ratio: float,
    dropout: float,
) -> float:
    """Sum of background log-likelihoods for a labels readout."""
    total = 0.0
    for ch in usable:
        m = int(ch["m"])
        rho = float(lam[m]) * np.asarray(ch["w"], dtype=float)
        log_marg, _, _, _ = _labels_component_logs(
            np.asarray(ch["y"], dtype=float),
            float(mu[m]),
            float(tau[m]),
            log_ratio,
            dropout,
            rho,
        )
        total += float(np.sum(log_marg))
    return total


def _labels_step(
    usable: list[dict[str, object]],
    mu: np.ndarray,
    tau: np.ndarray,
    lam: np.ndarray,
    log_ratio: float,
    dropout: float,
    update_location: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One EM update for a two-size labels readout.

    Biologically: the depressed size sits a known ``log(ratio)`` below the
    naive size. The channel's mean hit rate is the only free description of
    how often contacts were reached by background memories.
    """
    new_mu = mu.copy()
    new_tau = tau.copy()
    new_lam = lam.copy()
    for ch in usable:
        m = int(ch["m"])
        y = np.asarray(ch["y"], dtype=float)
        w = np.asarray(ch["w"], dtype=float)
        rho = float(lam[m]) * w
        _, _, p_ge1, gamma_d = _labels_component_logs(
            y, float(mu[m]), float(tau[m]), log_ratio, dropout, rho
        )
        if update_location:
            mu_m = float(np.mean(y - gamma_d * log_ratio))
            resid_n = y - mu_m
            resid_d = y - mu_m - log_ratio
            tau2 = float(
                np.mean((1.0 - gamma_d) * resid_n**2 + gamma_d * resid_d**2)
            )
            new_mu[m] = mu_m
            new_tau[m] = _clip_tau(float(np.sqrt(max(tau2, 0.0))))
        eh = p_ge1 * _mean_h_at_least_one(rho)
        wsum = float(w.sum())
        if wsum > 0.0:
            new_lam[m] = _clip_lam(float(eh.sum()) / wsum)
    return new_mu, new_tau, new_lam


def _fit_labels(
    usable: list[dict[str, object]],
    mu0: np.ndarray,
    tau0: np.ndarray,
    lam0: np.ndarray,
    log_ratio: float,
    dropout: float,
    update_location: bool,
) -> dict[str, object]:
    """EM for labels. The measurement ratio is fixed, so ``r`` is not fit."""
    n_syn = sum(int(ch["n"]) for ch in usable)
    mu = mu0.copy()
    tau = tau0.copy()
    lam = lam0.copy()
    ll = _labels_ll(usable, mu, tau, lam, log_ratio, dropout)
    for _ in range(_PRIOR_MAX_ITER):
        new_mu, new_tau, new_lam = _labels_step(
            usable, mu, tau, lam, log_ratio, dropout, update_location
        )
        new_ll = _labels_ll(usable, new_mu, new_tau, new_lam, log_ratio, dropout)
        if new_ll + 1e-8 < ll:
            break
        mu, tau, lam = new_mu, new_tau, new_lam
        if new_ll - ll < _PRIOR_LL_TOL * max(n_syn, 1):
            ll = new_ll
            break
        ll = new_ll
    return {
        "mu": mu,
        "tau": tau,
        "lam": lam,
        "r": float("nan"),
        "loglik": float(ll),
    }


def _scores_from_llr(
    llr: np.ndarray, k_active: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Odor score is the max channel LLR; channel identity is the argmax."""
    k = np.asarray(k_active, dtype=float)
    if k.ndim == 1:
        k = k[np.newaxis, :]
    if k.ndim != 2 or k.shape[1] != llr.shape[1]:
        raise ValueError(
            f"k_active width must be {llr.shape[1]}, got shape {k.shape}"
        )
    active = (k > 0.0).astype(float)
    channel_scores = active @ llr.T
    scores = channel_scores.max(axis=1)
    pred = np.argmax(channel_scores, axis=1).astype(int)
    return scores, pred


def _apply_hit_visibility(
    raw0: np.ndarray,
    raw1: np.ndarray,
    hit_visibility: float | None,
    floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Alternative and null log probabilities after optional hit thinning.

    Biologically: ``hit_visibility`` is the probability that the candidate
    odor's own pairing is visible. ``None`` and 1 leave the alternative as
    one extra visible hit. Smaller values mix that alternative with the
    null, because the extra hit may have left no structural trace.
    """
    ll0 = np.maximum(np.asarray(raw0, dtype=float), float(floor))
    if hit_visibility is None or float(hit_visibility) == 1.0:
        return np.maximum(np.asarray(raw1, dtype=float), float(floor)), ll0
    v = float(hit_visibility)
    if v == 0.0:
        return ll0.copy(), ll0
    raw0_arr = np.asarray(raw0, dtype=float)
    raw1_arr = np.asarray(raw1, dtype=float)
    mixed = np.logaddexp(np.log1p(-v) + raw0_arr, np.log(v) + raw1_arr)
    return np.maximum(mixed, float(floor)), ll0


def _score_prior_llr(
    packed: list[dict[str, object] | None],
    usable: list[dict[str, object]],
    kind: str,
    mu: np.ndarray,
    tau: np.ndarray,
    lam: np.ndarray,
    r: float,
    ratio: float,
    dropout: float,
    llr_floor: float,
    n_kc: int,
    hit_visibility: float | None = None,
) -> np.ndarray:
    """Per-synapse log-likelihood ratio under the fitted prior emission."""
    n_channels = len(packed)
    llr = np.zeros((n_channels, n_kc), dtype=float)
    floor = float(llr_floor)
    usable_m = {int(ch["m"]) for ch in usable}
    if kind == _KIND_LABELS:
        log_ratio = float(np.log(ratio))
        for ch in usable:
            m = int(ch["m"])
            if m not in usable_m:
                continue
            y = np.asarray(ch["y"], dtype=float)
            w = np.asarray(ch["w"], dtype=float)
            rho = float(lam[m]) * w
            log_marg, log_py1, _, _ = _labels_component_logs(
                y, float(mu[m]), float(tau[m]), log_ratio, dropout, rho
            )
            ll0 = np.maximum(log_marg, floor)
            ll1 = np.maximum(log_py1, floor)
            row = np.zeros(n_kc, dtype=float)
            row[np.asarray(ch["idx"], dtype=int)] = ll1 - ll0
            llr[m] = row
        return llr
    slope = float(np.log(r))
    for ch in usable:
        m = int(ch["m"])
        y = np.asarray(ch["y"], dtype=float)
        w = np.asarray(ch["w"], dtype=float)
        rho = float(lam[m]) * w
        rho_max = float(np.max(rho)) if rho.size else 0.0
        cutoff = poisson_hmax(max(rho_max, 0.0), tol=_PRIOR_H_TOL)
        counts = np.arange(cutoff + 1, dtype=float)
        log_pois = _log_poisson_grid(counts, rho)
        log0 = _log_emit_continuous(
            y, counts, float(mu[m]), float(tau[m]), slope, dropout
        )
        log1 = _log_emit_continuous(
            y, counts + 1.0, float(mu[m]), float(tau[m]), slope, dropout
        )
        raw0 = logsumexp(log0 + log_pois, axis=1)
        raw1 = logsumexp(log1 + log_pois, axis=1)
        ll1, ll0 = _apply_hit_visibility(raw0, raw1, hit_visibility, floor)
        row = np.zeros(n_kc, dtype=float)
        row[np.asarray(ch["idx"], dtype=int)] = ll1 - ll0
        llr[m] = row
    return llr


def _point_mass_decode(
    W_obs: np.ndarray,
    packed: list[dict[str, object] | None],
    usable: list[dict[str, object]],
    k_active: np.ndarray,
    kind: str,
    mu: np.ndarray,
    r: float,
    ratio: float,
    rates: str,
    p: np.ndarray | None,
    llr_floor: float,
    hit_visibility: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Figure 15 decoder when every synapse in a channel shares one known size.

    Biologically: if the naive count does not vary inside a compartment and
    the microscope adds no noise, log size identifies the hit count (or the
    weakened label) exactly, which is the Figure 15 emission with that
    constant baseline.
    """
    W0_hat = np.zeros(np.asarray(W_obs).shape, dtype=float)
    for ch in usable:
        m = int(ch["m"])
        W0_hat[m, np.asarray(ch["idx"], dtype=int)] = np.exp(float(mu[m]))
    p_pass = p if rates == _RATES_KC else None
    if kind == _KIND_CONTINUOUS:
        eta = 1.0 - float(r)
        if hit_visibility is None or float(hit_visibility) == 1.0:
            scores, pred, _ = candidate_odor_decode_channels_likelihood(
                W_obs,
                W0_hat,
                k_active,
                kind=_KIND_CONTINUOUS,
                eta=eta,
                llr_floor=llr_floor,
                p=p_pass,
            )
        else:
            scores, pred = _score_exact_thinned(
                W_obs,
                W0_hat,
                k_active,
                p_pass,
                float(r),
                float(hit_visibility),
                llr_floor,
            )
    else:
        scores, pred, _ = candidate_odor_decode_channels_likelihood(
            W_obs,
            W0_hat,
            k_active,
            kind=_KIND_LABELS,
            sigma=0.0,
            dropout=0.0,
            ratio=ratio,
            llr_floor=llr_floor,
            p=p_pass,
        )
    return scores, pred


def candidate_odor_decode_channels_likelihood_prior(
    W_obs: np.ndarray,
    connected: np.ndarray,
    k_active: np.ndarray,
    kind: str,
    mode: str = _MODE_FIT,
    rates: str = _RATES_CHANNEL,
    p: np.ndarray | None = None,
    mu_ref: np.ndarray | None = None,
    s_ref: np.ndarray | None = None,
    sigma: float = 0.0,
    dropout: float = 0.0,
    ratio: float = 0.2,
    fixed_mu: np.ndarray | float | None = None,
    fixed_tau: np.ndarray | float | None = None,
    fixed_lam: np.ndarray | float | None = None,
    fixed_r: float | None = None,
    llr_floor: float = LLR_FLOOR,
    r_starts: tuple[float, ...] | None = None,
    hit_visibility: float | None = None,
    known_r: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Score odors after integrating out an unknown per-channel baseline.

    Biologically: the decoder knows which KC→MBON contacts exist, but not
    each contact's naive synapse count. Counts in one compartment are
    treated as log-normal. A memory multiplies a contact by ``r`` (continuous
    readout) or moves it to ``ratio`` times naive size (labels). Dropout
    removes that shift and leaves the measurement noise. Background hits
    are Poisson, either one rate per compartment or a rate proportional to
    how often that Kenyon cell fires.

    ``mode='fit'`` estimates the log-count mean, the total log spread
    (baseline spread and measurement noise are not separable), the mean hit
    rate, and, for continuous readouts, one ``r`` shared by every channel.
    ``mode='ref'`` takes the mean and spread from a reference animal and the
    measurement scale ``sigma``, and estimates only the hit rate and ``r``.
    Passing ``fixed_mu``, ``fixed_tau``, and ``fixed_lam`` skips the fit and
    scores those parameters. A spread of exactly 0 with no dropout is the
    Figure 15 decoder on a constant baseline ``exp(mu)``.

    Channels with fewer than two anatomical synapses, and channels whose
    firing probabilities are all zero, score 0 and do not affect ``r``.

    Parameters
    ----------
    W_obs : observed weights, shape (n_channels, n_kc).
    connected : True where the contact exists anatomically, same shape.
        Values of the naive counts are not read.
    k_active : binary KC codes, shape (n_kc,) or (n_odors, n_kc).
    kind : ``'continuous'`` or ``'labels'``.
    mode : ``'fit'`` or ``'ref'``.
    rates : ``'channel'`` (one Poisson rate) or ``'per_kc'``.
    p : firing probability per KC, required for ``rates='per_kc'``.
    mu_ref, s_ref : reference log-count mean and standard deviation per
        channel, required for ``mode='ref'`` unless parameters are fixed.
    sigma : measurement noise scale. Used only for ``mode='ref'``, where
        the total spread is ``sqrt(s_ref^2 + sigma^2)``. Ignored by ``'fit'``.
    dropout : probability a contact is observed with shift 0.
    ratio : depressed size relative to naive size. Used for labels. Not fit.
    fixed_mu, fixed_tau, fixed_lam, fixed_r : optional parameters that skip
        EM. ``fixed_r`` is the continuous multiplier. Labels use ``ratio``.
    llr_floor : clamp for a log probability, default ``log(1e-12)``.
    r_starts : continuous EM starts for the shared multiplier. Default is the
        single Figure 16 start. Figure 17 passes several starts and keeps
        the best likelihood.
    hit_visibility : if set, the candidate's own hit is visible with this
        probability. ``None`` and 1 use one extra visible hit. Continuous
        readouts only.
    known_r : if set, EM holds this shared continuous multiplier and still
        fits ``mu``, ``tau``, and ``lam``. ``None`` fits ``r`` as before.
        Continuous readouts only. Cannot be combined with fixed parameters.

    Returns
    -------
    scores : max channel log-likelihood ratio, shape (n_odors,).
    pred_channel : argmax channel, shape (n_odors,).
    info : dict with per-channel ``mu``, ``tau``, ``lam``, shared ``r``
        (nan for labels), and ``loglik``.
    """
    if kind not in (_KIND_CONTINUOUS, _KIND_LABELS):
        raise ValueError(f"kind must be 'continuous' or 'labels', got {kind!r}")
    if mode not in (_MODE_FIT, _MODE_REF):
        raise ValueError(f"mode must be 'fit' or 'ref', got {mode!r}")
    if sigma < 0.0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    if not (0.0 <= float(dropout) <= 1.0):
        raise ValueError(f"dropout must be in [0, 1], got {dropout}")
    if kind == _KIND_LABELS and ratio <= 0.0:
        raise ValueError(f"ratio must be > 0, got {ratio}")
    if hit_visibility is not None:
        if kind != _KIND_CONTINUOUS:
            raise ValueError("hit_visibility is only defined for continuous readouts")
        if not (0.0 <= float(hit_visibility) <= 1.0):
            raise ValueError(f"hit_visibility must be in [0, 1], got {hit_visibility}")
    if known_r is not None:
        if kind != _KIND_CONTINUOUS:
            raise ValueError("known_r is only defined for continuous readouts")
        _validate_known_r(known_r)
        if (
            fixed_mu is not None
            or fixed_tau is not None
            or fixed_lam is not None
            or fixed_r is not None
        ):
            raise ValueError("known_r cannot be combined with fixed parameters")
    if r_starts is None:
        r_starts = _R_STARTS
    if len(tuple(r_starts)) < 1:
        raise ValueError("r_starts must contain at least one value")
    W = np.asarray(W_obs, dtype=float)
    if W.ndim != 2:
        raise ValueError(f"W_obs must be 2-D, got shape {W.shape}")
    n_channels, n_kc = W.shape
    k = np.asarray(k_active, dtype=float)
    if k.ndim == 1:
        k = k[np.newaxis, :]
    if k.ndim != 2 or k.shape[1] != n_kc:
        raise ValueError(
            f"k_active must have width {n_kc}, got shape {np.asarray(k_active).shape}"
        )
    packed = _pack_prior_channels(W, connected, p, rates)
    usable = _usable_channels(packed)
    fixed = (
        fixed_mu is not None
        or fixed_tau is not None
        or fixed_lam is not None
        or fixed_r is not None
    )
    if fixed and (fixed_mu is None or fixed_tau is None):
        raise ValueError("fixed parameters require fixed_mu and fixed_tau")
    if not usable:
        n_odors = k.shape[0]
        info = _empty_params(n_channels)
        return (
            np.zeros(n_odors, dtype=float),
            np.zeros(n_odors, dtype=int),
            info,
        )

    if fixed:
        mu = _as_channel_values(fixed_mu, n_channels, "fixed_mu")
        tau = _as_channel_values(fixed_tau, n_channels, "fixed_tau")
        lam_in = fixed_lam if fixed_lam is not None else _LAM_LO
        lam = _as_channel_values(lam_in, n_channels, "fixed_lam")
        assert mu is not None and tau is not None and lam is not None
        if kind == _KIND_CONTINUOUS:
            if fixed_r is None:
                raise ValueError("continuous fixed parameters require fixed_r")
            r = float(fixed_r)
            if not (0.0 < r < 1.0):
                raise ValueError(f"fixed_r must be in (0, 1), got {r}")
        else:
            r = float("nan")
        loglik = float("nan")
    else:
        mu = np.full(n_channels, np.nan, dtype=float)
        tau = np.full(n_channels, np.nan, dtype=float)
        lam = np.full(n_channels, np.nan, dtype=float)
        if mode == _MODE_REF:
            mu_in = _as_channel_values(mu_ref, n_channels, "mu_ref")
            s_in = _as_channel_values(s_ref, n_channels, "s_ref")
            if mu_in is None or s_in is None:
                raise ValueError("mode='ref' requires mu_ref and s_ref")
            if np.any(s_in[np.isfinite(s_in)] < 0.0):
                raise ValueError("s_ref must be >= 0")
            for ch in usable:
                m = int(ch["m"])
                mu[m] = float(mu_in[m])
                tau[m] = float(np.sqrt(float(s_in[m]) ** 2 + float(sigma) ** 2))
                lam[m] = 0.25
        else:
            for ch in usable:
                m = int(ch["m"])
                mu[m], tau[m], lam[m] = _init_fit_channel(
                    np.asarray(ch["y"], dtype=float)
                )
        r = float("nan")
        loglik = float("nan")

    usable_tau = np.array([float(tau[int(ch["m"])]) for ch in usable], dtype=float)
    if np.any(usable_tau < 0.0):
        raise ValueError("tau must be >= 0")
    if np.any(usable_tau == 0.0):
        if not np.all(usable_tau == 0.0):
            raise ValueError("tau = 0 must hold on every channel that is scored")
        if float(dropout) != 0.0:
            raise ValueError("tau = 0 with dropout is not the Figure 15 point mass")
        if kind == _KIND_CONTINUOUS and not (0.0 < float(r) < 1.0):
            raise ValueError("continuous point mass requires r in (0, 1)")
        scores, pred = _point_mass_decode(
            W, packed, usable, k, kind, mu, float(r) if kind == _KIND_CONTINUOUS else 0.2,
            ratio, rates, p, llr_floor, hit_visibility,
        )
        info = {
            "mu": mu,
            "tau": tau,
            "lam": lam,
            "r": float(r) if kind == _KIND_CONTINUOUS else float("nan"),
            "loglik": float("nan"),
        }
        return scores, pred, info

    if not fixed:
        if kind == _KIND_CONTINUOUS:
            fitted = _fit_continuous(
                usable,
                mu,
                tau,
                lam,
                float(dropout),
                update_location=(mode == _MODE_FIT),
                r_starts=tuple(r_starts),
                known_r=known_r,
            )
        else:
            fitted = _fit_labels(
                usable,
                mu,
                tau,
                lam,
                float(np.log(ratio)),
                float(dropout),
                update_location=(mode == _MODE_FIT),
            )
        mu = np.asarray(fitted["mu"], dtype=float)
        tau = np.asarray(fitted["tau"], dtype=float)
        lam = np.asarray(fitted["lam"], dtype=float)
        r = float(fitted["r"])
        loglik = float(fitted["loglik"])

    llr = _score_prior_llr(
        packed,
        usable,
        kind,
        mu,
        tau,
        lam,
        float(r) if kind == _KIND_CONTINUOUS else 0.2,
        ratio,
        float(dropout),
        llr_floor,
        n_kc,
        hit_visibility,
    )
    scores, pred = _scores_from_llr(llr, k)
    info = {
        "mu": mu,
        "tau": tau,
        "lam": lam,
        "r": float(r) if kind == _KIND_CONTINUOUS else float("nan"),
        "loglik": loglik,
    }
    return scores, pred, info


def _score_exact_thinned(
    W_obs: np.ndarray,
    W0_hat: np.ndarray,
    k_active: np.ndarray,
    p: np.ndarray | None,
    r: float,
    hit_visibility: float,
    llr_floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Integer-hit LLR when the candidate hit is visible with probability v.

    Biologically: exact sizes recover the visible hit count. The null is a
    Poisson count. The alternative keeps the candidate's extra hit with
    probability ``hit_visibility`` and otherwise matches the null.
    """
    v = float(hit_visibility)
    if not (0.0 <= v < 1.0):
        raise ValueError(f"thinned exact score expects v in [0, 1), got {hit_visibility}")
    eta = 1.0 - float(r)
    h_hat = continuous_hit_hat(W_obs, W0_hat, eta)
    W0_arr = np.asarray(W0_hat, dtype=float)
    k = np.asarray(k_active, dtype=float)
    if k.ndim == 1:
        k = k[np.newaxis, :]
    n_channels, n_kc = W0_arr.shape
    connected = W0_arr > 0.0
    llr = np.zeros((n_channels, n_kc), dtype=float)
    floor = float(llr_floor)
    log_keep = float(np.log(v)) if v > 0.0 else float("-inf")
    log_drop = float(np.log1p(-v))
    for m in range(n_channels):
        mask = connected[m]
        if not np.any(mask):
            continue
        mode_w, weights = _kc_rate_weights(p, mask)
        if mode_w == "skip":
            continue
        h_m = np.asarray(h_hat[m, mask], dtype=float)
        if mode_w == "equal":
            lam = estimate_lambda_mle_continuous(h_m)
            log_p0 = _log_poisson_pmf(h_m, lam)
            log_shift = np.full(h_m.shape, -np.inf, dtype=float)
            pos = h_m >= 1.0
            if np.any(pos):
                log_shift[pos] = _log_poisson_pmf(h_m[pos] - 1.0, lam)
        else:
            assert weights is not None
            lam = _lambda_from_hit_counts(h_m, weights)
            rho = lam * weights
            log_p0 = _log_poisson_pmf_vec(h_m, rho)
            log_shift = np.full(h_m.shape, -np.inf, dtype=float)
            pos = h_m >= 1.0
            if np.any(pos):
                log_shift[pos] = _log_poisson_pmf_vec(h_m[pos] - 1.0, rho[pos])
        if v == 0.0:
            log_p1 = log_p0
        else:
            log_p1 = np.logaddexp(log_drop + log_p0, log_keep + log_shift)
        log_p0 = np.where(np.isfinite(log_p0), log_p0, floor)
        log_p1 = np.where(np.isfinite(log_p1), log_p1, floor)
        row = np.zeros(n_kc, dtype=float)
        row[mask] = log_p1 - log_p0
        llr[m] = row
    active = (k > 0.0).astype(float)
    channel_scores = active @ llr.T
    scores = channel_scores.max(axis=1)
    pred = np.argmax(channel_scores, axis=1).astype(int)
    return scores, pred


def largest_visible_step(
    W_obs: np.ndarray,
    W0: np.ndarray,
    rel_tol: float = _VISIBLE_STEP_TOL,
) -> float | None:
    """Largest observed ``W / W0`` strictly below 1, clipped to the fit range.

    Biologically: one visible hit multiplies a synapse by the per-hit factor,
    and further hits multiply again. The mildest ratio still below the naive
    weight is that single-hit step. A smaller ratio is a multi-hit step.
    Ratios within ``rel_tol`` of 1 are treated as unhit and ignored.

    Parameters
    ----------
    W_obs : observed weights, shape (n_channels, n_kc).
    W0 : naive weights, same shape.
    rel_tol : relative distance from 1 at which a ratio still counts as naive.

    Returns
    -------
    step : the clipped ratio, or ``None`` when every anatomical contact is naive.
    """
    W_arr = np.asarray(W_obs, dtype=float)
    W0_arr = np.asarray(W0, dtype=float)
    if W_arr.shape != W0_arr.shape:
        raise ValueError("W_obs and W0 must share shape")
    if not (0.0 <= float(rel_tol) < 1.0):
        raise ValueError(f"rel_tol must be in [0, 1), got {rel_tol}")
    connected = W0_arr > 0.0
    if not np.any(connected):
        return None
    ratio = W_arr[connected] / W0_arr[connected]
    below = np.isfinite(ratio) & (ratio > 0.0) & (ratio < 1.0 - float(rel_tol))
    if not np.any(below):
        return None
    return _clip_r(float(np.max(ratio[below])))


def known_w0_r_starts(
    W_obs: np.ndarray,
    W0: np.ndarray,
    base: tuple[float, ...] = (0.05, 0.3, 0.6, 0.85),
) -> tuple[float, ...]:
    """Base starts plus the single-hit step, for exact weights with known W0.

    Biologically: the largest ratio below 1 is one visible hit. Starting EM
    there recovers that step even when a multi-hit synapse is smaller.
    """
    starts = [float(value) for value in base]
    step = largest_visible_step(W_obs, W0)
    if step is None:
        return tuple(starts)
    if not any(abs(step - value) <= 1e-6 for value in starts):
        starts.append(float(step))
    return tuple(starts)


def _fit_r_point_mass(
    packed: list[dict[str, object] | None],
    usable: list[dict[str, object]],
    r_starts: tuple[float, ...],
) -> dict[str, object]:
    """Hard-assignment EM for an exact geometric ladder with known naive size.

    Biologically: with no measurement noise the log ratio is ``h log r``.
    A trial ``r`` is kept only when every contact lands on that ladder.
    Among those, the Poisson likelihood of the recovered counts picks the start.
    """
    n_syn = sum(int(ch["n"]) for ch in usable)
    best_r = _clip_r(float(r_starts[0]))
    best_ll = -np.inf
    for r0 in r_starts:
        r = _clip_r(float(r0))
        local_best_r = r
        local_best_ll = -np.inf
        for _ in range(_PRIOR_MAX_ITER):
            log_r = float(np.log(r))
            num = 0.0
            den = 0.0
            ll = 0.0
            resid = 0.0
            for ch in usable:
                y = np.asarray(ch["y"], dtype=float)
                w = np.asarray(ch["w"], dtype=float)
                h = np.maximum(np.rint(y / log_r).astype(int), 0)
                if y.size:
                    resid = max(resid, float(np.max(np.abs(y - h * log_r))))
                wsum = float(np.sum(w))
                lam = _clip_lam(float(np.sum(h)) / wsum) if wsum > 0.0 else _LAM_LO
                rho = lam * w
                logp = _log_poisson_pmf_vec(h.astype(float), rho)
                finite = np.isfinite(logp)
                if np.any(finite):
                    ll += float(np.sum(logp[finite]))
                num += float(np.dot(h, y))
                den += float(np.dot(h, h))
            if resid > _STEP_RESID_TOL:
                ll = -np.inf
            if ll > local_best_ll:
                local_best_ll = ll
                local_best_r = r
            new_r = r
            if den >= _SLOPE_DEN_EPS and np.isfinite(num) and np.isfinite(den):
                new_r = _clip_r(float(np.exp(num / den)))
            if not np.isfinite(ll):
                if abs(new_r - r) <= 1e-12:
                    break
                r = new_r
                continue
            if abs(new_r - r) <= 1e-12 or (ll - local_best_ll) > -1e-8 and abs(
                ll - local_best_ll
            ) < _PRIOR_LL_TOL * max(n_syn, 1):
                # Re-score once at the updated step when it still moves.
                if abs(new_r - r) > 1e-12:
                    r = new_r
                    continue
                break
            r = new_r
        if local_best_ll > best_ll:
            best_ll = local_best_ll
            best_r = local_best_r
    return {"r": float(best_r), "loglik": float(best_ll)}


def _pack_known_w0(
    W_obs: np.ndarray,
    W0: np.ndarray,
    p: np.ndarray,
) -> list[dict[str, object] | None]:
    """Log ratio to the known naive size, and per-KC firing weights."""
    W_arr = np.asarray(W_obs, dtype=float)
    W0_arr = np.asarray(W0, dtype=float)
    connected = W0_arr > 0.0
    relative = np.ones(W_arr.shape, dtype=float)
    relative[connected] = W_arr[connected] / W0_arr[connected]
    return _pack_prior_channels(relative, connected, p, _RATES_KC)


def candidate_odor_decode_channels_known_w0(
    W_obs: np.ndarray,
    W0: np.ndarray,
    k_active: np.ndarray,
    p: np.ndarray,
    sigma: float = 0.0,
    dropout: float = 0.0,
    r_starts: tuple[float, ...] = (0.05, 0.3, 0.6, 0.85),
    hit_visibility: float | None = None,
    fitted: dict[str, object] | None = None,
    llr_floor: float = LLR_FLOOR,
    known_r: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Score odors with known naive counts, fitting the visible per-hit factor.

    Biologically: the decoder is told each contact's naive size and how often
    each Kenyon cell fires, but not the depression strength or how much of it
    EM recorded. It fits one multiplier ``r`` shared by every channel.
    Exact sizes use a point-mass ladder. Noisy sizes use the Figure 16
    continuous emission with the mean fixed at ``log W0`` and the spread
    fixed at the microscope scale. ``hit_visibility``, when set, is the
    probability that the candidate odor's own hit is visible.

    Parameters
    ----------
    W_obs : observed weights, shape (n_channels, n_kc).
    W0 : naive weights, same shape. Values are used.
    k_active : binary KC codes, shape (n_kc,) or (n_odors, n_kc).
    p : firing probability per KC, shape (n_kc,).
    sigma : log-normal measurement scale. 0 with ``dropout`` 0 is exact.
    dropout : probability a contact is observed with no depression shift.
    r_starts : EM starts. Exact readout also starts at the single-hit ratio.
    hit_visibility : optional visibility of the candidate's own hit.
    fitted : previous return value's info dict. Skips the fit and re-scores.
    llr_floor : clamp for a log probability.
    known_r : if set, EM holds this visible per-hit factor and still fits
        ``lam`` on noisy sizes. Exact sizes skip the search and score at
        this ``r`` (``lam`` stays unused / NaN). ``None`` fits ``r``.
        Cannot be combined with ``fitted``.

    Returns
    -------
    scores, pred_channel, info
        ``info`` carries ``r``, ``loglik``, ``lam``, ``mu``, ``tau``, and the
        packed channels used to score a second visibility without refitting.
    """
    if sigma < 0.0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    if not (0.0 <= float(dropout) <= 1.0):
        raise ValueError(f"dropout must be in [0, 1], got {dropout}")
    if sigma == 0.0 and float(dropout) != 0.0:
        raise ValueError("exact sizes with dropout are not a point-mass ladder")
    if hit_visibility is not None and not (0.0 <= float(hit_visibility) <= 1.0):
        raise ValueError(f"hit_visibility must be in [0, 1], got {hit_visibility}")
    if known_r is not None and fitted is not None:
        raise ValueError("known_r cannot be combined with fitted")
    _validate_known_r(known_r)
    W_arr = np.asarray(W_obs, dtype=float)
    W0_arr = np.asarray(W0, dtype=float)
    if W_arr.shape != W0_arr.shape or W_arr.ndim != 2:
        raise ValueError("W_obs and W0 must share shape (n_channels, n_kc)")
    n_channels, n_kc = W_arr.shape
    if np.asarray(p, dtype=float).ravel().shape != (n_kc,):
        raise ValueError(f"p must have shape ({n_kc},)")
    exact = sigma == 0.0 and float(dropout) == 0.0
    if fitted is None:
        starts = tuple(float(value) for value in r_starts)
        if len(starts) < 1:
            raise ValueError("r_starts must contain at least one value")
        if exact:
            starts = known_w0_r_starts(W_arr, W0_arr, starts)
        packed = _pack_known_w0(W_arr, W0_arr, np.asarray(p, dtype=float))
        usable = _usable_channels(packed)
        if not usable:
            k = np.asarray(k_active, dtype=float)
            n_odors = 1 if k.ndim == 1 else int(k.shape[0])
            info = _empty_params(n_channels)
            info["packed"] = packed
            info["usable"] = usable
            info["exact"] = exact
            return np.zeros(n_odors, dtype=float), np.zeros(n_odors, dtype=int), info
        if exact:
            if known_r is None:
                found = _fit_r_point_mass(packed, usable, starts)
                r = float(found["r"])
                loglik = float(found["loglik"])
            else:
                r = float(known_r)
                loglik = float("nan")
            mu = np.zeros(n_channels, dtype=float)
            tau = np.zeros(n_channels, dtype=float)
            lam = np.full(n_channels, np.nan, dtype=float)
        else:
            mu = np.zeros(n_channels, dtype=float)
            tau = np.full(n_channels, float(sigma), dtype=float)
            lam = np.full(n_channels, 0.25, dtype=float)
            found = _fit_continuous(
                usable,
                mu,
                tau,
                lam,
                float(dropout),
                update_location=False,
                r_starts=starts,
                known_r=known_r,
            )
            mu = np.asarray(found["mu"], dtype=float)
            tau = np.asarray(found["tau"], dtype=float)
            lam = np.asarray(found["lam"], dtype=float)
            r = float(found["r"])
            loglik = float(found["loglik"])
        fitted = {
            "mu": mu,
            "tau": tau,
            "lam": lam,
            "r": r,
            "loglik": loglik,
            "packed": packed,
            "usable": usable,
            "exact": exact,
        }
    r = float(fitted["r"])
    if not (0.0 < r < 1.0):
        raise ValueError(f"fitted r must be in (0, 1), got {r}")
    if bool(fitted["exact"]):
        if hit_visibility is None or float(hit_visibility) == 1.0:
            scores, pred, _ = candidate_odor_decode_channels_likelihood(
                W_arr,
                W0_arr,
                k_active,
                kind=_KIND_CONTINUOUS,
                eta=1.0 - r,
                llr_floor=llr_floor,
                p=p,
            )
        else:
            scores, pred = _score_exact_thinned(
                W_arr,
                W0_arr,
                k_active,
                p,
                r,
                float(hit_visibility),
                llr_floor,
            )
    else:
        scores_llr = _score_prior_llr(
            fitted["packed"],
            fitted["usable"],
            _KIND_CONTINUOUS,
            np.asarray(fitted["mu"], dtype=float),
            np.asarray(fitted["tau"], dtype=float),
            np.asarray(fitted["lam"], dtype=float),
            r,
            0.2,
            float(dropout),
            llr_floor,
            n_kc,
            hit_visibility,
        )
        scores, pred = _scores_from_llr(scores_llr, k_active)
    return scores, pred, fitted

