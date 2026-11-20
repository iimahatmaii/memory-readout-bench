"""Candidate-odor and blind memory decoders from connectome (J, W)."""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln, logsumexp

from mrb.circuit import F, NORMALIZE_NONE, encode_odors, n_active_kcs
from mrb.learning import APPROACH, AVOID, ETA, PUNISH, REWARD

# Floor and ceiling for the background weakened fraction q_m so log(q) and
# log(1-q) stay finite when a channel is fully naive or fully depressed.
_Q_EPS = 1e-6
_LN10 = float(np.log(10.0))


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
