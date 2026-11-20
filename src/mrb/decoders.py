"""Candidate-odor and blind memory decoders from connectome (J, W)."""

from __future__ import annotations

import numpy as np

from mrb.circuit import F, NORMALIZE_NONE, encode_odors, n_active_kcs
from mrb.learning import APPROACH, AVOID, ETA, PUNISH, REWARD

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
