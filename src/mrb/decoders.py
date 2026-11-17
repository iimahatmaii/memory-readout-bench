"""Candidate-odor and blind memory decoders from connectome (J, W)."""

from __future__ import annotations

import numpy as np

from mrb.circuit import F, encode_odors
from mrb.learning import APPROACH, AVOID, PUNISH, REWARD


def candidate_odor_decode(
    W: np.ndarray,
    J: np.ndarray,
    candidates: np.ndarray | list[np.ndarray],
    f: float = F,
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

    k = encode_odors(J, odors, f=f)  # (n_candidates, n_kc)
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
