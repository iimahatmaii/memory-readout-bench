"""Evaluation metrics: ROC-AUC, cosine similarity."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def conditioned_auc(y_conditioned: np.ndarray, scores: np.ndarray) -> float:
    """ROC-AUC for separating conditioned odors from distractors.

    Biologically: a useful readout of the connectome ranks odors that were
    actually paired with dopamine above unconditioned distractors. AUC = 1
    means perfect ranking; AUC = 0.5 is chance.

    Parameters
    ----------
    y_conditioned : binary labels, shape (n,); 1 = conditioned, 0 = distractor.
    scores : decoder conditioned scores, shape (n,); higher = more evidence of
        conditioning.

    Returns
    -------
    auc : ROC area under the curve in [0, 1].
    """
    y = np.asarray(y_conditioned)
    s = np.asarray(scores, dtype=float)
    if y.shape != s.shape:
        raise ValueError(f"label/score shape mismatch: {y.shape} vs {s.shape}")
    return float(roc_auc_score(y, s))


def valence_accuracy(
    true_valences: list[str] | np.ndarray,
    predicted_valences: list[str] | np.ndarray,
) -> float:
    """Fraction of odors whose predicted punish/reward valence is correct.

    Biologically: beyond detecting that an odor was conditioned, the compartment
    that was depressed (approach vs avoid) should recover whether dopamine
    signaled punishment or reward.

    Parameters
    ----------
    true_valences : ground-truth ``"punish"`` / ``"reward"`` labels.
    predicted_valences : decoder-predicted valences, same length.

    Returns
    -------
    accuracy : fraction correct in [0, 1].
    """
    true = list(true_valences)
    pred = list(predicted_valences)
    if len(true) != len(pred):
        raise ValueError(
            f"valence list length mismatch: {len(true)} vs {len(pred)}"
        )
    if len(true) == 0:
        raise ValueError("valence lists must be non-empty")
    n_correct = sum(t == p for t, p in zip(true, pred))
    return n_correct / len(true)


def centered_cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity after subtracting each vector's own mean.

    Biologically: PN odor patterns and blind reconstructions may share a common
    offset (overall drive). Centering removes that bias so similarity reflects
    pattern shape rather than absolute level. Same vectors → 1; opposite
    patterns → −1.

    Parameters
    ----------
    a, b : 1D vectors of equal length (e.g. PN-space odor estimate vs true odor).

    Returns
    -------
    similarity : cosine of mean-centered ``a`` and ``b`` in [-1, 1].
    """
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    a_c = a - a.mean()
    b_c = b - b.mean()
    # Exact self / anti-self after centering (avoids FP cosine slightly below 1).
    if np.array_equal(a_c, b_c):
        return 1.0 if np.any(a_c) else 0.0
    if np.array_equal(a_c, -b_c):
        return -1.0 if np.any(a_c) else 0.0
    denom = np.linalg.norm(a_c) * np.linalg.norm(b_c)
    if denom == 0.0:
        return 0.0
    # Clip to [-1, 1] so floating-point roundoff cannot leave the valid range.
    return float(np.clip(np.dot(a_c, b_c) / denom, -1.0, 1.0))


def rank_percentile(
    estimate: np.ndarray,
    true_odor: np.ndarray,
    distractors: np.ndarray | list[np.ndarray],
) -> float:
    """Fraction of distractors less similar to the estimate than the true odor.

    Biologically: a good blind reconstruction should match the conditioned odor
    more closely (centered cosine) than random unconditioned odors. Rank
    percentile 1 means every distractor scores lower than the true odor;
    0.5 is chance ranking among a large distractor set.

    Parameters
    ----------
    estimate : reconstructed PN-space odor, shape (n_pn,).
    true_odor : ground-truth conditioned odor, shape (n_pn,).
    distractors : unconditioned odor patterns, shape (n_distractors, n_pn).

    Returns
    -------
    percentile : fraction of distractors with
        ``centered_cosine(estimate, d) < centered_cosine(estimate, true_odor)``.
    """
    distractors = np.asarray(distractors, dtype=float)
    if distractors.ndim == 1:
        distractors = distractors[np.newaxis, :]
    if distractors.ndim != 2:
        raise ValueError(f"distractors must be 1D or 2D, got shape {distractors.shape}")
    if distractors.shape[0] == 0:
        raise ValueError("distractors must be non-empty")

    sim_true = centered_cosine(estimate, true_odor)
    n_lower = sum(
        1 for d in distractors if centered_cosine(estimate, d) < sim_true
    )
    return n_lower / distractors.shape[0]
