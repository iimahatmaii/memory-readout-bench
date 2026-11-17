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
