"""EM measurement model for observable KC→MBON synapse weights."""

from __future__ import annotations

import numpy as np


def degrade(
    W: np.ndarray,
    rng: np.random.Generator | None = None,
    dropout: float = 0.0,
    sigma: float = 0.0,
    floor: float = 0.0,
) -> np.ndarray:
    """Model what EM can observe of the true KC→MBON weight matrix.

    Biologically: electron microscopy recovers synapse *sizes*, not true synaptic
    efficacies. Size-to-weight conversion is noisy (``sigma``), small synapses
    sit near a detection floor (``floor``), and some synapses are simply missed
    (``dropout``); a missed synapse is treated as naive/untouched (weight 1).

    Operations are applied in fixed order: multiplicative log-normal noise, then
    lower clipping, then dropout-to-1. The input ``W`` is never modified.

    Parameters
    ----------
    W : true KC→MBON weights, shape (2, n_kc). Row 0 = approach, row 1 = avoid.
    rng : seeded NumPy Generator; required whenever stochastic steps can run.
    dropout : probability each synapse is unobserved and replaced by 1.0.
    sigma : scale of log-normal size-to-weight noise; 0 skips the noise step.
    floor : minimum observable weight; 0 skips clipping.

    Returns
    -------
    W_obs : degraded observation of ``W``, same shape.
    """
    if rng is None:
        raise ValueError("rng (np.random.Generator) must be provided explicitly")
    if not (0.0 <= dropout <= 1.0):
        raise ValueError(f"dropout must be in [0, 1], got {dropout}")
    if sigma < 0.0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    if floor < 0.0:
        raise ValueError(f"floor must be >= 0, got {floor}")

    W_obs = np.array(W, dtype=float, copy=True)

    # (1) Noisy size-to-weight mapping: multiplicative log-normal noise.
    if sigma > 0.0:
        W_obs *= np.exp(sigma * rng.standard_normal(W_obs.shape))

    # (2) Limited dynamic range: clip observable size from below.
    if floor > 0.0:
        np.maximum(W_obs, floor, out=W_obs)

    # (3) Unobserved synapses assumed untouched (naive weight 1).
    if dropout > 0.0:
        missed = rng.random(W_obs.shape) < dropout
        W_obs[missed] = 1.0

    return W_obs
