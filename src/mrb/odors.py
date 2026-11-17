"""Correlated odor families sharing a common PN activity base."""

from __future__ import annotations

import numpy as np


def correlated_odors(
    n: int,
    rho: float,
    base: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Draw ``n`` PN odor patterns that share a fixed base with strength ``rho``.

    Biologically: real odors are not independent random glomerulus patterns —
    related chemicals activate overlapping PN ensembles. Here each odor is a
    convex mixture of an independent Uniform[0, 1) draw and a shared nonnegative
    base pattern, so ``rho`` controls how much of the PN activity is common
    across the family (``rho=0`` → independent; ``rho=1`` → identical to base).

    Parameters
    ----------
    n : number of odor patterns to draw.
    rho : correlation / shared-base weight in [0, 1].
    base : fixed PN activity pattern shared by all odors, length ``n_pn``.
    rng : seeded NumPy Generator; required for reproducibility.

    Returns
    -------
    odors : array of shape ``(n, n_pn)`` =
        ``(1 - rho) * rng.random((n, n_pn)) + rho * base``.
    """
    if rng is None:
        raise ValueError("rng (np.random.Generator) must be provided explicitly")
    base = np.asarray(base, dtype=float).ravel()
    n_pn = len(base)
    return (1.0 - rho) * rng.random((n, n_pn)) + rho * base
