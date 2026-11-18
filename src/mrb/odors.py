"""Odor families: correlated mixtures, and glomerular (sister-PN) patterns."""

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


def sample_glomerular_odors(
    n_odors: int,
    glomeruli: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample odors with one Uniform[0, 1) value per glomerulus.

    Biologically: sister uniglomerular PNs of one antennal-lobe glomerulus
    receive the same olfactory receptor neurons, so an odor is a pattern
    across glomeruli. Every PN of a glomerulus is assigned that glomerulus's
    single draw. This is the alternative to independent Uniform[0, 1) values
    on each PN (``sample_odors``).

    Glomeruli are ordered by sorted label before drawing, so the random
    values depend on the set of labels, not on which PN column is listed
    first.

    Parameters
    ----------
    n_odors : number of odor patterns to draw.
    glomeruli : glomerulus label for each PN, length n_pn (J column order).
    rng : seeded NumPy Generator; required for reproducibility.

    Returns
    -------
    odors : array of shape (n_odors, n_pn). Columns that share a label are
        identical. Each distinct label is one Uniform[0, 1) draw per odor.
    """
    if rng is None:
        raise ValueError("rng (np.random.Generator) must be provided explicitly")
    labels = np.asarray(glomeruli, dtype=str).ravel()
    # Sorted unique names: draw order does not depend on column position.
    uniq, inverse = np.unique(labels, return_inverse=True)
    values = rng.random((n_odors, int(uniq.shape[0])))
    return values[:, inverse]
