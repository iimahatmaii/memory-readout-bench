"""Build PN→KC connectivity J, odor generation, and k-WTA KC coding."""

from __future__ import annotations

import numpy as np

# Defaults from PROJECT_SPEC (hemibrain-scale cartoon: ~1 PN/glomerulus, ~2k KCs).
N_PN = 50
N_KC = 2000
C = 6  # PN inputs per KC
F = 0.05  # KC coding level (fraction active)


def build_J(
    n_kc: int = N_KC,
    n_pn: int = N_PN,
    c: int = C,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Build the random binary PN→KC projection matrix.

    Biologically: each Kenyon cell samples a small random subset of projection
    neurons (antennal-lobe outputs), approximating the clawed KC dendritic
    sampling of PN boutons in the calyx.

    Parameters
    ----------
    n_kc : number of Kenyon cells (rows).
    n_pn : number of projection neurons (columns).
    c : number of PN inputs per KC (claws); must satisfy 1 <= c <= n_pn.
    rng : seeded NumPy Generator; required for reproducibility.

    Returns
    -------
    J : array of shape (n_kc, n_pn) with exactly ``c`` ones per row.
    """
    if rng is None:
        raise ValueError("rng (np.random.Generator) must be provided explicitly")
    if not (1 <= c <= n_pn):
        raise ValueError(f"c must be in [1, n_pn], got c={c}, n_pn={n_pn}")

    J = np.zeros((n_kc, n_pn), dtype=float)
    for i in range(n_kc):
        pn_idx = rng.choice(n_pn, size=c, replace=False)
        J[i, pn_idx] = 1.0
    return J


def build_degree_matched_J(
    degrees: np.ndarray,
    n_pn: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Build a random binary J that preserves each KC's PN in-degree.

    Biologically: a degree-matched null model keeps the claw count of every
    Kenyon cell (as measured in EM) but redraws which projection neurons those
    claws contact. Comparing real wiring to this control asks whether anatomy
    beyond degree structure matters for memory readout.

    Parameters
    ----------
    degrees : integer PN-partner count per KC, shape (n_kc,). Each entry must
        satisfy 0 <= d <= n_pn.
    n_pn : number of projection neurons (columns).
    rng : seeded NumPy Generator; required for reproducibility.

    Returns
    -------
    J : array of shape (n_kc, n_pn) with exactly ``degrees[i]`` ones in row i.
    """
    if rng is None:
        raise ValueError("rng (np.random.Generator) must be provided explicitly")
    degrees = np.asarray(degrees, dtype=int)
    if degrees.ndim != 1:
        raise ValueError(f"degrees must be 1-D, got shape {degrees.shape}")
    if np.any(degrees < 0) or np.any(degrees > n_pn):
        raise ValueError(f"each degree must be in [0, n_pn], got range "
                         f"[{int(degrees.min())}, {int(degrees.max())}] vs n_pn={n_pn}")

    n_kc = int(degrees.shape[0])
    J = np.zeros((n_kc, n_pn), dtype=float)
    for i in range(n_kc):
        d = int(degrees[i])
        if d == 0:
            continue
        pn_idx = rng.choice(n_pn, size=d, replace=False)
        J[i, pn_idx] = 1.0
    return J


def sample_odors(
    n_odors: int,
    n_pn: int = N_PN,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample nonnegative random odor patterns over PNs.

    Biologically: an odor is a distributed activity pattern across glomeruli /
    projection neurons. Values are i.i.d. Uniform[0, 1) so the vector is
    nonnegative and dense (no extra sparsity assumed at the PN layer).

    Parameters
    ----------
    n_odors : number of odor patterns to draw.
    n_pn : number of projection neurons (odor dimensionality).
    rng : seeded NumPy Generator; required for reproducibility.

    Returns
    -------
    odors : array of shape (n_odors, n_pn), all entries >= 0.
    """
    if rng is None:
        raise ValueError("rng (np.random.Generator) must be provided explicitly")
    return rng.random((n_odors, n_pn))


def n_active_kcs(n_kc: int = N_KC, f: float = F) -> int:
    """Number of KCs that fire under k-WTA at coding level ``f``.

    Biologically: APL feedback inhibition sparsifies the KC population so that
    only a fixed fraction remains active for each odor.
    """
    return int(round(f * n_kc))


def encode_odors(
    J: np.ndarray,
    odors: np.ndarray,
    f: float = F,
) -> np.ndarray:
    """Map odor PN patterns to sparse binary KC population codes via k-WTA.

    Biologically: KC membrane drive is the weighted sum of PN inputs (``J @ odor``);
    global inhibition (APL stand-in) keeps only the top ``round(f * N_KC)`` KCs
    active. The resulting binary vector ``k(odor)`` is the sparse odor code.

    Parameters
    ----------
    J : PN→KC weights, shape (n_kc, n_pn).
    odors : PN activity patterns, shape (n_pn,) or (n_odors, n_pn).
    f : target KC coding level (fraction active).

    Returns
    -------
    k : binary KC codes, shape (n_kc,) for a single odor or (n_odors, n_kc)
        for a batch. Exactly ``round(f * n_kc)`` ones per odor.
    """
    single = odors.ndim == 1
    if single:
        odors = odors[np.newaxis, :]

    n_kc = J.shape[0]
    k_winners = n_active_kcs(n_kc, f)
    if k_winners < 1:
        raise ValueError(f"k-WTA needs at least 1 winner; got round({f}*{n_kc})={k_winners}")

    # Drive: (n_odors, n_kc)
    drive = odors @ J.T

    # For each odor, keep the k_winners largest drives (ties broken by larger index
    # via a stable secondary key so the active set is deterministic).
    n_odors = drive.shape[0]
    # lexsort: last key is primary; we want high drive first, then high index.
    order = np.lexsort(
        (np.broadcast_to(np.arange(n_kc), drive.shape), drive),
        axis=1,
    )
    winners = order[:, -k_winners:]

    k = np.zeros_like(drive, dtype=float)
    row_idx = np.arange(n_odors)[:, np.newaxis]
    k[row_idx, winners] = 1.0

    if single:
        return k[0]
    return k
