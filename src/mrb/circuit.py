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


# Fixed seed for z-score reference odors inside ``encode_odors`` when stats
# are not supplied by the caller.
_ZSCORE_REF_SEED = 12345
_ZSCORE_N_REF = 2000

NORMALIZE_NONE = "none"
NORMALIZE_DEGREE = "degree"
NORMALIZE_ZSCORE = "zscore"
_NORMALIZE_OPTIONS = (NORMALIZE_NONE, NORMALIZE_DEGREE, NORMALIZE_ZSCORE)


def kc_input_stats(
    J: np.ndarray,
    n_ref: int,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-KC mean and SD of raw PN-sum drive over reference random odors.

    Biologically: before comparing KCs for k-WTA, each cell's input distribution
    under typical PN activity can be estimated once from the wiring. Mean and
    SD then convert a new odor's drive into a within-KC z-score so high-degree
    KCs are not systematically preferred.

    Parameters
    ----------
    J : PN→KC weights, shape (n_kc, n_pn).
    n_ref : number of Uniform[0, 1) reference odors used to estimate stats.
    rng : seeded NumPy Generator; required for reproducibility.

    Returns
    -------
    mean, std : arrays of shape (n_kc,). Std is 0 for KCs with no variance
        (including zero-partner rows).
    """
    if rng is None:
        raise ValueError("rng (np.random.Generator) must be provided explicitly")
    if n_ref < 1:
        raise ValueError(f"n_ref must be >= 1, got {n_ref}")

    n_pn = J.shape[1]
    ref_odors = sample_odors(n_ref, n_pn=n_pn, rng=rng)
    # Raw summed drive: (n_ref, n_kc)
    drive = ref_odors @ J.T
    mean = drive.mean(axis=0)
    std = drive.std(axis=0)
    return mean, std


def encode_odors(
    J: np.ndarray,
    odors: np.ndarray,
    f: float = F,
    normalize: str = NORMALIZE_NONE,
    ref_mean: np.ndarray | None = None,
    ref_std: np.ndarray | None = None,
) -> np.ndarray:
    """Map odor PN patterns to sparse binary KC population codes via k-WTA.

    Biologically: KC membrane drive is the weighted sum of PN inputs (``J @ odor``);
    optional per-KC normalization can remove the bias of unequal claw counts
    before global inhibition (APL stand-in) keeps only the top
    ``round(f * N_KC)`` KCs active. The resulting binary vector ``k(odor)`` is
    the sparse odor code.

    Parameters
    ----------
    J : PN→KC weights, shape (n_kc, n_pn).
    odors : PN activity patterns, shape (n_pn,) or (n_odors, n_pn).
    f : target KC coding level (fraction active).
    normalize : ``"none"`` (raw sum, default), ``"degree"`` (divide by PN
        partner count), or ``"zscore"`` (subtract per-KC mean, divide by SD
        from reference odors). Zero-partner or zero-SD KCs get drive 0.
    ref_mean, ref_std : optional precomputed per-KC stats from
        ``kc_input_stats`` for ``normalize="zscore"``. If omitted, computed
        once from 2000 reference odors with fixed seed 12345.

    Returns
    -------
    k : binary KC codes, shape (n_kc,) for a single odor or (n_odors, n_kc)
        for a batch. Exactly ``round(f * n_kc)`` ones per odor.
    """
    if normalize not in _NORMALIZE_OPTIONS:
        raise ValueError(
            f"normalize must be one of {_NORMALIZE_OPTIONS}, got {normalize!r}"
        )

    single = odors.ndim == 1
    if single:
        odors = odors[np.newaxis, :]

    n_kc = J.shape[0]
    k_winners = n_active_kcs(n_kc, f)
    if k_winners < 1:
        raise ValueError(f"k-WTA needs at least 1 winner; got round({f}*{n_kc})={k_winners}")

    # Drive: (n_odors, n_kc)
    drive = odors @ J.T

    if normalize == NORMALIZE_DEGREE:
        degrees = (J > 0.0).sum(axis=1).astype(float)  # (n_kc,)
        safe = degrees > 0.0
        drive[:, safe] = drive[:, safe] / degrees[safe]
        drive[:, ~safe] = 0.0
    elif normalize == NORMALIZE_ZSCORE:
        if ref_mean is None or ref_std is None:
            ref_mean, ref_std = kc_input_stats(
                J,
                n_ref=_ZSCORE_N_REF,
                rng=np.random.default_rng(_ZSCORE_REF_SEED),
            )
        ref_mean = np.asarray(ref_mean, dtype=float).ravel()
        ref_std = np.asarray(ref_std, dtype=float).ravel()
        if ref_mean.shape != (n_kc,) or ref_std.shape != (n_kc,):
            raise ValueError(
                f"ref_mean/ref_std must have shape ({n_kc},), "
                f"got {ref_mean.shape}, {ref_std.shape}"
            )
        safe = ref_std > 0.0
        drive[:, safe] = (drive[:, safe] - ref_mean[safe]) / ref_std[safe]
        drive[:, ~safe] = 0.0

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
