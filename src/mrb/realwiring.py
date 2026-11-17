"""Load real PN→KC wiring matrices from connectome exports."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_real_J(
    path: str | Path,
    binarize: bool = True,
    min_synapses: int = 1,
) -> np.ndarray:
    """Load a hemibrain PN→KC synapse-count matrix as model wiring ``J``.

    Biologically: Kenyon cells sample projection-neuron boutons in the calyx.
    The saved array is synapse counts with rows = KCs and columns = PNs (same
    orientation as ``build_J``). Weak edges below ``min_synapses`` are treated
    as absent; with ``binarize=True`` the result is a binary claw matrix.

    Parameters
    ----------
    path : path to an ``.npz`` with arrays ``counts`` (n_kc, n_pn), ``kc_ids``,
        and ``pn_ids``.
    binarize : if True, return 0/1 connectivity; if False, return thresholded
        synapse counts as float.
    min_synapses : minimum synapse count to keep an edge (inclusive).

    Returns
    -------
    J : array of shape (n_kc, n_pn), float. Binary if ``binarize`` else counts.
    """
    data = np.load(path)
    if "counts" not in data:
        raise KeyError(f"{path} must contain array 'counts'")
    counts = np.asarray(data["counts"], dtype=float)
    if counts.ndim != 2:
        raise ValueError(f"counts must be 2-D (n_kc, n_pn); got shape {counts.shape}")

    J = counts.copy()
    J[J < float(min_synapses)] = 0.0
    if binarize:
        J = (J > 0.0).astype(float)
    return J
