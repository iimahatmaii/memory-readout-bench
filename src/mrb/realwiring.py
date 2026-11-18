"""Load real PN→KC wiring matrices from connectome exports."""

from __future__ import annotations

from collections.abc import Sequence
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


def drop_zero_partner_kcs(J: np.ndarray) -> np.ndarray:
    """Remove Kenyon cells that receive no PN input after thresholding.

    Biologically: a KC with zero PN partners cannot encode odors under the
    PN→KC drive model used here, so those rows are dropped before learning
    and decoding. Remaining rows keep their original PN columns.

    Parameters
    ----------
    J : PN→KC connectivity, shape (n_kc, n_pn). Nonzero entries count as
        partners (works for binary or count matrices).

    Returns
    -------
    J_kept : same width as ``J``, with only rows that have at least one
        nonzero PN partner.
    """
    J = np.asarray(J, dtype=float)
    if J.ndim != 2:
        raise ValueError(f"J must be 2-D (n_kc, n_pn); got shape {J.shape}")
    keep = np.any(J != 0.0, axis=1)
    return J[keep]


def load_pn_types(path: str | Path) -> np.ndarray:
    """Load hemibrain PN type names aligned with columns of ``load_real_J``.

    Biologically: each column of the PN→KC matrix is one uniglomerular
    projection neuron. neuPrint names it ``{glomerulus}_{lineage}PN``
    (for example ``DA1_lPN``), which identifies the antennal-lobe glomerulus
    that neuron innervates.

    Parameters
    ----------
    path : path to an ``.npz`` written by ``scripts/fetch_hemibrain_pn_kc.py``,
        with ``pn_types`` in the same order as ``pn_ids`` and ``counts`` columns.

    Returns
    -------
    pn_types : string array of length n_pn.
    """
    data = np.load(path)
    if "pn_types" not in data:
        raise KeyError(
            f"{path} has no 'pn_types'. Re-run scripts/fetch_hemibrain_pn_kc.py "
            "so PN type names are saved in the same order as pn_ids."
        )
    pn_types = np.asarray(data["pn_types"], dtype=str).ravel()
    if "pn_ids" in data and len(pn_types) != len(np.asarray(data["pn_ids"]).ravel()):
        raise ValueError(
            f"pn_types length {len(pn_types)} != pn_ids length "
            f"{len(np.asarray(data['pn_ids']).ravel())}"
        )
    if "counts" in data:
        n_pn = int(np.asarray(data["counts"]).shape[1])
        if len(pn_types) != n_pn:
            raise ValueError(
                f"pn_types length {len(pn_types)} != counts columns {n_pn}"
            )
    return pn_types


def pn_glomeruli(pn_types: np.ndarray | Sequence[str]) -> np.ndarray:
    """Glomerulus of each projection neuron, from its neuPrint type name.

    Biologically: a uniglomerular PN innervates one antennal-lobe glomerulus.
    Hemibrain type names put that glomerulus before the first underscore and
    the lineage after it, so ``DA1_lPN`` is glomerulus DA1 and ``VP1d_il2PN``
    is glomerulus VP1d. Sister PNs of one glomerulus share olfactory receptor
    input.

    Parameters
    ----------
    pn_types : type name per PN, same order as columns of ``J``.

    Returns
    -------
    glomeruli : string array, one glomerulus label per PN (the substring
        before the first underscore; the whole name if there is no underscore).
    """
    types = np.asarray(pn_types, dtype=str).ravel()
    return np.array([name.split("_", 1)[0] for name in types.tolist()], dtype=str)
