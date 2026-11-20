"""Real hemibrain KC→MBON weights, pooled by MBON type."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_kc_mbon_channels(
    path: str | Path,
    kc_ids_kept: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build one weight row per MBON type for a chosen set of Kenyon cells.

    Biologically: each mushroom-body output neuron type pools sister cells that
    share a compartment. ``W0[m, i]`` is the total chemical synapses from
    Kenyon cell ``i`` onto all cells of type ``m``. Columns follow
    ``kc_ids_kept``, which must be the same order as rows of the filtered
    PN→KC matrix so odor codes and readout weights refer to the same cells.

    Parameters
    ----------
    path : ``.npz`` from ``scripts/fetch_hemibrain_kc_mbon.py`` with
        ``counts`` (n_kc, n_mbon), ``kc_ids``, and ``mbon_types``.
    kc_ids_kept : body ids of Kenyon cells to keep, in filtered-J row order.

    Returns
    -------
    W0 : float array, shape (n_types, n_kc). Synapse counts summed over cells
        of each type. Types are sorted by name.
    type_names : string array, shape (n_types,).
    coverage : float array, shape (n_types,). Fraction of kept KCs with
        ``W0 > 0`` on that channel.
    """
    path = Path(path)
    data = np.load(path)
    for key in ("counts", "kc_ids", "mbon_types"):
        if key not in data.files:
            raise KeyError(f"{path} must contain array {key!r}")

    counts = np.asarray(data["counts"], dtype=float)
    kc_ids = np.asarray(data["kc_ids"], dtype=np.int64).ravel()
    mbon_types = np.asarray(data["mbon_types"]).astype(str).ravel()
    if counts.ndim != 2:
        raise ValueError(f"counts must be 2-D, got shape {counts.shape}")
    if counts.shape[0] != len(kc_ids):
        raise ValueError(
            f"counts rows {counts.shape[0]} != kc_ids length {len(kc_ids)}"
        )
    if counts.shape[1] != len(mbon_types):
        raise ValueError(
            f"counts columns {counts.shape[1]} != mbon_types length {len(mbon_types)}"
        )

    id_to_row: dict[int, int] = {}
    for i, body_id in enumerate(kc_ids.tolist()):
        bid = int(body_id)
        if bid in id_to_row:
            raise ValueError(f"duplicate kc id {bid} in {path}")
        id_to_row[bid] = i

    kept = np.asarray(kc_ids_kept, dtype=np.int64).ravel()
    missing = [int(b) for b in kept.tolist() if int(b) not in id_to_row]
    if missing:
        raise ValueError(
            f"{len(missing)} KC ids are not in {path} (e.g. {missing[0]})"
        )
    row_idx = np.array([id_to_row[int(b)] for b in kept.tolist()], dtype=int)

    type_names = np.array(sorted(set(mbon_types.tolist())), dtype=str)
    n_types = len(type_names)
    n_kc = len(kept)
    W0 = np.zeros((n_types, n_kc), dtype=float)
    counts_kept = counts[row_idx]
    for m, name in enumerate(type_names.tolist()):
        cols = np.flatnonzero(mbon_types == name)
        W0[m] = counts_kept[:, cols].sum(axis=1)

    coverage = (W0 > 0.0).mean(axis=1) if n_kc else np.zeros(n_types, dtype=float)
    return W0, type_names, coverage
