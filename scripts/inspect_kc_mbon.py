"""Inspect hemibrain KC→MBON wiring stats from a local npz (no network).

Loads data/hemibrain_kc_mbon.npz, prints MBON census and connectivity
summaries, and writes per-type synapse totals to results/kc_mbon_stats.csv.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
NPZ_PATH = REPO_ROOT / "data" / "hemibrain_kc_mbon.npz"
RESULTS_CSV = REPO_ROOT / "results" / "kc_mbon_stats.csv"


def load_kc_mbon(path: Path) -> dict[str, np.ndarray]:
    """Load KC→MBON synapse counts and MBON labels from disk.

    Biological meaning: each entry of ``counts`` is the number of chemical
    synapses from one Kenyon cell onto one mushroom-body output neuron in the
    hemibrain EM volume.

    Returns
    -------
    dict
        ``counts`` (n_kc, n_mbon), ``mbon_types``, and optional ``roi_*`` arrays.
    """
    data = np.load(path, allow_pickle=True)
    out: dict[str, np.ndarray] = {
        "counts": np.asarray(data["counts"], dtype=np.float64),
        "mbon_types": np.asarray(data["mbon_types"]),
    }
    for key in ("mbon_ids", "mbon_instances", "kc_ids", "roi_counts", "roi_names"):
        if key in data.files:
            out[key] = np.asarray(data[key])
    return out


def per_type_table(
    counts: np.ndarray, mbon_types: np.ndarray
) -> list[dict[str, object]]:
    """Aggregate MBON cell counts and total KC synapses by MBON type.

    Biological meaning: each type is a genetically/anatomically defined MBON
    class; total synapses is the summed KC drive onto all cells of that class.

    Parameters
    ----------
    counts : ndarray, shape (n_kc, n_mbon)
        Synapse counts; columns align with ``mbon_types``.
    mbon_types : ndarray, shape (n_mbon,)
        Type name per MBON column.

    Returns
    -------
    list of dict
        Rows with mbon_type, n_cells, total_synapses, sorted by type name.
    """
    types = np.asarray(mbon_types).astype(str)
    rows: list[dict[str, object]] = []
    for tname in sorted(set(types.tolist())):
        cols = np.flatnonzero(types == tname)
        rows.append(
            {
                "mbon_type": tname,
                "n_cells": int(cols.size),
                "total_synapses": float(counts[:, cols].sum()),
            }
        )
    return rows


def main() -> None:
    """Print KC→MBON wiring summaries and write the per-type CSV."""
    if not NPZ_PATH.is_file():
        raise SystemExit(f"Missing {NPZ_PATH}; run scripts/fetch_hemibrain_kc_mbon.py first.")

    data = load_kc_mbon(NPZ_PATH)
    counts = data["counts"]
    mbon_types = data["mbon_types"]
    n_kc, n_mbon = counts.shape

    type_rows = per_type_table(counts, mbon_types)
    n_types = len(type_rows)

    partners_per_kc = (counts > 0).sum(axis=1)
    n_kc_with_mbon = int((partners_per_kc > 0).sum())
    nonzero = counts[counts > 0]

    print(f"Loaded {NPZ_PATH}")
    print(f"number of MBON cells: {n_mbon}")
    print(f"number of MBON types: {n_types}")
    print("cells per MBON type:")
    for row in type_rows:
        print(f"  {row['mbon_type']}: {row['n_cells']}")
    print(f"KCs connecting to ≥1 MBON: {n_kc_with_mbon} / {n_kc}")
    print(
        "MBONs per KC (min / median / max): "
        f"{int(partners_per_kc.min())} / "
        f"{float(np.median(partners_per_kc)):.1f} / "
        f"{int(partners_per_kc.max())}"
    )
    if nonzero.size:
        print(
            "synapses per KC–MBON pair (median / max over nonzero): "
            f"{float(np.median(nonzero)):.1f} / {float(nonzero.max()):.1f}"
        )
    else:
        print("synapses per KC–MBON pair: no nonzero connections")
    print("total synapses per MBON type:")
    for row in type_rows:
        print(f"  {row['mbon_type']}: {row['total_synapses']:.0f}")

    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["mbon_type", "n_cells", "total_synapses"]
        )
        writer.writeheader()
        writer.writerows(type_rows)
    print(f"Wrote {RESULTS_CSV}")


if __name__ == "__main__":
    main()
