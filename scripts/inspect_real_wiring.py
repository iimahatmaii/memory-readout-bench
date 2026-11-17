"""Inspect hemibrain PN→KC wiring stats from a local npz (no network).

Loads data/hemibrain_pn_kc.npz, sweeps synapse-count thresholds, prints
partner-degree and sparsity statistics, and writes results/real_wiring_stats.csv.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
NPZ_PATH = REPO_ROOT / "data" / "hemibrain_pn_kc.npz"
RESULTS_CSV = REPO_ROOT / "results" / "real_wiring_stats.csv"

MIN_SYNAPSES = [1, 2, 3, 5]
FIELDNAMES = [
    "min_synapses",
    "mean_partners",
    "median_partners",
    "min_partners",
    "max_partners",
    "n_kc_zero_partners",
    "frac_nonzero",
]

# Bins for raw synapse-count distribution over existing connections (counts > 0).
SYNAPSE_BINS = [
    ("1", 1, 1),
    ("2", 2, 2),
    ("3-4", 3, 4),
    ("5-9", 5, 9),
    ("10+", 10, None),
]


def load_counts(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Load PN→KC synapse-count matrix and optional label arrays from disk.

    Biological meaning: each entry is the number of chemical synapses from
    one uniglomerular PN onto one Kenyon cell in the calyx (hemibrain EM).

    Returns
    -------
    counts : ndarray, shape (n_kc, n_pn)
        Synapse counts; rows = KCs, columns = PNs.
    extras : dict
        Optional arrays from the npz (e.g. kc_types) keyed by name.
    """
    data = np.load(path, allow_pickle=True)
    counts = np.asarray(data["counts"], dtype=np.float64)
    extras: dict[str, np.ndarray] = {}
    for key in ("kc_types", "kc_type", "types"):
        if key in data.files:
            extras["kc_types"] = np.asarray(data[key])
            break
    return counts, extras


def partner_stats(counts: np.ndarray, min_synapses: int) -> dict[str, float | int]:
    """Degree and sparsity after thresholding weak PN→KC contacts.

    Biological meaning: a contact with fewer than ``min_synapses`` is treated
    as absent (binarized wiring). Partners per KC is the in-degree of each
    Kenyon cell in that binary PN→KC graph.

    Parameters
    ----------
    counts : ndarray, shape (n_kc, n_pn)
        Raw synapse counts.
    min_synapses : int
        Minimum count to keep an edge.

    Returns
    -------
    dict
        mean/median/min/max partners, zero-partner KC count, frac nonzero.
    """
    binary = counts >= min_synapses
    partners = binary.sum(axis=1)
    return {
        "min_synapses": int(min_synapses),
        "mean_partners": float(partners.mean()),
        "median_partners": float(np.median(partners)),
        "min_partners": int(partners.min()),
        "max_partners": int(partners.max()),
        "n_kc_zero_partners": int(np.sum(partners == 0)),
        "frac_nonzero": float(binary.mean()),
    }


def synapse_count_distribution(counts: np.ndarray) -> list[tuple[str, int]]:
    """Histogram of synapse sizes over existing PN→KC connections.

    Biological meaning: each nonzero entry is one anatomical PN→KC contact;
    the count is how many synapses that contact contains in EM.

    Returns
    -------
    list of (bin_label, n_connections)
    """
    weights = counts[counts > 0]
    out: list[tuple[str, int]] = []
    for label, lo, hi in SYNAPSE_BINS:
        if hi is None:
            n = int(np.sum(weights >= lo))
        else:
            n = int(np.sum((weights >= lo) & (weights <= hi)))
        out.append((label, n))
    return out


def mean_partners_by_kc_type(
    counts: np.ndarray, kc_types: np.ndarray, min_synapses: int = 1
) -> list[tuple[str, float, int]]:
    """Mean PN partners per KC, grouped by Kenyon-cell type label.

    Biological meaning: α/β, α'/β', and γ KCs can have different calyx
    innervation; this reports in-degree after a synapse-count threshold.

    Returns
    -------
    list of (type_name, mean_partners, n_kc)
    """
    binary = counts >= min_synapses
    partners = binary.sum(axis=1)
    rows: list[tuple[str, float, int]] = []
    for t in sorted(set(map(str, kc_types.tolist()))):
        mask = np.asarray([str(x) == t for x in kc_types])
        rows.append((t, float(partners[mask].mean()), int(mask.sum())))
    return rows


def print_table(rows: list[dict[str, float | int]]) -> None:
    """Print a fixed-width summary table of thresholded wiring statistics."""
    cols = [
        ("min_syn", "min_synapses", "int"),
        ("mean", "mean_partners", "float2"),
        ("median", "median_partners", "float2"),
        ("min", "min_partners", "int"),
        ("max", "max_partners", "int"),
        ("n_zero", "n_kc_zero_partners", "int"),
        ("frac_nz", "frac_nonzero", "float6"),
    ]
    print(" ".join(f"{label:>10}" for label, _, _ in cols))
    for row in rows:
        cells = []
        for _, key, kind in cols:
            val = row[key]
            if kind == "float6":
                cells.append(f"{float(val):>10.6f}")
            elif kind == "float2":
                cells.append(f"{float(val):>10.2f}")
            else:
                cells.append(f"{int(val):>10}")
        print(" ".join(cells))


def save_csv(path: Path, rows: list[dict[str, float | int]]) -> None:
    """Write thresholded partner/sparsity stats to a CSV for later figures."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in FIELDNAMES})


def main() -> None:
    """Load local hemibrain PN→KC counts and print/save wiring statistics."""
    if not NPZ_PATH.is_file():
        raise SystemExit(f"Missing {NPZ_PATH}; run fetch_hemibrain_pn_kc.py first.")

    counts, extras = load_counts(NPZ_PATH)
    n_kc, n_pn = counts.shape
    print(f"Loaded {NPZ_PATH}")
    print(f"n_kc={n_kc}, n_pn={n_pn}, nonzero connections={(counts > 0).sum()}")
    print()

    rows = [partner_stats(counts, thr) for thr in MIN_SYNAPSES]
    print("PN partners per KC (binarized at min_synapses):")
    print_table(rows)
    print()

    print("Synapse-count distribution per connection (counts > 0):")
    dist = synapse_count_distribution(counts)
    for label, n in dist:
        print(f"  {label:>4} synapses: {n}")
    print()

    if "kc_types" in extras:
        print("Mean PN partners per KC by type (min_synapses=1):")
        for t, mean_p, n in mean_partners_by_kc_type(
            counts, extras["kc_types"], min_synapses=1
        ):
            print(f"  {t}: mean={mean_p:.2f} (n={n})")
        print()
    else:
        print("No KC type labels in npz; skipping per-type partner means.")
        print()

    save_csv(RESULTS_CSV, rows)
    print(f"Wrote {RESULTS_CSV}")


if __name__ == "__main__":
    main()
