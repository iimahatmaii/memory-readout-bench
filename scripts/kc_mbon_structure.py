"""Summarize KC→MBON structure by MBON type and ROI (local npz only).

Loads data/hemibrain_kc_mbon.npz and writes:
  - results/kc_mbon_type_by_roi.csv  (synapses per type × ROI)
  - results/kc_mbon_type_coverage.csv (KC coverage per MBON type)

Uses numpy and csv only.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
NPZ_PATH = REPO_ROOT / "data" / "hemibrain_kc_mbon.npz"
ROI_CSV = REPO_ROOT / "results" / "kc_mbon_type_by_roi.csv"
COVERAGE_CSV = REPO_ROOT / "results" / "kc_mbon_type_coverage.csv"


def load_arrays(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load KC→MBON counts, types, and per-ROI arrays from disk.

    Biological meaning: rows are Kenyon cells, columns are individual MBON
    cells; ``roi_counts`` breaks the same synapses into neuropil compartments
    (mushroom-body lobes and other primary ROIs).

    Returns
    -------
    counts, mbon_types, roi_counts, roi_names
    """
    data = np.load(path, allow_pickle=True)
    counts = np.asarray(data["counts"], dtype=np.float64)
    mbon_types = np.asarray(data["mbon_types"]).astype(str)
    roi_counts = np.asarray(data["roi_counts"], dtype=np.float64)
    roi_names = np.asarray(data["roi_names"]).astype(str)
    return counts, mbon_types, roi_counts, roi_names


def type_column_groups(mbon_types: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Group MBON column indices by type name (sorted).

    Biological meaning: sister cells of one MBON type share compartment and
    genetic identity; aggregating them yields a type-level KC input vector.
    """
    types = sorted(set(mbon_types.tolist()))
    return [(t, np.flatnonzero(mbon_types == t)) for t in types]


def type_by_roi_rows(
    roi_counts: np.ndarray,
    mbon_types: np.ndarray,
    roi_names: np.ndarray,
) -> list[dict[str, object]]:
    """Per-MBON-type synapse totals in each ROI, plus dominant-ROI stats.

    Biological meaning: MBONs dendrite in specific mushroom-body compartments;
    the ROI that holds most of a type's KC synapses is that type's primary
    input compartment.
    """
    rows: list[dict[str, object]] = []
    for tname, cols in type_column_groups(mbon_types):
        # Sum over KCs and over cells of this type → vector over ROIs.
        syn_per_roi = roi_counts[:, cols, :].sum(axis=(0, 1))
        total = float(syn_per_roi.sum())
        if total > 0:
            dom_i = int(np.argmax(syn_per_roi))
            dom_roi = str(roi_names[dom_i])
            dom_frac = float(syn_per_roi[dom_i] / total)
        else:
            dom_roi = ""
            dom_frac = 0.0
        row: dict[str, object] = {
            "mbon_type": tname,
            "total_synapses": total,
            "dominant_roi": dom_roi,
            "dominant_roi_fraction": dom_frac,
        }
        for i, rname in enumerate(roi_names):
            row[str(rname)] = float(syn_per_roi[i])
        rows.append(row)
    return rows


def type_coverage_rows(
    counts: np.ndarray, mbon_types: np.ndarray
) -> list[dict[str, object]]:
    """Per-MBON-type number and fraction of KCs with ≥1 synapse onto that type.

    Biological meaning: coverage is how broadly a readout type samples the
    Kenyon-cell population (union over sister MBON cells of the type).
    """
    n_kc = counts.shape[0]
    rows: list[dict[str, object]] = []
    for tname, cols in type_column_groups(mbon_types):
        connected = (counts[:, cols] > 0).any(axis=1)
        n_connected = int(connected.sum())
        rows.append(
            {
                "mbon_type": tname,
                "n_kc_connected": n_connected,
                "frac_kc_connected": float(n_connected / n_kc) if n_kc else 0.0,
            }
        )
    return rows


def type_input_matrix(
    counts: np.ndarray, mbon_types: np.ndarray
) -> tuple[list[str], np.ndarray]:
    """Build KC×type matrix by summing synapse counts over cells of each type.

    Biological meaning: each column is the total KC drive onto one MBON type
    (pooled sister cells), used to compare how similarly types sample KCs.
    """
    groups = type_column_groups(mbon_types)
    type_names = [t for t, _ in groups]
    mat = np.column_stack([counts[:, cols].sum(axis=1) for _, cols in groups])
    return type_names, mat


def pairwise_pearson(mat: np.ndarray) -> np.ndarray:
    """Pearson correlation matrix between columns of ``mat``.

    Biological meaning: high correlation means two MBON types receive similar
    relative synaptic weights from the same Kenyon cells.
    """
    n = mat.shape[1]
    corr = np.full((n, n), np.nan, dtype=np.float64)
    # Center each type's KC input vector.
    centered = mat - mat.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=0)
    for i in range(n):
        corr[i, i] = 1.0
        if norms[i] == 0:
            continue
        for j in range(i + 1, n):
            if norms[j] == 0:
                continue
            r = float(np.dot(centered[:, i], centered[:, j]) / (norms[i] * norms[j]))
            corr[i, j] = r
            corr[j, i] = r
    return corr


def mean_offdiag(corr: np.ndarray) -> float:
    """Mean of upper-triangle (i < j) finite entries of a square matrix."""
    n = corr.shape[0]
    vals = [float(corr[i, j]) for i in range(n) for j in range(i + 1, n) if np.isfinite(corr[i, j])]
    if not vals:
        return float("nan")
    return float(np.mean(vals))


def extreme_pairs(
    type_names: list[str], corr: np.ndarray, n: int = 5
) -> tuple[list[tuple[str, str, float]], list[tuple[str, str, float]]]:
    """Return the ``n`` most and least similar type pairs by Pearson r."""
    pairs: list[tuple[str, str, float]] = []
    m = len(type_names)
    for i in range(m):
        for j in range(i + 1, m):
            r = corr[i, j]
            if not np.isfinite(r):
                continue
            pairs.append((type_names[i], type_names[j], float(r)))
    pairs.sort(key=lambda p: p[2])
    least = pairs[:n]
    most = list(reversed(pairs[-n:])) if pairs else []
    return most, least


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    """Write a list of dict rows to CSV with a fixed column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Write type×ROI and coverage CSVs; print compartment and correlation summary."""
    if not NPZ_PATH.is_file():
        raise SystemExit(f"Missing {NPZ_PATH}")

    counts, mbon_types, roi_counts, roi_names = load_arrays(NPZ_PATH)
    roi_rows = type_by_roi_rows(roi_counts, mbon_types, roi_names)
    coverage_rows = type_coverage_rows(counts, mbon_types)

    roi_fields = [
        "mbon_type",
        "total_synapses",
        "dominant_roi",
        "dominant_roi_fraction",
        *[str(r) for r in roi_names],
    ]
    write_csv(ROI_CSV, roi_rows, roi_fields)
    write_csv(
        COVERAGE_CSV,
        coverage_rows,
        ["mbon_type", "n_kc_connected", "frac_kc_connected"],
    )

    n_dom90 = sum(1 for r in roi_rows if float(r["dominant_roi_fraction"]) >= 0.9)
    type_names, type_mat = type_input_matrix(counts, mbon_types)
    corr = pairwise_pearson(type_mat)
    mean_r = mean_offdiag(corr)
    most, least = extreme_pairs(type_names, corr, n=5)

    print(f"Loaded {NPZ_PATH}")
    print(f"Wrote {ROI_CSV}")
    print(f"Wrote {COVERAGE_CSV}")
    print(f"MBON types with ≥90% synapses in a single ROI: {n_dom90} / {len(roi_rows)}")
    print(f"mean pairwise Pearson r between MBON-type KC input vectors: {mean_r:.4f}")
    print("5 most similar type pairs:")
    for a, b, r in most:
        print(f"  {a}–{b}: {r:.4f}")
    print("5 least similar type pairs:")
    for a, b, r in least:
        print(f"  {a}–{b}: {r:.4f}")


if __name__ == "__main__":
    main()
