"""Paired real-minus-degree-matched AUC from results/fig9_100seeds.csv (100 seeds)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

WIRING_REAL = "real_min3"
WIRING_NULL = "degree_matched"
TCRIT_100 = 1.9842  # two-sided 95% Student-t critical value for df = 99
K_VALUES = [80, 160, 320, 640]

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_CSV = REPO_ROOT / "results" / "fig9_100seeds.csv"
RESULTS_CSV = REPO_ROOT / "results" / "paired_fig9_100seeds.csv"

FIELDNAMES = [
    "K",
    "n",
    "mean_real",
    "mean_degree_matched",
    "mean_diff",
    "ci_low",
    "ci_high",
    "n_real_lower",
]


def load_rows(path: Path) -> list[dict[str, str]]:
    """Read per-seed conditioned AUC rows from the 100-seed Figure 9 CSV."""
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def paired_summary(rows: list[dict[str, str]], K: int) -> dict[str, float | int]:
    """Pair real_min3 with degree_matched by seed at one K; return mean and 95% t CI.

    Biologically: each seed is one animal; mean_diff < 0 means real hemibrain
    PN→KC wiring scored lower conditioned AUC than the degree-matched null.
    """
    real: dict[int, float] = {}
    null: dict[int, float] = {}
    for row in rows:
        if int(row["K"]) != int(K):
            continue
        seed = int(row["seed"])
        auc = float(row["conditioned_auc"])
        if row["wiring"] == WIRING_REAL:
            real[seed] = auc
        elif row["wiring"] == WIRING_NULL:
            null[seed] = auc
    if set(real) != set(null):
        raise ValueError(f"seeds do not match at K={K}")
    seeds = sorted(real)
    n = len(seeds)
    assert n == 100, f"expected 100 paired seeds at K={K}, got {n}"
    real_auc = np.array([real[s] for s in seeds], dtype=float)
    null_auc = np.array([null[s] for s in seeds], dtype=float)
    diffs = real_auc - null_auc
    mean_diff = float(np.mean(diffs))
    se = float(np.std(diffs, ddof=1) / np.sqrt(n))
    half = TCRIT_100 * se
    return {
        "K": int(K),
        "n": n,
        "mean_real": float(np.mean(real_auc)),
        "mean_degree_matched": float(np.mean(null_auc)),
        "mean_diff": mean_diff,
        "ci_low": mean_diff - half,
        "ci_high": mean_diff + half,
        "n_real_lower": int(np.sum(diffs < 0)),
    }


def main() -> None:
    """Print and save the paired real-minus-null table for the 100-seed rerun."""
    rows = load_rows(SOURCE_CSV)
    summaries = [paired_summary(rows, K) for K in K_VALUES]
    header = (
        f"{'K':>5} {'n':>4} {'mean_real':>12} {'mean_null':>12} "
        f"{'mean_diff':>12} {'ci_low':>12} {'ci_high':>12} {'n_real_lower':>12}"
    )
    print(header)
    for s in summaries:
        print(
            f"{int(s['K']):5d} {int(s['n']):4d} "
            f"{float(s['mean_real']):12.6f} {float(s['mean_degree_matched']):12.6f} "
            f"{float(s['mean_diff']):12.6f} {float(s['ci_low']):12.6f} "
            f"{float(s['ci_high']):12.6f} {int(s['n_real_lower']):12d}"
        )
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for s in summaries:
            writer.writerow(
                {
                    "K": int(s["K"]),
                    "n": int(s["n"]),
                    "mean_real": f"{float(s['mean_real']):.10f}",
                    "mean_degree_matched": f"{float(s['mean_degree_matched']):.10f}",
                    "mean_diff": f"{float(s['mean_diff']):.10f}",
                    "ci_low": f"{float(s['ci_low']):.10f}",
                    "ci_high": f"{float(s['ci_high']):.10f}",
                    "n_real_lower": int(s["n_real_lower"]),
                }
            )
    print(f"Wrote {RESULTS_CSV}")


if __name__ == "__main__":
    main()
