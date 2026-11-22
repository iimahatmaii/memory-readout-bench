"""Summarize Figure 17 AUCs.

Reads results/fig17_auc.csv and writes results/fig17_summary.csv.
Baseline labels are those stored by the sweep: b0 and med for fractional
and binomial, b0 and prior_fit for the model-based decoder and oracle.
A single seed is reported as a mean with a blank interval.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
AUC_CSV = REPO_ROOT / "results" / "fig17_auc.csv"
SUMMARY_CSV = REPO_ROOT / "results" / "fig17_summary.csv"
SUMMARY_FIELDS = [
    "eta",
    "v",
    "mode",
    "obs",
    "baseline",
    "decoder",
    "K",
    "n_seeds",
    "mean_auc",
    "ci_low",
    "ci_high",
]


def t_crit_975(df: int) -> float:
    """Approximate Student-t 0.975 quantile."""
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    z = 1.959963984540054
    inv = 1.0 / float(df)
    return float(
        z
        + (z**3 + z) * inv / 4.0
        + (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) * inv**2 / 96.0
    )


def main() -> None:
    """Group AUC by the Figure 17 factors and write the mean."""
    groups: dict[tuple, list[float]] = {}
    with AUC_CSV.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (
                float(row["eta"]),
                float(row["v"]),
                row["mode"],
                row["obs"],
                row["baseline"],
                row["decoder"],
                int(row["K"]),
            )
            groups.setdefault(key, []).append(float(row["auc"]))
    out_rows: list[dict[str, object]] = []
    for key in sorted(groups):
        values = np.asarray(groups[key], dtype=float)
        n = int(values.size)
        mean = float(np.mean(values))
        if n >= 2:
            half = t_crit_975(n - 1) * float(np.std(values, ddof=1) / np.sqrt(n))
            lo: float | str = mean - half
            hi: float | str = mean + half
        else:
            lo = ""
            hi = ""
        eta, v, mode, obs, baseline, decoder, K = key
        out_rows.append(
            {
                "eta": eta,
                "v": v,
                "mode": mode,
                "obs": obs,
                "baseline": baseline,
                "decoder": decoder,
                "K": K,
                "n_seeds": n,
                "mean_auc": mean,
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"Wrote {SUMMARY_CSV} ({len(out_rows)} rows)")


if __name__ == "__main__":
    main()
