"""Summarize Figure 14 stacking-diagnostic AUCs (numpy + csv only).

Reads results/fig14_auc.csv and results/fig14_stacking.csv.
Writes results/fig14_summary.csv and results/fig14_gaps.csv.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
AUC_CSV = REPO_ROOT / "results" / "fig14_auc.csv"
STACKING_CSV = REPO_ROOT / "results" / "fig14_stacking.csv"
SUMMARY_CSV = REPO_ROOT / "results" / "fig14_summary.csv"
GAPS_CSV = REPO_ROOT / "results" / "fig14_gaps.csv"

ETA_ORDER = (0.6, 0.8, 0.95)

SUMMARY_FIELDS = [
    "eta",
    "readout",
    "baseline",
    "decoder",
    "K",
    "n_seeds",
    "mean_auc",
    "ci_low",
    "ci_high",
]
GAPS_FIELDS = [
    "table",
    "eta",
    "K",
    "baseline",
    "mean_diff",
    "ci_low",
    "ci_high",
    "n_seeds",
]


def t_crit_975(df: int) -> float:
    """Approximate Student-t 0.975 quantile (same as fig12_summary)."""
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    z = 1.959963984540054
    inv = 1.0 / float(df)
    return float(
        z
        + (z**3 + z) * inv / 4.0
        + (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) * inv**2 / 96.0
    )


def mean_t_interval(values: np.ndarray) -> tuple[float, float, float]:
    """Mean of per-seed values and a 95% t interval."""
    sample = np.asarray(values, dtype=float).ravel()
    n = int(sample.size)
    if n < 2:
        raise ValueError("t interval needs at least 2 seeds")
    mean = float(np.mean(sample))
    se = float(np.std(sample, ddof=1) / np.sqrt(n))
    half = t_crit_975(n - 1) * se
    return mean, mean - half, mean + half


def load_overall_auc(path: Path) -> list[dict[str, str]]:
    """Load channel=-1 (overall) AUC rows."""
    rows: list[dict[str, str]] = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no header")
        for row in reader:
            if int(row["channel"]) == -1:
                rows.append(row)
    if not rows:
        raise ValueError(f"{path} has no overall (channel=-1) rows")
    return rows


def load_stacking(path: Path) -> list[dict[str, str]]:
    """Load mean stacking fractions."""
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def summarize_overall(
    rows: list[dict[str, str]],
) -> list[dict[str, object]]:
    """Mean AUC ± t interval per (eta, readout, baseline, decoder, K)."""
    buckets: dict[tuple[float, str, str, str, int], list[float]] = {}
    for row in rows:
        key = (
            float(row["eta"]),
            row["readout"],
            row["baseline"],
            row["decoder"],
            int(row["K"]),
        )
        buckets.setdefault(key, []).append(float(row["auc"]))
    out: list[dict[str, object]] = []
    for eta, readout, baseline, decoder, K in sorted(buckets):
        aucs = np.asarray(buckets[(eta, readout, baseline, decoder, K)], dtype=float)
        mean, low, high = mean_t_interval(aucs)
        out.append(
            {
                "eta": eta,
                "readout": readout,
                "baseline": baseline,
                "decoder": decoder,
                "K": K,
                "n_seeds": int(aucs.size),
                "mean_auc": mean,
                "ci_low": low,
                "ci_high": high,
            }
        )
    return out


def paired_diff_table(
    rows: list[dict[str, str]],
    *,
    left_readout: str,
    right_readout: str,
    baseline: str,
    decoder: str,
    table_name: str,
) -> list[dict[str, object]]:
    """Paired mean (left − right) AUC over seeds per (eta, K)."""
    # seed -> auc for each (eta, K, readout)
    by: dict[tuple[float, int, str, int], float] = {}
    for row in rows:
        if row["baseline"] != baseline or row["decoder"] != decoder:
            continue
        key = (
            float(row["eta"]),
            int(row["K"]),
            row["readout"],
            int(row["seed"]),
        )
        by[key] = float(row["auc"])

    etas = sorted({float(r["eta"]) for r in rows})
    k_values = sorted({int(r["K"]) for r in rows})
    out: list[dict[str, object]] = []
    for eta in etas:
        for K in k_values:
            seeds = sorted(
                {
                    seed
                    for e, k, readout, seed in by
                    if e == eta and k == K and readout == left_readout
                }
                & {
                    seed
                    for e, k, readout, seed in by
                    if e == eta and k == K and readout == right_readout
                }
            )
            if len(seeds) < 2:
                continue
            diffs = np.array(
                [
                    by[(eta, K, left_readout, seed)]
                    - by[(eta, K, right_readout, seed)]
                    for seed in seeds
                ],
                dtype=float,
            )
            mean, low, high = mean_t_interval(diffs)
            out.append(
                {
                    "table": table_name,
                    "eta": eta,
                    "K": K,
                    "baseline": baseline,
                    "mean_diff": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "n_seeds": len(seeds),
                }
            )
    return out


def med_minus_b0_continuous_fractional(
    rows: list[dict[str, str]],
) -> list[dict[str, object]]:
    """Paired (med − b0) for continuous fractional decoder."""
    by: dict[tuple[float, int, str, int], float] = {}
    for row in rows:
        if row["readout"] != "continuous" or row["decoder"] != "fractional":
            continue
        key = (
            float(row["eta"]),
            int(row["K"]),
            row["baseline"],
            int(row["seed"]),
        )
        by[key] = float(row["auc"])

    etas = sorted({float(r["eta"]) for r in rows})
    k_values = sorted({int(r["K"]) for r in rows})
    out: list[dict[str, object]] = []
    for eta in etas:
        for K in k_values:
            seeds = sorted(
                {
                    seed
                    for e, k, baseline, seed in by
                    if e == eta and k == K and baseline == "med"
                }
                & {
                    seed
                    for e, k, baseline, seed in by
                    if e == eta and k == K and baseline == "b0"
                }
            )
            if len(seeds) < 2:
                continue
            diffs = np.array(
                [by[(eta, K, "med", seed)] - by[(eta, K, "b0", seed)] for seed in seeds],
                dtype=float,
            )
            mean, low, high = mean_t_interval(diffs)
            out.append(
                {
                    "table": "med_minus_b0_continuous_fractional",
                    "eta": eta,
                    "K": K,
                    "baseline": "med-b0",
                    "mean_diff": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "n_seeds": len(seeds),
                }
            )
    return out


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    """Write dict rows to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_report(
    summary: list[dict[str, object]],
    gaps: list[dict[str, object]],
    stacking: list[dict[str, str]],
) -> None:
    """Print the requested Figure 14 tables."""
    print("mean AUC (overall) by eta, readout, baseline, decoder, K:")
    print(
        f"{'eta':>5} {'readout':>11} {'base':>4} {'decoder':>11} {'K':>5} "
        f"{'n':>3} {'mean':>7} {'ci_lo':>7} {'ci_hi':>7}"
    )
    for row in summary:
        print(
            f"{float(row['eta']):5.2f} {str(row['readout']):>11} "
            f"{str(row['baseline']):>4} {str(row['decoder']):>11} "
            f"{int(row['K']):5d} {int(row['n_seeds']):3d} "
            f"{float(row['mean_auc']):7.4f} {float(row['ci_low']):7.4f} "
            f"{float(row['ci_high']):7.4f}"
        )

    print("fractional gap (labels − continuous) for b0 and med:")
    for table in (
        "labels_minus_continuous_fractional_b0",
        "labels_minus_continuous_fractional_med",
    ):
        block = [r for r in gaps if r["table"] == table]
        print(f"  {table}:")
        for row in block:
            print(
                f"    eta={float(row['eta']):.2f} K={int(row['K'])}: "
                f"{float(row['mean_diff']):+.4f} "
                f"[{float(row['ci_low']):+.4f}, {float(row['ci_high']):+.4f}]"
            )

    print("med − b0 for continuous fractional decoder:")
    for row in gaps:
        if row["table"] != "med_minus_b0_continuous_fractional":
            continue
        print(
            f"  eta={float(row['eta']):.2f} K={int(row['K'])}: "
            f"{float(row['mean_diff']):+.4f} "
            f"[{float(row['ci_low']):+.4f}, {float(row['ci_high']):+.4f}]"
        )

    print("binomial AUC by eta and K (continuous, b0):")
    k_values = sorted({int(r["K"]) for r in summary})
    header = f"{'eta':>5}" + "".join(f"{K:>10}" for K in k_values)
    print(header)
    for eta in ETA_ORDER:
        cells = [f"{eta:5.2f}"]
        for K in k_values:
            row = next(
                (
                    r
                    for r in summary
                    if abs(float(r["eta"]) - eta) < 1e-12
                    and int(r["K"]) == K
                    and r["readout"] == "continuous"
                    and r["baseline"] == "b0"
                    and r["decoder"] == "binomial"
                ),
                None,
            )
            cells.append(
                f"{float(row['mean_auc']):10.4f}" if row is not None else f"{'—':>10}"
            )
        print("".join(cells))

    print("stacking fractions (mean over seeds):")
    print(
        f"{'K':>5} {'eta':>5} {'n':>3} {'frac_0':>8} {'frac_1':>8} "
        f"{'frac_2':>8} {'frac_3+':>8}"
    )
    for row in stacking:
        print(
            f"{int(row['K']):5d} {float(row['eta']):5.2f} {int(row['n_seeds']):3d} "
            f"{float(row['frac_0']):8.4f} {float(row['frac_1']):8.4f} "
            f"{float(row['frac_2']):8.4f} {float(row['frac_3plus']):8.4f}"
        )


def main() -> None:
    """Read Figure 14 AUCs, write summary/gaps, print tables."""
    overall = load_overall_auc(AUC_CSV)
    stacking = load_stacking(STACKING_CSV)
    summary = summarize_overall(overall)
    gaps: list[dict[str, object]] = []
    gaps.extend(
        paired_diff_table(
            overall,
            left_readout="labels",
            right_readout="continuous",
            baseline="b0",
            decoder="fractional",
            table_name="labels_minus_continuous_fractional_b0",
        )
    )
    gaps.extend(
        paired_diff_table(
            overall,
            left_readout="labels",
            right_readout="continuous",
            baseline="med",
            decoder="fractional",
            table_name="labels_minus_continuous_fractional_med",
        )
    )
    gaps.extend(med_minus_b0_continuous_fractional(overall))

    write_csv(SUMMARY_CSV, summary, SUMMARY_FIELDS)
    write_csv(GAPS_CSV, gaps, GAPS_FIELDS)
    print(f"Wrote {SUMMARY_CSV}")
    print(f"Wrote {GAPS_CSV}")
    print_report(summary, gaps, stacking)


if __name__ == "__main__":
    main()
