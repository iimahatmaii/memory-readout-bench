"""Paired fine-K AUC summary and threshold crossings from results/fig9_fine_k.csv."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

WIRING_REAL = "real_min3"
WIRING_NULL = "degree_matched"
WIRINGS = (WIRING_REAL, WIRING_NULL)
THRESHOLDS = (0.99, 0.98)
TCRIT_100 = 1.9842  # two-sided 95% Student-t critical value for df = 99
N_BOOT = 4000

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_CSV = REPO_ROOT / "results" / "fig9_fine_k.csv"
SUMMARY_CSV = REPO_ROOT / "results" / "fine_k_summary.csv"
CROSSINGS_CSV = REPO_ROOT / "results" / "fine_k_crossings.csv"

SUMMARY_FIELDS = [
    "K",
    "n",
    "mean_real",
    "mean_degree_matched",
    "mean_diff",
    "ci_low",
    "ci_high",
    "n_real_lower",
]
CROSSING_FIELDS = [
    "wiring",
    "threshold",
    "crossing_K",
    "boot_low",
    "boot_high",
]


def load_rows(path: Path) -> list[dict[str, str]]:
    """Read per-seed conditioned AUC rows from the fine-K Figure 9 CSV."""
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def auc_by_wiring_seed(
    rows: list[dict[str, str]], K: int
) -> tuple[dict[int, float], dict[int, float]]:
    """Collect real and degree-matched conditioned AUC by seed at one K."""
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
    return real, null


def paired_summary(rows: list[dict[str, str]], K: int) -> dict[str, float | int]:
    """Pair real vs degree-matched by seed; mean AUC and 95% t CI on the difference.

    Biologically: each seed is one animal; mean_diff < 0 means real hemibrain
    PN→KC wiring scored lower conditioned AUC than the degree-matched null.
    """
    real, null = auc_by_wiring_seed(rows, K)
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


def crossing_K(Ks: np.ndarray, means: np.ndarray, threshold: float) -> float | None:
    """Linear-interpolate the K where mean AUC first falls below threshold.

    Biologically: memory load at which readout reliability crosses a quality
    cutoff; None if the curve stays at or above the threshold on the whole grid.
    """
    for i in range(len(Ks) - 1):
        y0, y1 = float(means[i]), float(means[i + 1])
        if y0 >= threshold and y1 < threshold:
            k0, k1 = float(Ks[i]), float(Ks[i + 1])
            return k0 + (k1 - k0) * (y0 - threshold) / (y0 - y1)
    return None


def mean_curve_matrix(
    rows: list[dict[str, str]],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Build (n_seed, n_K) AUC matrices for real and degree-matched wiring.

    Rows align on shared seeds; columns follow sorted K. Each entry is one
    animal's conditioned-odor readout AUC at that memory load.
    """
    Ks = np.array(sorted({int(r["K"]) for r in rows}), dtype=int)
    real0, _ = auc_by_wiring_seed(rows, int(Ks[0]))
    seeds = sorted(real0)
    n = len(seeds)
    assert n == 100, f"expected 100 seeds, got {n}"
    matrices = {
        WIRING_REAL: np.empty((n, len(Ks)), dtype=float),
        WIRING_NULL: np.empty((n, len(Ks)), dtype=float),
    }
    for j, K in enumerate(Ks):
        real, null = auc_by_wiring_seed(rows, int(K))
        if sorted(real) != seeds:
            raise ValueError(f"seed set changed at K={K}")
        matrices[WIRING_REAL][:, j] = [real[s] for s in seeds]
        matrices[WIRING_NULL][:, j] = [null[s] for s in seeds]
    return Ks, matrices


def crossings(
    Ks: np.ndarray,
    matrices: dict[str, np.ndarray],
    rng: np.random.Generator,
) -> list[dict[str, str | float]]:
    """For each wiring and AUC threshold, report mean crossing and bootstrap CI.

    Biologically: compares how many memories real vs degree-matched circuits
    can hold before mean readout AUC drops below a quality cutoff.
    """
    out: list[dict[str, str | float]] = []
    n = matrices[WIRING_REAL].shape[0]
    for wiring in WIRINGS:
        mat = matrices[wiring]
        for thr in THRESHOLDS:
            point = crossing_K(Ks, mat.mean(axis=0), thr)
            if point is None:
                out.append(
                    {
                        "wiring": wiring,
                        "threshold": thr,
                        "crossing_K": "not reached",
                        "boot_low": "not reached",
                        "boot_high": "not reached",
                    }
                )
                continue
            boots = np.empty(N_BOOT, dtype=float)
            for b in range(N_BOOT):
                idx = rng.integers(0, n, size=n)
                cross = crossing_K(Ks, mat[idx].mean(axis=0), thr)
                boots[b] = np.nan if cross is None else cross
            low, high = np.nanpercentile(boots, [2.5, 97.5])
            out.append(
                {
                    "wiring": wiring,
                    "threshold": thr,
                    "crossing_K": float(point),
                    "boot_low": float(low),
                    "boot_high": float(high),
                }
            )
    return out


def _fmt_crossing(value: str | float) -> str:
    """Format a crossing cell for CSV."""
    if isinstance(value, str):
        return value
    return f"{value:.10f}"


def main() -> None:
    """Print and save paired fine-K summary and threshold-crossing tables."""
    rows = load_rows(SOURCE_CSV)
    Ks, matrices = mean_curve_matrix(rows)
    summaries = [paired_summary(rows, int(K)) for K in Ks]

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

    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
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
    print(f"Wrote {SUMMARY_CSV}")

    rng = np.random.default_rng(0)
    cross_rows = crossings(Ks, matrices, rng)
    print(
        f"{'wiring':>16} {'threshold':>10} {'crossing_K':>14} "
        f"{'boot_low':>14} {'boot_high':>14}"
    )
    for c in cross_rows:
        ck, bl, bh = c["crossing_K"], c["boot_low"], c["boot_high"]
        ck_s = f"{ck:>14}" if isinstance(ck, str) else f"{float(ck):14.6f}"
        bl_s = f"{bl:>14}" if isinstance(bl, str) else f"{float(bl):14.6f}"
        bh_s = f"{bh:>14}" if isinstance(bh, str) else f"{float(bh):14.6f}"
        print(
            f"{str(c['wiring']):>16} {float(c['threshold']):10.2f} "
            f"{ck_s} {bl_s} {bh_s}"
        )

    with CROSSINGS_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CROSSING_FIELDS)
        writer.writeheader()
        for c in cross_rows:
            writer.writerow(
                {
                    "wiring": c["wiring"],
                    "threshold": f"{float(c['threshold']):.2f}",
                    "crossing_K": _fmt_crossing(c["crossing_K"]),
                    "boot_low": _fmt_crossing(c["boot_low"]),
                    "boot_high": _fmt_crossing(c["boot_high"]),
                }
            )
    print(f"Wrote {CROSSINGS_CSV}")


if __name__ == "__main__":
    main()
