"""Summarize Figure 15 likelihood-decoder AUCs (numpy + csv only).

Reads results/fig15_auc.csv, optional fig15_clamp.csv, fig15_timing.csv,
and results/fig12_summary.csv. Writes results/fig15_summary.csv and
results/fig15_paired.csv.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
AUC_CSV = REPO_ROOT / "results" / "fig15_auc.csv"
CLAMP_CSV = REPO_ROOT / "results" / "fig15_clamp.csv"
TIMING_CSV = REPO_ROOT / "results" / "fig15_timing.csv"
FIG12_SUMMARY = REPO_ROOT / "results" / "fig12_summary.csv"
SUMMARY_CSV = REPO_ROOT / "results" / "fig15_summary.csv"
PAIRED_CSV = REPO_ROOT / "results" / "fig15_paired.csv"

ETA_ORDER = (0.6, 0.8, 0.95)
OBS_ORDER = ("continuous_s0", "labels_s0", "labels_s1", "labels_s2")
BASELINE_ORDER = ("b0", "med")
DECODER_ORDER = (
    "fractional",
    "binomial",
    "likelihood_oracle",
    "likelihood_oracle_lse",
    "likelihood_assumed",
    "likelihood_assumed_lse",
)
K_ORDER = (80, 160, 320, 640)

SUMMARY_FIELDS = [
    "eta",
    "obs",
    "baseline",
    "decoder",
    "K",
    "n_seeds",
    "mean_auc",
    "ci_low",
    "ci_high",
    "channel_id_accuracy",
]
PAIRED_FIELDS = [
    "table",
    "eta",
    "obs",
    "baseline",
    "K",
    "n_seeds",
    "mean_diff",
    "ci_low",
    "ci_high",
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


def load_auc(path: Path) -> list[dict[str, str]]:
    """Load per-seed overall AUC rows."""
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def summarize_overall(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """Mean AUC ± t interval per (eta, obs, baseline, decoder, K)."""
    buckets: dict[tuple[float, str, str, str, int], list[tuple[float, float]]] = {}
    for row in rows:
        key = (
            float(row["eta"]),
            row["obs"],
            row["baseline"],
            row["decoder"],
            int(row["K"]),
        )
        buckets.setdefault(key, []).append(
            (float(row["auc"]), float(row["channel_id_accuracy"]))
        )
    out: list[dict[str, object]] = []
    for eta in ETA_ORDER:
        for obs in OBS_ORDER:
            for baseline in BASELINE_ORDER:
                for decoder in DECODER_ORDER:
                    for K in K_ORDER:
                        key = (eta, obs, baseline, decoder, K)
                        if key not in buckets:
                            continue
                        aucs = np.array([a for a, _ in buckets[key]], dtype=float)
                        accs = np.array([c for _, c in buckets[key]], dtype=float)
                        mean, lo, hi = mean_t_interval(aucs)
                        out.append(
                            {
                                "eta": eta,
                                "obs": obs,
                                "baseline": baseline,
                                "decoder": decoder,
                                "K": K,
                                "n_seeds": int(aucs.size),
                                "mean_auc": mean,
                                "ci_low": lo,
                                "ci_high": hi,
                                "channel_id_accuracy": float(np.mean(accs)),
                            }
                        )
    return out


def _index_auc(
    rows: list[dict[str, str]], decoder: str
) -> dict[tuple[float, str, str, int, int], float]:
    """Map (eta, obs, baseline, K, seed) -> auc for one decoder."""
    out: dict[tuple[float, str, str, int, int], float] = {}
    for row in rows:
        if row["decoder"] != decoder:
            continue
        key = (
            float(row["eta"]),
            row["obs"],
            row["baseline"],
            int(row["K"]),
            int(row["seed"]),
        )
        out[key] = float(row["auc"])
    return out


def paired_decoder_minus(
    rows: list[dict[str, str]],
    left: str,
    right: str,
    table: str,
    obs_filter: tuple[str, ...] | None = None,
    baseline_filter: tuple[str, ...] | None = None,
) -> list[dict[str, object]]:
    """Paired (left - right) mean AUC difference with 95% t intervals."""
    left_ix = _index_auc(rows, left)
    right_ix = _index_auc(rows, right)
    buckets: dict[tuple[float, str, str, int], list[float]] = {}
    for key, auc_l in left_ix.items():
        if key not in right_ix:
            continue
        eta, obs, baseline, K, _seed = key
        if obs_filter is not None and obs not in obs_filter:
            continue
        if baseline_filter is not None and baseline not in baseline_filter:
            continue
        buckets.setdefault((eta, obs, baseline, K), []).append(auc_l - right_ix[key])
    out: list[dict[str, object]] = []
    for eta in ETA_ORDER:
        for obs in OBS_ORDER:
            for baseline in BASELINE_ORDER:
                for K in K_ORDER:
                    cell = (eta, obs, baseline, K)
                    if cell not in buckets or len(buckets[cell]) < 2:
                        continue
                    diffs = np.asarray(buckets[cell], dtype=float)
                    mean, lo, hi = mean_t_interval(diffs)
                    out.append(
                        {
                            "table": table,
                            "eta": eta,
                            "obs": obs,
                            "baseline": baseline,
                            "K": K,
                            "n_seeds": int(diffs.size),
                            "mean_diff": mean,
                            "ci_low": lo,
                            "ci_high": hi,
                        }
                    )
    return out


def fig12_identity(rows: list[dict[str, str]]) -> list[str]:
    """Compare eta 0.8, continuous_s0, b0 fractional/binomial to Figure 12 s0."""
    lines: list[str] = []
    if not FIG12_SUMMARY.is_file():
        return ["Figure 12 identity: results/fig12_summary.csv missing"]
    fig12: dict[tuple[int, str], tuple[float, float, float]] = {}
    with FIG12_SUMMARY.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["cond"] != "s0":
                continue
            if row["decoder"] not in ("fractional", "binomial"):
                continue
            fig12[(int(row["K"]), row["decoder"])] = (
                float(row["mean_auc"]),
                float(row["ci_low"]),
                float(row["ci_high"]),
            )
    for decoder in ("fractional", "binomial"):
        for K in K_ORDER:
            block = [
                float(r["auc"])
                for r in rows
                if abs(float(r["eta"]) - 0.8) < 1e-12
                and r["obs"] == "continuous_s0"
                and r["baseline"] == "b0"
                and r["decoder"] == decoder
                and int(r["K"]) == K
            ]
            if not block:
                lines.append(f"  {decoder} K={K}: no Figure 15 rows")
                continue
            mean, lo, hi = mean_t_interval(np.asarray(block, dtype=float))
            if (K, decoder) not in fig12:
                lines.append(f"  {decoder} K={K}: missing in fig12_summary")
                continue
            f12_mean, f12_lo, f12_hi = fig12[(K, decoder)]
            delta = mean - f12_mean
            lines.append(
                f"  {decoder} K={K}: fig15={mean:.10f} [{lo:.6f}, {hi:.6f}] "
                f"fig12={f12_mean:.10f} [{f12_lo:.6f}, {f12_hi:.6f}] "
                f"delta={delta:+.3e} n={len(block)}"
            )
    return lines


def k80_continuous_s0_b0_vs_baselines(summary: list[dict[str, object]]) -> list[str]:
    """Report whether likelihood mean AUC >= fractional and binomial at K=80."""
    lines: list[str] = []
    for eta in ETA_ORDER:
        def get(decoder: str) -> dict[str, object] | None:
            return next(
                (
                    r
                    for r in summary
                    if abs(float(r["eta"]) - eta) < 1e-12
                    and r["obs"] == "continuous_s0"
                    and r["baseline"] == "b0"
                    and int(r["K"]) == 80
                    and r["decoder"] == decoder
                ),
                None,
            )

        like = get("likelihood_oracle")
        frac = get("fractional")
        bino = get("binomial")
        if like is None or frac is None or bino is None:
            lines.append(f"  eta={eta:.2f}: missing rows")
            continue
        like_m = float(like["mean_auc"])
        frac_m = float(frac["mean_auc"])
        bino_m = float(bino["mean_auc"])
        floor = max(frac_m, bino_m)
        lines.append(
            f"  eta={eta:.2f}: likelihood={like_m:.4f} "
            f"fractional={frac_m:.4f} binomial={bino_m:.4f} "
            f"likelihood - max(frac,binom)={like_m - floor:+.4f} "
            f"{'GE' if like_m + 1e-15 >= floor else 'LT'}"
        )
    return lines


def clamp_report(path: Path) -> list[str]:
    """Whether seed 4000 K=640 AUCs change at log(1e-6) vs log(1e-12)."""
    if not path.is_file():
        return ["clamp check: results/fig15_clamp.csv missing"]
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return ["clamp check: empty file"]
    lines = ["clamp log(1e-12) vs log(1e-6), seed 4000, K=640, continuous s0:"]
    max_abs = 0.0
    any_change = False
    for row in rows:
        d = float(row["abs_diff"])
        max_abs = max(max_abs, d)
        changed = d > 0.0
        any_change = any_change or changed
        lines.append(
            f"  eta={float(row['eta']):.2f} {row['baseline']} {row['decoder']}: "
            f"auc12={float(row['auc_log1e12']):.10f} "
            f"auc6={float(row['auc_log1e6']):.10f} "
            f"abs_diff={d:.3e} "
            f"{'CHANGED' if changed else 'identical'}"
        )
    lines.append(
        f"  max abs_diff={max_abs:.3e}; "
        f"{'AUCs changed' if any_change else 'AUCs unchanged'}"
    )
    return lines


def timing_report(path: Path) -> list[str]:
    """Wall-clock from per-seed timing rows."""
    if not path.is_file():
        return ["timing: results/fig15_timing.csv missing"]
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return ["timing: empty file"]
    secs = np.array([float(r["seconds"]) for r in rows], dtype=float)
    kvals = sorted({r["K_values"] for r in rows})
    return [
        f"timing: n_seed_runs={secs.size} K_values={kvals} "
        f"sum_sec={float(secs.sum()):.1f} "
        f"mean_sec_per_seed={float(secs.mean()):.1f} "
        f"max_sec={float(secs.max()):.1f}"
    ]


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    """Write dict rows to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_report(
    summary: list[dict[str, object]],
    paired: list[dict[str, object]],
    identity: list[str],
    k80: list[str],
    clamp: list[str],
    timing: list[str],
) -> None:
    """Print the requested Figure 15 tables."""
    print("mean AUC (overall) by eta, obs, baseline, decoder, K:")
    print(
        f"{'eta':>5} {'obs':>14} {'base':>4} {'decoder':>24} {'K':>5} "
        f"{'n':>3} {'mean':>7} {'ci_lo':>7} {'ci_hi':>7}"
    )
    for row in summary:
        print(
            f"{float(row['eta']):5.2f} {str(row['obs']):>14} "
            f"{str(row['baseline']):>4} {str(row['decoder']):>24} "
            f"{int(row['K']):5d} {int(row['n_seeds']):3d} "
            f"{float(row['mean_auc']):7.4f} {float(row['ci_low']):7.4f} "
            f"{float(row['ci_high']):7.4f}"
        )

    for table in (
        "likelihood_oracle_minus_binomial",
        "likelihood_oracle_minus_fractional",
        "likelihood_oracle_minus_assumed_continuous_s0",
    ):
        block = [r for r in paired if r["table"] == table]
        print(f"{table}:")
        for row in block:
            print(
                f"  eta={float(row['eta']):.2f} {row['obs']} {row['baseline']} "
                f"K={int(row['K'])}: {float(row['mean_diff']):+.4f} "
                f"[{float(row['ci_low']):+.4f}, {float(row['ci_high']):+.4f}]"
            )

    print("Figure 12 identity (eta 0.8, continuous_s0, b0):")
    for line in identity:
        print(line)

    print("K=80 continuous s0 b0: likelihood vs max(fractional, binomial):")
    for line in k80:
        print(line)

    for line in clamp:
        print(line)
    for line in timing:
        print(line)


def main() -> None:
    """Read Figure 15 AUCs, write summary/paired, print tables."""
    rows = load_auc(AUC_CSV)
    summary = summarize_overall(rows)
    paired: list[dict[str, object]] = []
    paired.extend(
        paired_decoder_minus(
            rows,
            "likelihood_oracle",
            "binomial",
            "likelihood_oracle_minus_binomial",
        )
    )
    paired.extend(
        paired_decoder_minus(
            rows,
            "likelihood_oracle",
            "fractional",
            "likelihood_oracle_minus_fractional",
        )
    )
    paired.extend(
        paired_decoder_minus(
            rows,
            "likelihood_oracle",
            "likelihood_assumed",
            "likelihood_oracle_minus_assumed_continuous_s0",
            obs_filter=("continuous_s0",),
        )
    )
    identity = fig12_identity(rows)
    k80 = k80_continuous_s0_b0_vs_baselines(summary)
    clamp = clamp_report(CLAMP_CSV)
    timing = timing_report(TIMING_CSV)

    write_csv(SUMMARY_CSV, summary, SUMMARY_FIELDS)
    write_csv(PAIRED_CSV, paired, PAIRED_FIELDS)
    print(f"Wrote {SUMMARY_CSV}")
    print(f"Wrote {PAIRED_CSV}")
    print_report(summary, paired, identity, k80, clamp, timing)


if __name__ == "__main__":
    main()
