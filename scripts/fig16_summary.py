"""Summarize Figure 16 AUCs and check the shared cells against Figure 15.

Reads results/fig16_auc.csv, fig16_fit.csv, fig16_w0_lognormal.csv, and
results/fig15_auc.csv. Writes results/fig16_summary.csv and
results/fig16_paired.csv.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
AUC_CSV = REPO_ROOT / "results" / "fig16_auc.csv"
FIT_CSV = REPO_ROOT / "results" / "fig16_fit.csv"
W0_CSV = REPO_ROOT / "results" / "fig16_w0_lognormal.csv"
FIG15_AUC = REPO_ROOT / "results" / "fig15_auc.csv"
SUMMARY_CSV = REPO_ROOT / "results" / "fig16_summary.csv"
PAIRED_CSV = REPO_ROOT / "results" / "fig16_paired.csv"

ETA_ORDER = (0.6, 0.8, 0.95)
OBS_ORDER = ("continuous_s0", "labels_s0", "labels_s1", "labels_s2")
BASELINE_ORDER = ("b0", "med", "prior_fit", "prior_ref")
DECODER_ORDER = (
    "fractional",
    "binomial",
    "L15",
    "L16_rates",
    "L16_full",
    "L16_baseline",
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
    """Approximate Student-t 0.975 quantile (same as fig15_summary)."""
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


def load_rows(path: Path) -> list[dict[str, str]]:
    """Load a CSV written by the Figure 16 sweep."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def summarize_overall(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """Mean AUC and channel-ID accuracy per grid cell."""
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
                        if aucs.size < 2:
                            continue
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


def _index(
    rows: list[dict[str, str]], decoder: str, baseline: str | None = None
) -> dict[tuple[float, str, str, int, int], float]:
    """Map (eta, obs, baseline, K, seed) to AUC."""
    out: dict[tuple[float, str, str, int, int], float] = {}
    for row in rows:
        if row["decoder"] != decoder:
            continue
        if baseline is not None and row["baseline"] != baseline:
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


def paired_same_baseline(
    rows: list[dict[str, str]],
    left: str,
    right: str,
    table: str,
    baselines: tuple[str, ...],
) -> list[dict[str, object]]:
    """Paired left-minus-right AUC on the baselines where both decoders ran."""
    left_ix = _index(rows, left)
    right_ix = _index(rows, right)
    buckets: dict[tuple[float, str, str, int], list[float]] = {}
    for key, auc_l in left_ix.items():
        if key not in right_ix:
            continue
        eta, obs, baseline, K, _seed = key
        if baseline not in baselines:
            continue
        buckets.setdefault((eta, obs, baseline, K), []).append(auc_l - right_ix[key])
    return _paired_rows(buckets, table)


def paired_across_baselines(
    rows: list[dict[str, str]],
    left_decoder: str,
    left_baseline: str,
    right_decoder: str,
    right_baseline: str,
    table: str,
) -> list[dict[str, object]]:
    """Paired AUC difference when the two decoders use different baselines."""
    left_ix = _index(rows, left_decoder, left_baseline)
    right_ix = _index(rows, right_decoder, right_baseline)
    buckets: dict[tuple[float, str, str, int], list[float]] = {}
    for key, auc_l in left_ix.items():
        eta, obs, _baseline, K, seed = key
        other = (eta, obs, right_baseline, K, seed)
        if other not in right_ix:
            continue
        buckets.setdefault((eta, obs, left_baseline, K), []).append(auc_l - right_ix[other])
    return _paired_rows(buckets, table)


def _paired_rows(
    buckets: dict[tuple[float, str, str, int], list[float]], table: str
) -> list[dict[str, object]]:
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


def reproduction_report(rows: list[dict[str, str]], fig15_path: Path) -> tuple[str, float]:
    """Max absolute AUC difference on cells shared with Figure 15."""
    if not fig15_path.is_file():
        return "Figure 15 AUC file missing", float("nan")
    fig15: dict[tuple[int, int, float, str, str, str], float] = {}
    with fig15_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["decoder"] not in ("fractional", "binomial", "likelihood_oracle"):
                continue
            if row["baseline"] not in ("b0", "med"):
                continue
            decoder = "L15" if row["decoder"] == "likelihood_oracle" else row["decoder"]
            fig15[
                (
                    int(row["seed"]),
                    int(row["K"]),
                    float(row["eta"]),
                    row["obs"],
                    row["baseline"],
                    decoder,
                )
            ] = float(row["auc"])
    diffs: list[float] = []
    missing = 0
    for row in rows:
        if row["decoder"] not in ("fractional", "binomial", "L15"):
            continue
        if row["baseline"] not in ("b0", "med"):
            continue
        key = (
            int(row["seed"]),
            int(row["K"]),
            float(row["eta"]),
            row["obs"],
            row["baseline"],
            row["decoder"],
        )
        if key not in fig15:
            missing += 1
            continue
        diffs.append(abs(float(row["auc"]) - fig15[key]))
    if not diffs:
        return f"no shared cells compared; missing={missing}", float("nan")
    worst = float(np.max(diffs))
    return (
        f"shared cells={len(diffs)} missing={missing} max_abs_diff={worst:.3e}",
        worst,
    )


def fit_report(path: Path) -> list[str]:
    """Mean fitted r and median parameter errors on continuous s0."""
    if not path.is_file():
        return ["fit file missing"]
    rows = load_rows(path)
    lines = ["continuous_s0 fitted r and median |mu|, |tau| errors:"]
    for eta in ETA_ORDER:
        for baseline in ("prior_fit", "prior_ref"):
            block = [
                r
                for r in rows
                if r["obs"] == "continuous_s0"
                and r["baseline"] == baseline
                and r["decoder"] == "L16_full"
                and abs(float(r["eta"]) - eta) < 1e-12
                and r["r_hat"] != ""
            ]
            if not block:
                continue
            r_hat = np.array([float(r["r_hat"]) for r in block], dtype=float)
            mu_err = np.array([float(r["median_abs_mu_err"]) for r in block], dtype=float)
            tau_err = np.array(
                [float(r["median_abs_tau_err"]) for r in block], dtype=float
            )
            lines.append(
                f"  eta={eta:.2f} {baseline}: r_hat={float(np.mean(r_hat)):.4f} "
                f"(1-eta={1.0 - eta:.4f}) "
                f"median|mu|={float(np.mean(mu_err)):.4f} "
                f"median|tau|={float(np.mean(tau_err)):.4f} n={len(block)}"
            )
    return lines


def w0_report(path: Path) -> list[str]:
    """How close a normal is to each channel's log synapse counts."""
    if not path.is_file():
        return ["W0 lognormal file missing"]
    rows = load_rows(path)
    ks = np.array([float(r["ks"]) for r in rows], dtype=float)
    pvalues = np.array([float(r["pvalue"]) for r in rows], dtype=float)
    return [
        f"log W0 vs Normal: n_channels={len(rows)} "
        f"KS min/median/max={float(ks.min()):.3f}/{float(np.median(ks)):.3f}/{float(ks.max()):.3f} "
        f"p<0.01 {int(np.sum(pvalues < 0.01))}/{len(rows)}"
    ]


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Write the Figure 16 summary and paired-difference tables."""
    rows = load_rows(AUC_CSV)
    summary = summarize_overall(rows)
    paired: list[dict[str, object]] = []
    paired.extend(
        paired_same_baseline(
            rows, "L16_rates", "L15", "rates_minus_l15", ("b0", "med")
        )
    )
    paired.extend(
        paired_same_baseline(
            rows,
            "L16_full",
            "L16_baseline",
            "full_minus_baseline",
            ("prior_fit", "prior_ref"),
        )
    )
    paired.extend(
        paired_across_baselines(
            rows,
            "L16_full",
            "prior_fit",
            "L15",
            "b0",
            "prior_fit_full_minus_b0_l15",
        )
    )
    write_csv(SUMMARY_CSV, summary, SUMMARY_FIELDS)
    write_csv(PAIRED_CSV, paired, PAIRED_FIELDS)
    text, worst = reproduction_report(rows, FIG15_AUC)
    print(f"Wrote {SUMMARY_CSV}")
    print(f"Wrote {PAIRED_CSV}")
    print(text)
    for line in w0_report(W0_CSV):
        print(line)
    for line in fit_report(FIT_CSV):
        print(line)
    if np.isfinite(worst) and worst > 1e-9:
        raise SystemExit("Figure 16 does not reproduce Figure 15 on a shared cell")


if __name__ == "__main__":
    main()
