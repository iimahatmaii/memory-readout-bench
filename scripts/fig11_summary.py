"""Summarize Figure 11 binomial vs fractional decoder scores (numpy + csv only).

Reads results/fig11_scores.csv and results/fig10_channels.csv.
Writes results/fig11_summary.csv, results/fig11_paired.csv, and
results/fig11_by_channel.csv, then prints all three.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCORES_CSV = REPO_ROOT / "results" / "fig11_scores.csv"
CHANNELS_CSV = REPO_ROOT / "results" / "fig10_channels.csv"
SUMMARY_CSV = REPO_ROOT / "results" / "fig11_summary.csv"
PAIRED_CSV = REPO_ROOT / "results" / "fig11_paired.csv"
BY_CHANNEL_CSV = REPO_ROOT / "results" / "fig11_by_channel.csv"

DECODER_FRACTIONAL = "fractional"
DECODER_BINOMIAL = "binomial"
DECODER_ORDER = (DECODER_FRACTIONAL, DECODER_BINOMIAL)

SUMMARY_FIELDS = [
    "K",
    "decoder",
    "n_seeds",
    "mean_auc",
    "ci_low",
    "ci_high",
    "channel_id_accuracy",
]
PAIRED_FIELDS = [
    "K",
    "n_seeds",
    "mean_diff",
    "ci_low",
    "ci_high",
]
BY_CHANNEL_FIELDS = [
    "K",
    "decoder",
    "channel",
    "mbon_type",
    "coverage",
    "n_trained",
    "channel_auc",
    "spearman_r",
]


def roc_auc(y: np.ndarray, scores: np.ndarray) -> float:
    """ROC-AUC with midranks for ties (trained vs distractor).

    Biologically: fraction of (trained, distractor) pairs where the trained
    odor scores higher. Ties count as half.
    """
    labels = np.asarray(y, dtype=int).ravel()
    values = np.asarray(scores, dtype=float).ravel()
    if labels.shape != values.shape:
        raise ValueError(f"label/score shape mismatch: {labels.shape} vs {values.shape}")
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))
    if n_pos + n_neg != labels.size or n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC needs both trained odors and distractors")

    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(labels.size, dtype=float)
    start = 0
    n = labels.size
    while start < n:
        stop = start + 1
        while stop < n and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * ((start + 1) + stop)
        start = stop
    sum_pos = float(ranks[labels == 1].sum())
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def t_crit_975(df: int) -> float:
    """Approximate Student-t 0.975 quantile (Cornish–Fisher in 1/df).

    Used for 95% mean intervals without importing scipy in this script.
    """
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    z = 1.959963984540054
    # Two-term expansion; accurate to ~0.001 for df >= 2 and better for large df.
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


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """1-based midranks for a 1-D array (ties share the average rank)."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    start = 0
    n = values.size
    sorted_values = values[order]
    while start < n:
        stop = start + 1
        while stop < n and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * ((start + 1) + stop)
        start = stop
    return ranks


def spearman_r(auc: np.ndarray, coverage: np.ndarray) -> float:
    """Spearman correlation of per-channel AUC with coverage (no scipy)."""
    auc = np.asarray(auc, dtype=float).ravel()
    coverage = np.asarray(coverage, dtype=float).ravel()
    ok = np.isfinite(auc) & np.isfinite(coverage)
    if int(ok.sum()) < 2:
        return float("nan")
    x = _average_ranks(auc[ok])
    y = _average_ranks(coverage[ok])
    x = x - x.mean()
    y = y - y.mean()
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    if denom == 0.0:
        return float("nan")
    return float(np.dot(x, y) / denom)


def load_scores(
    path: Path,
) -> list[tuple[int, int, str, str, int, int, float]]:
    """Load (seed, K, decoder, kind, true_channel, pred_channel, score)."""
    rows: list[tuple[int, int, str, str, int, int, float]] = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = [
            "seed",
            "K",
            "decoder",
            "kind",
            "true_channel",
            "pred_channel",
            "score",
        ]
        if reader.fieldnames is None or any(
            c not in reader.fieldnames for c in required
        ):
            raise ValueError(f"{path} is missing columns {required}")
        for row in reader:
            rows.append(
                (
                    int(row["seed"]),
                    int(row["K"]),
                    row["decoder"],
                    row["kind"],
                    int(row["true_channel"]),
                    int(row["pred_channel"]),
                    float(row["score"]),
                )
            )
    if not rows:
        raise ValueError(f"{path} has no data rows")
    return rows


def load_channels(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load MBON type names and coverage in channel-index order."""
    names: list[str] = []
    coverage: list[float] = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = ["mbon_type", "coverage"]
        if reader.fieldnames is None or any(
            c not in reader.fieldnames for c in required
        ):
            raise ValueError(f"{path} is missing columns {required}")
        for row in reader:
            names.append(row["mbon_type"])
            coverage.append(float(row["coverage"]))
    if not names:
        raise ValueError(f"{path} has no data rows")
    return np.array(names, dtype=str), np.asarray(coverage, dtype=float)


def summarize(
    score_rows: list[tuple[int, int, str, str, int, int, float]],
    type_names: np.ndarray,
    coverage: np.ndarray,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Build summary, paired, and per-channel tables for both decoders.

    Biologically: the summary asks which readout better marks trained odors
    and names the depressed MBON type. The paired table is binomial minus
    fractional AUC on the same seeds. Per-channel rows ask whether high-
    coverage types are easier to read under each decoder.
    """
    n_channels = len(type_names)
    if coverage.shape != (n_channels,):
        raise ValueError(
            f"coverage length {coverage.shape} != {n_channels} type names"
        )

    # (decoder, K, seed) -> trained / distractor scores and ID hits.
    trained: dict[tuple[str, int, int], list[float]] = {}
    distractors: dict[tuple[str, int, int], list[float]] = {}
    hits: dict[tuple[str, int, int], int] = {}
    n_trained_seed: dict[tuple[str, int, int], int] = {}
    by_channel: dict[tuple[str, int, int], list[float]] = {}
    distractors_by_kd: dict[tuple[str, int], list[float]] = {}

    for seed, K, decoder, kind, true_ch, pred_ch, score in score_rows:
        key = (decoder, K, seed)
        if kind == "trained":
            if not (0 <= true_ch < n_channels):
                raise ValueError(
                    f"trained channel {true_ch} outside 0..{n_channels - 1}"
                )
            trained.setdefault(key, []).append(score)
            n_trained_seed[key] = n_trained_seed.get(key, 0) + 1
            hits[key] = hits.get(key, 0) + int(pred_ch == true_ch)
            by_channel.setdefault((decoder, K, true_ch), []).append(score)
        elif kind == "distractor":
            distractors.setdefault(key, []).append(score)
            distractors_by_kd.setdefault((decoder, K), []).append(score)
        else:
            raise ValueError(f"kind must be trained or distractor, got {kind!r}")

    k_values = sorted({K for _, K, _ in trained})
    decoders = [d for d in DECODER_ORDER if any(dec == d for dec, _, _ in trained)]
    for d in sorted({dec for dec, _, _ in trained}):
        if d not in decoders:
            decoders.append(d)

    # Per-seed AUC for pairing: (K, seed, decoder) -> auc
    seed_auc: dict[tuple[int, int, str], float] = {}
    summary_rows: list[dict[str, object]] = []
    channel_rows: list[dict[str, object]] = []

    for K in k_values:
        for decoder in decoders:
            seeds = sorted({seed for dec, k, seed in trained if dec == decoder and k == K})
            aucs: list[float] = []
            n_hit = 0
            n_tr = 0
            for seed in seeds:
                key = (decoder, K, seed)
                pos = trained.get(key, [])
                neg = distractors.get(key, [])
                if not pos or not neg:
                    raise ValueError(
                        f"decoder={decoder} K={K} seed={seed} missing scores"
                    )
                y = np.array([1] * len(pos) + [0] * len(neg))
                scores = np.array(pos + neg, dtype=float)
                auc = roc_auc(y, scores)
                aucs.append(auc)
                seed_auc[(K, seed, decoder)] = auc
                n_hit += hits.get(key, 0)
                n_tr += n_trained_seed.get(key, 0)
            mean_auc, ci_low, ci_high = mean_t_interval(np.array(aucs))
            summary_rows.append(
                {
                    "K": K,
                    "decoder": decoder,
                    "n_seeds": len(seeds),
                    "mean_auc": mean_auc,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "channel_id_accuracy": n_hit / n_tr if n_tr else float("nan"),
                }
            )

            dist = np.asarray(distractors_by_kd.get((decoder, K), []), dtype=float)
            if dist.size == 0:
                raise ValueError(f"decoder={decoder} K={K} has no distractors")
            channel_aucs = np.full(n_channels, np.nan)
            n_per = np.zeros(n_channels, dtype=int)
            for channel in range(n_channels):
                pos = np.asarray(
                    by_channel.get((decoder, K, channel), []), dtype=float
                )
                n_per[channel] = int(pos.size)
                if pos.size == 0:
                    continue
                y = np.array([1] * pos.size + [0] * dist.size)
                channel_aucs[channel] = roc_auc(y, np.concatenate([pos, dist]))
            rho = spearman_r(channel_aucs, coverage)
            for channel in range(n_channels):
                auc_value: float | str
                if np.isfinite(channel_aucs[channel]):
                    auc_value = float(channel_aucs[channel])
                else:
                    auc_value = ""
                channel_rows.append(
                    {
                        "K": K,
                        "decoder": decoder,
                        "channel": channel,
                        "mbon_type": str(type_names[channel]),
                        "coverage": float(coverage[channel]),
                        "n_trained": int(n_per[channel]),
                        "channel_auc": auc_value,
                        "spearman_r": rho,
                    }
                )

    paired_rows: list[dict[str, object]] = []
    for K in k_values:
        seeds = sorted(
            {
                seed
                for k, seed, dec in seed_auc
                if k == K and dec == DECODER_BINOMIAL
            }
            & {
                seed
                for k, seed, dec in seed_auc
                if k == K and dec == DECODER_FRACTIONAL
            }
        )
        if len(seeds) < 2:
            raise ValueError(f"K={K} needs >= 2 paired seeds for both decoders")
        diffs = np.array(
            [
                seed_auc[(K, seed, DECODER_BINOMIAL)]
                - seed_auc[(K, seed, DECODER_FRACTIONAL)]
                for seed in seeds
            ],
            dtype=float,
        )
        mean_diff, ci_low, ci_high = mean_t_interval(diffs)
        paired_rows.append(
            {
                "K": K,
                "n_seeds": len(seeds),
                "mean_diff": mean_diff,
                "ci_low": ci_low,
                "ci_high": ci_high,
            }
        )

    return summary_rows, paired_rows, channel_rows


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    """Write dict rows to CSV with a fixed column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_tables(
    summary_rows: list[dict[str, object]],
    paired_rows: list[dict[str, object]],
    channel_rows: list[dict[str, object]],
) -> None:
    """Print the three summary tables."""
    print("fig11_summary (per K, decoder):")
    print(
        f"{'K':>6}  {'decoder':>11}  {'n':>4}  {'mean_auc':>8}  "
        f"{'ci_low':>8}  {'ci_high':>8}  {'channel_id_acc':>14}"
    )
    for row in summary_rows:
        print(
            f"{int(row['K']):6d}  {str(row['decoder']):>11}  {int(row['n_seeds']):4d}  "
            f"{float(row['mean_auc']):8.4f}  {float(row['ci_low']):8.4f}  "
            f"{float(row['ci_high']):8.4f}  {float(row['channel_id_accuracy']):14.4f}"
        )

    print("fig11_paired (binomial − fractional AUC):")
    print(f"{'K':>6}  {'n':>4}  {'mean_diff':>9}  {'ci_low':>8}  {'ci_high':>8}")
    for row in paired_rows:
        print(
            f"{int(row['K']):6d}  {int(row['n_seeds']):4d}  "
            f"{float(row['mean_diff']):9.4f}  {float(row['ci_low']):8.4f}  "
            f"{float(row['ci_high']):8.4f}"
        )

    print("fig11_by_channel Spearman(AUC, coverage) per K, decoder:")
    seen: set[tuple[int, str]] = set()
    for row in channel_rows:
        key = (int(row["K"]), str(row["decoder"]))
        if key in seen:
            continue
        seen.add(key)
        print(
            f"  K={key[0]}, decoder={key[1]}: "
            f"Spearman r = {float(row['spearman_r']):.4f}"
        )


def main() -> None:
    """Read Figure 11 scores, write and print the three summary CSVs."""
    scores = load_scores(SCORES_CSV)
    type_names, coverage = load_channels(CHANNELS_CSV)
    summary_rows, paired_rows, channel_rows = summarize(scores, type_names, coverage)
    write_csv(SUMMARY_CSV, summary_rows, SUMMARY_FIELDS)
    write_csv(PAIRED_CSV, paired_rows, PAIRED_FIELDS)
    write_csv(BY_CHANNEL_CSV, channel_rows, BY_CHANNEL_FIELDS)
    print(f"Wrote {SUMMARY_CSV}")
    print(f"Wrote {PAIRED_CSV}")
    print(f"Wrote {BY_CHANNEL_CSV}")
    print_tables(summary_rows, paired_rows, channel_rows)


if __name__ == "__main__":
    main()
