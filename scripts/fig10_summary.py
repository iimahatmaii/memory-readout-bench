"""Summarize the Figure 10 KC→MBON channel sweep from saved CSVs.

Reads results/fig10_scores.csv and results/fig10_channels.csv.
Writes results/fig10_summary.csv (per seed and per K) and
results/fig10_by_channel.csv (per channel, plus the Spearman correlation
of channel AUC with coverage). Uses numpy, csv, and scipy.
"""

from __future__ import annotations

import csv
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from scipy.stats import t as student_t

REPO_ROOT = Path(__file__).resolve().parents[1]
SCORES_CSV = REPO_ROOT / "results" / "fig10_scores.csv"
CHANNELS_CSV = REPO_ROOT / "results" / "fig10_channels.csv"
SUMMARY_CSV = REPO_ROOT / "results" / "fig10_summary.csv"
BY_CHANNEL_CSV = REPO_ROOT / "results" / "fig10_by_channel.csv"

SUMMARY_FIELDS = [
    "K",
    "seed",
    "conditioned_auc",
    "n_seeds",
    "mean_auc",
    "ci_low",
    "ci_high",
    "channel_id_accuracy",
]
BY_CHANNEL_FIELDS = [
    "K",
    "channel",
    "mbon_type",
    "coverage",
    "n_trained",
    "channel_auc",
    "spearman_r",
]


def roc_auc(y: np.ndarray, scores: np.ndarray) -> float:
    """ROC-AUC of conditioned odors against distractors.

    Biologically: the fraction of (trained odor, distractor) pairs in which
    the trained odor's fractional-drop score is higher. Ties count as one
    half. 1 is perfect ranking; 0.5 is chance.

    Parameters
    ----------
    y : 1 for a trained odor, 0 for a distractor.
    scores : decoder scores, higher meaning more evidence of training.

    Returns
    -------
    auc : area in [0, 1].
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
        # Average of 1-based ranks start+1 .. stop, for tied scores.
        ranks[order[start:stop]] = 0.5 * ((start + 1) + stop)
        start = stop
    sum_pos = float(ranks[labels == 1].sum())
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def mean_t_interval(values: np.ndarray) -> tuple[float, float, float]:
    """Mean of per-seed AUCs and a 95% Student-t interval.

    Biologically: each seed is one animal. The interval is the mean across
    animals ± t_{0.975, n-1} times the standard error (sample SD / sqrt(n)).

    Parameters
    ----------
    values : one conditioned AUC per seed.

    Returns
    -------
    mean, ci_low, ci_high
    """
    sample = np.asarray(values, dtype=float).ravel()
    n = int(sample.size)
    if n < 2:
        raise ValueError("t interval needs at least 2 seeds")
    mean = float(np.mean(sample))
    se = float(np.std(sample, ddof=1) / np.sqrt(n))
    half = float(student_t.ppf(0.975, n - 1)) * se
    return mean, mean - half, mean + half


def spearman_r(auc: np.ndarray, coverage: np.ndarray) -> float:
    """Spearman correlation of per-channel AUC with KC coverage.

    Biologically: asks whether MBON types that contact more Kenyon cells are
    the ones whose trained odors separate more cleanly from distractors.
    Channels with no trained odors are omitted.

    Parameters
    ----------
    auc : channel AUC, NaN where the channel had no trained odor.
    coverage : fraction of kept KCs with at least one synapse onto that type.

    Returns
    -------
    r : Spearman rank correlation, or NaN if fewer than two usable channels
        or if either ranking has no variation.
    """
    auc = np.asarray(auc, dtype=float).ravel()
    coverage = np.asarray(coverage, dtype=float).ravel()
    ok = np.isfinite(auc) & np.isfinite(coverage)
    if int(ok.sum()) < 2:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = spearmanr(auc[ok], coverage[ok])
    r = result.correlation if hasattr(result, "correlation") else result[0]
    return float(r)


def load_scores(path: Path) -> list[tuple[int, int, str, int, int, float]]:
    """Load one scored odor per row from the Figure 10 score CSV.

    Biologically: each row is one odor shown to the fractional-drop decoder
    after K memories. ``kind`` is trained or distractor; ``true_channel`` is
    the MBON type that was depressed, or -1 for a distractor.

    Returns
    -------
    rows : (seed, K, kind, true_channel, pred_channel, score).
    """
    rows: list[tuple[int, int, str, int, int, float]] = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = ["seed", "K", "kind", "true_channel", "pred_channel", "score"]
        if reader.fieldnames is None or any(c not in reader.fieldnames for c in required):
            raise ValueError(f"{path} is missing columns {required}")
        for row in reader:
            rows.append(
                (
                    int(row["seed"]),
                    int(row["K"]),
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
    """Load MBON type names and KC coverage in channel-index order.

    Biologically: row ``i`` is MBON channel ``i`` in the weight matrix, and
    coverage is the fraction of kept Kenyon cells with a synapse onto that type.

    Returns
    -------
    type_names, coverage
    """
    names: list[str] = []
    coverage: list[float] = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = ["mbon_type", "coverage"]
        if reader.fieldnames is None or any(c not in reader.fieldnames for c in required):
            raise ValueError(f"{path} is missing columns {required}")
        for row in reader:
            names.append(row["mbon_type"])
            coverage.append(float(row["coverage"]))
    if not names:
        raise ValueError(f"{path} has no data rows")
    return np.array(names, dtype=str), np.asarray(coverage, dtype=float)


def summarize(
    score_rows: list[tuple[int, int, str, int, int, float]],
    type_names: np.ndarray,
    coverage: np.ndarray,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Build the per-seed AUC table and the per-channel AUC table.

    Biologically: part (a) asks whether trained odors outrank that seed's
    distractors, and whether the channel with the biggest fractional drop is
    the one that was depressed. Part (b) asks the same ranking question for
    one MBON type at a time, against every distractor at that memory load.
    Part (c) relates that per-type AUC to how many KCs the type contacts.

    Returns
    -------
    summary_rows : one dict per (K, seed).
    channel_rows : one dict per (K, channel), including that K's Spearman r.
    """
    n_channels = len(type_names)
    if coverage.shape != (n_channels,):
        raise ValueError(
            f"coverage length {coverage.shape} != {n_channels} type names"
        )

    # Per (K, seed): trained scores, distractor scores, and ID hits.
    trained: dict[tuple[int, int], list[float]] = {}
    distractors: dict[tuple[int, int], list[float]] = {}
    hits: dict[tuple[int, int], int] = {}
    n_trained_seed: dict[tuple[int, int], int] = {}
    # Per (K, channel): trained scores pooled over seeds.
    by_channel: dict[tuple[int, int], list[float]] = {}
    distractors_by_k: dict[int, list[float]] = {}

    for seed, K, kind, true_ch, pred_ch, score in score_rows:
        key = (K, seed)
        if kind == "trained":
            if not (0 <= true_ch < n_channels):
                raise ValueError(f"trained channel {true_ch} outside 0..{n_channels - 1}")
            trained.setdefault(key, []).append(score)
            n_trained_seed[key] = n_trained_seed.get(key, 0) + 1
            hits[key] = hits.get(key, 0) + int(pred_ch == true_ch)
            by_channel.setdefault((K, true_ch), []).append(score)
        elif kind == "distractor":
            distractors.setdefault(key, []).append(score)
            distractors_by_k.setdefault(K, []).append(score)
        else:
            raise ValueError(f"kind must be trained or distractor, got {kind!r}")

    k_values = sorted({K for K, _ in trained})
    summary_rows: list[dict[str, object]] = []
    channel_rows: list[dict[str, object]] = []

    for K in k_values:
        seeds = sorted({seed for k, seed in trained if k == K})
        seed_aucs: list[float] = []
        n_hit = 0
        n_trained = 0
        per_seed: list[tuple[int, float]] = []
        for seed in seeds:
            key = (K, seed)
            y_scores_train = trained.get(key, [])
            y_scores_dist = distractors.get(key, [])
            if not y_scores_train or not y_scores_dist:
                raise ValueError(f"K={K} seed={seed} is missing trained odors or distractors")
            y = np.array([1] * len(y_scores_train) + [0] * len(y_scores_dist))
            scores = np.array(y_scores_train + y_scores_dist, dtype=float)
            auc = roc_auc(y, scores)
            seed_aucs.append(auc)
            per_seed.append((seed, auc))
            n_hit += hits.get(key, 0)
            n_trained += n_trained_seed.get(key, 0)
        mean_auc, ci_low, ci_high = mean_t_interval(np.array(seed_aucs))
        accuracy = n_hit / n_trained if n_trained else float("nan")
        for seed, auc in per_seed:
            summary_rows.append(
                {
                    "K": K,
                    "seed": seed,
                    "conditioned_auc": auc,
                    "n_seeds": len(seeds),
                    "mean_auc": mean_auc,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "channel_id_accuracy": accuracy,
                }
            )

        dist = np.asarray(distractors_by_k.get(K, []), dtype=float)
        if dist.size == 0:
            raise ValueError(f"K={K} has no distractors")
        channel_aucs = np.full(n_channels, np.nan)
        n_per_channel = np.zeros(n_channels, dtype=int)
        for channel in range(n_channels):
            pos = np.asarray(by_channel.get((K, channel), []), dtype=float)
            n_per_channel[channel] = int(pos.size)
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
                    "channel": channel,
                    "mbon_type": str(type_names[channel]),
                    "coverage": float(coverage[channel]),
                    "n_trained": int(n_per_channel[channel]),
                    "channel_auc": auc_value,
                    "spearman_r": rho,
                }
            )

    return summary_rows, channel_rows


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    """Write dict rows to CSV with a fixed column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_report(
    summary_rows: list[dict[str, object]],
    channel_rows: list[dict[str, object]],
) -> None:
    """Print the per-K table, Spearman correlations, and K=160 extremes.

    Biologically: the table is how well a fractional drop marks trained odors
    and names the depressed MBON type. The K=160 extremes show which types
    are easiest and hardest to read at that memory load.
    """
    k_values = sorted({int(r["K"]) for r in summary_rows})
    print(
        f"{'K':>6}  {'n_seeds':>7}  {'mean_auc':>8}  {'ci_low':>8}  {'ci_high':>8}  "
        f"{'channel_id_accuracy':>20}"
    )
    for K in k_values:
        sample = next(r for r in summary_rows if int(r["K"]) == K)
        print(
            f"{K:6d}  {int(sample['n_seeds']):7d}  {float(sample['mean_auc']):8.4f}  "
            f"{float(sample['ci_low']):8.4f}  {float(sample['ci_high']):8.4f}  "
            f"{float(sample['channel_id_accuracy']):20.4f}"
        )

    print("Spearman correlation of per-channel AUC with coverage:")
    seen: set[int] = set()
    for row in channel_rows:
        K = int(row["K"])
        if K in seen:
            continue
        seen.add(K)
        print(f"  K={K}: {float(row['spearman_r']):.4f}")

    at_160 = [r for r in channel_rows if int(r["K"]) == 160 and r["channel_auc"] != ""]
    if not at_160:
        print("No per-channel AUCs at K=160")
        return
    ranked = sorted(at_160, key=lambda r: (float(r["channel_auc"]), str(r["mbon_type"])))
    print("5 lowest-AUC channels at K=160:")
    for row in ranked[:5]:
        print(
            f"  {row['mbon_type']}: AUC={float(row['channel_auc']):.4f}, "
            f"coverage={float(row['coverage']):.4f}"
        )
    print("5 highest-AUC channels at K=160:")
    for row in reversed(ranked[-5:]):
        print(
            f"  {row['mbon_type']}: AUC={float(row['channel_auc']):.4f}, "
            f"coverage={float(row['coverage']):.4f}"
        )


def main() -> None:
    """Read the Figure 10 CSVs, write the two summary tables, and print them."""
    scores = load_scores(SCORES_CSV)
    type_names, coverage = load_channels(CHANNELS_CSV)
    summary_rows, channel_rows = summarize(scores, type_names, coverage)
    write_csv(SUMMARY_CSV, summary_rows, SUMMARY_FIELDS)
    write_csv(BY_CHANNEL_CSV, channel_rows, BY_CHANNEL_FIELDS)
    print(f"Wrote {SUMMARY_CSV}")
    print(f"Wrote {BY_CHANNEL_CSV}")
    print_report(summary_rows, channel_rows)


if __name__ == "__main__":
    main()
