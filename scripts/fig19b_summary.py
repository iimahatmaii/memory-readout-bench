"""Summarize Figure 19b identification trials, paired contrasts, and the plot.

Reads results/fig19b_trials.csv. Writes results/fig19b_summary.csv,
results/fig19b_contrasts.csv, results/fig19b_by_odor.csv, and
figures/fig19b_real_odors.png: one panel per decoder, x = condition,
grouped by K, chance at 1/32, right axis in bits.
"""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TRIALS_CSV = REPO_ROOT / "results" / "fig19b_trials.csv"
SUMMARY_CSV = REPO_ROOT / "results" / "fig19b_summary.csv"
CONTRASTS_CSV = REPO_ROOT / "results" / "fig19b_contrasts.csv"
BY_ODOR_CSV = REPO_ROOT / "results" / "fig19b_by_odor.csv"
FIGURE_PNG = REPO_ROOT / "figures" / "fig19b_real_odors.png"

N_CHOICES = 32
CHANCE = 1.0 / float(N_CHOICES)

CONDITION_ORDER = (
    "random_any_all",
    "door_any_all",
    "door_ppl1_all",
    "door_ppl1_ppl1",
    "door_y1pedc_all",
    "door_y1pedc_y1pedc",
)
CONDITION_LABELS = {
    "random_any_all": "C1 random\nany/all",
    "door_any_all": "C2 DoOR\nany/all",
    "door_ppl1_all": "C3 DoOR\nPPL1/all",
    "door_ppl1_ppl1": "C4 DoOR\nPPL1/PPL1",
    "door_y1pedc_all": "C5 DoOR\nγ1pedc/all",
    "door_y1pedc_y1pedc": "C6 DoOR\nγ1pedc/γ1pedc",
}
DECODER_ORDER = ("binomial", "model_known", "model_unknown")
DECODER_LABELS = {
    "binomial": "binomial",
    "model_known": "model, W0 known",
    "model_unknown": "model, W0 unknown",
}
K_ORDER = (1, 20, 160)
K_COLORS = {1: "C0", 20: "C1", 160: "C2"}
DOOR_CONDITIONS = CONDITION_ORDER[1:]

CONTRASTS = (
    ("C2-C1", "door_any_all", "random_any_all"),
    ("C3-C2", "door_ppl1_all", "door_any_all"),
    ("C4-C3", "door_ppl1_ppl1", "door_ppl1_all"),
    ("C5-C2", "door_y1pedc_all", "door_any_all"),
    ("C6-C5", "door_y1pedc_y1pedc", "door_y1pedc_all"),
)

SUMMARY_FIELDS = [
    "K",
    "condition",
    "decoder",
    "n_trials",
    "p_correct",
    "ci_low",
    "ci_high",
    "mean_rank",
    "bits",
    "flies_for_p001",
]
CONTRAST_FIELDS = [
    "K",
    "decoder",
    "contrast",
    "n_flies",
    "mean_diff",
    "ci_low",
    "ci_high",
]
BY_ODOR_FIELDS = [
    "trained_odor",
    "condition",
    "decoder",
    "n_trials",
    "p_correct",
]

_FIG19_SUMMARY = None


def fig19_summary():
    """Cached Figure 19 summary module: Wilson CI, bits, flies_for_p001."""
    global _FIG19_SUMMARY
    if _FIG19_SUMMARY is None:
        path = REPO_ROOT / "scripts" / "fig19_summary.py"
        spec = importlib.util.spec_from_file_location(
            "fig19_summary_for_fig19b", path
        )
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        _FIG19_SUMMARY = module
    return _FIG19_SUMMARY


def load_rows(path: Path) -> list[dict[str, str]]:
    """Load the per-trial Figure 19b identification table."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def summarize(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """P(correct), Wilson interval, mean rank, bits, flies for p < 0.001.

    Biologically: pool every fly of one load, condition, and decoder. Each
    fly contributes one trained-odor trial.
    """
    s19 = fig19_summary()
    buckets: dict[tuple[int, str, str], list[tuple[float, float]]] = {}
    for row in rows:
        key = (int(row["K"]), row["condition"], row["decoder"])
        buckets.setdefault(key, []).append(
            (float(row["correct_credit"]), float(row["rank"]))
        )
    out: list[dict[str, object]] = []
    for key in sorted(buckets):
        K, condition, decoder = key
        credits = np.array([c for c, _ in buckets[key]], dtype=float)
        ranks = np.array([r for _, r in buckets[key]], dtype=float)
        n = int(credits.size)
        p = float(credits.mean())
        lo, hi = s19.wilson_interval(float(credits.sum()), n)
        n_flies = s19.flies_for_p001(p)
        out.append(
            {
                "K": K,
                "condition": condition,
                "decoder": decoder,
                "n_trials": n,
                "p_correct": p,
                "ci_low": lo,
                "ci_high": hi,
                "mean_rank": float(ranks.mean()),
                "bits": s19.identification_bits(p),
                "flies_for_p001": "" if n_flies is None else int(n_flies),
            }
        )
    return out


def paired_mean_diff(
    a: np.ndarray, b: np.ndarray
) -> tuple[int, float, float, float]:
    """Mean of paired differences with a 1.96 * se interval (sd ddof=1)."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = int(diff.size)
    if n < 2:
        raise ValueError(f"need at least 2 paired flies, got {n}")
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1))
    se = sd / float(np.sqrt(n))
    z = 1.96
    return n, mean, mean - z * se, mean + z * se


def contrasts(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """Paired credit differences for the same flies with one thing changed.

    Biologically: each contrast compares the same flies with one change
    (odor source, trained compartment, or which channels are searched).
    C2-C1 is real vs random odors; C3-C2 trains in PPL1; C4-C3 searches
    only PPL1; C5-C2 trains in γ1pedc; C6-C5 searches only γ1pedc.
    """
    by_key: dict[tuple[int, int, str, str], float] = {}
    for row in rows:
        key = (
            int(row["K"]),
            int(row["seed"]),
            row["decoder"],
            row["condition"],
        )
        by_key[key] = float(row["correct_credit"])
    k_values = sorted({int(row["K"]) for row in rows})
    out: list[dict[str, object]] = []
    for K in k_values:
        for decoder in DECODER_ORDER:
            seeds = sorted(
                {
                    int(row["seed"])
                    for row in rows
                    if int(row["K"]) == K and row["decoder"] == decoder
                }
            )
            for contrast_name, cond_a, cond_b in CONTRASTS:
                a_vals: list[float] = []
                b_vals: list[float] = []
                for seed in seeds:
                    ka = (K, seed, decoder, cond_a)
                    kb = (K, seed, decoder, cond_b)
                    if ka in by_key and kb in by_key:
                        a_vals.append(by_key[ka])
                        b_vals.append(by_key[kb])
                n, mean, lo, hi = paired_mean_diff(
                    np.asarray(a_vals, dtype=float),
                    np.asarray(b_vals, dtype=float),
                )
                out.append(
                    {
                        "K": K,
                        "decoder": decoder,
                        "contrast": contrast_name,
                        "n_flies": n,
                        "mean_diff": mean,
                        "ci_low": lo,
                        "ci_high": hi,
                    }
                )
    return out


def by_odor(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """P(correct) per trained DoOR odor, pooled over K, for C2-C6.

    Biologically: this is 9 trials per odor per condition (3 flies × 3 K),
    so it flags hard odors but cannot rank them precisely.
    """
    buckets: dict[tuple[str, str, str], list[float]] = {}
    for row in rows:
        if row["condition"] not in DOOR_CONDITIONS:
            continue
        if row["trained_odor"] == "random":
            continue
        key = (row["trained_odor"], row["condition"], row["decoder"])
        buckets.setdefault(key, []).append(float(row["correct_credit"]))
    out: list[dict[str, object]] = []
    for key in sorted(buckets):
        odor, condition, decoder = key
        credits = np.asarray(buckets[key], dtype=float)
        out.append(
            {
                "trained_odor": odor,
                "condition": condition,
                "decoder": decoder,
                "n_trials": int(credits.size),
                "p_correct": float(credits.mean()),
            }
        )
    return out


def _bits_forward(p: np.ndarray | float) -> np.ndarray:
    """Map P(correct) in [1/32, 1] to bits for the right-hand axis."""
    s19 = fig19_summary()
    arr = np.asarray(p, dtype=float)
    clipped = np.clip(arr, CHANCE, 1.0)
    flat = clipped.ravel()
    out = np.empty(flat.shape, dtype=float)
    for i, pi in enumerate(flat):
        out[i] = s19.identification_bits(float(pi))
    return out.reshape(arr.shape)


def _bits_inverse(b: np.ndarray | float) -> np.ndarray:
    """Invert bits to P(correct) on [1/32, 1] by binary search."""
    s19 = fig19_summary()
    arr = np.asarray(b, dtype=float)
    flat = arr.ravel()
    out = np.empty(flat.shape, dtype=float)
    for i, bv in enumerate(flat):
        lo = CHANCE
        hi = 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if s19.identification_bits(mid) < float(bv):
                lo = mid
            else:
                hi = mid
        out[i] = 0.5 * (lo + hi)
    return out.reshape(arr.shape)


def plot_identification(
    summary: list[dict[str, object]], path: Path
) -> None:
    """One panel per decoder; grouped bars by K across the six conditions."""
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), sharey=True)
    x = np.arange(len(CONDITION_ORDER), dtype=float)
    width = 0.24
    offsets = {1: -width, 20: 0.0, 160: width}
    for ax, decoder in zip(axes, DECODER_ORDER):
        ax.set_title(DECODER_LABELS[decoder])
        ax.axhline(CHANCE, color="gray", linestyle=":", linewidth=1)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("P(correct)")
        ax.set_xticks(x)
        ax.set_xticklabels(
            [CONDITION_LABELS[c] for c in CONDITION_ORDER], fontsize=7
        )
        ax.grid(True, axis="y", alpha=0.3)
        for K in K_ORDER:
            ys = []
            yerr_lo = []
            yerr_hi = []
            for cond in CONDITION_ORDER:
                matches = [
                    row
                    for row in summary
                    if int(row["K"]) == K
                    and row["condition"] == cond
                    and row["decoder"] == decoder
                ]
                if not matches:
                    ys.append(np.nan)
                    yerr_lo.append(0.0)
                    yerr_hi.append(0.0)
                    continue
                row = matches[0]
                y = float(row["p_correct"])
                ys.append(y)
                yerr_lo.append(max(y - float(row["ci_low"]), 0.0))
                yerr_hi.append(max(float(row["ci_high"]) - y, 0.0))
            ax.errorbar(
                x + offsets[K],
                ys,
                yerr=np.vstack([yerr_lo, yerr_hi]),
                color=K_COLORS[K],
                linestyle="none",
                marker="o",
                markersize=5,
                capsize=3,
                linewidth=1.2,
                label=f"K={K}",
            )
        sec = ax.secondary_yaxis("right", functions=(_bits_forward, _bits_inverse))
        sec.set_ylabel("bits")
    handles = [
        Line2D(
            [0],
            [0],
            color=K_COLORS[K],
            marker="o",
            linestyle="none",
            markersize=5,
            label=f"K={K}",
        )
        for K in K_ORDER
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            color="gray",
            linestyle=":",
            linewidth=1,
            label="Chance (1/32)",
        )
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    """Overwrite a CSV with the given rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Write the Figure 19b summary tables and identification figure."""
    rows = load_rows(TRIALS_CSV)
    summary = summarize(rows)
    write_csv(SUMMARY_CSV, summary, SUMMARY_FIELDS)
    write_csv(CONTRASTS_CSV, contrasts(rows), CONTRAST_FIELDS)
    write_csv(BY_ODOR_CSV, by_odor(rows), BY_ODOR_FIELDS)
    plot_identification(summary, FIGURE_PNG)
    print(f"Wrote {SUMMARY_CSV}")
    print(f"Wrote {CONTRASTS_CSV}")
    print(f"Wrote {BY_ODOR_CSV}")
    print(f"Wrote {FIGURE_PNG}")


if __name__ == "__main__":
    main()
