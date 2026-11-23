"""Summarize Figure 18 AUCs and draw the robustness figure.

Reads results/fig18_auc.csv. Writes results/fig18_summary.csv and
figures/fig18_robustness.png: two observation rows by four columns
(AUC vs eps and vs achieved overlap at K=160 and K=640).
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
AUC_CSV = REPO_ROOT / "results" / "fig18_auc.csv"
SUMMARY_CSV = REPO_ROOT / "results" / "fig18_summary.csv"
FIGURE_PNG = REPO_ROOT / "figures" / "fig18_robustness.png"

OBS_ORDER = ("continuous_s0", "labels_s1")
OBS_TITLES = {
    "continuous_s0": "Exact weights",
    "labels_s1": "Labels, typical EM noise",
}
DECODER_ORDER = (
    "fractional",
    "binomial",
    "model_known",
    "model_unknown",
    "model_known_tolerant",
    "model_unknown_tolerant",
)
DECODER_LABELS = {
    "fractional": "fractional",
    "binomial": "binomial",
    "model_known": "model, W0 known",
    "model_unknown": "model, W0 unknown",
    "model_known_tolerant": "model, W0 known, tolerant",
    "model_unknown_tolerant": "model, W0 unknown, tolerant",
}
DECODER_STYLE = {
    "fractional": ("C0", "-"),
    "binomial": ("C1", "-"),
    "model_known": ("C2", "-"),
    "model_unknown": ("C3", "-"),
    "model_known_tolerant": ("C2", "--"),
    "model_unknown_tolerant": ("C3", "--"),
}
K_PANELS = (160, 640)

SUMMARY_FIELDS = [
    "factor",
    "level",
    "obs",
    "decoder",
    "K",
    "n_seeds",
    "mean_auc",
    "ci_low",
    "ci_high",
    "channel_id_accuracy",
    "mean_achieved_overlap",
]


def t_crit_975(df: int) -> float:
    """Approximate Student-t 0.975 quantile (same as Figure 16)."""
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
    """Load the per-seed Figure 18 AUC table."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def summarize(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """Mean AUC, 95% CI, channel-ID accuracy, and achieved overlap over seeds."""
    buckets: dict[
        tuple[str, str, str, str, int], list[tuple[float, float, float]]
    ] = {}
    for row in rows:
        key = (
            row["factor"],
            row["level"],
            row["obs"],
            row["decoder"],
            int(row["K"]),
        )
        buckets.setdefault(key, []).append(
            (
                float(row["auc"]),
                float(row["channel_id_accuracy"]),
                float(row["achieved_overlap"]),
            )
        )
    out: list[dict[str, object]] = []
    for key, values in sorted(buckets.items()):
        factor, level, obs, decoder, K = key
        aucs = np.array([a for a, _, _ in values], dtype=float)
        accs = np.array([c for _, c, _ in values], dtype=float)
        overlaps = np.array([o for _, _, o in values], dtype=float)
        n = int(aucs.size)
        if n >= 2:
            mean, lo, hi = mean_t_interval(aucs)
        else:
            mean, lo, hi = float(np.mean(aucs)), "", ""
        out.append(
            {
                "factor": factor,
                "level": level,
                "obs": obs,
                "decoder": decoder,
                "K": K,
                "n_seeds": n,
                "mean_auc": mean,
                "ci_low": lo,
                "ci_high": hi,
                "channel_id_accuracy": float(np.mean(accs)),
                "mean_achieved_overlap": float(np.mean(overlaps)),
            }
        )
    return out


def _series(
    summary: list[dict[str, object]],
    factor: str,
    obs: str,
    decoder: str,
    K: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """X, mean AUC, CI low, CI high for one decoder line, ordered by level."""
    block = [
        row
        for row in summary
        if row["factor"] == factor
        and row["obs"] == obs
        and row["decoder"] == decoder
        and int(row["K"]) == int(K)
    ]
    block.sort(key=lambda row: float(row["level"]))
    if factor == "kc_error":
        x = np.array([float(row["level"]) for row in block], dtype=float)
    else:
        x = np.array(
            [float(row["mean_achieved_overlap"]) for row in block], dtype=float
        )
    y = np.array([float(row["mean_auc"]) for row in block], dtype=float)
    lo = np.array(
        [
            float(row["mean_auc"])
            if row["ci_low"] == ""
            else float(row["ci_low"])
            for row in block
        ],
        dtype=float,
    )
    hi = np.array(
        [
            float(row["mean_auc"])
            if row["ci_high"] == ""
            else float(row["ci_high"])
            for row in block
        ],
        dtype=float,
    )
    return x, y, lo, hi


def _style_panel(ax: plt.Axes, title: str, xlabel: str) -> None:
    """Chance line at 0.5, y axis starting below chance so the line is visible."""
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Conditioned AUC")
    ax.set_ylim(0.45, 1.0)
    ax.grid(True, alpha=0.3)


def plot_robustness(summary: list[dict[str, object]], path: Path) -> None:
    """Two observation rows, eps and overlap columns at K=160 and K=640."""
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 7.2), sharey=True)
    for row_i, obs in enumerate(OBS_ORDER):
        for col_i, (factor, K, xlabel) in enumerate(
            (
                ("kc_error", 160, "KC-code error ε"),
                ("kc_error", 640, "KC-code error ε"),
                ("overlap", 160, "Achieved KC overlap"),
                ("overlap", 640, "Achieved KC overlap"),
            )
        ):
            ax = axes[row_i, col_i]
            title = f"{OBS_TITLES[obs]}, K={K}"
            _style_panel(ax, title, xlabel)
            for decoder in DECODER_ORDER:
                color, linestyle = DECODER_STYLE[decoder]
                x, y, lo, hi = _series(summary, factor, obs, decoder, K)
                if x.size == 0:
                    continue
                yerr = np.vstack([y - lo, hi - y])
                ax.errorbar(
                    x,
                    y,
                    yerr=yerr,
                    color=color,
                    linestyle=linestyle,
                    marker="o",
                    markersize=4,
                    capsize=3,
                    linewidth=1.5,
                )
            if factor == "kc_error":
                ax.set_xticks([0.0, 0.05, 0.10, 0.20])
    handles = [
        Line2D(
            [0],
            [0],
            color=DECODER_STYLE[name][0],
            linestyle=DECODER_STYLE[name][1],
            marker="o",
            markersize=4,
            label=DECODER_LABELS[name],
        )
        for name in DECODER_ORDER
    ]
    handles.append(
        Line2D(
            [0], [0], color="gray", linestyle=":", linewidth=1, label="Chance (0.5)"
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
    fig.subplots_adjust(bottom=0.18)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    """Overwrite a CSV with the summary rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Write the Figure 18 summary table and robustness figure."""
    rows = load_rows(AUC_CSV)
    summary = summarize(rows)
    write_csv(SUMMARY_CSV, summary, SUMMARY_FIELDS)
    plot_robustness(summary, FIGURE_PNG)
    print(f"Wrote {SUMMARY_CSV}")
    print(f"Wrote {FIGURE_PNG}")


if __name__ == "__main__":
    main()
