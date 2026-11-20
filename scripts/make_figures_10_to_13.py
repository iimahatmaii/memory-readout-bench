"""Draw Figures 10–13 from saved summary CSVs (no new experiments).

Reads results/fig10–fig13 summary tables and writes PNGs under figures/.
Matches the Figure 9 look: log-K axes where appropriate, CI error bars,
Chance (0.5) line, conditioned AUC on the y axis.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

COLOR_FRACTIONAL = "C0"  # blue
COLOR_BINOMIAL = "C1"  # orange

FIG12_COND_ORDER = ("s0", "bin", "s0.5", "s1", "s2")
FIG12_COND_LABELS = {
    "s0": "exact",
    "bin": "labels only",
    "s0.5": "half noise",
    "s1": "full noise",
    "s2": "double noise",
}
FIG13_MICRO_ORDER = ("s0", "s1")
FIG13_MICRO_LABELS = {
    "s0": "Exact readout",
    "s1": "Full-noise readout",
}
FIG13_BASELINE_ORDER = ("b0", "i0.25", "i0.5", "i1.0", "med")
FIG13_BASELINE_LABELS = {
    "b0": "exact",
    "i0.25": "reference σ=0.25",
    "i0.5": "reference σ=0.5",
    "i1.0": "reference σ=1.0",
    "med": "no reference",
}
K_MARKERS = {80: "o", 160: "s", 320: "^", 640: "D"}


def load_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Load a results CSV and return (fieldnames, rows)."""
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no header")
        rows = list(reader)
    return list(reader.fieldnames), rows


def print_headers(results_dir: Path) -> None:
    """Print the header of each CSV used by this script."""
    names = [
        "fig10_summary.csv",
        "fig10_by_channel.csv",
        "fig11_summary.csv",
        "fig11_paired.csv",
        "fig11_by_channel.csv",
        "fig12_summary.csv",
        "fig12_by_channel.csv",
        "fig13_summary.csv",
        "fig13_by_channel.csv",
    ]
    for name in names:
        path = results_dir / name
        if not path.is_file():
            print(f"{name}: MISSING", flush=True)
            continue
        fields, _ = load_csv(path)
        print(f"{name}: {','.join(fields)}", flush=True)


def _f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def _i(row: dict[str, str], key: str) -> int:
    return int(row[key])


def ci_err(mean: float, low: float, high: float) -> list[list[float]]:
    """ asymmetric error bars as [[below], [above]] for errorbar."""
    return [[mean - low], [high - mean]]


def style_auc_axis(ax: plt.Axes, title: str, xlabel: str, log_x: bool = True) -> None:
    """Apply the Figure 9-like AUC axis style (zoom to 0.45–1.0)."""
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1, label="Chance (0.5)")
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Conditioned AUC")
    ax.set_title(title)
    ax.set_ylim(0.45, 1.0)
    ax.grid(True, which="both", alpha=0.3)


def fig10_unique_k_summary(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """One summary row per K (fig10_summary repeats mean/CI on every seed)."""
    by_k: dict[int, dict[str, str]] = {}
    for row in rows:
        by_k[_i(row, "K")] = row
    return [by_k[k] for k in sorted(by_k)]


def plot_fig10(results_dir: Path, out_path: Path) -> None:
    """Figure 10: fractional-drop AUC vs K, and coverage scatter."""
    _, summary = load_csv(results_dir / "fig10_summary.csv")
    _, by_ch = load_csv(results_dir / "fig10_by_channel.csv")
    summary = fig10_unique_k_summary(summary)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5))

    ks = np.array([_i(r, "K") for r in summary], dtype=float)
    means = np.array([_f(r, "mean_auc") for r in summary])
    lows = np.array([_f(r, "ci_low") for r in summary])
    highs = np.array([_f(r, "ci_high") for r in summary])
    yerr = np.vstack([means - lows, highs - means])
    axes[0].errorbar(
        ks,
        means,
        yerr=yerr,
        marker="o",
        color=COLOR_FRACTIONAL,
        capsize=3,
        label="Fractional drop",
    )
    style_auc_axis(
        axes[0],
        "(a) Candidate-odor AUC (real KC→MBON)",
        "Number of memories K",
    )
    axes[0].legend(fontsize=8)

    ax = axes[1]
    for K, color, marker in ((160, "C2", "o"), (640, "C3", "s")):
        pts = [r for r in by_ch if _i(r, "K") == K and r["channel_auc"] != ""]
        if not pts:
            continue
        cov = np.array([_f(r, "coverage") for r in pts])
        auc = np.array([_f(r, "channel_auc") for r in pts])
        rho = _f(pts[0], "spearman_r")
        ax.scatter(
            cov,
            auc,
            s=28,
            alpha=0.85,
            color=color,
            marker=marker,
            label=f"K={K}, Spearman r={rho:.2f}",
        )
    ax.set_xlabel("Channel coverage (fraction of KCs contacted)")
    ax.set_ylabel("Per-channel conditioned AUC")
    ax.set_title("(b) Per-channel AUC vs coverage")
    ax.set_ylim(0.4, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("Figure 10: Real KC→MBON channels", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig11(results_dir: Path, out_path: Path) -> None:
    """Figure 11: both decoders, paired gap, coverage scatter."""
    _, summary = load_csv(results_dir / "fig11_summary.csv")
    _, paired = load_csv(results_dir / "fig11_paired.csv")
    _, by_ch = load_csv(results_dir / "fig11_by_channel.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3))

    for decoder, color, label in (
        ("fractional", COLOR_FRACTIONAL, "Fractional drop"),
        ("binomial", COLOR_BINOMIAL, "Binomial tail"),
    ):
        rows = sorted(
            (r for r in summary if r["decoder"] == decoder),
            key=lambda r: _i(r, "K"),
        )
        ks = np.array([_i(r, "K") for r in rows], dtype=float)
        means = np.array([_f(r, "mean_auc") for r in rows])
        lows = np.array([_f(r, "ci_low") for r in rows])
        highs = np.array([_f(r, "ci_high") for r in rows])
        yerr = np.vstack([means - lows, highs - means])
        axes[0].errorbar(
            ks, means, yerr=yerr, marker="o", color=color, capsize=3, label=label
        )
    style_auc_axis(axes[0], "(a) AUC by decoder", "Number of memories K")
    axes[0].legend(fontsize=8)

    paired_sorted = sorted(paired, key=lambda r: _i(r, "K"))
    ks = np.array([_i(r, "K") for r in paired_sorted], dtype=float)
    means = np.array([_f(r, "mean_diff") for r in paired_sorted])
    lows = np.array([_f(r, "ci_low") for r in paired_sorted])
    highs = np.array([_f(r, "ci_high") for r in paired_sorted])
    yerr = np.vstack([means - lows, highs - means])
    axes[1].errorbar(
        ks,
        means,
        yerr=yerr,
        marker="o",
        color="C2",
        capsize=3,
        label="Binomial − fractional",
    )
    axes[1].axhline(0.0, color="gray", linestyle="--", linewidth=1)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Number of memories K")
    axes[1].set_ylabel("Paired AUC difference")
    axes[1].set_title("(b) Binomial minus fractional")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=8)

    ax = axes[2]
    for decoder, color, alpha, label_prefix in (
        ("fractional", COLOR_FRACTIONAL, 0.35, "Fractional"),
        ("binomial", COLOR_BINOMIAL, 0.9, "Binomial"),
    ):
        pts = [
            r
            for r in by_ch
            if _i(r, "K") == 320
            and r["decoder"] == decoder
            and r["channel_auc"] != ""
        ]
        if not pts:
            continue
        cov = np.array([_f(r, "coverage") for r in pts])
        auc = np.array([_f(r, "channel_auc") for r in pts])
        rho = _f(pts[0], "spearman_r")
        ax.scatter(
            cov,
            auc,
            s=28,
            alpha=alpha,
            color=color,
            label=f"{label_prefix}, Spearman r={rho:.2f}",
        )
    ax.set_xlabel("Channel coverage (fraction of KCs contacted)")
    ax.set_ylabel("Per-channel conditioned AUC")
    ax.set_title("(c) Per-channel AUC vs coverage at K=320")
    ax.set_ylim(0.4, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("Figure 11: Binomial-tail vs fractional-drop decoder", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig12(results_dir: Path, out_path: Path) -> None:
    """Figure 12: noise conditions on the x axis, one line per K."""
    _, summary = load_csv(results_dir / "fig12_summary.csv")
    k_values = sorted({_i(r, "K") for r in summary})
    x = np.arange(len(FIG12_COND_ORDER), dtype=float)
    xlabels = [FIG12_COND_LABELS[c] for c in FIG12_COND_ORDER]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), sharey=True)
    for ax, decoder, title in (
        (axes[0], "fractional", "Fractional drop"),
        (axes[1], "binomial", "Binomial tail"),
    ):
        color = COLOR_FRACTIONAL if decoder == "fractional" else COLOR_BINOMIAL
        for K in k_values:
            means = []
            lows = []
            highs = []
            for cond in FIG12_COND_ORDER:
                row = next(
                    (
                        r
                        for r in summary
                        if r["cond"] == cond
                        and r["decoder"] == decoder
                        and _i(r, "K") == K
                    ),
                    None,
                )
                if row is None:
                    means.append(np.nan)
                    lows.append(np.nan)
                    highs.append(np.nan)
                else:
                    means.append(_f(row, "mean_auc"))
                    lows.append(_f(row, "ci_low"))
                    highs.append(_f(row, "ci_high"))
            means_a = np.asarray(means, dtype=float)
            yerr = np.vstack([means_a - np.asarray(lows), np.asarray(highs) - means_a])
            ax.errorbar(
                x,
                means_a,
                yerr=yerr,
                marker=K_MARKERS.get(K, "o"),
                capsize=3,
                color=color,
                alpha=0.35 + 0.15 * k_values.index(K),
                label=f"K={K}",
            )
        ax.axhline(0.5, color="gray", linestyle=":", linewidth=1, label="Chance (0.5)")
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, rotation=20, ha="right")
        ax.set_xlabel("Measurement condition")
        ax.set_ylabel("Conditioned AUC")
        ax.set_title(title)
        ax.set_ylim(0.45, 1.0)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Figure 12: Noisy KC→MBON readout", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig13(results_dir: Path, out_path: Path) -> None:
    """Figure 13: 2×2 grid of microscope × decoder over baseline conditions."""
    _, summary = load_csv(results_dir / "fig13_summary.csv")
    k_values = sorted({_i(r, "K") for r in summary})
    x = np.arange(len(FIG13_BASELINE_ORDER), dtype=float)
    xlabels = [FIG13_BASELINE_LABELS[b] for b in FIG13_BASELINE_ORDER]

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0), sharex=True, sharey=True)
    for i, micro in enumerate(FIG13_MICRO_ORDER):
        for j, decoder in enumerate(("fractional", "binomial")):
            ax = axes[i, j]
            color = COLOR_FRACTIONAL if decoder == "fractional" else COLOR_BINOMIAL
            for K in k_values:
                means = []
                lows = []
                highs = []
                for baseline in FIG13_BASELINE_ORDER:
                    row = next(
                        (
                            r
                            for r in summary
                            if r["micro"] == micro
                            and r["baseline"] == baseline
                            and r["decoder"] == decoder
                            and _i(r, "K") == K
                        ),
                        None,
                    )
                    if row is None:
                        means.append(np.nan)
                        lows.append(np.nan)
                        highs.append(np.nan)
                    else:
                        means.append(_f(row, "mean_auc"))
                        lows.append(_f(row, "ci_low"))
                        highs.append(_f(row, "ci_high"))
                means_a = np.asarray(means, dtype=float)
                yerr = np.vstack(
                    [means_a - np.asarray(lows), np.asarray(highs) - means_a]
                )
                ax.errorbar(
                    x,
                    means_a,
                    yerr=yerr,
                    marker=K_MARKERS.get(K, "o"),
                    capsize=3,
                    color=color,
                    alpha=0.35 + 0.15 * k_values.index(K),
                    label=f"K={K}",
                )
            ax.axhline(
                0.5, color="gray", linestyle=":", linewidth=1, label="Chance (0.5)"
            )
            ax.set_xticks(x)
            ax.set_xticklabels(xlabels, rotation=25, ha="right")
            ax.set_ylim(0.45, 1.0)
            ax.grid(True, axis="y", alpha=0.3)
            dec_title = (
                "Fractional drop" if decoder == "fractional" else "Binomial tail"
            )
            ax.set_title(f"{FIG13_MICRO_LABELS[micro]} — {dec_title}")
            if i == 1:
                ax.set_xlabel("Baseline given to the decoder")
            if j == 0:
                ax.set_ylabel("Conditioned AUC")
            ax.legend(fontsize=8)

    fig.suptitle("Figure 13: Unknown starting weights", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse output and results directories."""
    parser = argparse.ArgumentParser(
        description="Draw Figures 10–13 from saved summary CSVs."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "figures",
        help="directory for PNG outputs (default: figures)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results",
        help="directory with summary CSVs (default: results)",
    )
    return parser.parse_args(sys.argv[1:] if argv is None else argv)


def main(argv: list[str] | None = None) -> None:
    """Print CSV headers, then write the four figure PNGs."""
    args = parse_args(argv)
    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    print_headers(results_dir)

    outputs = [
        ("fig10_real_kc_mbon.png", plot_fig10),
        ("fig11_binomial_decoder.png", plot_fig11),
        ("fig12_noisy_readout.png", plot_fig12),
        ("fig13_unknown_baseline.png", plot_fig13),
    ]
    for name, plotter in outputs:
        path = out_dir / name
        plotter(results_dir, path)
        print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
