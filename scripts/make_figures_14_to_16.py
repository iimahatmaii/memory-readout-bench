"""Draw Figures 14–17 from saved summary CSVs (no new experiments).

Reads results/fig14–fig17 summary tables and writes PNGs under figures/.
Matches Figures 10–13: CI error bars, Chance (0.5) line, conditioned AUC
on the y axis. Figures 14–16 use log-K; Figure 17 uses visibility v.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parents[1]

COLOR_FRACTIONAL = "C0"  # blue
COLOR_BINOMIAL = "C1"  # orange
COLOR_LIKELIHOOD = "C2"  # green
COLOR_L15 = "C3"  # red
COLOR_L16_FIT = "C4"  # purple
COLOR_L16_REF = "C5"  # brown
COLOR_BINOMIAL_B0 = "0.45"  # grey reference

ETA_COLORS = {0.6: "C0", 0.8: "C1", 0.95: "C2"}
K_TICKS = (80, 160, 320, 640)
V_TICKS = (0.0, 0.25, 0.5, 0.75, 1.0)
OBS_ORDER = ("continuous_s0", "labels_s0", "labels_s1", "labels_s2")
OBS_TITLES = {
    "continuous_s0": "Exact weights, no noise",
    "labels_s0": "Weakened/not labels, no noise",
    "labels_s1": "Labels, typical noise",
    "labels_s2": "Labels, heavy noise",
}


def load_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Load a results CSV and return (fieldnames, rows)."""
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no header")
        rows = list(reader)
    return list(reader.fieldnames), rows


def _f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def _i(row: dict[str, str], key: str) -> int:
    return int(row[key])


def style_auc_axis(ax: plt.Axes, title: str, xlabel: str = "Number of memories K") -> None:
    """Apply the shared AUC vs K style (log K, chance line, 0.5–1.0)."""
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(mticker.FixedLocator(list(K_TICKS)))
    ax.xaxis.set_major_formatter(mticker.FixedFormatter([str(k) for k in K_TICKS]))
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Conditioned AUC")
    ax.set_title(title)
    ax.set_ylim(0.5, 1.0)
    ax.grid(True, which="both", alpha=0.3)


def require_series(
    rows: list[dict[str, str]],
    *,
    filters: dict[str, str | float | int],
    label: str,
) -> list[dict[str, str]]:
    """Return rows matching filters sorted by K; raise if any K tick is missing."""
    matched = []
    for row in rows:
        ok = True
        for key, want in filters.items():
            got = row[key]
            if isinstance(want, float):
                if abs(float(got) - want) > 1e-12:
                    ok = False
                    break
            elif isinstance(want, int) and key != "K":
                if int(float(got)) != want:
                    ok = False
                    break
            else:
                if got != str(want):
                    ok = False
                    break
        if ok:
            matched.append(row)
    by_k = {_i(r, "K"): r for r in matched}
    missing = [k for k in K_TICKS if k not in by_k]
    if missing:
        raise ValueError(f"missing data for {label}: K={missing}; filters={filters}")
    return [by_k[k] for k in K_TICKS]


def plot_errorbar_series(
    ax: plt.Axes,
    series: list[dict[str, str]],
    *,
    color: str,
    linestyle: str,
    label: str | None,
    linewidth: float = 1.5,
    marker: str = "o",
) -> None:
    """Plot mean AUC vs K with 95% CI error bars."""
    ks = np.array([_i(r, "K") for r in series], dtype=float)
    means = np.array([_f(r, "mean_auc") for r in series])
    lows = np.array([_f(r, "ci_low") for r in series])
    highs = np.array([_f(r, "ci_high") for r in series])
    yerr = np.vstack([means - lows, highs - means])
    ax.errorbar(
        ks,
        means,
        yerr=yerr,
        color=color,
        linestyle=linestyle,
        marker=marker,
        linewidth=linewidth,
        capsize=3,
        label=label,
    )


def shared_legend(fig: plt.Figure, handles: list, ncol: int, bottom: float = 0.12) -> None:
    """Place one shared legend below the figure panels."""
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=ncol,
        fontsize=8,
        frameon=True,
    )
    fig.tight_layout(rect=(0, bottom, 1, 0.93))


def plot_fig14(results_dir: Path, out_path: Path) -> None:
    """Figure 14: stacking / depression strength, two side-by-side panels."""
    _, summary = load_csv(results_dir / "fig14_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True)

    # (a) Fractional, exact baseline: color=eta, solid=continuous, dashed=labels
    for eta, color in ETA_COLORS.items():
        for readout, ls in (("continuous", "-"), ("labels", "--")):
            series = require_series(
                summary,
                filters={
                    "eta": float(eta),
                    "readout": readout,
                    "baseline": "b0",
                    "decoder": "fractional",
                },
                label=f"fig14 (a) fractional b0 eta={eta} {readout}",
            )
            plot_errorbar_series(
                axes[0],
                series,
                color=color,
                linestyle=ls,
                label=None,
            )
    style_auc_axis(axes[0], "(a) Fractional decoder, exact baseline")
    axes[0].legend(
        handles=[
            Line2D([0], [0], color="black", lw=2, linestyle="-", label="exact weights"),
            Line2D([0], [0], color="black", lw=2, linestyle="--", label="labels only"),
        ],
        fontsize=8,
        loc="best",
    )

    # (b) Continuous, exact baseline: solid=fractional, dashed=binomial, color=eta
    for eta, color in ETA_COLORS.items():
        for decoder, ls in (("fractional", "-"), ("binomial", "--")):
            series = require_series(
                summary,
                filters={
                    "eta": float(eta),
                    "readout": "continuous",
                    "baseline": "b0",
                    "decoder": decoder,
                },
                label=f"fig14 (b) continuous b0 eta={eta} {decoder}",
            )
            plot_errorbar_series(
                axes[1],
                series,
                color=color,
                linestyle=ls,
                label=None,
            )
    style_auc_axis(axes[1], "(b) Continuous readout, exact baseline")
    axes[1].legend(
        handles=[
            Line2D([0], [0], color="black", lw=2, linestyle="-", label="fractional"),
            Line2D([0], [0], color="black", lw=2, linestyle="--", label="binomial"),
        ],
        fontsize=8,
        loc="best",
    )

    handles = [
        Line2D([0], [0], color=color, lw=2, label=f"eta = {eta}")
        for eta, color in ETA_COLORS.items()
    ]
    handles.append(
        Line2D([0], [0], color="gray", lw=1, linestyle=":", label="Chance (0.5)")
    )
    fig.suptitle(
        "Figure 14: Repeated weakening (stacking) and depression strength",
        fontsize=12,
    )
    shared_legend(fig, handles, ncol=4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig15(results_dir: Path, out_path: Path) -> None:
    """Figure 15: likelihood vs fractional/binomial at eta=0.8, exact baseline."""
    _, summary = load_csv(results_dir / "fig15_summary.csv")
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.2), sharey=True)

    series_specs = (
        ("fractional", COLOR_FRACTIONAL, "-", "fractional"),
        ("binomial", COLOR_BINOMIAL, "-", "binomial"),
        ("likelihood_oracle", COLOR_LIKELIHOOD, "-", "likelihood (Fig 15)"),
    )

    for ax, obs in zip(axes, OBS_ORDER):
        for decoder, color, ls, _label in series_specs:
            series = require_series(
                summary,
                filters={
                    "eta": 0.8,
                    "obs": obs,
                    "baseline": "b0",
                    "decoder": decoder,
                },
                label=f"fig15 {obs} {decoder} b0 eta=0.8",
            )
            plot_errorbar_series(ax, series, color=color, linestyle=ls, label=None)
        style_auc_axis(ax, OBS_TITLES[obs])

    handles = [
        Line2D([0], [0], color=COLOR_FRACTIONAL, lw=2, label="fractional"),
        Line2D([0], [0], color=COLOR_BINOMIAL, lw=2, label="binomial"),
        Line2D([0], [0], color=COLOR_LIKELIHOOD, lw=2, label="likelihood (Fig 15)"),
        Line2D([0], [0], color="gray", lw=1, linestyle=":", label="Chance (0.5)"),
    ]
    fig.suptitle(
        "Figure 15: A decoder built from the rules of learning (eta = 0.8, exact baseline)",
        fontsize=12,
    )
    shared_legend(fig, handles, ncol=4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


FIG16_SERIES = (
    ("fractional", "med", COLOR_FRACTIONAL, "-", 1.5, "fractional (median baseline)"),
    ("binomial", "med", COLOR_BINOMIAL, "-", 1.5, "binomial (median baseline)"),
    ("L15", "med", COLOR_L15, "-", 1.5, "likelihood, Fig 15 (median baseline)"),
    (
        "L16_full",
        "prior_fit",
        COLOR_L16_FIT,
        "-",
        1.5,
        "likelihood + baseline model + firing rates (fitted)",
    ),
    (
        "L16_full",
        "prior_ref",
        COLOR_L16_REF,
        "-",
        1.5,
        "same, told this fly's lognormal parameters",
    ),
    (
        "binomial",
        "b0",
        COLOR_BINOMIAL_B0,
        "--",
        1.0,
        "binomial with exact baseline (reference line)",
    ),
)


def _plot_fig16_panel(
    ax: plt.Axes,
    summary: list[dict[str, str]],
    *,
    eta: float,
    obs: str,
    title: str,
) -> None:
    """Draw one fig16 panel; raise if any required series is incomplete."""
    for decoder, baseline, color, ls, lw, label in FIG16_SERIES:
        series = require_series(
            summary,
            filters={
                "eta": float(eta),
                "obs": obs,
                "baseline": baseline,
                "decoder": decoder,
            },
            label=f"fig16 {obs} eta={eta} {decoder}/{baseline} ({label})",
        )
        plot_errorbar_series(
            ax,
            series,
            color=color,
            linestyle=ls,
            label=None,
            linewidth=lw,
        )
    style_auc_axis(ax, title)


def fig16_legend_handles() -> list[Line2D]:
    """Shared legend handles for both Figure 16 PNGs."""
    handles = [
        Line2D([0], [0], color=color, lw=lw, linestyle=ls, label=label)
        for _dec, _base, color, ls, lw, label in FIG16_SERIES
    ]
    handles.append(
        Line2D([0], [0], color="gray", lw=1, linestyle=":", label="Chance (0.5)")
    )
    return handles


def plot_fig16(results_dir: Path, out_path: Path) -> None:
    """Figure 16: no starting weights, eta=0.8, four observation panels."""
    _, summary = load_csv(results_dir / "fig16_summary.csv")
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.4), sharey=True)
    for ax, obs in zip(axes, OBS_ORDER):
        _plot_fig16_panel(ax, summary, eta=0.8, obs=obs, title=OBS_TITLES[obs])
    fig.suptitle(
        "Figure 16: Reading memories without the starting weights (eta = 0.8)",
        fontsize=12,
    )
    shared_legend(fig, fig16_legend_handles(), ncol=3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_fig16_eta(results_dir: Path, out_path: Path) -> None:
    """Figure 16 eta sweep: labels s0 only, one panel per eta."""
    _, summary = load_csv(results_dir / "fig16_summary.csv")
    eta_titles = (
        (0.6, "Weak depression (eta = 0.6)"),
        (0.8, "eta = 0.8"),
        (0.95, "Strong depression (eta = 0.95)"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), sharey=True)
    for ax, (eta, title) in zip(axes, eta_titles):
        _plot_fig16_panel(
            ax,
            summary,
            eta=eta,
            obs="labels_s0",
            title=title,
        )
    fig.suptitle(
        "Figure 16b: Without the starting weights, by depression strength (labels, no noise)",
        fontsize=12,
    )
    shared_legend(fig, fig16_legend_handles(), ncol=3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


FIG17_SHARED = (
    (
        "model",
        "continuous_exact",
        "b0",
        COLOR_LIKELIHOOD,
        "-",
        1.5,
        "Model, exact sizes, known baseline",
    ),
    (
        "model",
        "continuous_noisy",
        "b0",
        COLOR_FRACTIONAL,
        "-",
        1.5,
        "Model, noisy sizes, known baseline",
    ),
    (
        "model",
        "continuous_noisy",
        "prior_fit",
        COLOR_L16_FIT,
        "-",
        1.5,
        "Model, noisy sizes, unknown baseline",
    ),
    (
        "binomial",
        "continuous_noisy",
        "b0",
        COLOR_BINOMIAL_B0,
        "-",
        1.5,
        "Binomial, noisy sizes, known baseline",
    ),
)
FIG17_ORACLE = (
    (
        "oracle",
        "continuous_exact",
        "b0",
        COLOR_LIKELIHOOD,
        "--",
        1.5,
        "Oracle (told v), exact sizes, known baseline",
    ),
    (
        "oracle",
        "continuous_noisy",
        "prior_fit",
        COLOR_L16_FIT,
        "--",
        1.5,
        "Oracle (told v), noisy sizes, unknown baseline",
    ),
)


def require_v_series(
    rows: list[dict[str, str]],
    *,
    filters: dict[str, str | float | int],
    label: str,
) -> list[dict[str, str]]:
    """Return rows matching filters sorted by visibility; raise if a v is missing."""
    matched = []
    for row in rows:
        ok = True
        for key, want in filters.items():
            got = row[key]
            if isinstance(want, float):
                if abs(float(got) - want) > 1e-12:
                    ok = False
                    break
            elif isinstance(want, int) and key != "K":
                if int(float(got)) != want:
                    ok = False
                    break
            else:
                if got != str(want):
                    ok = False
                    break
        if ok:
            matched.append(row)
    by_v = {round(_f(r, "v"), 6): r for r in matched}
    missing = [v for v in V_TICKS if round(v, 6) not in by_v]
    if missing:
        raise ValueError(f"missing data for {label}: v={missing}; filters={filters}")
    return [by_v[round(v, 6)] for v in V_TICKS]


def plot_errorbar_vs_v(
    ax: plt.Axes,
    series: list[dict[str, str]],
    *,
    color: str,
    linestyle: str,
    label: str | None,
    linewidth: float = 1.5,
    marker: str = "o",
) -> None:
    """Plot mean AUC vs visibility with 95% CI error bars."""
    vs = np.array([_f(r, "v") for r in series], dtype=float)
    means = np.array([_f(r, "mean_auc") for r in series])
    lows = np.array([_f(r, "ci_low") for r in series])
    highs = np.array([_f(r, "ci_high") for r in series])
    yerr = np.vstack([means - lows, highs - means])
    ax.errorbar(
        vs,
        means,
        yerr=yerr,
        color=color,
        linestyle=linestyle,
        marker=marker,
        linewidth=linewidth,
        capsize=3,
        label=label,
    )


def style_visibility_axis(ax: plt.Axes, title: str) -> None:
    """AUC vs visibility: linear v, chance line, 0.5–1.0."""
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1)
    ax.set_xticks(list(V_TICKS))
    ax.set_xlabel("Visibility v")
    ax.set_ylabel("Conditioned AUC")
    ax.set_title(title)
    ax.set_ylim(0.5, 1.0)
    ax.set_xlim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)


def plot_fig17(results_dir: Path, out_path: Path) -> None:
    """Figure 17: how much of learning must be visible in EM, eta 0.6, K 160."""
    _, summary = load_csv(results_dir / "fig17_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True)
    panel_modes = (
        (axes[0], "graded", "Graded visibility", FIG17_SHARED),
        (axes[1], "all_or_none", "All-or-none visibility", FIG17_SHARED + FIG17_ORACLE),
    )
    for ax, mode, title, series_specs in panel_modes:
        for decoder, obs, baseline, color, ls, lw, label in series_specs:
            series = require_v_series(
                summary,
                filters={
                    "eta": 0.6,
                    "mode": mode,
                    "obs": obs,
                    "baseline": baseline,
                    "decoder": decoder,
                    "K": 160,
                },
                label=f"fig17 {mode} {decoder}/{baseline}/{obs} ({label})",
            )
            plot_errorbar_vs_v(
                ax,
                series,
                color=color,
                linestyle=ls,
                label=None,
                linewidth=lw,
            )
        style_visibility_axis(ax, title)

    handles = [
        Line2D([0], [0], color=color, lw=lw, linestyle=ls, label=label)
        for _dec, _obs, _base, color, ls, lw, label in FIG17_SHARED + FIG17_ORACLE
    ]
    handles.append(
        Line2D([0], [0], color="gray", lw=1, linestyle=":", label="Chance (0.5)")
    )
    fig.suptitle(
        "Figure 17: How visible must learning be in the microscope? (eta = 0.6, 160 memories)",
        fontsize=12,
    )
    shared_legend(fig, handles, ncol=2, bottom=0.20)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse output and results directories."""
    parser = argparse.ArgumentParser(
        description="Draw Figures 14–17 from saved summary CSVs."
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
    """Write the figure PNGs from saved CSVs."""
    args = parse_args(argv)
    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)

    outputs = [
        ("fig14_stacking.png", plot_fig14),
        ("fig15_likelihood.png", plot_fig15),
        ("fig16_no_baseline.png", plot_fig16),
        ("fig16_eta.png", plot_fig16_eta),
        ("fig17_visibility.png", plot_fig17),
    ]
    for name, plotter in outputs:
        path = out_dir / name
        plotter(results_dir, path)
        print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
