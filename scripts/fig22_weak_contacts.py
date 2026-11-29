"""Figure 22: why the decoder without pre-learning sizes needs a large visible shrink.

Biologically: the real Kenyon-cell contacts onto MBON11 (γ1pedc) form a tight
bulk (typically 8 to 30 synapses) plus a separate pile of single-synapse
contacts, far more than a smooth lognormal curve with the same mean and
spread allows. A decoder that models starting sizes as lognormal explains
that pile as learning: a contact of 1 synapse next to a typical 13 looks like
a synapse that one memory shrank to about a tenth of its size. So it fits a
visible step near 0.12 whatever the truth, and a memory that shrinks synapses
less than that looks like no memory at all.

No new simulation. Panel (a) uses the hemibrain counts in data/; panels (b)
and (c) re-plot results/check_weak_contact_tail.csv (10 flies of Figure 19c,
one memory in γ1pedc, real vs lognormal-redrawn starting sizes; written by
scripts/check_weak_contact_tail.py).

Usage:  python scripts/fig22_weak_contacts.py
Writes: figures/fig22_weak_contacts.png
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import norm

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

CHECK_CSV = REPO_ROOT / "results" / "check_weak_contact_tail.csv"
OUT_PNG = REPO_ROOT / "figures" / "fig22_weak_contacts.png"

REAL_COLOR = "#257de0"  # categorical slot 1 (blue): real hemibrain sizes
SMOOTH_COLOR = "#f47230"  # categorical slot 2 (orange): lognormal-redrawn sizes
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"


def mbon11_counts() -> np.ndarray:
    """Synapse counts of every Kenyon cell that contacts MBON11 (γ1pedc).

    Biologically: the pre-learning sizes the decoder must model, exactly as
    the Figure 19c decoder sees them (W0 summed over MBON11's cells).
    """
    import fig19b_real_odors as f19b

    _J, W0, _glom, _p, _names = f19b.load_circuit("degree")
    _n, _comp, _ppl1, mbon11 = f19b.mbon_channel_table(f19b.MBON_NPZ)
    row = np.asarray(W0[mbon11], dtype=float)
    return row[row > 0]


def tail_summary(counts: np.ndarray) -> dict[str, float]:
    """Real counts against a lognormal with the same log-mean and log-sd.

    Biologically: how many single-synapse contacts real wiring has, and how
    many a smooth curve of the same typical size and spread would predict.
    """
    lw = np.log(counts)
    mu, sd = float(lw.mean()), float(lw.std())
    expected_single = len(counts) * float(norm.cdf((np.log(1.5) - mu) / sd))
    return {
        "contacts": float(len(counts)),
        "median": float(np.median(counts)),
        "single": float((counts < 1.5).sum()),
        "one_to_four": float((counts < 4.5).sum()),
        "expected_single": expected_single,
        "log_mean": mu,
        "log_sd": sd,
    }


def check_cells(path: Path = CHECK_CSV) -> dict[str, list[tuple[float, float, float, int]]]:
    """Per variant: (visible shrink, median fitted step, flies named, flies).

    Biologically: for each starting-size variant, what step the decoder
    believed one memory leaves, and in how many of the 10 flies it named the
    trained odor out of 32.
    """
    groups: dict[tuple[str, float], list[dict[str, str]]] = defaultdict(list)
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            shrink = round(1.0 - float(row["true_r"]), 2)
            groups[(row["variant"], shrink)].append(row)
    out: dict[str, list[tuple[float, float, float, int]]] = defaultdict(list)
    for (variant, shrink), rows in sorted(groups.items(), key=lambda kv: kv[0][1]):
        r_hat = float(np.median([float(r["r_hat"]) for r in rows]))
        named = float(sum(float(r["correct_credit"]) for r in rows))
        out[variant].append((shrink, r_hat, named, len(rows)))
    return dict(out)


def make_figure(counts: np.ndarray, cells: dict, out_path: Path = OUT_PNG) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = tail_summary(counts)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.35, 1, 1]})
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(INK_2)
        ax.tick_params(colors=INK_2, labelcolor=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)

    # (a) real sizes vs the smooth curve the decoder assumes
    ax = axes[0]
    edges = np.array([0.5, 1.5, 2.5, 3.5, 4.5, 6.5, 9.5, 13.5, 20.5, 30.5, 45.5, 70.5, 110.5])
    hist, _ = np.histogram(counts, edges)
    widths = np.diff(np.log(edges))
    centers = np.exp(0.5 * (np.log(edges[:-1]) + np.log(edges[1:])))
    ax.bar(edges[:-1], hist, width=np.diff(edges), align="edge", color=REAL_COLOR,
           edgecolor="white", linewidth=1.5, label="Real hemibrain counts")
    expected = len(counts) * np.diff(norm.cdf((np.log(edges) - s["log_mean"]) / s["log_sd"]))
    ax.plot(centers, expected, color=SMOOTH_COLOR, linewidth=2.2, marker="o", markersize=6,
            label="Smooth (lognormal) curve, same mean and spread")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
    ax.set_xlabel("Synapses per Kenyon-cell contact (starting size)", color=INK)
    ax.set_ylabel("Number of contacts onto MBON11", color=INK)
    ax.set_title("(a) Real starting sizes: a tight bulk plus a pile at 1", color=INK, loc="left", fontsize=11)
    ax.annotate(f"{int(s['single'])} single-synapse contacts\n(smooth curve expects ~{s['expected_single']:.0f})",
                xy=(1.0, s["single"]), xytext=(1.25, s["single"] + 190), color=INK, fontsize=9,
                arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 0.8})
    ax.annotate(f"typical contact: {s['median']:.0f} synapses",
                xy=(s["median"], hist.max()), xytext=(22, hist.max() + 25), color=INK, fontsize=9,
                arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 0.8})
    ax.set_ylim(0, hist.max() * 1.35)
    ax.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=INK)

    # (b) fitted step against the true step
    ax = axes[1]
    for variant, color, label in (("real", REAL_COLOR, "Real starting sizes"),
                                  ("lognormal", SMOOTH_COLOR, "Smooth (redrawn) starting sizes")):
        rows = cells[variant]
        x = [100 * r[0] for r in rows]
        y = [r[1] for r in rows]
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=8,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
    xs = np.array([0, 37, 60, 68, 90])
    ax.plot(xs, 1 - xs / 100, color=INK_2, linestyle="--", linewidth=1.2, label="True step")
    ax.set_xlabel("True visible shrink per memory (%)", color=INK)
    ax.set_ylabel("Step the decoder fitted (share of size kept)", color=INK)
    ax.set_title("(b) With real sizes the fitted step is stuck near 0.12", color=INK, loc="left", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([0, 37, 60, 68, 90])
    ax.annotate("same step even when\nnothing is visible", xy=(0, 0.116), xytext=(4, 0.24),
                color=INK, fontsize=9, arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 0.8})
    ax.legend(frameon=False, loc="upper right", fontsize=9, labelcolor=INK)

    # (c) flies named out of 10 (shrink levels as evenly spaced categories)
    ax = axes[2]
    levels = [r[0] for r in cells["real"]]
    pos = np.arange(len(levels))
    off = {"real": -0.19, "lognormal": 0.19}
    for variant, color, label in (("real", REAL_COLOR, "Real starting sizes"),
                                  ("lognormal", SMOOTH_COLOR, "Smooth (redrawn) starting sizes")):
        y = [r[2] for r in cells[variant]]
        x = pos + off[variant]
        ax.bar(x, y, width=0.36, color=color, edgecolor="white", linewidth=1.5, label=label)
        for xi, yi in zip(x, y):
            ax.text(xi, yi + 0.2, f"{yi:.0f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.axhline(10 / 32, color=INK_2, linestyle=":", linewidth=1.2, label="Guessing (1 in 32)")
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{100 * v:.0f}" for v in levels])
    ax.set_xlabel("True visible shrink per memory (%)", color=INK)
    ax.set_ylabel("Flies whose odor was named (of 10)", color=INK)
    ax.set_title("(c) Same flies: 2 of 10 vs 10 of 10 at 60%", color=INK, loc="left", fontsize=11)
    ax.set_ylim(0, 14)
    ax.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=INK)

    fig.suptitle("Without pre-learning sizes, the decoder reads naturally tiny contacts as learning "
                 "(γ1pedc / MBON11, one memory, real odors, noisy sizes)", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    counts = mbon11_counts()
    s = tail_summary(counts)
    cells = check_cells()
    print(f"MBON11: {int(s['contacts'])} contacts, median {s['median']:.0f} synapses, "
          f"{int(s['single'])} single-synapse (lognormal expects {s['expected_single']:.1f}), "
          f"{int(s['one_to_four'])} with 1-4")
    for variant, rows in cells.items():
        for shrink, r_hat, named, n in rows:
            print(f"  {variant:9s} shrink {100 * shrink:3.0f}%  fitted step {r_hat:.3f}  named {named:.0f}/{n}")
    print(f"wrote {make_figure(counts, cells)}")


if __name__ == "__main__":
    main()
