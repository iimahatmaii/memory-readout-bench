"""Summarize Figure 21 identification trials and draw P(correct) vs visibility.

Reads results/fig21_trials.csv. Writes results/fig21_summary.csv and
figures/fig21_told_step.png: rows eta 0.6 and 0.9, columns W0 known and
W0 unknown, P(correct) vs v, one line per (K, r_source), chance at 1/32,
right axis in bits.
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
TRIALS_CSV = REPO_ROOT / "results" / "fig21_trials.csv"
SUMMARY_CSV = REPO_ROOT / "results" / "fig21_summary.csv"
FIGURE_PNG = REPO_ROOT / "figures" / "fig21_told_step.png"

N_CHOICES = 32
CHANCE = 1.0 / float(N_CHOICES)
ETA_ORDER = (0.6, 0.9)
COLUMN_DECODERS = (
    ("model_b0", "W0 known"),
    ("model_prior_fit", "W0 unknown"),
)
K_ORDER = (1, 20, 160)
K_COLOR = {1: "C0", 20: "C1", 160: "C2"}
R_SOURCE_ORDER = ("fitted", "told_true", "told_physiology")
R_SOURCE_STYLE = {
    "fitted": "-",
    "told_true": "--",
    "told_physiology": ":",
}
R_SOURCE_LABELS = {
    "fitted": "fitted r",
    "told_true": "told true r",
    "told_physiology": "told 1−η",
}

SUMMARY_FIELDS = [
    "K",
    "eta",
    "v",
    "decoder",
    "r_source",
    "n_trials",
    "p_correct",
    "ci_low",
    "ci_high",
    "mean_rank",
    "bits",
    "flies_for_p001",
    "median_r_used",
]

_FIG20_SUMMARY = None
_FIG21 = None


def fig20_summary():
    """Cached Figure 20 summary module, for Wilson intervals and flies_for_p001."""
    global _FIG20_SUMMARY
    if _FIG20_SUMMARY is None:
        path = REPO_ROOT / "scripts" / "fig20_summary.py"
        spec = importlib.util.spec_from_file_location("fig20_summary_for_fig21", path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        _FIG20_SUMMARY = module
    return _FIG20_SUMMARY


def fig21():
    """Cached Figure 21 identification module, for the bits formula."""
    global _FIG21
    if _FIG21 is None:
        path = REPO_ROOT / "scripts" / "fig21_told_step.py"
        spec = importlib.util.spec_from_file_location("fig21_for_summary", path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        _FIG21 = module
    return _FIG21


def identification_bits(p: float, n: int = N_CHOICES) -> float:
    """Bits of a 1-of-n identification with success probability p.

    Biologically: naming one odor from a panel of 32 is worth 5 bits if
    always correct and 0 bits at chance. 0 * log 0 is defined as 0.
    """
    return fig20_summary().identification_bits(p, n)


def wilson_interval(
    k: float, n: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    """95% Wilson interval on the probability of naming the trained odor.

    Biologically: with a finite number of flies (and of trained odors per
    fly), P(correct) is estimated with noise. k may be fractional because
    ties at the top split credit. The interval is clipped to [0, 1].
    """
    return fig20_summary().wilson_interval(k, n, z)


def flies_for_p001(
    p_correct: float,
    n_choices: int = N_CHOICES,
    alpha: float = 0.001,
    n_max: int = 100,
) -> int | None:
    """Smallest number of flies for a 0.001-significant Experiment 01 result.

    Biologically: how many independently trained flies a 1-of-32 study would
    need so that the expected number of correct identifications would be
    unlikely under chance naming (1/32).
    """
    return fig20_summary().flies_for_p001(p_correct, n_choices, alpha, n_max)


def load_rows(path: Path) -> list[dict[str, str]]:
    """Load the per-trial Figure 21 identification table.

    Biologically: each row is one attempt to name a stored odor out of 32,
    with the visible step either fitted from the weights or told to the
    decoder.
    """
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def summarize(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """P(correct), Wilson interval, bits, flies for p<0.001, and median r.

    Biologically: pool every trained-odor trial of one load, depression
    strength, visibility, decoder, and told or fitted step. median_r_used
    is the per-hit factor the decoder actually scored with.
    """
    buckets: dict[
        tuple[int, float, float, str, str], list[tuple[float, float, float]]
    ] = {}
    for row in rows:
        key = (
            int(row["K"]),
            float(row["eta"]),
            float(row["v"]),
            row["decoder"],
            row["r_source"],
        )
        buckets.setdefault(key, []).append(
            (
                float(row["correct_credit"]),
                float(row["rank"]),
                float(row["r_used"]),
            )
        )
    out: list[dict[str, object]] = []
    for key in sorted(buckets):
        K, eta, v, decoder, r_source = key
        credits = np.array([c for c, _, _ in buckets[key]], dtype=float)
        ranks = np.array([r for _, r, _ in buckets[key]], dtype=float)
        r_used = np.array([u for _, _, u in buckets[key]], dtype=float)
        n = int(credits.size)
        p = float(credits.mean())
        lo, hi = wilson_interval(float(credits.sum()), n)
        n_flies = flies_for_p001(p)
        out.append(
            {
                "K": K,
                "eta": eta,
                "v": v,
                "decoder": decoder,
                "r_source": r_source,
                "n_trials": n,
                "p_correct": p,
                "ci_low": lo,
                "ci_high": hi,
                "mean_rank": float(ranks.mean()),
                "bits": identification_bits(p),
                "flies_for_p001": "" if n_flies is None else int(n_flies),
                "median_r_used": float(np.median(r_used)),
            }
        )
    return out


def _bits_forward(p: np.ndarray | float) -> np.ndarray:
    """Map P(correct) in [1/32, 1] to bits for the right-hand axis.

    Biologically: more correct names of the trained odor mean more
    information recovered from the connectome, from chance (0 bits) up to
    a perfect 5-bit 1-of-32 identification.
    """
    return fig20_summary()._bits_forward(p)


def _bits_inverse(b: np.ndarray | float) -> np.ndarray:
    """Invert bits to P(correct) on [1/32, 1] by binary search.

    Biologically: the bit axis is only defined above chance, where more
    correct names always mean more information.
    """
    return fig20_summary()._bits_inverse(b)


def _series(
    summary: list[dict[str, object]],
    eta: float,
    decoder: str,
    K: int,
    r_source: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """v, P(correct), Wilson low, Wilson high for one (K, r_source) line.

    Biologically: how often the decoder names the trained odor as more of
    the weakening becomes visible, at this memory load and told or fitted
    step.
    """
    block = [
        row
        for row in summary
        if abs(float(row["eta"]) - float(eta)) < 1e-12
        and row["decoder"] == decoder
        and int(row["K"]) == int(K)
        and row["r_source"] == r_source
    ]
    block.sort(key=lambda row: float(row["v"]))
    x = np.array([float(row["v"]) for row in block], dtype=float)
    y = np.array([float(row["p_correct"]) for row in block], dtype=float)
    lo = np.array([float(row["ci_low"]) for row in block], dtype=float)
    hi = np.array([float(row["ci_high"]) for row in block], dtype=float)
    return x, y, lo, hi


def plot_told_step(summary: list[dict[str, object]], path: Path) -> None:
    """P(correct) vs visible fraction v, panels for eta × known/unknown W0.

    Biologically: how often the decoder names the trained odor when it
    estimates the visible step from the weights, is told the true visible
    step, or is told the physiological step that assumes full visibility.
    Chance is 1/32 (0 bits); perfect identification is 1 (5 bits).
    """
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0), sharey=True)
    for row_i, eta in enumerate(ETA_ORDER):
        for col_i, (decoder, col_title) in enumerate(COLUMN_DECODERS):
            ax = axes[row_i, col_i]
            ax.axhline(CHANCE, color="gray", linestyle=":", linewidth=1)
            ax.set_title(rf"$\eta$ = {eta}, {col_title}")
            ax.set_xlabel("v (visible fraction)")
            ax.set_ylabel("P(correct)")
            ax.set_xlim(0.4, 1.05)
            ax.set_ylim(0.0, 1.05)
            ax.grid(True, alpha=0.3)
            for K in K_ORDER:
                color = K_COLOR[K]
                for r_source in R_SOURCE_ORDER:
                    linestyle = R_SOURCE_STYLE[r_source]
                    x, y, lo, hi = _series(summary, eta, decoder, K, r_source)
                    if x.size == 0:
                        continue
                    yerr = np.vstack(
                        [np.maximum(y - lo, 0.0), np.maximum(hi - y, 0.0)]
                    )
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
            sec = ax.secondary_yaxis(
                "right", functions=(_bits_forward, _bits_inverse)
            )
            sec.set_ylabel("bits")
    handles = [
        Line2D(
            [0],
            [0],
            color=K_COLOR[K],
            linestyle="-",
            marker="o",
            markersize=4,
            label=f"K = {K}",
        )
        for K in K_ORDER
    ]
    handles.extend(
        [
            Line2D(
                [0],
                [0],
                color="black",
                linestyle=R_SOURCE_STYLE[src],
                label=R_SOURCE_LABELS[src],
            )
            for src in R_SOURCE_ORDER
        ]
    )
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
    fig.subplots_adjust(bottom=0.16)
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
    """Write the Figure 21 summary table and told-step identification figure."""
    rows = load_rows(TRIALS_CSV)
    summary = summarize(rows)
    write_csv(SUMMARY_CSV, summary, SUMMARY_FIELDS)
    plot_told_step(summary, FIGURE_PNG)
    print(f"Wrote {SUMMARY_CSV}")
    print(f"Wrote {FIGURE_PNG}")


if __name__ == "__main__":
    main()
