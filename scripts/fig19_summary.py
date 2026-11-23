"""Summarize Figure 19a identification trials and draw P(correct) vs K.

Reads results/fig19_trials.csv. Writes results/fig19_summary.csv and
figures/fig19_identification.png: two observation rows by two eps columns,
P(correct) vs K (log x), one line per decoder, chance at 1/32, right axis
in bits.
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
from scipy.stats import binom

REPO_ROOT = Path(__file__).resolve().parents[1]
TRIALS_CSV = REPO_ROOT / "results" / "fig19_trials.csv"
SUMMARY_CSV = REPO_ROOT / "results" / "fig19_summary.csv"
FIGURE_PNG = REPO_ROOT / "figures" / "fig19_identification.png"

N_CHOICES = 32
CHANCE = 1.0 / float(N_CHOICES)
OBS_ORDER = ("continuous_s0", "labels_s1")
OBS_TITLES = {
    "continuous_s0": "Exact weights",
    "labels_s1": "Labels, typical EM noise",
}
EPS_ORDER = ("0.00", "0.10")
EPS_TITLES = {
    "0.00": "ε = 0",
    "0.10": "ε = 0.10",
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

SUMMARY_FIELDS = [
    "K",
    "obs",
    "eps",
    "decoder",
    "n_trials",
    "p_correct",
    "ci_low",
    "ci_high",
    "mean_rank",
    "bits",
    "flies_for_p001",
]

_FIG19 = None


def fig19():
    """Cached Figure 19 identification module, for the bits formula."""
    global _FIG19
    if _FIG19 is None:
        path = REPO_ROOT / "scripts" / "fig19_identification.py"
        spec = importlib.util.spec_from_file_location("fig19_for_summary", path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        _FIG19 = module
    return _FIG19


def identification_bits(p: float, n: int = N_CHOICES) -> float:
    """Bits of a 1-of-n identification with success probability p.

    Biologically: naming one odor from a panel of 32 is worth 5 bits if
    always correct and 0 bits at chance. 0 * log 0 is defined as 0.
    """
    return fig19().identification_bits(p, n)


def wilson_interval(
    k: float, n: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    """95% Wilson interval on the probability of naming the trained odor.

    Biologically: with a finite number of flies (and of trained odors per
    fly), P(correct) is estimated with noise. k may be fractional because
    ties at the top split credit. The interval is clipped to [0, 1].
    """
    n_val = int(n)
    if n_val < 1:
        raise ValueError(f"n must be >= 1, got {n_val}")
    p = float(k) / float(n_val)
    z2 = float(z) * float(z)
    denom = 1.0 + z2 / float(n_val)
    center = (p + z2 / (2.0 * float(n_val))) / denom
    inner = p * (1.0 - p) / float(n_val) + z2 / (4.0 * float(n_val) * float(n_val))
    margin = float(z) * float(np.sqrt(max(inner, 0.0))) / denom
    lo = max(0.0, center - margin)
    hi = min(1.0, center + margin)
    return float(lo), float(hi)


def flies_for_p001(
    p_correct: float,
    n_choices: int = N_CHOICES,
    alpha: float = 0.001,
    n_max: int = 100,
) -> int | None:
    """Smallest number of flies for a 0.001-significant Experiment 01 result.

    Biologically: how many independently trained flies a 1-of-32 study would
    need so that the expected number of correct identifications, c =
    ceil(n * p_correct), would be unlikely under chance naming (1/32):
    P(X >= c) < 0.001 for X ~ Binomial(n, 1/32). Returns None if no n in
    1..n_max suffices.
    """
    p = float(p_correct)
    n_ch = int(n_choices)
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"p_correct must be in [0, 1], got {p}")
    if n_ch < 2:
        raise ValueError(f"n_choices must be >= 2, got {n_ch}")
    p_chance = 1.0 / float(n_ch)
    for n in range(1, int(n_max) + 1):
        c = int(np.ceil(float(n) * p))
        if c <= 0:
            continue
        p_tail = float(binom.sf(c - 1, n, p_chance))
        if p_tail < float(alpha):
            return int(n)
    return None


def load_rows(path: Path) -> list[dict[str, str]]:
    """Load the per-trial Figure 19 identification table."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def summarize(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """P(correct), Wilson interval, mean rank, bits, and flies for p < 0.001.

    Biologically: pool every trained-odor trial of one load, observation,
    code-error rate, and decoder. P(correct) is the chance of naming the
    trained odor; bits is what that is worth on a 32-odor panel; flies_for_p001
    is how many animals an Experiment 01 paper would need for a convincing
    result.
    """
    buckets: dict[tuple[int, str, str, str], list[tuple[float, float]]] = {}
    for row in rows:
        key = (
            int(row["K"]),
            row["obs"],
            f"{float(row['eps']):.2f}",
            row["decoder"],
        )
        buckets.setdefault(key, []).append(
            (float(row["correct_credit"]), float(row["rank"]))
        )
    out: list[dict[str, object]] = []
    for key in sorted(buckets):
        K, obs, eps, decoder = key
        credits = np.array([c for c, _ in buckets[key]], dtype=float)
        ranks = np.array([r for _, r in buckets[key]], dtype=float)
        n = int(credits.size)
        p = float(credits.mean())
        lo, hi = wilson_interval(float(credits.sum()), n)
        n_flies = flies_for_p001(p)
        out.append(
            {
                "K": K,
                "obs": obs,
                "eps": eps,
                "decoder": decoder,
                "n_trials": n,
                "p_correct": p,
                "ci_low": lo,
                "ci_high": hi,
                "mean_rank": float(ranks.mean()),
                "bits": identification_bits(p),
                "flies_for_p001": "" if n_flies is None else int(n_flies),
            }
        )
    return out


def _bits_forward(p: np.ndarray | float) -> np.ndarray:
    """Map P(correct) in [1/32, 1] to bits for the right-hand axis."""
    arr = np.asarray(p, dtype=float)
    clipped = np.clip(arr, CHANCE, 1.0)
    flat = clipped.ravel()
    out = np.empty(flat.shape, dtype=float)
    for i, pi in enumerate(flat):
        out[i] = identification_bits(float(pi))
    return out.reshape(arr.shape)


def _bits_inverse(b: np.ndarray | float) -> np.ndarray:
    """Invert bits to P(correct) on [1/32, 1] by binary search.

    Biologically: the bit axis is only defined above chance, where more
    correct names always mean more information.
    """
    arr = np.asarray(b, dtype=float)
    flat = arr.ravel()
    out = np.empty(flat.shape, dtype=float)
    for i, bv in enumerate(flat):
        lo = CHANCE
        hi = 1.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if identification_bits(mid) < float(bv):
                lo = mid
            else:
                hi = mid
        out[i] = 0.5 * (lo + hi)
    return out.reshape(arr.shape)


def _series(
    summary: list[dict[str, object]], obs: str, eps: str, decoder: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """K, P(correct), Wilson low, Wilson high for one decoder line."""
    block = [
        row
        for row in summary
        if row["obs"] == obs
        and str(row["eps"]) == eps
        and row["decoder"] == decoder
    ]
    block.sort(key=lambda row: int(row["K"]))
    x = np.array([int(row["K"]) for row in block], dtype=float)
    y = np.array([float(row["p_correct"]) for row in block], dtype=float)
    lo = np.array([float(row["ci_low"]) for row in block], dtype=float)
    hi = np.array([float(row["ci_high"]) for row in block], dtype=float)
    return x, y, lo, hi


def plot_identification(summary: list[dict[str, object]], path: Path) -> None:
    """P(correct) vs K on a log x axis, panels for observation × eps.

    Biologically: how often the decoder names the trained odor as load
    grows, with and without 10% Kenyon-cell catalog errors, on exact
    weights and on typical EM labels. Chance is 1/32 (0 bits); perfect
    identification is 1 (5 bits).
    """
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0), sharey=True)
    for row_i, obs in enumerate(OBS_ORDER):
        for col_i, eps in enumerate(EPS_ORDER):
            ax = axes[row_i, col_i]
            title = f"{OBS_TITLES[obs]}, {EPS_TITLES[eps]}"
            ax.axhline(CHANCE, color="gray", linestyle=":", linewidth=1)
            ax.set_title(title)
            ax.set_xlabel("K (memories)")
            ax.set_ylabel("P(correct)")
            ax.set_xscale("log")
            ax.set_ylim(0.0, 1.05)
            ax.grid(True, alpha=0.3)
            for decoder in DECODER_ORDER:
                color, linestyle = DECODER_STYLE[decoder]
                x, y, lo, hi = _series(summary, obs, eps, decoder)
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
    """Write the Figure 19 summary table and identification figure."""
    rows = load_rows(TRIALS_CSV)
    summary = summarize(rows)
    write_csv(SUMMARY_CSV, summary, SUMMARY_FIELDS)
    plot_identification(summary, FIGURE_PNG)
    print(f"Wrote {SUMMARY_CSV}")
    print(f"Wrote {FIGURE_PNG}")


if __name__ == "__main__":
    main()
