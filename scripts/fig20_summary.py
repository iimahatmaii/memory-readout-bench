"""Summarize Figure 20 identification trials and draw P(correct) vs visibility.

Reads results/fig20_trials.csv. Writes results/fig20_summary.csv and
figures/fig20_visibility_identification.png: rows eta 0.6 and 0.9, columns
noisy EM with W0 known and noisy EM with W0 unknown, P(correct) vs v, one
line per K, chance at 1/32, right axis in bits.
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
TRIALS_CSV = REPO_ROOT / "results" / "fig20_trials.csv"
SUMMARY_CSV = REPO_ROOT / "results" / "fig20_summary.csv"
FIGURE_PNG = REPO_ROOT / "figures" / "fig20_visibility_identification.png"

N_CHOICES = 32
CHANCE = 1.0 / float(N_CHOICES)
PLOT_OBS = "continuous_noisy"
ETA_ORDER = (0.6, 0.9)
COLUMN_DECODERS = (
    ("model_b0", "noisy EM, W0 known"),
    ("model_prior_fit", "noisy EM, W0 unknown"),
)
K_ORDER = (1, 20, 160, 640)
K_STYLE = {
    1: ("C0", "-"),
    20: ("C1", "-"),
    160: ("C2", "-"),
    640: ("C3", "-"),
}

SUMMARY_FIELDS = [
    "K",
    "eta",
    "v",
    "obs",
    "decoder",
    "n_trials",
    "p_correct",
    "ci_low",
    "ci_high",
    "mean_rank",
    "bits",
    "flies_for_p001",
]

_FIG19_SUMMARY = None
_FIG20 = None


def fig19_summary():
    """Cached Figure 19 summary module, for Wilson intervals and flies_for_p001."""
    global _FIG19_SUMMARY
    if _FIG19_SUMMARY is None:
        path = REPO_ROOT / "scripts" / "fig19_summary.py"
        spec = importlib.util.spec_from_file_location("fig19_summary_for_fig20", path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        _FIG19_SUMMARY = module
    return _FIG19_SUMMARY


def fig20():
    """Cached Figure 20 identification module, for the bits formula."""
    global _FIG20
    if _FIG20 is None:
        path = REPO_ROOT / "scripts" / "fig20_visibility_identification.py"
        spec = importlib.util.spec_from_file_location("fig20_for_summary", path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        _FIG20 = module
    return _FIG20


def identification_bits(p: float, n: int = N_CHOICES) -> float:
    """Bits of a 1-of-n identification with success probability p.

    Biologically: naming one odor from a panel of 32 is worth 5 bits if
    always correct and 0 bits at chance. 0 * log 0 is defined as 0.
    """
    return fig19_summary().identification_bits(p, n)


def wilson_interval(
    k: float, n: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    """95% Wilson interval on the probability of naming the trained odor.

    Biologically: with a finite number of flies (and of trained odors per
    fly), P(correct) is estimated with noise. k may be fractional because
    ties at the top split credit. The interval is clipped to [0, 1].
    """
    return fig19_summary().wilson_interval(k, n, z)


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
    return fig19_summary().flies_for_p001(p_correct, n_choices, alpha, n_max)


def load_rows(path: Path) -> list[dict[str, str]]:
    """Load the per-trial Figure 20 identification table.

    Biologically: each row is one attempt to name a stored odor out of 32
    from a fly whose synapses show only a fraction of the learning-induced
    weakening.
    """
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def summarize(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """P(correct), Wilson interval, mean rank, bits, and flies for p < 0.001.

    Biologically: pool every trained-odor trial of one load, depression
    strength, visibility, observation, and decoder. P(correct) is the chance
    of naming the trained odor; bits is what that is worth on a 32-odor
    panel; flies_for_p001 is how many animals an Experiment 01 paper would
    need for a convincing result.
    """
    buckets: dict[tuple[int, float, float, str, str], list[tuple[float, float]]] = {}
    for row in rows:
        key = (
            int(row["K"]),
            float(row["eta"]),
            float(row["v"]),
            row["obs"],
            row["decoder"],
        )
        buckets.setdefault(key, []).append(
            (float(row["correct_credit"]), float(row["rank"]))
        )
    out: list[dict[str, object]] = []
    for key in sorted(buckets):
        K, eta, v, obs, decoder = key
        credits = np.array([c for c, _ in buckets[key]], dtype=float)
        ranks = np.array([r for _, r in buckets[key]], dtype=float)
        n = int(credits.size)
        p = float(credits.mean())
        lo, hi = wilson_interval(float(credits.sum()), n)
        n_flies = flies_for_p001(p)
        out.append(
            {
                "K": K,
                "eta": eta,
                "v": v,
                "obs": obs,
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
    """Map P(correct) in [1/32, 1] to bits for the right-hand axis.

    Biologically: more correct names of the trained odor mean more
    information recovered from the connectome, from chance (0 bits) up to
    a perfect 5-bit 1-of-32 identification.
    """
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
    summary: list[dict[str, object]], eta: float, decoder: str, K: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """v, P(correct), Wilson low, Wilson high for one K line.

    Biologically: how often the decoder names the trained odor as more of
    the weakening becomes visible in EM, at this memory load.
    """
    block = [
        row
        for row in summary
        if abs(float(row["eta"]) - float(eta)) < 1e-12
        and row["decoder"] == decoder
        and int(row["K"]) == int(K)
        and row["obs"] == PLOT_OBS
    ]
    block.sort(key=lambda row: float(row["v"]))
    x = np.array([float(row["v"]) for row in block], dtype=float)
    y = np.array([float(row["p_correct"]) for row in block], dtype=float)
    lo = np.array([float(row["ci_low"]) for row in block], dtype=float)
    hi = np.array([float(row["ci_high"]) for row in block], dtype=float)
    return x, y, lo, hi


def plot_visibility_identification(
    summary: list[dict[str, object]], path: Path
) -> None:
    """P(correct) vs visible fraction v, panels for eta × known/unknown W0.

    Biologically: how often the decoder names the trained odor as more of
    the functional weakening shows up as a change in synapse size, with
    typical EM noise, when the pre-learning weights are known or fitted.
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
            ax.set_xlim(-0.05, 1.05)
            ax.set_ylim(0.0, 1.05)
            ax.grid(True, alpha=0.3)
            for K in K_ORDER:
                color, linestyle = K_STYLE[K]
                x, y, lo, hi = _series(summary, eta, decoder, K)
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
            color=K_STYLE[K][0],
            linestyle=K_STYLE[K][1],
            marker="o",
            markersize=4,
            label=f"K = {K}",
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
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.14)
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
    """Write the Figure 20 summary table and visibility-identification figure."""
    rows = load_rows(TRIALS_CSV)
    summary = summarize(rows)
    write_csv(SUMMARY_CSV, summary, SUMMARY_FIELDS)
    plot_visibility_identification(summary, FIGURE_PNG)
    print(f"Wrote {SUMMARY_CSV}")
    print(f"Wrote {FIGURE_PNG}")


if __name__ == "__main__":
    main()
