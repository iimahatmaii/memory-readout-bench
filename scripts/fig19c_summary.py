"""Summarize Figure 19c identification trials, paired routing contrasts, and the plot.

Reads results/fig19c_trials.csv. Writes results/fig19c_summary.csv,
results/fig19c_contrasts.csv, and figures/fig19c_y1pedc_visibility.png:
one panel per decoder, x = visible shrink per memory, color = routing,
marker = K, chance at 1/32, right axis in bits.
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
TRIALS_CSV = REPO_ROOT / "results" / "fig19c_trials.csv"
SUMMARY_CSV = REPO_ROOT / "results" / "fig19c_summary.csv"
CONTRASTS_CSV = REPO_ROOT / "results" / "fig19c_contrasts.csv"
FIGURE_PNG = REPO_ROOT / "figures" / "fig19c_y1pedc_visibility.png"

N_CHOICES = 32
CHANCE = 1.0 / float(N_CHOICES)
DECODER_ORDER = ("binomial", "model_b0", "model_prior_fit")
DECODER_LABELS = {
    "binomial": "binomial",
    "model_b0": "model, W0 known",
    "model_prior_fit": "model, W0 unknown",
}
ROUTING_ANY = "any"
ROUTING_Y1PEDC = "y1pedc"
ROUTING_ORDER = (ROUTING_ANY, ROUTING_Y1PEDC)
ROUTING_LABELS = {
    ROUTING_ANY: "any channel",
    ROUTING_Y1PEDC: r"$\gamma$1pedc (MBON11)",
}
ROUTING_COLORS = {ROUTING_ANY: "C0", ROUTING_Y1PEDC: "C1"}
K_ORDER = (1, 160)
K_MARKERS = {1: "o", 160: "s"}
CONTRAST_NAME = "y1pedc-any"

SUMMARY_FIELDS = [
    "K",
    "eta",
    "v",
    "routing",
    "decoder",
    "n_trials",
    "p_correct",
    "ci_low",
    "ci_high",
    "mean_rank",
    "bits",
    "flies_for_p001",
    "visible_shrink",
]
CONTRAST_FIELDS = [
    "K",
    "eta",
    "v",
    "decoder",
    "contrast",
    "n_flies",
    "mean_diff",
    "ci_low",
    "ci_high",
]

_FIG20_SUMMARY = None
_FIG19B_SUMMARY = None


def fig20_summary():
    """Cached Figure 20 summary module: Wilson intervals, bits, flies_for_p001."""
    global _FIG20_SUMMARY
    if _FIG20_SUMMARY is None:
        path = REPO_ROOT / "scripts" / "fig20_summary.py"
        spec = importlib.util.spec_from_file_location(
            "fig20_summary_for_fig19c", path
        )
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        _FIG20_SUMMARY = module
    return _FIG20_SUMMARY


def fig19b_summary():
    """Cached Figure 19b summary module: paired-difference interval."""
    global _FIG19B_SUMMARY
    if _FIG19B_SUMMARY is None:
        path = REPO_ROOT / "scripts" / "fig19b_summary.py"
        spec = importlib.util.spec_from_file_location(
            "fig19b_summary_for_fig19c", path
        )
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        _FIG19B_SUMMARY = module
    return _FIG19B_SUMMARY


def visible_shrink(eta: float, v: float) -> float:
    """Fraction of naive synaptic strength lost per pairing that EM can see.

    Biologically: one pairing multiplies strength by (1 - eta), but EM may
    record only a fraction v of that change. The visible shrink is
    1 - (1 - eta)^v: how much smaller a once-hit contact looks than naive.
    """
    return 1.0 - (1.0 - float(eta)) ** float(v)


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

    Biologically: with a finite number of flies, P(correct) is estimated
    with noise. k may be fractional because ties at the top split credit.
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
    """Load the per-trial Figure 19c identification table.

    Biologically: each row is one attempt to name the trained DoOR odor out
    of 32 from a fly whose synapses show only a fraction of the learning-
    induced weakening, with the memory in γ1pedc or on a random channel.
    """
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def summarize(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """P(correct), Wilson interval, bits, flies for p<0.001, and visible shrink.

    Biologically: pool every fly of one load, depression strength, visibility,
    routing, and decoder. visible_shrink is how much of each pairing's
    weakening EM records as a smaller synapse.
    """
    buckets: dict[
        tuple[int, float, float, str, str], list[tuple[float, float]]
    ] = {}
    for row in rows:
        key = (
            int(row["K"]),
            float(row["eta"]),
            float(row["v"]),
            row["routing"],
            row["decoder"],
        )
        buckets.setdefault(key, []).append(
            (float(row["correct_credit"]), float(row["rank"]))
        )
    out: list[dict[str, object]] = []
    for key in sorted(buckets):
        K, eta, v, routing, decoder = key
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
                "routing": routing,
                "decoder": decoder,
                "n_trials": n,
                "p_correct": p,
                "ci_low": lo,
                "ci_high": hi,
                "mean_rank": float(ranks.mean()),
                "bits": identification_bits(p),
                "flies_for_p001": "" if n_flies is None else int(n_flies),
                "visible_shrink": visible_shrink(eta, v),
            }
        )
    return out


def contrasts(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """Paired credit difference y1pedc minus any, same flies, one thing changed.

    Biologically: each fly is trained twice, once with the shock in a random
    compartment and once in γ1pedc. The difference is the coverage gain of
    writing the memory where 87% of Kenyon cells contact the channel, at this
    visibility and depression strength.
    """
    by_key: dict[tuple[int, float, float, str, int, str], float] = {}
    for row in rows:
        key = (
            int(row["K"]),
            float(row["eta"]),
            float(row["v"]),
            row["decoder"],
            int(row["seed"]),
            row["routing"],
        )
        by_key[key] = float(row["correct_credit"])
    k_values = sorted({int(row["K"]) for row in rows})
    etas = sorted({float(row["eta"]) for row in rows})
    vis = sorted({float(row["v"]) for row in rows})
    pair_fn = fig19b_summary().paired_mean_diff
    out: list[dict[str, object]] = []
    for K in k_values:
        for eta in etas:
            for v in vis:
                for decoder in DECODER_ORDER:
                    seeds = sorted(
                        {
                            int(row["seed"])
                            for row in rows
                            if int(row["K"]) == K
                            and abs(float(row["eta"]) - eta) < 1e-12
                            and abs(float(row["v"]) - v) < 1e-12
                            and row["decoder"] == decoder
                        }
                    )
                    a_vals: list[float] = []
                    b_vals: list[float] = []
                    for seed in seeds:
                        ka = (K, eta, v, decoder, seed, ROUTING_Y1PEDC)
                        kb = (K, eta, v, decoder, seed, ROUTING_ANY)
                        if ka in by_key and kb in by_key:
                            a_vals.append(by_key[ka])
                            b_vals.append(by_key[kb])
                    n, mean, lo, hi = pair_fn(
                        np.asarray(a_vals, dtype=float),
                        np.asarray(b_vals, dtype=float),
                    )
                    out.append(
                        {
                            "K": K,
                            "eta": eta,
                            "v": v,
                            "decoder": decoder,
                            "contrast": CONTRAST_NAME,
                            "n_flies": n,
                            "mean_diff": mean,
                            "ci_low": lo,
                            "ci_high": hi,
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
    summary: list[dict[str, object]], decoder: str, routing: str, K: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Visible shrink, P(correct), Wilson low, Wilson high for one series.

    Biologically: how often the decoder names the trained odor as more of
    each pairing's weakening becomes visible in EM, at this load and routing.
    """
    block = [
        row
        for row in summary
        if row["decoder"] == decoder
        and row["routing"] == routing
        and int(row["K"]) == int(K)
    ]
    block.sort(key=lambda row: float(row["visible_shrink"]))
    x = np.array([float(row["visible_shrink"]) for row in block], dtype=float)
    y = np.array([float(row["p_correct"]) for row in block], dtype=float)
    lo = np.array([float(row["ci_low"]) for row in block], dtype=float)
    hi = np.array([float(row["ci_high"]) for row in block], dtype=float)
    return x, y, lo, hi


def plot_identification(
    summary: list[dict[str, object]], path: Path
) -> None:
    """P(correct) vs visible shrink per memory, one panel per decoder.

    Biologically: how often the decoder names the trained DoOR odor as more
    of the functional weakening shows up as a smaller synapse, with the
    memory in γ1pedc or on a random channel. Chance is 1/32 (0 bits);
    perfect identification is 1 (5 bits).
    """
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), sharey=True)
    for ax, decoder in zip(axes, DECODER_ORDER):
        ax.set_title(DECODER_LABELS[decoder])
        ax.axhline(CHANCE, color="gray", linestyle=":", linewidth=1)
        ax.set_xlabel("visible shrink per memory")
        ax.set_ylabel("P(correct)")
        ax.set_ylim(0.0, 1.05)
        ax.set_xlim(-0.02, 1.02)
        ax.grid(True, alpha=0.3)
        for routing in ROUTING_ORDER:
            color = ROUTING_COLORS[routing]
            for K in K_ORDER:
                x, y, lo, hi = _series(summary, decoder, routing, K)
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
                    linestyle="-",
                    marker=K_MARKERS[K],
                    markersize=6,
                    capsize=3,
                    linewidth=1.4,
                )
        sec = ax.secondary_yaxis(
            "right", functions=(_bits_forward, _bits_inverse)
        )
        sec.set_ylabel("bits")
    handles: list[Line2D] = []
    for routing in ROUTING_ORDER:
        handles.append(
            Line2D(
                [0],
                [0],
                color=ROUTING_COLORS[routing],
                linestyle="-",
                linewidth=1.4,
                label=ROUTING_LABELS[routing],
            )
        )
    for K in K_ORDER:
        handles.append(
            Line2D(
                [0],
                [0],
                color="0.3",
                linestyle="none",
                marker=K_MARKERS[K],
                markersize=6,
                label=f"K={K}",
            )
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
        ncol=5,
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
    """Write the Figure 19c summary tables and identification figure."""
    rows = load_rows(TRIALS_CSV)
    summary = summarize(rows)
    write_csv(SUMMARY_CSV, summary, SUMMARY_FIELDS)
    write_csv(CONTRASTS_CSV, contrasts(rows), CONTRAST_FIELDS)
    plot_identification(summary, FIGURE_PNG)
    print(f"Wrote {SUMMARY_CSV}")
    print(f"Wrote {CONTRASTS_CSV}")
    print(f"Wrote {FIGURE_PNG}")


if __name__ == "__main__":
    main()
