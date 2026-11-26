"""Summarize Figure 19e (memory in α3, optionally α2sc) next to Figure 19c (γ1pedc).

Reads results/fig19e_trials_a3.csv, results/fig19e_trials_a2sc.csv if it
exists, and results/fig19c_trials.csv (γ1pedc and random-channel rows of the
same flies). Writes:
  results/fig19e_summary.csv    P(correct), Wilson interval, bits, median
                                fitted step vs true step, fewest flies with
                                80% power (scripts/fly_power.py), per cell
  results/fig19e_contrasts.csv  paired per-fly differences: a3 - y1pedc,
                                a3 - any, and a2sc - a3 if α2sc was run
  figures/fig19e_a3_visibility.png
and prints a compact P(correct) table.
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
RESULTS = REPO_ROOT / "results"
FIG19C_TRIALS = RESULTS / "fig19c_trials.csv"
SUMMARY_CSV = RESULTS / "fig19e_summary.csv"
CONTRASTS_CSV = RESULTS / "fig19e_contrasts.csv"
FIGURE_PNG = REPO_ROOT / "figures" / "fig19e_a3_visibility.png"

NEW_ROUTINGS = ("a3", "a2sc")
REF_ROUTINGS = ("y1pedc", "any")
ROUTING_ORDER = ("y1pedc", "a3", "a2sc", "any")
ROUTING_LABELS = {
    "y1pedc": r"$\gamma$1pedc (MBON11), Fig 19c",
    "a3": r"$\alpha$3 (MBON14)",
    "a2sc": r"$\alpha$2sc (MBON18)",
    "any": "random channel, Fig 19c",
}
# Validated with the dataviz palette checker (CVD and contrast pass);
# line style is a second encoding, so identity is never color alone.
ROUTING_STYLE = {
    "y1pedc": ("#d55e00", "--"),
    "a3": ("#1f77b4", "-"),
    "a2sc": ("#7b3294", "-."),
}
PLOT_ROUTINGS = ("y1pedc", "a3", "a2sc")
DECODER_ORDER = ("binomial", "model_b0", "model_prior_fit")
DECODER_LABELS = {
    "binomial": "binomial (W0 known)",
    "model_b0": "model, W0 known",
    "model_prior_fit": "model, W0 unknown",
}
K_ORDER = (1, 160)
K_MARKERS = {1: "o", 160: "s"}
CONTRASTS = (("a3", "y1pedc"), ("a3", "any"), ("a2sc", "a3"))

SUMMARY_FIELDS = [
    "K", "eta", "v", "visible_shrink", "routing", "decoder", "n_trials",
    "p_correct", "ci_low", "ci_high", "mean_rank", "bits",
    "median_r_hat", "true_step", "min_flies_80pct_power",
]
CONTRAST_FIELDS = [
    "K", "eta", "v", "visible_shrink", "decoder", "contrast", "n_flies",
    "mean_diff", "ci_low", "ci_high",
]

_MODULES: dict[str, object] = {}


def _module(name: str):
    if name not in _MODULES:
        path = REPO_ROOT / "scripts" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"{name}_for_fig19e", path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        _MODULES[name] = module
    return _MODULES[name]


def visible_shrink(eta: float, v: float) -> float:
    """1 - (1 - eta)^v: how much smaller a once-hit contact looks in EM."""
    return 1.0 - (1.0 - float(eta)) ** float(v)


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_all(
    results: Path = RESULTS, fig19c_trials: Path = FIG19C_TRIALS
) -> list[dict[str, str]]:
    """α3 (required), α2sc (if present) and the paired Figure 19c rows."""
    rows: list[dict[str, str]] = []
    a3 = results / "fig19e_trials_a3.csv"
    if not a3.is_file():
        raise FileNotFoundError(f"{a3} not found: run the α3 sweep first")
    for routing in NEW_ROUTINGS:
        path = results / f"fig19e_trials_{routing}.csv"
        if path.is_file():
            rows.extend(r for r in load_rows(path) if r["routing"] == routing)
    rows.extend(
        r for r in load_rows(fig19c_trials) if r["routing"] in REF_ROUTINGS
    )
    return rows


def summarize(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """One row per (K, eta, v, routing, decoder) cell."""
    f20s = _module("fig20_summary")
    power = _module("fly_power")
    buckets: dict[tuple, list[dict[str, str]]] = {}
    for row in rows:
        key = (int(row["K"]), float(row["eta"]), float(row["v"]),
               row["routing"], row["decoder"])
        buckets.setdefault(key, []).append(row)
    out: list[dict[str, object]] = []
    for key in sorted(buckets):
        K, eta, v, routing, decoder = key
        block = buckets[key]
        credits = np.array([float(r["correct_credit"]) for r in block])
        ranks = np.array([float(r["rank"]) for r in block])
        r_hats = [float(r["r_hat"]) for r in block if r.get("r_hat", "") != ""]
        n = int(credits.size)
        p = float(credits.mean())
        lo, hi = f20s.wilson_interval(float(credits.sum()), n)
        n80 = power.min_flies(p)
        out.append(
            {
                "K": K, "eta": eta, "v": v,
                "visible_shrink": visible_shrink(eta, v),
                "routing": routing, "decoder": decoder, "n_trials": n,
                "p_correct": p, "ci_low": lo, "ci_high": hi,
                "mean_rank": float(ranks.mean()),
                "bits": f20s.identification_bits(p, 32),
                "median_r_hat": float(np.median(r_hats)) if r_hats else "",
                "true_step": (1.0 - eta) ** v,
                "min_flies_80pct_power": "" if n80 is None else int(n80),
            }
        )
    return out


def contrasts(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """Paired per-fly credit differences between two trained channels.

    Biologically: the same fly, background, odor and microscope, with only
    the compartment that received the odor-shock memory changed.
    """
    pair_fn = _module("fig19b_summary").paired_mean_diff
    credit: dict[tuple, float] = {}
    for row in rows:
        credit[(int(row["K"]), round(float(row["eta"]), 9),
                round(float(row["v"]), 9), row["decoder"], row["routing"],
                int(row["seed"]))] = float(row["correct_credit"])
    cells = sorted({k[:4] for k in credit})
    out: list[dict[str, object]] = []
    for a, b in CONTRASTS:
        for K, eta, v, decoder in cells:
            seeds = sorted(
                k[5] for k in credit
                if k[:4] == (K, eta, v, decoder) and k[4] == a
                and (K, eta, v, decoder, b, k[5]) in credit
            )
            if len(seeds) < 2:
                continue
            va = np.array([credit[(K, eta, v, decoder, a, s)] for s in seeds])
            vb = np.array([credit[(K, eta, v, decoder, b, s)] for s in seeds])
            n, mean, lo, hi = pair_fn(va, vb)
            out.append(
                {
                    "K": K, "eta": eta, "v": v,
                    "visible_shrink": visible_shrink(eta, v),
                    "decoder": decoder, "contrast": f"{a}-{b}",
                    "n_flies": n, "mean_diff": mean, "ci_low": lo, "ci_high": hi,
                }
            )
    return out


def plot(summary: list[dict[str, object]], path: Path) -> None:
    """P(correct) vs visible shrink, one panel per decoder; chance at 1/32."""
    f20s = _module("fig20_summary")
    present = {str(r["routing"]) for r in summary}
    routings = [r for r in PLOT_ROUTINGS if r in present]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), sharey=True)
    for ax, decoder in zip(axes, DECODER_ORDER):
        ax.set_title(DECODER_LABELS[decoder])
        ax.axhline(1.0 / 32.0, color="gray", linestyle=":", linewidth=1)
        ax.set_xlabel("visible shrink per memory")
        ax.set_ylim(0.0, 1.05)
        ax.set_xlim(0.3, 0.95)
        ax.grid(True, alpha=0.3)
        for routing in routings:
            color, ls = ROUTING_STYLE[routing]
            for K in K_ORDER:
                block = sorted(
                    (r for r in summary if r["routing"] == routing
                     and r["decoder"] == decoder and int(r["K"]) == K),
                    key=lambda r: float(r["visible_shrink"]),
                )
                if not block:
                    continue
                x = np.array([float(r["visible_shrink"]) for r in block])
                y = np.array([float(r["p_correct"]) for r in block])
                lo = np.array([float(r["ci_low"]) for r in block])
                hi = np.array([float(r["ci_high"]) for r in block])
                ax.errorbar(
                    x, y, yerr=np.vstack([np.maximum(y - lo, 0), np.maximum(hi - y, 0)]),
                    color=color, linestyle=ls, marker=K_MARKERS[K],
                    markersize=6, capsize=3, linewidth=1.4,
                    markerfacecolor=color if K == 1 else "white",
                )
        sec = ax.secondary_yaxis(
            "right", functions=(f20s._bits_forward, f20s._bits_inverse)
        )
        sec.set_ylabel("bits")
    axes[0].set_ylabel("P(correct), 1 of 32")
    handles = [
        Line2D([0], [0], color=ROUTING_STYLE[r][0], linestyle=ROUTING_STYLE[r][1],
               linewidth=1.4, label=ROUTING_LABELS[r])
        for r in routings
    ]
    handles += [
        Line2D([0], [0], color="0.3", linestyle="none", marker=K_MARKERS[K],
               markersize=6, markerfacecolor="0.3" if K == 1 else "white",
               label=f"K={K}")
        for K in K_ORDER
    ]
    handles.append(Line2D([0], [0], color="gray", linestyle=":", linewidth=1,
                          label="chance (1/32)"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def print_table(summary: list[dict[str, object]]) -> None:
    shrinks = sorted({round(float(r["visible_shrink"]), 2) for r in summary},
                     reverse=True)
    print("P(correct) by visible shrink " + " / ".join(f"{s:.0%}" for s in shrinks))
    for routing in ROUTING_ORDER:
        for decoder in DECODER_ORDER:
            for K in K_ORDER:
                cells = {round(float(r["visible_shrink"]), 2): float(r["p_correct"])
                         for r in summary if r["routing"] == routing
                         and r["decoder"] == decoder and int(r["K"]) == K}
                if cells:
                    vals = " / ".join(f"{cells[s]:.2f}" if s in cells else "-"
                                      for s in shrinks)
                    print(f"  {routing:7s} {decoder:16s} K={K:<4d} {vals}")


def main() -> None:
    rows = load_all()
    summary = summarize(rows)
    write_csv(SUMMARY_CSV, summary, SUMMARY_FIELDS)
    write_csv(CONTRASTS_CSV, contrasts(rows), CONTRAST_FIELDS)
    plot(summary, FIGURE_PNG)
    print_table(summary)
    print(f"Wrote {SUMMARY_CSV}")
    print(f"Wrote {CONTRASTS_CSV}")
    print(f"Wrote {FIGURE_PNG}")


if __name__ == "__main__":
    main()
