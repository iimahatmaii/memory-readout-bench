"""Figure 6: candidate-odor AUC vs K under continuous vs binary EM models.

For each K and seed: build J, train K memories, then compare four observation
conditions — perfect weights, continuous degrade(sigma=0.52), binary map without
dropout, and binary map with dropout=0.11 — scoring conditioned odors plus 100
distractors. Saves results/fig6.csv and figures/fig6_realistic_measurement.png.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mrb.circuit import build_J, sample_odors
from mrb.decoders import candidate_odor_decode
from mrb.learning import train_memories
from mrb.measurement import degrade, degrade_binary
from mrb.metrics import conditioned_auc

K_VALUES = [5, 10, 20, 40, 80, 160, 320]
SEEDS = list(range(20))
N_DISTRACTORS = 100

SIGMA = 0.52
RATIO = 0.224
DROPOUT_BINARY = 0.11

# Named observation conditions applied to the same true W.
CONDITION_NAMES = [
    "perfect",
    "degrade_sigma=0.52",
    "binary_dropout=0.0",
    "binary_dropout=0.11",
]

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = REPO_ROOT / "results" / "fig6.csv"
FIGURE_PNG = REPO_ROOT / "figures" / "fig6_realistic_measurement.png"

FIELDNAMES = ["K", "seed", "condition", "conditioned_auc"]


def observe_W(name: str, W: np.ndarray, meas_rng: np.random.Generator) -> np.ndarray:
    """Apply one named measurement model to true KC→MBON weights.

    Biologically: each condition is a different model of what EM recovers from
    the same underlying synapses (exact sizes, noisy continuous sizes, or a
    binary depressed/naive map with optional missed synapses).

    Parameters
    ----------
    name : one of CONDITION_NAMES.
    W : true trained weights, shape (2, n_kc).
    meas_rng : seeded Generator for stochastic measurement steps.

    Returns
    -------
    W_obs : observed weights under ``name``, same shape as ``W``.
    """
    if name == "perfect":
        return np.array(W, dtype=float, copy=True)
    if name == "degrade_sigma=0.52":
        return degrade(W, rng=meas_rng, sigma=SIGMA)
    if name == "binary_dropout=0.0":
        return degrade_binary(W, rng=meas_rng, sigma=SIGMA, ratio=RATIO, dropout=0.0)
    if name == "binary_dropout=0.11":
        return degrade_binary(
            W, rng=meas_rng, sigma=SIGMA, ratio=RATIO, dropout=DROPOUT_BINARY
        )
    raise ValueError(f"unknown condition {name!r}")


def run_one(K: int, seed: int) -> list[dict[str, float | int | str]]:
    """Train K memories once, then score AUC under each measurement condition.

    Biologically: one seed is one animal (wiring + memories). Conditions ask how
    much of the memory footprint survives when EM only sees noisy continuous
    sizes versus a binary depressed/naive map.

    Parameters
    ----------
    K : number of conditioned odor–dopamine pairings.
    seed : RNG seed for J, memories, distractors, and measurement noise.

    Returns
    -------
    rows : one dict per condition with K, seed, condition, conditioned_auc.
    """
    rng = np.random.default_rng(seed)
    J = build_J(rng=rng)
    W, memories = train_memories(J, n_memories=K, rng=rng)

    conditioned = np.stack([odor for odor, _ in memories], axis=0)
    distractors = sample_odors(N_DISTRACTORS, n_pn=J.shape[1], rng=rng)
    candidates = np.vstack([conditioned, distractors])
    y = np.array([1] * K + [0] * N_DISTRACTORS)

    rows: list[dict[str, float | int | str]] = []
    for cond_idx, name in enumerate(CONDITION_NAMES):
        # Independent measurement RNG per condition so noise draws do not couple.
        meas_rng = np.random.default_rng([seed, cond_idx])
        W_obs = observe_W(name, W, meas_rng)
        scores, _ = candidate_odor_decode(W_obs, J, candidates)
        rows.append(
            {
                "K": K,
                "seed": seed,
                "condition": name,
                "conditioned_auc": conditioned_auc(y, scores),
            }
        )
    return rows


def run_sweep(
    k_values: list[int] | None = None,
    seeds: list[int] | None = None,
) -> list[dict[str, float | int | str]]:
    """Sweep K × seeds × measurement conditions.

    Parameters
    ----------
    k_values : memory loads to evaluate.
    seeds : RNG seeds (independent animals).

    Returns
    -------
    rows : list of dicts with K, seed, condition, conditioned_auc.
    """
    if k_values is None:
        k_values = K_VALUES
    if seeds is None:
        seeds = SEEDS

    rows: list[dict[str, float | int | str]] = []
    n_total = len(k_values) * len(seeds)
    done = 0
    for K in k_values:
        for seed in seeds:
            rows.extend(run_one(K, seed))
            done += 1
            print(f"[{done}/{n_total}] K={K}, seed={seed}", flush=True)
    return rows


def save_results(
    rows: list[dict[str, float | int | str]], path: Path = RESULTS_CSV
) -> None:
    """Write per-(K, seed, condition) metrics to CSV.

    Parameters
    ----------
    rows : sweep output from ``run_sweep``.
    path : destination CSV path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def plot_fig6(
    rows: list[dict[str, float | int | str]], out_path: Path = FIGURE_PNG
) -> None:
    """Plot mean AUC vs K (log x-axis), one line per measurement condition.

    Biologically: continuous size noise barely erases the depression footprint,
    but collapsing grades to a binary depressed/naive map — and missing some
    synapses — removes depth cues the candidate decoder uses. Chance = 0.5.

    Parameters
    ----------
    rows : sweep results with keys K, condition, conditioned_auc.
    out_path : path for the PNG figure.
    """
    k_arr = np.array([r["K"] for r in rows], dtype=int)
    cond_arr = np.array([r["condition"] for r in rows])
    auc_arr = np.array([r["conditioned_auc"] for r in rows], dtype=float)

    unique_k = np.array(sorted(set(k_arr.tolist())), dtype=float)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in CONDITION_NAMES:
        means = np.empty(len(unique_k))
        for i, K in enumerate(unique_k):
            mask = (k_arr == int(K)) & (cond_arr == name)
            means[i] = auc_arr[mask].mean()
        ax.plot(unique_k, means, marker="o", label=name)

    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Chance (0.5)")
    ax.set_xscale("log")
    ax.set_xlabel("Number of memories K")
    ax.set_ylabel("Conditioned AUC")
    ax.set_title("Candidate-odor decoding: continuous vs binary EM")
    ax.set_ylim(0.0, 1.05)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    """Run the Figure 6 sweep, write CSV, and save the summary plot."""
    rows = run_sweep()
    save_results(rows, RESULTS_CSV)
    print(f"Wrote {RESULTS_CSV}")

    plot_fig6(rows, FIGURE_PNG)
    print(f"Wrote {FIGURE_PNG}")


if __name__ == "__main__":
    main()
