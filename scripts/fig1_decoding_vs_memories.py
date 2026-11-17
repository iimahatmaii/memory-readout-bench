"""Figure 1: candidate-odor decoding accuracy vs number of stored memories K.

For each K and seed: build J, train K memories, score conditioned odors plus
100 distractors with the candidate-odor decoder, and record conditioned AUC
and valence accuracy (conditioned odors only). Aggregates mean ± std across
seeds and saves results/fig1.csv plus figures/fig1_decoding_vs_memories.png.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mrb.circuit import build_J, sample_odors
from mrb.decoders import candidate_odor_decode
from mrb.learning import train_memories
from mrb.metrics import conditioned_auc, valence_accuracy

# Sweep from PROJECT_SPEC Figure 1 / week-2 prompt.
K_VALUES = [1, 2, 5, 10, 20, 40, 80, 160, 320, 640]
SEEDS = list(range(20))
N_DISTRACTORS = 100

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = REPO_ROOT / "results" / "fig1.csv"
FIGURE_PNG = REPO_ROOT / "figures" / "fig1_decoding_vs_memories.png"

FIELDNAMES = ["K", "seed", "conditioned_auc", "valence_accuracy"]


def run_one(K: int, seed: int) -> dict[str, float | int]:
    """Train K memories and score candidate-odor decode for one RNG seed.

    Biologically: each seed is an independent animal (random PN→KC wiring,
    random conditioned odors, random distractors). AUC asks whether depressed
    synapses rank true memories above novel odors; valence accuracy asks
    whether the depressed compartment recovers punish vs reward.

    Parameters
    ----------
    K : number of conditioned odor–dopamine pairings.
    seed : RNG seed for J, memories, and distractors.

    Returns
    -------
    row : dict with K, seed, conditioned_auc, and valence_accuracy.
    """
    rng = np.random.default_rng(seed)
    J = build_J(rng=rng)
    W, memories = train_memories(J, n_memories=K, rng=rng)

    conditioned = np.stack([odor for odor, _ in memories], axis=0)
    true_valences = [valence for _, valence in memories]
    distractors = sample_odors(N_DISTRACTORS, n_pn=J.shape[1], rng=rng)

    candidates = np.vstack([conditioned, distractors])
    scores, predicted_valences = candidate_odor_decode(W, J, candidates)

    y = np.array([1] * K + [0] * N_DISTRACTORS)
    auc = conditioned_auc(y, scores)
    # Valence is only defined for odors that were actually conditioned.
    v_acc = valence_accuracy(true_valences, predicted_valences[:K])

    return {
        "K": K,
        "seed": seed,
        "conditioned_auc": auc,
        "valence_accuracy": v_acc,
    }


def run_sweep(
    k_values: list[int] | None = None,
    seeds: list[int] | None = None,
) -> list[dict[str, float | int]]:
    """Sweep K × seeds and return one row per (K, seed) trial.

    Parameters
    ----------
    k_values : memory loads to evaluate.
    seeds : RNG seeds (independent animals).

    Returns
    -------
    rows : list of dicts with K, seed, conditioned_auc, valence_accuracy.
    """
    if k_values is None:
        k_values = K_VALUES
    if seeds is None:
        seeds = SEEDS

    rows: list[dict[str, float | int]] = []
    n_total = len(k_values) * len(seeds)
    done = 0
    for K in k_values:
        for seed in seeds:
            rows.append(run_one(K, seed))
            done += 1
            print(f"[{done}/{n_total}] K={K}, seed={seed}", flush=True)
    return rows


def save_results(rows: list[dict[str, float | int]], path: Path = RESULTS_CSV) -> None:
    """Write per-(K, seed) metrics to CSV.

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


def plot_fig1(rows: list[dict[str, float | int]], out_path: Path = FIGURE_PNG) -> None:
    """Plot mean ± std of AUC and valence accuracy vs K (log x-axis).

    Biologically: as more odor–valence associations overwrite the same KC→MBON
    synapses, the connectome footprint of any one memory becomes harder to
    read out. Chance for both metrics is 0.5 (random ranking / coin-flip valence).

    Parameters
    ----------
    rows : sweep results with keys K, conditioned_auc, valence_accuracy.
    out_path : path for the PNG figure.
    """
    k_arr = np.array([r["K"] for r in rows], dtype=int)
    auc_arr = np.array([r["conditioned_auc"] for r in rows], dtype=float)
    val_arr = np.array([r["valence_accuracy"] for r in rows], dtype=float)

    unique_k = np.array(sorted(set(k_arr.tolist())), dtype=float)
    auc_mean = np.empty(len(unique_k))
    auc_std = np.empty(len(unique_k))
    val_mean = np.empty(len(unique_k))
    val_std = np.empty(len(unique_k))

    for i, K in enumerate(unique_k):
        mask = k_arr == int(K)
        auc_mean[i] = auc_arr[mask].mean()
        auc_std[i] = auc_arr[mask].std()
        val_mean[i] = val_arr[mask].mean()
        val_std[i] = val_arr[mask].std()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(
        unique_k,
        auc_mean,
        yerr=auc_std,
        marker="o",
        label="Conditioned AUC",
        capsize=3,
    )
    ax.errorbar(
        unique_k,
        val_mean,
        yerr=val_std,
        marker="s",
        label="Valence accuracy",
        capsize=3,
    )
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Chance (0.5)")
    ax.set_xscale("log")
    ax.set_xlabel("Number of memories K")
    ax.set_ylabel("Score")
    ax.set_title("Candidate-odor decoding vs number of stored memories")
    ax.set_ylim(0.0, 1.05)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    """Run the Figure 1 sweep, write CSV, and save the summary plot."""
    rows = run_sweep()
    save_results(rows, RESULTS_CSV)
    print(f"Wrote {RESULTS_CSV}")

    plot_fig1(rows, FIGURE_PNG)
    print(f"Wrote {FIGURE_PNG}")


if __name__ == "__main__":
    main()
