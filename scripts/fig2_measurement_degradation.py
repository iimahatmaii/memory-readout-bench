"""Figure 2: candidate-odor AUC vs K under EM measurement degradation.

For each K and seed: build J, train K memories, then for each measurement
condition degrade W, score conditioned odors plus 100 distractors, and record
conditioned AUC. Aggregates mean AUC across seeds and saves results/fig2.csv
plus figures/fig2_measurement_degradation.png.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mrb.circuit import build_J, sample_odors
from mrb.decoders import candidate_odor_decode
from mrb.learning import train_memories
from mrb.measurement import degrade
from mrb.metrics import conditioned_auc

K_VALUES = [1, 2, 5, 10, 20, 40, 80, 160, 320, 640]
SEEDS = list(range(20))
N_DISTRACTORS = 100

# Named EM observation conditions (applied one at a time to the true W).
CONDITIONS: list[tuple[str, dict[str, float]]] = [
    ("perfect", {"dropout": 0.0, "sigma": 0.0, "floor": 0.0}),
    ("sigma=0.5", {"dropout": 0.0, "sigma": 0.5, "floor": 0.0}),
    ("sigma=1.0", {"dropout": 0.0, "sigma": 1.0, "floor": 0.0}),
    ("floor=0.2", {"dropout": 0.0, "sigma": 0.0, "floor": 0.2}),
    ("dropout=0.5", {"dropout": 0.5, "sigma": 0.0, "floor": 0.0}),
]

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = REPO_ROOT / "results" / "fig2.csv"
FIGURE_PNG = REPO_ROOT / "figures" / "fig2_measurement_degradation.png"

FIELDNAMES = ["K", "seed", "condition", "conditioned_auc"]


def run_one(K: int, seed: int) -> list[dict[str, float | int | str]]:
    """Train K memories once, then score AUC under each measurement condition.

    Biologically: one seed is one animal (wiring + memories). Each condition is
    a different model of what EM can see of the same underlying synapses.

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
    for cond_idx, (name, kwargs) in enumerate(CONDITIONS):
        # Independent measurement RNG per condition so noise draws do not couple.
        meas_rng = np.random.default_rng([seed, cond_idx])
        W_obs = degrade(W, rng=meas_rng, **kwargs)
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


def plot_fig2(
    rows: list[dict[str, float | int | str]], out_path: Path = FIGURE_PNG
) -> None:
    """Plot mean AUC vs K (log x-axis), one line per measurement condition.

    Biologically: noisy size-to-weight mapping, clipped dynamic range, and
    missed synapses all erase memory footprints that the perfect-connectome
    decoder (Figure 1) could still read. Chance ranking is AUC = 0.5.

    Parameters
    ----------
    rows : sweep results with keys K, condition, conditioned_auc.
    out_path : path for the PNG figure.
    """
    k_arr = np.array([r["K"] for r in rows], dtype=int)
    cond_arr = np.array([r["condition"] for r in rows])
    auc_arr = np.array([r["conditioned_auc"] for r in rows], dtype=float)

    unique_k = np.array(sorted(set(k_arr.tolist())), dtype=float)
    condition_names = [name for name, _ in CONDITIONS]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in condition_names:
        means = np.empty(len(unique_k))
        for i, K in enumerate(unique_k):
            mask = (k_arr == int(K)) & (cond_arr == name)
            means[i] = auc_arr[mask].mean()
        ax.plot(unique_k, means, marker="o", label=name)

    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Chance (0.5)")
    ax.set_xscale("log")
    ax.set_xlabel("Number of memories K")
    ax.set_ylabel("Conditioned AUC")
    ax.set_title("Candidate-odor decoding under EM measurement degradation")
    ax.set_ylim(0.0, 1.05)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    """Run the Figure 2 sweep, write CSV, and save the summary plot."""
    rows = run_sweep()
    save_results(rows, RESULTS_CSV)
    print(f"Wrote {RESULTS_CSV}")

    plot_fig2(rows, FIGURE_PNG)
    print(f"Wrote {FIGURE_PNG}")


if __name__ == "__main__":
    main()
