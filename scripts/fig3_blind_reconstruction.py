"""Figure 3: blind odor reconstruction quality vs K under measurement noise.

For each K and seed: build J, train K memories, then for each measurement
condition degrade W, run blind_decode, and for each true memory record the
centered cosine between the valence-matched estimate and the true odor.
Aggregates mean centered cosine across seeds/memories and saves
results/fig3.csv plus figures/fig3_blind_reconstruction.png.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mrb.circuit import build_J
from mrb.decoders import blind_decode
from mrb.learning import train_memories
from mrb.measurement import degrade
from mrb.metrics import centered_cosine

K_VALUES = [1, 2, 3, 5, 10]
SEEDS = list(range(20))

# Named EM observation conditions (applied one at a time to the true W).
CONDITIONS: list[tuple[str, dict[str, float]]] = [
    ("perfect", {"dropout": 0.0, "sigma": 0.0, "floor": 0.0}),
    ("dropout=0.5", {"dropout": 0.5, "sigma": 0.0, "floor": 0.0}),
    ("floor=0.2", {"dropout": 0.0, "sigma": 0.0, "floor": 0.2}),
]

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = REPO_ROOT / "results" / "fig3.csv"
FIGURE_PNG = REPO_ROOT / "figures" / "fig3_blind_reconstruction.png"

FIELDNAMES = ["K", "seed", "condition", "memory_idx", "valence", "centered_cosine"]


def run_one(K: int, seed: int) -> list[dict[str, float | int | str]]:
    """Train K memories once, then score blind reconstructions per condition.

    Biologically: one seed is one animal (wiring + memories). Each condition is
    a different model of what EM can see of the same underlying synapses. Blind
    decode recovers a PN-space odor estimate from depressed KC→MBON weights
    alone, without candidate odors.

    Parameters
    ----------
    K : number of conditioned odor–dopamine pairings.
    seed : RNG seed for J, memories, and measurement noise.

    Returns
    -------
    rows : one dict per (condition, memory) with K, seed, condition,
        memory_idx, valence, centered_cosine (NaN if that valence estimate is
        missing).
    """
    rng = np.random.default_rng(seed)
    J = build_J(rng=rng)
    W, memories = train_memories(J, n_memories=K, rng=rng)

    rows: list[dict[str, float | int | str]] = []
    for cond_idx, (name, kwargs) in enumerate(CONDITIONS):
        # Independent measurement RNG per condition so noise draws do not couple.
        meas_rng = np.random.default_rng([seed, cond_idx])
        W_obs = degrade(W, rng=meas_rng, **kwargs)
        estimates = blind_decode(W_obs, J)

        for mem_idx, (odor, valence) in enumerate(memories):
            estimate = estimates[valence]
            if estimate is None:
                sim = float("nan")
            else:
                sim = centered_cosine(estimate, odor)
            rows.append(
                {
                    "K": K,
                    "seed": seed,
                    "condition": name,
                    "memory_idx": mem_idx,
                    "valence": valence,
                    "centered_cosine": sim,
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
    rows : list of dicts with K, seed, condition, memory_idx, valence,
        centered_cosine.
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
    """Write per-(K, seed, condition, memory) metrics to CSV.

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


def plot_fig3(
    rows: list[dict[str, float | int | str]], out_path: Path = FIGURE_PNG
) -> None:
    """Plot mean centered cosine vs K, one line per measurement condition.

    Biologically: as more memories share a compartment, depressed KC sets
    overlap and the mean-J back-projection mixes odor patterns. Measurement
    dropout and dynamic-range floors further degrade the recoverable footprint.

    Parameters
    ----------
    rows : sweep results with keys K, condition, centered_cosine.
    out_path : path for the PNG figure.
    """
    k_arr = np.array([r["K"] for r in rows], dtype=int)
    cond_arr = np.array([r["condition"] for r in rows])
    sim_arr = np.array([r["centered_cosine"] for r in rows], dtype=float)

    unique_k = np.array(sorted(set(k_arr.tolist())), dtype=float)
    condition_names = [name for name, _ in CONDITIONS]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name in condition_names:
        means = np.empty(len(unique_k))
        for i, K in enumerate(unique_k):
            mask = (k_arr == int(K)) & (cond_arr == name)
            means[i] = np.nanmean(sim_arr[mask])
        ax.plot(unique_k, means, marker="o", label=name)

    ax.set_xlabel("Number of memories K")
    ax.set_ylabel("Mean centered cosine")
    ax.set_title("Blind odor reconstruction under EM measurement degradation")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    """Run the Figure 3 sweep, write CSV, and save the summary plot."""
    rows = run_sweep()
    save_results(rows, RESULTS_CSV)
    print(f"Wrote {RESULTS_CSV}")

    plot_fig3(rows, FIGURE_PNG)
    print(f"Wrote {FIGURE_PNG}")


if __name__ == "__main__":
    main()
