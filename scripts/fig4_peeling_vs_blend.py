"""Figure 4: peel decoder vs blind blend baseline as memory load K grows.

For each K and seed: train memories, then per valence group compare
(a) blind_decode blend scored as mean centered cosine to each true odor of
that valence, vs (b) peel_decode scored with matched_cosine. Also record
found/true estimate counts. Saves results/fig4.csv and
figures/fig4_peeling_vs_blend.png.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mrb.circuit import build_J
from mrb.decoders import blind_decode, peel_decode
from mrb.learning import PUNISH, REWARD, train_memories
from mrb.metrics import centered_cosine, matched_cosine

K_VALUES = [1, 2, 3, 5, 10, 20]
SEEDS = list(range(10))

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = REPO_ROOT / "results" / "fig4.csv"
FIGURE_PNG = REPO_ROOT / "figures" / "fig4_peeling_vs_blend.png"

FIELDNAMES = [
    "K",
    "seed",
    "valence",
    "decoder",
    "similarity",
    "found_ratio",
    "n_true",
    "n_found",
]


def _odors_by_valence(
    memories: list[tuple[np.ndarray, str]],
) -> dict[str, list[np.ndarray]]:
    """Group conditioned PN patterns by punish/reward teaching signal."""
    groups: dict[str, list[np.ndarray]] = {PUNISH: [], REWARD: []}
    for odor, valence in memories:
        groups[valence].append(odor)
    return groups


def blend_mean_cosine(
    estimate: np.ndarray | None, true_odors: list[np.ndarray]
) -> float:
    """Mean centered cosine of one blend estimate against each true odor.

    Biologically: the blind decoder returns a single PN pattern that is the
    mean of all depressed KC input rows — a blend of every memory in that
    compartment. Scoring it against each true odor (then averaging) shows how
    well that single blend matches the set.

    Parameters
    ----------
    estimate : blind_decode PN estimate, or None if no depressed synapses.
    true_odors : ground-truth conditioned odors of the same valence.

    Returns
    -------
    mean_sim : mean centered cosine, or NaN if estimate is None / no truths.
    """
    if estimate is None or len(true_odors) == 0:
        return float("nan")
    return float(np.mean([centered_cosine(estimate, t) for t in true_odors]))


def run_one(K: int, seed: int) -> list[dict[str, float | int | str]]:
    """Train K memories and score blend vs peel per valence group.

    Biologically: one seed is one animal. As K grows, same-valence memories
    share a depressed KC pool; peeling tries to unmix them while the blend
    baseline stays a single average.

    Parameters
    ----------
    K : number of conditioned odor–dopamine pairings.
    seed : RNG seed for J, memories, and peel search.

    Returns
    -------
    rows : one dict per (valence with ≥1 true memory, decoder).
    """
    rng = np.random.default_rng(seed)
    J = build_J(rng=rng)
    W, memories = train_memories(J, n_memories=K, rng=rng)
    groups = _odors_by_valence(memories)

    blend = blind_decode(W, J)
    peel_rng = np.random.default_rng([seed, 1])
    peel = peel_decode(W, J, rng=peel_rng)

    rows: list[dict[str, float | int | str]] = []
    for valence in (PUNISH, REWARD):
        true_odors = groups[valence]
        n_true = len(true_odors)
        if n_true == 0:
            continue

        # (a) blend baseline
        est_b = blend[valence]
        n_found_b = 0 if est_b is None else 1
        rows.append(
            {
                "K": K,
                "seed": seed,
                "valence": valence,
                "decoder": "blend",
                "similarity": blend_mean_cosine(est_b, true_odors),
                "found_ratio": n_found_b / n_true,
                "n_true": n_true,
                "n_found": n_found_b,
            }
        )

        # (b) peel decoder
        est_p = peel[valence]
        n_found_p = len(est_p)
        rows.append(
            {
                "K": K,
                "seed": seed,
                "valence": valence,
                "decoder": "peel",
                "similarity": matched_cosine(est_p, true_odors),
                "found_ratio": n_found_p / n_true,
                "n_true": n_true,
                "n_found": n_found_p,
            }
        )
    return rows


def run_sweep(
    k_values: list[int] | None = None,
    seeds: list[int] | None = None,
) -> list[dict[str, float | int | str]]:
    """Sweep K × seeds for blend vs peel comparison.

    Parameters
    ----------
    k_values : memory loads to evaluate.
    seeds : RNG seeds (independent animals).

    Returns
    -------
    rows : list of per-(K, seed, valence, decoder) metric dicts.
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
    """Write per-(K, seed, valence, decoder) metrics to CSV.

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


def plot_fig4(
    rows: list[dict[str, float | int | str]], out_path: Path = FIGURE_PNG
) -> None:
    """Two panels: similarity vs K and found/true count ratio vs K.

    Biologically: peel should keep higher matched cosine than the blend as
    more same-valence memories share a compartment, and recover a count closer
    to the true number of memories.

    Parameters
    ----------
    rows : sweep results with keys K, decoder, similarity, found_ratio.
    out_path : path for the PNG figure.
    """
    k_arr = np.array([r["K"] for r in rows], dtype=int)
    dec_arr = np.array([r["decoder"] for r in rows])
    sim_arr = np.array([r["similarity"] for r in rows], dtype=float)
    ratio_arr = np.array([r["found_ratio"] for r in rows], dtype=float)

    unique_k = np.array(sorted(set(k_arr.tolist())), dtype=float)
    decoders = ["blend", "peel"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    for name in decoders:
        means_sim = np.empty(len(unique_k))
        means_ratio = np.empty(len(unique_k))
        for i, K in enumerate(unique_k):
            mask = (k_arr == int(K)) & (dec_arr == name)
            means_sim[i] = np.nanmean(sim_arr[mask])
            means_ratio[i] = np.nanmean(ratio_arr[mask])
        axes[0].plot(unique_k, means_sim, marker="o", label=name)
        axes[1].plot(unique_k, means_ratio, marker="o", label=name)

    axes[0].set_xlabel("Number of memories K")
    axes[0].set_ylabel("Matched / mean centered cosine")
    axes[0].set_title("Odor similarity vs K")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].legend()
    axes[0].grid(True, which="both", alpha=0.3)

    axes[1].set_xlabel("Number of memories K")
    axes[1].set_ylabel("Found / true count")
    axes[1].set_title("Estimate count ratio vs K")
    axes[1].legend()
    axes[1].grid(True, which="both", alpha=0.3)

    fig.suptitle("Peel decoder vs blind blend baseline")
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    """Run the Figure 4 sweep, write CSV, and save the summary plot."""
    rows = run_sweep()
    save_results(rows, RESULTS_CSV)
    print(f"Wrote {RESULTS_CSV}")

    plot_fig4(rows, FIGURE_PNG)
    print(f"Wrote {FIGURE_PNG}")


if __name__ == "__main__":
    main()
