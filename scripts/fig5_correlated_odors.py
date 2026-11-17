"""Figure 5: candidate-odor decoding under correlated odor families.

For each rho, K, and seed: build J, draw a shared PN base, generate K
conditioned odors and 100 distractors from correlated_odors, assign random
valences, train by applying depression to encode_odors codes from init_W,
then score with candidate_odor_decode. Also record mean pairwise KC-code
overlap among 50 correlated odors. Saves results/fig5.csv and
figures/fig5_correlated_odors.png.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mrb.circuit import N_PN, build_J, encode_odors
from mrb.decoders import candidate_odor_decode
from mrb.learning import PUNISH, REWARD, apply_depression, init_W
from mrb.metrics import conditioned_auc, valence_accuracy
from mrb.odors import correlated_odors

RHO_VALUES = [0.0, 0.25, 0.5, 0.75, 0.9]
K_VALUES = [5, 20, 80]
SEEDS = list(range(20))
N_DISTRACTORS = 100
N_OVERLAP_ODORS = 50
N_ACTIVE = 100  # round(0.05 * 2000)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = REPO_ROOT / "results" / "fig5.csv"
FIGURE_PNG = REPO_ROOT / "figures" / "fig5_correlated_odors.png"

FIELDNAMES = [
    "rho",
    "K",
    "seed",
    "conditioned_auc",
    "valence_accuracy",
    "mean_kc_overlap",
]


def mean_pairwise_kc_overlap(codes: np.ndarray, n_active: int = N_ACTIVE) -> float:
    """Mean fraction of the active KC set shared between distinct odor pairs.

    Biologically: correlated PN patterns map through the same sparse projection
    to overlapping Kenyon-cell codes. Overlap is ``(k_i · k_j) / n_active`` —
    the fraction of the ~100 winners in common.

    Parameters
    ----------
    codes : binary KC codes, shape (n_odors, n_kc).
    n_active : number of winners per odor (project-scale k-WTA count).

    Returns
    -------
    mean_overlap : average pairwise shared fraction in [0, 1].
    """
    n = codes.shape[0]
    total = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += float(codes[i] @ codes[j]) / n_active
            count += 1
    return total / count


def run_one(rho: float, K: int, seed: int) -> dict[str, float | int]:
    """One (rho, K, seed) trial: train on correlated odors and decode.

    Biologically: one seed is one animal (wiring + base odor family). Higher
    rho makes conditioned and distractor odors share more PN / KC activity,
    so the depression footprint of true memories is harder to separate from
    related distractors.

    Parameters
    ----------
    rho : shared-base weight for correlated_odors.
    K : number of conditioned odor–dopamine pairings.
    seed : RNG seed for J, base, odors, and valences.

    Returns
    -------
    row : dict with rho, K, seed, conditioned_auc, valence_accuracy,
        mean_kc_overlap.
    """
    rng = np.random.default_rng(seed)
    J = build_J(rng=rng)
    base = rng.random(N_PN)

    conditioned = correlated_odors(K, rho=rho, base=base, rng=rng)
    distractors = correlated_odors(N_DISTRACTORS, rho=rho, base=base, rng=rng)

    true_valences = [str(rng.choice([PUNISH, REWARD])) for _ in range(K)]
    codes = encode_odors(J, conditioned)
    W = init_W(J.shape[0])
    for i in range(K):
        W = apply_depression(W, codes[i], true_valences[i])

    candidates = np.vstack([conditioned, distractors])
    scores, predicted_valences = candidate_odor_decode(W, J, candidates)

    y = np.array([1] * K + [0] * N_DISTRACTORS)
    auc = conditioned_auc(y, scores)
    v_acc = valence_accuracy(true_valences, predicted_valences[:K])

    overlap_odors = correlated_odors(N_OVERLAP_ODORS, rho=rho, base=base, rng=rng)
    overlap_codes = encode_odors(J, overlap_odors)
    overlap = mean_pairwise_kc_overlap(overlap_codes)

    return {
        "rho": rho,
        "K": K,
        "seed": seed,
        "conditioned_auc": auc,
        "valence_accuracy": v_acc,
        "mean_kc_overlap": overlap,
    }


def run_sweep(
    rho_values: list[float] | None = None,
    k_values: list[int] | None = None,
    seeds: list[int] | None = None,
) -> list[dict[str, float | int]]:
    """Sweep rho × K × seeds for correlated-odor decoding.

    Parameters
    ----------
    rho_values : shared-base weights to evaluate.
    k_values : memory loads to evaluate.
    seeds : RNG seeds (independent animals).

    Returns
    -------
    rows : list of per-(rho, K, seed) metric dicts.
    """
    if rho_values is None:
        rho_values = RHO_VALUES
    if k_values is None:
        k_values = K_VALUES
    if seeds is None:
        seeds = SEEDS

    rows: list[dict[str, float | int]] = []
    n_total = len(rho_values) * len(k_values) * len(seeds)
    done = 0
    for rho in rho_values:
        for K in k_values:
            for seed in seeds:
                rows.append(run_one(rho, K, seed))
                done += 1
                print(
                    f"[{done}/{n_total}] rho={rho}, K={K}, seed={seed}",
                    flush=True,
                )
    return rows


def save_results(
    rows: list[dict[str, float | int]], path: Path = RESULTS_CSV
) -> None:
    """Write per-(rho, K, seed) metrics to CSV.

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


def plot_fig5(
    rows: list[dict[str, float | int]], out_path: Path = FIGURE_PNG
) -> None:
    """Two panels: mean AUC vs rho (per K) and mean KC-code overlap vs rho.

    Biologically: as odor families share more PN activity, candidate ranking
    of true memories against related distractors should degrade, while KC
    population overlap among family members rises.

    Parameters
    ----------
    rows : sweep results with keys rho, K, conditioned_auc, mean_kc_overlap.
    out_path : path for the PNG figure.
    """
    rho_arr = np.array([r["rho"] for r in rows], dtype=float)
    k_arr = np.array([r["K"] for r in rows], dtype=int)
    auc_arr = np.array([r["conditioned_auc"] for r in rows], dtype=float)
    overlap_arr = np.array([r["mean_kc_overlap"] for r in rows], dtype=float)

    unique_rho = np.array(sorted(set(rho_arr.tolist())), dtype=float)
    unique_k = sorted(set(k_arr.tolist()))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    for K in unique_k:
        means = np.empty(len(unique_rho))
        for i, rho in enumerate(unique_rho):
            mask = (rho_arr == rho) & (k_arr == K)
            means[i] = auc_arr[mask].mean()
        axes[0].plot(unique_rho, means, marker="o", label=f"K={K}")

    axes[0].axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Chance (0.5)")
    axes[0].set_xlabel("Odor correlation ρ")
    axes[0].set_ylabel("Mean conditioned AUC")
    axes[0].set_title("Decoding AUC vs odor correlation")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].legend()
    axes[0].grid(True, which="both", alpha=0.3)

    overlap_mean = np.empty(len(unique_rho))
    for i, rho in enumerate(unique_rho):
        overlap_mean[i] = overlap_arr[rho_arr == rho].mean()
    axes[1].plot(unique_rho, overlap_mean, marker="o", color="C0")
    axes[1].set_xlabel("Odor correlation ρ")
    axes[1].set_ylabel("Mean pairwise KC-code overlap")
    axes[1].set_title("KC-code overlap vs odor correlation")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, which="both", alpha=0.3)

    fig.suptitle("Candidate-odor decoding under correlated odors")
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    """Run the Figure 5 sweep, write CSV, and save the summary plot."""
    rows = run_sweep()
    save_results(rows, RESULTS_CSV)
    print(f"Wrote {RESULTS_CSV}")

    plot_fig5(rows, FIGURE_PNG)
    print(f"Wrote {FIGURE_PNG}")


if __name__ == "__main__":
    main()
