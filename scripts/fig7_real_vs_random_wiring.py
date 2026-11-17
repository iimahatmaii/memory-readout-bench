"""Figure 7: candidate-odor AUC vs K for real vs degree-matched PN→KC wiring.

Three wirings: (1) hemibrain J at min_synapses=3 with zero-partner KCs dropped;
(2) degree-matched random control of (1), redrawn each seed; (3) hemibrain J at
min_synapses=5 with zero-partner KCs dropped. Same K sweep, F, ETA, seeds, and
candidate decoder as Figure 1. Saves results/fig7.csv and
figures/fig7_real_vs_random_wiring.png.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mrb.circuit import F, build_degree_matched_J, encode_odors, sample_odors
from mrb.decoders import candidate_odor_decode
from mrb.learning import ETA, train_memories
from mrb.metrics import conditioned_auc
from mrb.realwiring import drop_zero_partner_kcs, load_real_J

# Match Figure 1.
K_VALUES = [1, 2, 5, 10, 20, 40, 80, 160, 320, 640]
SEEDS = list(range(20))
N_DISTRACTORS = 100
N_OVERLAP_ODORS = 100

WIRING_REAL_MIN3 = "real_min3"
WIRING_DEGREE_MATCHED = "degree_matched"
WIRING_REAL_MIN5 = "real_min5"
WIRING_NAMES = [WIRING_REAL_MIN3, WIRING_DEGREE_MATCHED, WIRING_REAL_MIN5]

REPO_ROOT = Path(__file__).resolve().parents[1]
NPZ_PATH = REPO_ROOT / "data" / "hemibrain_pn_kc.npz"
RESULTS_CSV = REPO_ROOT / "results" / "fig7.csv"
FIGURE_PNG = REPO_ROOT / "figures" / "fig7_real_vs_random_wiring.png"

FIELDNAMES = ["wiring", "K", "seed", "conditioned_auc"]


def mean_partners_per_kc(J: np.ndarray) -> float:
    """Mean number of PN partners per Kenyon cell (binary in-degree).

    Biologically: each nonzero entry is one PN→KC claw / contact after
    synapse-count thresholding.
    """
    return float(np.sum(J > 0.0, axis=1).mean())


def mean_pairwise_kc_overlap(codes: np.ndarray) -> float:
    """Mean fraction of shared active KCs across distinct odor pairs.

    Biologically: random odors map through fixed PN→KC wiring to sparse codes;
    overlap is ``(k_i · k_j) / n_active`` with ``n_active = sum(k_i)``.

    Parameters
    ----------
    codes : binary KC codes, shape (n_odors, n_kc).

    Returns
    -------
    mean_overlap : average pairwise shared fraction in [0, 1].
    """
    n = codes.shape[0]
    n_active = float(codes[0].sum())
    if n_active < 1:
        raise ValueError("KC codes must have at least one active cell")
    total = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += float(codes[i] @ codes[j]) / n_active
            count += 1
    return total / count


def load_filtered_real_J(path: Path, min_synapses: int) -> np.ndarray:
    """Load binarized hemibrain J and drop KCs with no PN partners.

    Biologically: weak contacts below ``min_synapses`` are treated as absent;
    KCs left with zero partners cannot encode odors in this model.
    """
    J = load_real_J(path, binarize=True, min_synapses=min_synapses)
    return drop_zero_partner_kcs(J)


def prepare_wirings(path: Path = NPZ_PATH) -> dict[str, np.ndarray]:
    """Build the three fixed/template wirings used by the Figure 7 sweep.

    Returns
    -------
    wirings : mapping name → J. Degree-matched is a template whose row degrees
        are re-sampled each seed; real matrices are reused as-is.
    """
    J_min3 = load_filtered_real_J(path, min_synapses=3)
    J_min5 = load_filtered_real_J(path, min_synapses=5)
    return {
        WIRING_REAL_MIN3: J_min3,
        WIRING_DEGREE_MATCHED: J_min3,  # degree template; redrawn in make_J
        WIRING_REAL_MIN5: J_min5,
    }


def make_J(
    wiring: str,
    templates: dict[str, np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """Return the PN→KC matrix for one wiring condition and seed.

    Biologically: real wirings are fixed anatomy; the degree-matched control
    redraws PN partners while keeping each KC's claw count from min_synapses=3.
    """
    if wiring == WIRING_DEGREE_MATCHED:
        template = templates[WIRING_DEGREE_MATCHED]
        degrees = (template > 0.0).sum(axis=1).astype(int)
        return build_degree_matched_J(degrees, n_pn=template.shape[1], rng=rng)
    return templates[wiring]


def print_wiring_stats(
    templates: dict[str, np.ndarray],
    path: Path = NPZ_PATH,
) -> None:
    """Print n_kc, n_pn, mean partners, and mean KC-code overlap per wiring.

    Overlap uses 100 random odors through a fixed degree-matched draw (seed 0)
    for the null model, and the real matrices for the other two conditions.
    """
    print(f"Wiring source: {path}", flush=True)
    for i, name in enumerate(WIRING_NAMES):
        # Independent seed per wiring so overlap uses a fresh degree-matched draw
        # and comparable random odor sets.
        rng = np.random.default_rng(1000 + i)
        J = make_J(name, templates, rng)
        n_kc, n_pn = J.shape
        mean_p = mean_partners_per_kc(J)
        odors = sample_odors(N_OVERLAP_ODORS, n_pn=n_pn, rng=rng)
        codes = encode_odors(J, odors, f=F)
        overlap = mean_pairwise_kc_overlap(codes)
        print(
            f"  {name}: n_kc={n_kc}, n_pn={n_pn}, "
            f"mean_partners={mean_p:.4f}, "
            f"mean_kc_overlap(100 odors)={overlap:.4f}",
            flush=True,
        )


def run_one(
    wiring: str,
    K: int,
    seed: int,
    templates: dict[str, np.ndarray],
) -> dict[str, float | int | str]:
    """Train K memories on one wiring and score candidate-odor AUC.

    Biologically: each seed is an independent animal (random odors / valences;
    for the null model, also a fresh degree-matched projection). AUC asks
    whether depressed KC→MBON synapses rank true memories above novel odors.

    Parameters
    ----------
    wiring : one of WIRING_NAMES.
    K : number of conditioned odor–dopamine pairings.
    seed : RNG seed for degree-matched redraw (if any), memories, distractors.
    templates : output of ``prepare_wirings``.

    Returns
    -------
    row : dict with wiring, K, seed, conditioned_auc.
    """
    rng = np.random.default_rng(seed)
    J = make_J(wiring, templates, rng)
    W, memories = train_memories(J, n_memories=K, rng=rng, eta=ETA, f=F)

    conditioned = np.stack([odor for odor, _ in memories], axis=0)
    distractors = sample_odors(N_DISTRACTORS, n_pn=J.shape[1], rng=rng)
    candidates = np.vstack([conditioned, distractors])
    scores, _ = candidate_odor_decode(W, J, candidates, f=F)

    y = np.array([1] * K + [0] * N_DISTRACTORS)
    auc = conditioned_auc(y, scores)
    return {
        "wiring": wiring,
        "K": K,
        "seed": seed,
        "conditioned_auc": auc,
    }


def run_sweep(
    templates: dict[str, np.ndarray] | None = None,
    k_values: list[int] | None = None,
    seeds: list[int] | None = None,
    wirings: list[str] | None = None,
) -> list[dict[str, float | int | str]]:
    """Sweep wiring × K × seeds and return one row per trial."""
    if templates is None:
        templates = prepare_wirings()
    if k_values is None:
        k_values = K_VALUES
    if seeds is None:
        seeds = SEEDS
    if wirings is None:
        wirings = WIRING_NAMES

    rows: list[dict[str, float | int | str]] = []
    n_total = len(wirings) * len(k_values) * len(seeds)
    done = 0
    for wiring in wirings:
        for K in k_values:
            for seed in seeds:
                rows.append(run_one(wiring, K, seed, templates))
                done += 1
                print(
                    f"[{done}/{n_total}] wiring={wiring}, K={K}, seed={seed}",
                    flush=True,
                )
    return rows


def save_results(
    rows: list[dict[str, float | int | str]],
    path: Path = RESULTS_CSV,
) -> None:
    """Write per-(wiring, K, seed) AUC to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def plot_fig7(
    rows: list[dict[str, float | int | str]],
    out_path: Path = FIGURE_PNG,
) -> None:
    """Plot mean ± SD conditioned AUC vs K for each wiring (log x-axis).

    Biologically: if real PN→KC anatomy improves (or hurts) memory readout
    beyond claw counts alone, the real curves separate from the degree-matched
    null. Chance AUC is 0.5.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    markers = {
        WIRING_REAL_MIN3: "o",
        WIRING_DEGREE_MATCHED: "s",
        WIRING_REAL_MIN5: "^",
    }
    labels = {
        WIRING_REAL_MIN3: "Real J (min_synapses=3)",
        WIRING_DEGREE_MATCHED: "Degree-matched random",
        WIRING_REAL_MIN5: "Real J (min_synapses=5)",
    }

    k_arr = np.array([r["K"] for r in rows], dtype=int)
    wiring_arr = np.array([r["wiring"] for r in rows])
    auc_arr = np.array([r["conditioned_auc"] for r in rows], dtype=float)
    unique_k = np.array(sorted(set(k_arr.tolist())), dtype=float)

    for wiring in WIRING_NAMES:
        means = np.empty(len(unique_k))
        stds = np.empty(len(unique_k))
        for i, K in enumerate(unique_k):
            mask = (wiring_arr == wiring) & (k_arr == int(K))
            means[i] = auc_arr[mask].mean()
            stds[i] = auc_arr[mask].std()
        ax.errorbar(
            unique_k,
            means,
            yerr=stds,
            marker=markers[wiring],
            label=labels[wiring],
            capsize=3,
        )

    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Chance (0.5)")
    ax.set_xscale("log")
    ax.set_xlabel("Number of memories K")
    ax.set_ylabel("Conditioned AUC")
    ax.set_title("Candidate-odor decoding: real vs degree-matched PN→KC wiring")
    ax.set_ylim(0.0, 1.05)
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    """Print wiring stats, run the sweep, write CSV and figure."""
    templates = prepare_wirings()
    print_wiring_stats(templates)
    rows = run_sweep(templates=templates)
    save_results(rows, RESULTS_CSV)
    print(f"Wrote {RESULTS_CSV}")
    plot_fig7(rows, FIGURE_PNG)
    print(f"Wrote {FIGURE_PNG}")


if __name__ == "__main__":
    main()
