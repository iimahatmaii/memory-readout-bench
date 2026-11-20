"""Figure 10: candidate-odor readout on real KC→MBON channels.

Real hemibrain PN→KC wiring (min_synapses=3, zero-partner KCs dropped),
glomerular odors, and degree normalization as in Figure 9. Each memory
depresses one of 36 MBON-type channels drawn uniformly with replacement.
Scores K trained odors and K fresh distractors per seed.

Default sweep: seeds 3000–3049, K in {80, 160, 320, 640, 1280},
writes results/fig10_scores.csv and results/fig10_channels.csv.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from mrb.circuit import F, NORMALIZE_DEGREE, NORMALIZE_NONE, NORMALIZE_ZSCORE
from mrb.decoders import candidate_odor_decode_channels
from mrb.learning import ETA, train_memories_channels
from mrb.metrics import conditioned_auc
from mrb.odors import sample_glomerular_odors
from mrb.realmbon import load_kc_mbon_channels
from mrb.realwiring import load_pn_types, load_real_J, pn_glomeruli

K_VALUES = [80, 160, 320, 640, 1280]
SEED_START = 3000
N_SEEDS = 50
MIN_SYNAPSES = 3

REPO_ROOT = Path(__file__).resolve().parents[1]
PN_NPZ = REPO_ROOT / "data" / "hemibrain_pn_kc.npz"
MBON_NPZ = REPO_ROOT / "data" / "hemibrain_kc_mbon.npz"
RESULTS_CSV = REPO_ROOT / "results" / "fig10_scores.csv"
CHANNELS_CSV = REPO_ROOT / "results" / "fig10_channels.csv"

SCORE_FIELDS = ["seed", "K", "kind", "true_channel", "pred_channel", "score"]
NORMALIZE_CHOICES = [NORMALIZE_NONE, NORMALIZE_DEGREE, NORMALIZE_ZSCORE]


def load_real_min3(path: Path = PN_NPZ) -> tuple[np.ndarray, np.ndarray]:
    """Load binarized hemibrain J and the KC body ids that remain.

    Biologically: contacts below 3 synapses are treated as absent, and Kenyon
    cells left with no PN partner cannot encode odors, so those rows are
    dropped. The returned ids are in the same order as the remaining rows.

    Returns
    -------
    J : binary array, shape (n_kc_kept, n_pn).
    kc_ids_kept : int64 array, shape (n_kc_kept,).
    """
    data = np.load(path)
    if "kc_ids" not in data.files:
        raise KeyError(f"{path} must contain array 'kc_ids'")
    kc_ids = np.asarray(data["kc_ids"], dtype=np.int64).ravel()
    J_full = load_real_J(path, binarize=True, min_synapses=MIN_SYNAPSES)
    if J_full.shape[0] != len(kc_ids):
        raise ValueError(
            f"kc_ids length {len(kc_ids)} != J rows {J_full.shape[0]}"
        )
    keep = np.any(J_full != 0.0, axis=1)
    return J_full[keep], kc_ids[keep]


def run_one(
    J: np.ndarray,
    W0: np.ndarray,
    glomeruli: np.ndarray,
    K: int,
    seed: int,
    normalize: str,
) -> list[dict[str, float | int | str]]:
    """Train K channel-tagged memories and score them against K distractors.

    Biologically: each seed is one animal. A memory is an odor plus the MBON
    type that received dopamine. Distractors were never paired, so their true
    channel is recorded as -1.

    Returns
    -------
    rows : one dict per scored odor (trained, then distractors).
    """
    rng = np.random.default_rng(seed)
    W, memories = train_memories_channels(
        J,
        n_memories=K,
        W0=W0,
        rng=rng,
        eta=ETA,
        f=F,
        normalize=normalize,
        glomeruli=glomeruli,
    )
    trained = np.stack([odor for odor, _ in memories], axis=0)
    true_channels = [int(ch) for _, ch in memories]
    distractors = sample_glomerular_odors(K, glomeruli, rng=rng)
    candidates = np.vstack([trained, distractors])
    scores, pred = candidate_odor_decode_channels(
        W, W0, J, candidates, f=F, normalize=normalize
    )

    rows: list[dict[str, float | int | str]] = []
    for i in range(K):
        rows.append(
            {
                "seed": seed,
                "K": K,
                "kind": "trained",
                "true_channel": true_channels[i],
                "pred_channel": int(pred[i]),
                "score": float(scores[i]),
            }
        )
    for i in range(K):
        rows.append(
            {
                "seed": seed,
                "K": K,
                "kind": "distractor",
                "true_channel": -1,
                "pred_channel": int(pred[K + i]),
                "score": float(scores[K + i]),
            }
        )
    return rows


def write_scores(rows: list[dict[str, float | int | str]], path: Path) -> None:
    """Write one CSV row per scored odor."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SCORE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_channels(type_names: np.ndarray, coverage: np.ndarray, path: Path) -> None:
    """Write MBON type name and KC coverage for each channel."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["mbon_type", "coverage"])
        writer.writeheader()
        for name, cov in zip(type_names.tolist(), coverage.tolist()):
            writer.writerow({"mbon_type": name, "coverage": float(cov)})


def print_summary(rows: list[dict[str, float | int | str]]) -> None:
    """Print mean conditioned AUC and channel-ID accuracy at each K.

    Biologically: AUC asks whether trained odors outrank distractors. Channel
    accuracy asks whether the channel with the largest fractional drop is the
    one that was depressed. Both are averaged across seeds.
    """
    k_values = sorted({int(r["K"]) for r in rows})
    for K in k_values:
        seeds = sorted({int(r["seed"]) for r in rows if int(r["K"]) == K})
        aucs: list[float] = []
        accs: list[float] = []
        for seed in seeds:
            block = [r for r in rows if int(r["K"]) == K and int(r["seed"]) == seed]
            y = np.array([1 if r["kind"] == "trained" else 0 for r in block])
            scores = np.array([float(r["score"]) for r in block])
            aucs.append(conditioned_auc(y, scores))
            trained = [r for r in block if r["kind"] == "trained"]
            n_hit = sum(
                int(r["pred_channel"]) == int(r["true_channel"]) for r in trained
            )
            accs.append(n_hit / len(trained) if trained else float("nan"))
        print(
            f"K={K}: conditioned AUC (mean over seeds) = {float(np.mean(aucs)):.4f}, "
            f"channel-identification accuracy = {float(np.mean(accs)):.4f}",
            flush=True,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the Figure 10 sweep options.

    Parameters
    ----------
    argv : tokens without the program name; ``None`` uses ``sys.argv[1:]``.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Figure 10: real KC→MBON channels, glomerular odors, "
            "degree-normalized KC drive."
        )
    )
    parser.add_argument("--seed-start", type=int, default=SEED_START)
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS)
    parser.add_argument("--k-values", type=int, nargs="+", default=list(K_VALUES))
    parser.add_argument(
        "--normalize",
        choices=NORMALIZE_CHOICES,
        default=NORMALIZE_DEGREE,
    )
    parser.add_argument("--out", type=Path, default=RESULTS_CSV)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.n_seeds < 1:
        parser.error("--n-seeds must be >= 1")
    if any(k < 1 for k in args.k_values):
        parser.error("--k-values must be >= 1")
    return args


def main(argv: list[str] | None = None) -> None:
    """Load real wiring and MBON channels, sweep seeds and K, write CSVs."""
    args = parse_args(argv)
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))

    J, kc_ids_kept = load_real_min3(PN_NPZ)
    W0, type_names, coverage = load_kc_mbon_channels(MBON_NPZ, kc_ids_kept)
    pn_types = load_pn_types(PN_NPZ)
    glomeruli = pn_glomeruli(pn_types)
    if len(glomeruli) != J.shape[1]:
        raise ValueError(
            f"glomerulus labels {len(glomeruli)} != PN columns {J.shape[1]}"
        )
    if W0.shape[1] != J.shape[0]:
        raise ValueError(f"W0 columns {W0.shape[1]} != J rows {J.shape[0]}")

    print(
        f"J {J.shape[0]} KCs x {J.shape[1]} PNs, "
        f"{W0.shape[0]} MBON channels, normalize={args.normalize}, eta={ETA}",
        flush=True,
    )
    write_channels(type_names, coverage, CHANNELS_CSV)
    print(f"Wrote {CHANNELS_CSV}", flush=True)

    rows: list[dict[str, float | int | str]] = []
    for K in args.k_values:
        print(f"K={K} ({len(seeds)} seeds)", flush=True)
        for seed in seeds:
            rows.extend(
                run_one(J, W0, glomeruli, K, seed, args.normalize)
            )
    out = Path(args.out)
    write_scores(rows, out)
    print(f"Wrote {out}", flush=True)
    print_summary(rows)


if __name__ == "__main__":
    main()
