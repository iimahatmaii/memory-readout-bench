"""Figure 12: noisy KC→MBON readout for both Figure 11 decoders.

Same training as Figure 11 (seeds 4000–4049, real PN→KC, glomerular odors,
degree normalization, 36 channels). Train once per (seed, K), then score
both decoders under five measurement conditions. Baseline ``W0`` stays exact.

Default K in {80, 160, 320, 640}; writes results/fig12_scores.csv.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from mrb.circuit import F, NORMALIZE_DEGREE, NORMALIZE_NONE, NORMALIZE_ZSCORE, encode_odors
from mrb.decoders import (
    candidate_odor_decode_channels,
    candidate_odor_decode_channels_binom,
)
from mrb.learning import ETA, train_memories_channels
from mrb.measurement import degrade_binary_channels
from mrb.metrics import conditioned_auc
from mrb.odors import sample_glomerular_odors
from mrb.realmbon import load_kc_mbon_channels
from mrb.realwiring import load_pn_types, load_real_J, pn_glomeruli

K_VALUES = [80, 160, 320, 640]
SEED_START = 4000
N_SEEDS = 50
MIN_SYNAPSES = 3
RATIO = 0.2  # 1 - ETA
SIGMA_MICROSCOPE = 0.52
DROPOUT_MICROSCOPE = 0.11

DECODER_FRACTIONAL = "fractional"
DECODER_BINOMIAL = "binomial"
DECODER_NAMES = [DECODER_FRACTIONAL, DECODER_BINOMIAL]

# Order is the condition index used to seed the measurement RNG.
CONDITIONS = ("s0", "bin", "s0.5", "s1", "s2")

REPO_ROOT = Path(__file__).resolve().parents[1]
PN_NPZ = REPO_ROOT / "data" / "hemibrain_pn_kc.npz"
MBON_NPZ = REPO_ROOT / "data" / "hemibrain_kc_mbon.npz"
RESULTS_CSV = REPO_ROOT / "results" / "fig12_scores.csv"

SCORE_FIELDS = [
    "seed",
    "K",
    "cond",
    "decoder",
    "kind",
    "true_channel",
    "pred_channel",
    "score",
]
NORMALIZE_CHOICES = [NORMALIZE_NONE, NORMALIZE_DEGREE, NORMALIZE_ZSCORE]


def load_real_min3(path: Path = PN_NPZ) -> tuple[np.ndarray, np.ndarray]:
    """Load binarized hemibrain J and the KC body ids that remain."""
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


def measurement_rng(seed: int, K: int, cond_index: int) -> np.random.Generator:
    """RNG for measurement only; independent of training/odor draws.

    Biologically: microscope noise is a separate random process from which
    odors were trained. Seeding from ``(seed, K, condition index)`` keeps
    each condition reproducible without reshuffling the animal's memories.
    """
    return np.random.default_rng(
        np.random.SeedSequence([int(seed), int(K), int(cond_index)])
    )


def observe_W(
    cond: str,
    cond_index: int,
    W: np.ndarray,
    W0: np.ndarray,
    seed: int,
    K: int,
) -> np.ndarray:
    """Build the observed weight matrix for one measurement condition.

    Biologically: ``s0`` is perfect knowledge of the learned weights.
    ``bin`` is a noiseless binary size map (depressed vs naive anatomy).
    ``s0.5`` / ``s1`` / ``s2`` scale the Figure 6 microscope noise
    (sigma 0.52, miss rate 0.11) by s.
    """
    if cond == "s0":
        # Identity: no measurement draws.
        return np.asarray(W, dtype=float).copy()
    if cond == "bin":
        return degrade_binary_channels(
            W,
            W0,
            rng=measurement_rng(seed, K, cond_index),
            sigma=0.0,
            ratio=RATIO,
            dropout=0.0,
        )
    if cond == "s0.5":
        s = 0.5
    elif cond == "s1":
        s = 1.0
    elif cond == "s2":
        s = 2.0
    else:
        raise ValueError(f"unknown condition {cond!r}")
    return degrade_binary_channels(
        W,
        W0,
        rng=measurement_rng(seed, K, cond_index),
        sigma=SIGMA_MICROSCOPE * s,
        ratio=RATIO,
        dropout=DROPOUT_MICROSCOPE * s,
    )


def score_decoders(
    W_obs: np.ndarray,
    W0: np.ndarray,
    J: np.ndarray,
    candidates: np.ndarray,
    normalize: str,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Run fractional-drop and binomial-tail decoders on one observation."""
    frac_scores, frac_pred = candidate_odor_decode_channels(
        W_obs, W0, J, candidates, f=F, normalize=normalize
    )
    k_codes = encode_odors(J, candidates, f=F, normalize=normalize)
    bin_scores, bin_pred = candidate_odor_decode_channels_binom(W_obs, W0, k_codes)
    return {
        DECODER_FRACTIONAL: (frac_scores, frac_pred),
        DECODER_BINOMIAL: (bin_scores, bin_pred),
    }


def run_one(
    J: np.ndarray,
    W0: np.ndarray,
    glomeruli: np.ndarray,
    K: int,
    seed: int,
    normalize: str,
    conditions: tuple[str, ...] = CONDITIONS,
) -> list[dict[str, float | int | str]]:
    """Train once like Figure 11, then score every measurement condition.

    Biologically: one animal (one depressed connectome) is imaged under
    several microscope noise levels; both readouts see the same odors.

    Returns
    -------
    rows : one dict per (cond, decoder, odor).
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
    kinds = ["trained"] * K + ["distractor"] * K
    true_list = true_channels + [-1] * K

    rows: list[dict[str, float | int | str]] = []
    for cond_index, cond in enumerate(conditions):
        W_obs = observe_W(cond, cond_index, W, W0, seed, K)
        decoded = score_decoders(W_obs, W0, J, candidates, normalize)
        for decoder in DECODER_NAMES:
            scores, pred = decoded[decoder]
            for i in range(2 * K):
                rows.append(
                    {
                        "seed": seed,
                        "K": K,
                        "cond": cond,
                        "decoder": decoder,
                        "kind": kinds[i],
                        "true_channel": true_list[i],
                        "pred_channel": int(pred[i]),
                        "score": float(scores[i]),
                    }
                )
    return rows


def write_scores(rows: list[dict[str, float | int | str]], path: Path) -> None:
    """Write one CSV row per scored odor per decoder per condition."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SCORE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict[str, float | int | str]]) -> None:
    """Print mean AUC per condition, K, and decoder."""
    conds = [c for c in CONDITIONS if any(r["cond"] == c for r in rows)]
    k_values = sorted({int(r["K"]) for r in rows})
    for cond in conds:
        for K in k_values:
            for decoder in DECODER_NAMES:
                seeds = sorted(
                    {
                        int(r["seed"])
                        for r in rows
                        if r["cond"] == cond
                        and int(r["K"]) == K
                        and r["decoder"] == decoder
                    }
                )
                if not seeds:
                    continue
                aucs: list[float] = []
                for seed in seeds:
                    block = [
                        r
                        for r in rows
                        if r["cond"] == cond
                        and int(r["K"]) == K
                        and int(r["seed"]) == seed
                        and r["decoder"] == decoder
                    ]
                    y = np.array([1 if r["kind"] == "trained" else 0 for r in block])
                    scores = np.array([float(r["score"]) for r in block])
                    aucs.append(conditioned_auc(y, scores))
                print(
                    f"cond={cond}, K={K}, decoder={decoder}: "
                    f"conditioned AUC = {float(np.mean(aucs)):.4f}",
                    flush=True,
                )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the Figure 12 sweep options."""
    parser = argparse.ArgumentParser(
        description=(
            "Figure 12: noisy KC→MBON measurement for fractional and "
            "binomial channel decoders."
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
    """Load wiring, sweep seeds/K/conditions, write scores."""
    args = parse_args(argv)
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))

    J, kc_ids_kept = load_real_min3(PN_NPZ)
    W0, type_names, _coverage = load_kc_mbon_channels(MBON_NPZ, kc_ids_kept)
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
        f"{len(type_names)} MBON channels, normalize={args.normalize}, "
        f"eta={ETA}, conditions={list(CONDITIONS)}",
        flush=True,
    )

    rows: list[dict[str, float | int | str]] = []
    for K in args.k_values:
        print(f"K={K} ({len(seeds)} seeds)", flush=True)
        for seed in seeds:
            rows.extend(run_one(J, W0, glomeruli, K, seed, args.normalize))
    out = Path(args.out)
    write_scores(rows, out)
    print(f"Wrote {out}", flush=True)
    print_summary(rows)


if __name__ == "__main__":
    main()
