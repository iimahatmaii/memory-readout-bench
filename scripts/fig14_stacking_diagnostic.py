"""Figure 14: stacking diagnostic for the fractional decoder.

Sweeps depression strength eta in {0.6, 0.8, 0.95}, continuous vs labels-only
readout, and baselines b0 / med. Writes per-seed AUCs (overall + per channel)
to results/fig14_auc.csv with resume support, and stacking fractions to
results/fig14_stacking.csv.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

from mrb.circuit import F, NORMALIZE_DEGREE, NORMALIZE_NONE, NORMALIZE_ZSCORE, encode_odors
from mrb.decoders import (
    candidate_odor_decode_channels,
    candidate_odor_decode_channels_binom,
)
from mrb.learning import train_memories_channels
from mrb.measurement import degrade_binary_channels
from mrb.odors import sample_glomerular_odors
from mrb.realmbon import load_kc_mbon_channels
from mrb.realwiring import load_pn_types, load_real_J, pn_glomeruli

K_VALUES = [80, 160, 320, 640]
SEED_START = 4000
N_SEEDS = 50
MIN_SYNAPSES = 3
ETAS = (0.6, 0.8, 0.95)
READOUTS = ("continuous", "labels")
BASELINES = ("b0", "med")

DECODER_FRACTIONAL = "fractional"
DECODER_BINOMIAL = "binomial"
DECODER_NAMES = (DECODER_FRACTIONAL, DECODER_BINOMIAL)

REPO_ROOT = Path(__file__).resolve().parents[1]
PN_NPZ = REPO_ROOT / "data" / "hemibrain_pn_kc.npz"
MBON_NPZ = REPO_ROOT / "data" / "hemibrain_kc_mbon.npz"
AUC_CSV = REPO_ROOT / "results" / "fig14_auc.csv"
STACKING_SEEDS_CSV = REPO_ROOT / "results" / "fig14_stacking_seeds.csv"
STACKING_CSV = REPO_ROOT / "results" / "fig14_stacking.csv"

AUC_FIELDS = [
    "seed",
    "K",
    "eta",
    "readout",
    "baseline",
    "decoder",
    "channel",
    "n_trained",
    "auc",
]
STACKING_SEED_FIELDS = [
    "seed",
    "K",
    "eta",
    "frac_0",
    "frac_1",
    "frac_2",
    "frac_3plus",
]
NORMALIZE_CHOICES = [NORMALIZE_NONE, NORMALIZE_DEGREE, NORMALIZE_ZSCORE]


def load_real_min3(path: Path = PN_NPZ) -> tuple[np.ndarray, np.ndarray]:
    """Load binarized hemibrain J and kept KC body ids."""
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


def roc_auc(y: np.ndarray, scores: np.ndarray) -> float:
    """ROC-AUC with midranks for ties (trained vs distractor)."""
    labels = np.asarray(y, dtype=int).ravel()
    values = np.asarray(scores, dtype=float).ravel()
    if labels.shape != values.shape:
        raise ValueError(f"label/score shape mismatch: {labels.shape} vs {values.shape}")
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))
    if n_pos + n_neg != labels.size or n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC needs both trained odors and distractors")
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(labels.size, dtype=float)
    start = 0
    n = labels.size
    while start < n:
        stop = start + 1
        while stop < n and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * ((start + 1) + stop)
        start = stop
    sum_pos = float(ranks[labels == 1].sum())
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def depression_hit_counts(W: np.ndarray, W0: np.ndarray, eta: float) -> np.ndarray:
    """Integer depression-event counts from W / W0 ≈ (1-eta)^n.

    Biologically: each dopamine pairing multiplies a contact by (1-eta). The
    count n is how many times that KC→channel synapse was eligible. Non-anatomy
    entries (W0 == 0) are returned as -1.

    Parameters
    ----------
    W, W0 : post-learning and naive weights, same shape.
    eta : depression strength used in training.

    Returns
    -------
    counts : integer array, same shape; -1 where W0 == 0.
    """
    if not (0.0 < eta < 1.0):
        raise ValueError(f"eta must be in (0, 1), got {eta}")
    W_arr = np.asarray(W, dtype=float)
    W0_arr = np.asarray(W0, dtype=float)
    if W_arr.shape != W0_arr.shape:
        raise ValueError("W and W0 must share shape")
    connected = W0_arr > 0.0
    counts = np.full(W_arr.shape, -1, dtype=int)
    if not np.any(connected):
        return counts
    ratio = np.clip(W_arr[connected] / W0_arr[connected], 1e-300, 1.0)
    # (1-eta)^n = ratio  =>  n = log(ratio) / log(1-eta)
    n = np.log(ratio) / np.log(1.0 - eta)
    counts[connected] = np.rint(n).astype(int)
    counts[connected] = np.maximum(counts[connected], 0)
    return counts


def stacking_fractions(
    W: np.ndarray, W0: np.ndarray, eta: float
) -> dict[str, float]:
    """Fraction of anatomical contacts with 0, 1, 2, or ≥3 depression hits."""
    counts = depression_hit_counts(W, W0, eta)
    hits = counts[counts >= 0]
    if hits.size == 0:
        return {"frac_0": 0.0, "frac_1": 0.0, "frac_2": 0.0, "frac_3plus": 0.0}
    return {
        "frac_0": float(np.mean(hits == 0)),
        "frac_1": float(np.mean(hits == 1)),
        "frac_2": float(np.mean(hits == 2)),
        "frac_3plus": float(np.mean(hits >= 3)),
    }


def make_W0_hat(baseline: str, W0: np.ndarray, W_obs: np.ndarray) -> np.ndarray:
    """Exact W0 or per-channel median of observed anatomical weights."""
    W0_arr = np.asarray(W0, dtype=float)
    connected = W0_arr > 0.0
    if baseline == "b0":
        return W0_arr.copy()
    if baseline == "med":
        W_obs_arr = np.asarray(W_obs, dtype=float)
        W0_hat = np.zeros_like(W0_arr)
        for m in range(W0_arr.shape[0]):
            mask = connected[m]
            if not np.any(mask):
                continue
            W0_hat[m, mask] = float(np.median(W_obs_arr[m, mask]))
        return W0_hat
    raise ValueError(f"unknown baseline {baseline!r}")


def labels_rng(seed: int, K: int, eta: float) -> np.random.Generator:
    """Measurement RNG for labels-only binarization (sigma=dropout=0)."""
    # Include eta so different depression strengths do not share draws.
    eta_key = int(round(1000 * float(eta)))
    return np.random.default_rng(
        np.random.SeedSequence([int(seed), int(K), eta_key, 1])
    )


def observe_readout(
    readout: str,
    W: np.ndarray,
    W0: np.ndarray,
    eta: float,
    seed: int,
    K: int,
) -> np.ndarray:
    """Continuous = exact W; labels = binary map with ratio 1-eta."""
    if readout == "continuous":
        return np.asarray(W, dtype=float).copy()
    if readout == "labels":
        return degrade_binary_channels(
            W,
            W0,
            rng=labels_rng(seed, K, eta),
            sigma=0.0,
            ratio=1.0 - float(eta),
            dropout=0.0,
        )
    raise ValueError(f"unknown readout {readout!r}")


def score_decoders(
    W_obs: np.ndarray,
    W0_hat: np.ndarray,
    J: np.ndarray,
    candidates: np.ndarray,
    normalize: str,
) -> dict[str, np.ndarray]:
    """Return odor scores for both decoders (prediction unused here)."""
    frac_scores, _ = candidate_odor_decode_channels(
        W_obs, W0_hat, J, candidates, f=F, normalize=normalize
    )
    k_codes = encode_odors(J, candidates, f=F, normalize=normalize)
    bin_scores, _ = candidate_odor_decode_channels_binom(W_obs, W0_hat, k_codes)
    return {
        DECODER_FRACTIONAL: frac_scores,
        DECODER_BINOMIAL: bin_scores,
    }


def auc_rows_for_scores(
    seed: int,
    K: int,
    eta: float,
    readout: str,
    baseline: str,
    decoder: str,
    scores: np.ndarray,
    true_channels: list[int],
    n_channels: int,
) -> list[dict[str, float | int | str]]:
    """Overall (channel=-1) and per-channel AUC rows for one condition."""
    trained_scores = scores[:K]
    dist_scores = scores[K:]
    y_all = np.array([1] * K + [0] * K)
    s_all = np.concatenate([trained_scores, dist_scores])
    rows: list[dict[str, float | int | str]] = [
        {
            "seed": seed,
            "K": K,
            "eta": eta,
            "readout": readout,
            "baseline": baseline,
            "decoder": decoder,
            "channel": -1,
            "n_trained": K,
            "auc": roc_auc(y_all, s_all),
        }
    ]
    true_arr = np.asarray(true_channels, dtype=int)
    for channel in range(n_channels):
        idx = np.flatnonzero(true_arr == channel)
        if idx.size == 0:
            continue
        y = np.array([1] * int(idx.size) + [0] * K)
        s = np.concatenate([trained_scores[idx], dist_scores])
        rows.append(
            {
                "seed": seed,
                "K": K,
                "eta": eta,
                "readout": readout,
                "baseline": baseline,
                "decoder": decoder,
                "channel": channel,
                "n_trained": int(idx.size),
                "auc": roc_auc(y, s),
            }
        )
    return rows


def expected_overall_keys(
    k_values: list[int], etas: tuple[float, ...]
) -> set[tuple[int, float, str, str, str]]:
    """All (K, eta, readout, baseline, decoder) keys for one complete seed."""
    keys: set[tuple[int, float, str, str, str]] = set()
    for K in k_values:
        for eta in etas:
            for readout in READOUTS:
                for baseline in BASELINES:
                    for decoder in DECODER_NAMES:
                        keys.add((K, float(eta), readout, baseline, decoder))
    return keys


def load_complete_seeds(
    path: Path, k_values: list[int], etas: tuple[float, ...]
) -> set[int]:
    """Seeds that already have every overall (channel=-1) combination."""
    if not path.is_file():
        return set()
    expected = expected_overall_keys(k_values, etas)
    by_seed: dict[int, set[tuple[int, float, str, str, str]]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "channel" not in reader.fieldnames:
            return set()
        for row in reader:
            if int(row["channel"]) != -1:
                continue
            seed = int(row["seed"])
            key = (
                int(row["K"]),
                float(row["eta"]),
                row["readout"],
                row["baseline"],
                row["decoder"],
            )
            by_seed.setdefault(seed, set()).add(key)
    return {seed for seed, keys in by_seed.items() if expected <= keys}


def append_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    """Append rows; write header only if the file is new/empty."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = (not path.is_file()) or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def write_stacking_aggregate(seeds_path: Path, out_path: Path) -> None:
    """Mean stacking fractions over seeds → fig14_stacking.csv."""
    if not seeds_path.is_file():
        raise FileNotFoundError(seeds_path)
    rows: list[dict[str, str]] = []
    with seeds_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    buckets: dict[tuple[int, float], list[dict[str, str]]] = {}
    for row in rows:
        key = (int(row["K"]), float(row["eta"]))
        buckets.setdefault(key, []).append(row)
    out_rows: list[dict[str, object]] = []
    for K, eta in sorted(buckets):
        block = buckets[(K, eta)]
        out_rows.append(
            {
                "K": K,
                "eta": eta,
                "n_seeds": len(block),
                "frac_0": float(np.mean([float(r["frac_0"]) for r in block])),
                "frac_1": float(np.mean([float(r["frac_1"]) for r in block])),
                "frac_2": float(np.mean([float(r["frac_2"]) for r in block])),
                "frac_3plus": float(
                    np.mean([float(r["frac_3plus"]) for r in block])
                ),
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "K",
                "eta",
                "n_seeds",
                "frac_0",
                "frac_1",
                "frac_2",
                "frac_3plus",
            ],
        )
        writer.writeheader()
        writer.writerows(out_rows)


def run_one_seed(
    J: np.ndarray,
    W0: np.ndarray,
    glomeruli: np.ndarray,
    seed: int,
    k_values: list[int],
    etas: tuple[float, ...],
    normalize: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Train each (K, eta); score all readout×baseline×decoder combos.

    Returns
    -------
    auc_rows, stacking_seed_rows
    """
    n_channels = W0.shape[0]
    auc_rows: list[dict[str, object]] = []
    stacking_rows: list[dict[str, object]] = []

    for K in k_values:
        for eta in etas:
            # fig12 uses default_rng(seed) once per (seed, K). For eta=0.8
            # reuse that exact stream; for other etas use a tagged stream.
            if abs(float(eta) - 0.8) < 1e-12:
                rng = np.random.default_rng(seed)
            else:
                rng = np.random.default_rng(
                    np.random.SeedSequence(
                        [int(seed), int(K), int(round(1000 * float(eta)))]
                    )
                )
            W, memories = train_memories_channels(
                J,
                n_memories=K,
                W0=W0,
                rng=rng,
                eta=float(eta),
                f=F,
                normalize=normalize,
                glomeruli=glomeruli,
            )
            trained = np.stack([odor for odor, _ in memories], axis=0)
            true_channels = [int(ch) for _, ch in memories]
            distractors = sample_glomerular_odors(K, glomeruli, rng=rng)
            candidates = np.vstack([trained, distractors])

            fracs = stacking_fractions(W, W0, float(eta))
            stacking_rows.append(
                {
                    "seed": seed,
                    "K": K,
                    "eta": float(eta),
                    **fracs,
                }
            )

            for readout in READOUTS:
                W_obs = observe_readout(readout, W, W0, float(eta), seed, K)
                for baseline in BASELINES:
                    W0_hat = make_W0_hat(baseline, W0, W_obs)
                    decoded = score_decoders(
                        W_obs, W0_hat, J, candidates, normalize
                    )
                    for decoder in DECODER_NAMES:
                        auc_rows.extend(
                            auc_rows_for_scores(
                                seed,
                                K,
                                float(eta),
                                readout,
                                baseline,
                                decoder,
                                decoded[decoder],
                                true_channels,
                                n_channels,
                            )
                        )
    return auc_rows, stacking_rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse Figure 14 sweep options, including --fresh resume reset."""
    parser = argparse.ArgumentParser(
        description="Figure 14: stacking diagnostic across eta and readout."
    )
    parser.add_argument("--seed-start", type=int, default=SEED_START)
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS)
    parser.add_argument("--k-values", type=int, nargs="+", default=list(K_VALUES))
    parser.add_argument(
        "--normalize",
        choices=NORMALIZE_CHOICES,
        default=NORMALIZE_DEGREE,
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="delete existing fig14_auc.csv and stacking seed file first",
    )
    parser.add_argument("--auc-out", type=Path, default=AUC_CSV)
    parser.add_argument("--stacking-seeds-out", type=Path, default=STACKING_SEEDS_CSV)
    parser.add_argument("--stacking-out", type=Path, default=STACKING_CSV)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.n_seeds < 1:
        parser.error("--n-seeds must be >= 1")
    if any(k < 1 for k in args.k_values):
        parser.error("--k-values must be >= 1")
    return args


def main(argv: list[str] | None = None) -> None:
    """Run or resume the Figure 14 sweep; write AUC and stacking CSVs."""
    args = parse_args(argv)
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    etas = ETAS
    k_values = list(args.k_values)

    if args.fresh:
        for path in (args.auc_out, args.stacking_seeds_out, args.stacking_out):
            if Path(path).is_file():
                Path(path).unlink()
                print(f"Deleted {path}", flush=True)

    complete = load_complete_seeds(Path(args.auc_out), k_values, etas)
    todo = [s for s in seeds if s not in complete]
    print(
        f"seeds requested={len(seeds)}, already complete={len(seeds) - len(todo)}, "
        f"to run={len(todo)}, K={k_values}, etas={list(etas)}",
        flush=True,
    )

    J, kc_ids_kept = load_real_min3(PN_NPZ)
    W0, type_names, _cov = load_kc_mbon_channels(MBON_NPZ, kc_ids_kept)
    glomeruli = pn_glomeruli(load_pn_types(PN_NPZ))
    if len(glomeruli) != J.shape[1]:
        raise ValueError(
            f"glomerulus labels {len(glomeruli)} != PN columns {J.shape[1]}"
        )
    if W0.shape[1] != J.shape[0]:
        raise ValueError(f"W0 columns {W0.shape[1]} != J rows {J.shape[0]}")
    print(
        f"J {J.shape[0]}×{J.shape[1]}, {len(type_names)} channels, "
        f"normalize={args.normalize}",
        flush=True,
    )

    t0 = time.perf_counter()
    for i, seed in enumerate(todo, start=1):
        t_seed = time.perf_counter()
        auc_rows, stacking_rows = run_one_seed(
            J, W0, glomeruli, seed, k_values, etas, args.normalize
        )
        append_csv(Path(args.auc_out), auc_rows, AUC_FIELDS)
        append_csv(Path(args.stacking_seeds_out), stacking_rows, STACKING_SEED_FIELDS)
        dt = time.perf_counter() - t_seed
        print(
            f"[{i}/{len(todo)}] seed={seed} done in {dt:.1f}s "
            f"(wall {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    write_stacking_aggregate(Path(args.stacking_seeds_out), Path(args.stacking_out))
    print(f"Wrote {args.auc_out}", flush=True)
    print(f"Wrote {args.stacking_seeds_out}", flush=True)
    print(f"Wrote {args.stacking_out}", flush=True)


if __name__ == "__main__":
    main()
