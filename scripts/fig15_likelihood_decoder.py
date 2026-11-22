"""Figure 15: Poisson hit-count likelihood decoder vs fractional and binomial.

Grid: eta in {0.6, 0.8, 0.95}; observations continuous s0, labels s0/s1/s2;
baselines b0 and med; K in {80, 160, 320, 640}; seeds 4000-4049.
Training/odor RNG is default_rng(seed) for every eta (paired). Measurement
RNG matches Figure 12. Writes per-seed overall AUCs to results/fig15_auc.csv.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

from mrb.circuit import F, NORMALIZE_DEGREE, NORMALIZE_NONE, NORMALIZE_ZSCORE, encode_odors
from mrb.decoders import (
    LLR_FLOOR,
    candidate_odor_decode_channels,
    candidate_odor_decode_channels_binom,
    candidate_odor_decode_channels_likelihood,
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
ASSUMED_ETA = 0.8
OBS_NAMES = ("continuous_s0", "labels_s0", "labels_s1", "labels_s2")
BASELINES = ("b0", "med")
RATIO_MICROSCOPE = 0.2

DECODER_FRACTIONAL = "fractional"
DECODER_BINOMIAL = "binomial"
DECODER_LIKE_ORACLE = "likelihood_oracle"
DECODER_LIKE_ORACLE_LSE = "likelihood_oracle_lse"
DECODER_LIKE_ASSUMED = "likelihood_assumed"
DECODER_LIKE_ASSUMED_LSE = "likelihood_assumed_lse"
DECODER_NAMES = (
    DECODER_FRACTIONAL,
    DECODER_BINOMIAL,
    DECODER_LIKE_ORACLE,
    DECODER_LIKE_ORACLE_LSE,
    DECODER_LIKE_ASSUMED,
    DECODER_LIKE_ASSUMED_LSE,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PN_NPZ = REPO_ROOT / "data" / "hemibrain_pn_kc.npz"
MBON_NPZ = REPO_ROOT / "data" / "hemibrain_kc_mbon.npz"
AUC_CSV = REPO_ROOT / "results" / "fig15_auc.csv"
CLAMP_CSV = REPO_ROOT / "results" / "fig15_clamp.csv"
TIMING_CSV = REPO_ROOT / "results" / "fig15_timing.csv"

AUC_FIELDS = [
    "seed",
    "K",
    "eta",
    "obs",
    "baseline",
    "decoder",
    "auc",
    "channel_id_accuracy",
]
CLAMP_FIELDS = [
    "seed",
    "K",
    "eta",
    "baseline",
    "decoder",
    "auc_log1e12",
    "auc_log1e6",
    "abs_diff",
]
TIMING_FIELDS = ["seed", "K_values", "seconds"]
NORMALIZE_CHOICES = [NORMALIZE_NONE, NORMALIZE_DEGREE, NORMALIZE_ZSCORE]

_FIG12 = None


def _load_fig12():
    """Import Figure 12 so s1/s2 measurement RNG matches bit-for-bit."""
    path = REPO_ROOT / "scripts" / "fig12_noisy_kc_mbon.py"
    spec = importlib.util.spec_from_file_location("fig12_for_fig15", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def fig12():
    """Cached Figure 12 module."""
    global _FIG12
    if _FIG12 is None:
        _FIG12 = _load_fig12()
    return _FIG12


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


def observe(
    obs: str,
    W: np.ndarray,
    W0: np.ndarray,
    eta: float,
    seed: int,
    K: int,
) -> np.ndarray:
    """Build W_obs for one Figure 15 observation cell.

    Biologically: continuous s0 is the true post-learning matrix. Labels s0
    is a noiseless depressed-vs-naive map with ratio 1-eta. Labels s1/s2 are
    the Figure 12 microscope at scale 1 and 2 (same measurement seeds).
    """
    f12 = fig12()
    if obs == "continuous_s0":
        return f12.observe_W("s0", 0, W, W0, seed, K)
    if obs == "labels_s0":
        return degrade_binary_channels(
            W,
            W0,
            rng=f12.measurement_rng(seed, K, 1),
            sigma=0.0,
            ratio=1.0 - float(eta),
            dropout=0.0,
        )
    if obs == "labels_s1":
        return f12.observe_W("s1", 3, W, W0, seed, K)
    if obs == "labels_s2":
        return f12.observe_W("s2", 4, W, W0, seed, K)
    raise ValueError(f"unknown observation {obs!r}")


def emission_kind(obs: str) -> str:
    """Map observation name to likelihood emission kind."""
    if obs.startswith("continuous"):
        return "continuous"
    if obs.startswith("labels"):
        return "labels"
    raise ValueError(f"unknown observation {obs!r}")


def microscope_params(obs: str) -> tuple[float, float, float]:
    """(sigma, dropout, ratio) the labels likelihood should assume."""
    f12 = fig12()
    if obs == "continuous_s0":
        return 0.0, 0.0, RATIO_MICROSCOPE
    if obs == "labels_s0":
        return 0.0, 0.0, RATIO_MICROSCOPE
    if obs == "labels_s1":
        return f12.SIGMA_MICROSCOPE, f12.DROPOUT_MICROSCOPE, f12.RATIO
    if obs == "labels_s2":
        return (
            2.0 * f12.SIGMA_MICROSCOPE,
            2.0 * f12.DROPOUT_MICROSCOPE,
            f12.RATIO,
        )
    raise ValueError(f"unknown observation {obs!r}")


def score_likelihood(
    W_obs: np.ndarray,
    W0_hat: np.ndarray,
    k_codes: np.ndarray,
    obs: str,
    eta_assumed: float,
    llr_floor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the likelihood decoder with one assumed eta and floor."""
    kind = emission_kind(obs)
    sigma, dropout, ratio = microscope_params(obs)
    return candidate_odor_decode_channels_likelihood(
        W_obs,
        W0_hat,
        k_codes,
        kind=kind,
        eta=float(eta_assumed),
        sigma=sigma,
        dropout=dropout,
        ratio=ratio,
        llr_floor=llr_floor,
    )


def channel_id_accuracy(pred: np.ndarray, true_channels: list[int], K: int) -> float:
    """Fraction of trained odors whose argmax channel is the true one."""
    if K <= 0:
        return float("nan")
    pred_arr = np.asarray(pred, dtype=int).ravel()
    true_arr = np.asarray(true_channels[:K], dtype=int)
    return float(np.mean(pred_arr[:K] == true_arr))


def auc_and_acc(
    scores: np.ndarray,
    pred: np.ndarray,
    true_channels: list[int],
    K: int,
) -> tuple[float, float]:
    """Overall trained-vs-distractor AUC and trained channel-ID accuracy."""
    y = np.array([1] * K + [0] * K, dtype=int)
    auc = roc_auc(y, np.asarray(scores, dtype=float).ravel())
    acc = channel_id_accuracy(pred, true_channels, K)
    return auc, acc


def expected_overall_keys(
    k_values: list[int], etas: tuple[float, ...]
) -> set[tuple[int, float, str, str, str]]:
    """All (K, eta, obs, baseline, decoder) keys for one complete seed."""
    keys: set[tuple[int, float, str, str, str]] = set()
    for K in k_values:
        for eta in etas:
            for obs in OBS_NAMES:
                for baseline in BASELINES:
                    for decoder in DECODER_NAMES:
                        keys.add((K, float(eta), obs, baseline, decoder))
    return keys


def load_complete_seeds(
    path: Path, k_values: list[int], etas: tuple[float, ...]
) -> set[int]:
    """Seeds that already have every overall combination."""
    if not path.is_file():
        return set()
    expected = expected_overall_keys(k_values, etas)
    by_seed: dict[int, set[tuple[int, float, str, str, str]]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "decoder" not in reader.fieldnames:
            return set()
        for row in reader:
            seed = int(row["seed"])
            key = (
                int(row["K"]),
                float(row["eta"]),
                row["obs"],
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


def run_one_seed(
    J: np.ndarray,
    W0: np.ndarray,
    glomeruli: np.ndarray,
    seed: int,
    k_values: list[int],
    etas: tuple[float, ...],
    normalize: str,
    llr_floor: float = LLR_FLOOR,
    do_clamp_check: bool = False,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Train each (K, eta) with default_rng(seed); score the full grid.

    Returns
    -------
    auc_rows, clamp_rows
    """
    auc_rows: list[dict[str, object]] = []
    clamp_rows: list[dict[str, object]] = []

    for K in k_values:
        for eta in etas:
            rng = np.random.default_rng(seed)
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
            k_codes = encode_odors(J, candidates, f=F, normalize=normalize)

            for obs in OBS_NAMES:
                W_obs = observe(obs, W, W0, float(eta), seed, K)
                for baseline in BASELINES:
                    W0_hat = make_W0_hat(baseline, W0, W_obs)
                    frac_scores, frac_pred = candidate_odor_decode_channels(
                        W_obs, W0_hat, J, candidates, f=F, normalize=normalize
                    )
                    bin_scores, bin_pred = candidate_odor_decode_channels_binom(
                        W_obs, W0_hat, k_codes
                    )
                    oracle = score_likelihood(
                        W_obs, W0_hat, k_codes, obs, float(eta), llr_floor
                    )
                    assumed = score_likelihood(
                        W_obs, W0_hat, k_codes, obs, ASSUMED_ETA, llr_floor
                    )
                    if obs.startswith("labels"):
                        if not np.allclose(oracle[0], assumed[0], rtol=0.0, atol=1e-10):
                            raise AssertionError(
                                f"labels oracle vs assumed scores differ: "
                                f"seed={seed} K={K} eta={eta} obs={obs} "
                                f"baseline={baseline}"
                            )
                        if not np.allclose(oracle[2], assumed[2], rtol=0.0, atol=1e-10):
                            raise AssertionError(
                                f"labels oracle vs assumed lse scores differ: "
                                f"seed={seed} K={K} eta={eta} obs={obs} "
                                f"baseline={baseline}"
                            )
                    if obs == "continuous_s0" and abs(float(eta) - ASSUMED_ETA) < 1e-12:
                        if not np.allclose(oracle[0], assumed[0], rtol=0.0, atol=1e-10):
                            raise AssertionError(
                                "continuous s0 oracle vs assumed differ at eta=0.8"
                            )

                    decoded: dict[str, tuple[np.ndarray, np.ndarray]] = {
                        DECODER_FRACTIONAL: (frac_scores, frac_pred),
                        DECODER_BINOMIAL: (bin_scores, bin_pred),
                        DECODER_LIKE_ORACLE: (oracle[0], oracle[1]),
                        DECODER_LIKE_ORACLE_LSE: (oracle[2], oracle[1]),
                        DECODER_LIKE_ASSUMED: (assumed[0], assumed[1]),
                        DECODER_LIKE_ASSUMED_LSE: (assumed[2], assumed[1]),
                    }
                    for decoder, (scores, pred) in decoded.items():
                        auc, acc = auc_and_acc(scores, pred, true_channels, K)
                        auc_rows.append(
                            {
                                "seed": seed,
                                "K": K,
                                "eta": float(eta),
                                "obs": obs,
                                "baseline": baseline,
                                "decoder": decoder,
                                "auc": auc,
                                "channel_id_accuracy": acc,
                            }
                        )

                    if (
                        do_clamp_check
                        and obs == "continuous_s0"
                        and K == 640
                        and seed == 4000
                    ):
                        floor_loose = float(np.log(1e-6))
                        oracle_l = score_likelihood(
                            W_obs, W0_hat, k_codes, obs, float(eta), floor_loose
                        )
                        assumed_l = score_likelihood(
                            W_obs, W0_hat, k_codes, obs, ASSUMED_ETA, floor_loose
                        )
                        for decoder, scores_12, scores_6, pred in (
                            (
                                DECODER_LIKE_ORACLE,
                                oracle[0],
                                oracle_l[0],
                                oracle[1],
                            ),
                            (
                                DECODER_LIKE_ASSUMED,
                                assumed[0],
                                assumed_l[0],
                                assumed[1],
                            ),
                        ):
                            auc12, _ = auc_and_acc(scores_12, pred, true_channels, K)
                            auc6, _ = auc_and_acc(scores_6, pred, true_channels, K)
                            clamp_rows.append(
                                {
                                    "seed": seed,
                                    "K": K,
                                    "eta": float(eta),
                                    "baseline": baseline,
                                    "decoder": decoder,
                                    "auc_log1e12": auc12,
                                    "auc_log1e6": auc6,
                                    "abs_diff": abs(auc12 - auc6),
                                }
                            )
    return auc_rows, clamp_rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse Figure 15 sweep options, including --fresh resume reset."""
    parser = argparse.ArgumentParser(
        description="Figure 15: likelihood decoder vs fractional and binomial."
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
        help="delete existing fig15 AUC / clamp / timing files first",
    )
    parser.add_argument("--auc-out", type=Path, default=AUC_CSV)
    parser.add_argument("--clamp-out", type=Path, default=CLAMP_CSV)
    parser.add_argument("--timing-out", type=Path, default=TIMING_CSV)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.n_seeds < 1:
        parser.error("--n-seeds must be >= 1")
    if any(k < 1 for k in args.k_values):
        parser.error("--k-values must be >= 1")
    return args


def main(argv: list[str] | None = None) -> None:
    """Run or resume the Figure 15 sweep; write AUC, clamp, and timing CSVs."""
    args = parse_args(argv)
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    etas = ETAS
    k_values = list(args.k_values)

    if args.fresh:
        for path in (args.auc_out, args.clamp_out, args.timing_out):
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
        do_clamp = seed == 4000 and 640 in k_values
        auc_rows, clamp_rows = run_one_seed(
            J,
            W0,
            glomeruli,
            seed,
            k_values,
            etas,
            args.normalize,
            llr_floor=LLR_FLOOR,
            do_clamp_check=do_clamp,
        )
        append_csv(Path(args.auc_out), auc_rows, AUC_FIELDS)
        if clamp_rows:
            append_csv(Path(args.clamp_out), clamp_rows, CLAMP_FIELDS)
        dt = time.perf_counter() - t_seed
        append_csv(
            Path(args.timing_out),
            [
                {
                    "seed": seed,
                    "K_values": " ".join(str(k) for k in k_values),
                    "seconds": dt,
                }
            ],
            TIMING_FIELDS,
        )
        print(
            f"[{i}/{len(todo)}] seed={seed} done in {dt:.1f}s "
            f"(wall {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    print(f"Wrote {args.auc_out}", flush=True)
    print(f"Wrote {args.timing_out}", flush=True)
    if Path(args.clamp_out).is_file():
        print(f"Wrote {args.clamp_out}", flush=True)
    print(f"wall_clock_sec={time.perf_counter() - t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
