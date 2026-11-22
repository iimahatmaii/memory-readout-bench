"""Figure 13: unknown naive KC→MBON baseline under two microscopes.

Same training as Figure 12 (seeds 4000–4049, K in {80,160,320,640}).
Train once per (seed, K). Microscope s0 = identity; s1 = Figure 12 s1
(measurement RNG condition index 3). Decoders see W0_hat instead of true W0.

Writes results/fig13_scores.csv.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np

from mrb.circuit import F, NORMALIZE_DEGREE, NORMALIZE_NONE, NORMALIZE_ZSCORE, encode_odors
from mrb.decoders import (
    candidate_odor_decode_channels,
    candidate_odor_decode_channels_binom,
)
from mrb.learning import ETA, train_memories_channels
from mrb.metrics import conditioned_auc
from mrb.odors import sample_glomerular_odors
from mrb.realmbon import load_kc_mbon_channels
from mrb.realwiring import load_pn_types, load_real_J, pn_glomeruli

K_VALUES = [80, 160, 320, 640]
SEED_START = 4000
N_SEEDS = 50
MIN_SYNAPSES = 3

# Figure 12 CONDITIONS = (s0, bin, s0.5, s1, s2); s1 uses index 3.
FIG12_S1_COND_INDEX = 3

MICROSCOPES = ("s0", "s1")
BASELINES = ("b0", "i0.25", "i0.5", "i1.0", "med")
BASELINE_SIGMA = {"i0.25": 0.25, "i0.5": 0.5, "i1.0": 1.0}

DECODER_FRACTIONAL = "fractional"
DECODER_BINOMIAL = "binomial"
DECODER_NAMES = [DECODER_FRACTIONAL, DECODER_BINOMIAL]

REPO_ROOT = Path(__file__).resolve().parents[1]
PN_NPZ = REPO_ROOT / "data" / "hemibrain_pn_kc.npz"
MBON_NPZ = REPO_ROOT / "data" / "hemibrain_kc_mbon.npz"
RESULTS_CSV = REPO_ROOT / "results" / "fig13_scores.csv"

SCORE_FIELDS = [
    "seed",
    "K",
    "micro",
    "baseline",
    "decoder",
    "kind",
    "true_channel",
    "pred_channel",
    "score",
]
NORMALIZE_CHOICES = [NORMALIZE_NONE, NORMALIZE_DEGREE, NORMALIZE_ZSCORE]


def _load_fig12():
    """Import Figure 12 helpers so s1 measurement matches bit-for-bit."""
    path = REPO_ROOT / "scripts" / "fig12_noisy_kc_mbon.py"
    spec = importlib.util.spec_from_file_location("fig12_for_fig13", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


_FIG12 = None


def fig12():
    """Cached Figure 12 module (observe_W / measurement seeding)."""
    global _FIG12
    if _FIG12 is None:
        _FIG12 = _load_fig12()
    return _FIG12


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


# Purpose tag for the baseline-perturbation stream. Figure 12 seeds its
# microscope with SeedSequence([seed, K, cond_index]). Before this tag was
# added, the i1.0 baseline (index 3) and the s1 microscope (condition 3) drew
# identical random numbers, so their noise partly cancelled (corrected
# 2026-11-23). 1301 is not used as a stream tag anywhere else in the repo.
BASELINE_STREAM = 1301


def baseline_rng(seed: int, K: int, baseline_index: int) -> np.random.Generator:
    """RNG for baseline perturbation only; never touches training or microscope draws."""
    return np.random.default_rng(
        np.random.SeedSequence(
            [int(seed), int(K), BASELINE_STREAM, int(baseline_index)]
        )
    )


def observe_microscope(
    micro: str, W: np.ndarray, W0: np.ndarray, seed: int, K: int
) -> np.ndarray:
    """Apply the Figure 12 microscope path for s0 or s1.

    Biologically: s0 is exact post-learning weights; s1 is the Figure 12
    binary-plus-noise microscope at scale 1, with the same measurement seed
    as fig12 condition index 3.
    """
    f12 = fig12()
    if micro == "s0":
        return f12.observe_W("s0", 0, W, W0, seed, K)
    if micro == "s1":
        return f12.observe_W("s1", FIG12_S1_COND_INDEX, W, W0, seed, K)
    raise ValueError(f"unknown microscope {micro!r}")


def make_W0_hat(
    baseline: str,
    baseline_index: int,
    W0: np.ndarray,
    W_obs: np.ndarray,
    seed: int,
    K: int,
) -> np.ndarray:
    """Build the baseline the decoders are told is naive anatomy.

    Biologically: b0 is perfect knowledge of W0; i* multiplies each real
    contact by independent lognormal animal-to-animal variation; med uses
    only the observed matrix (per-channel median on anatomical contacts).
    Entries with true W0 == 0 stay exactly 0.
    """
    W0_arr = np.asarray(W0, dtype=float)
    connected = W0_arr > 0.0
    if baseline == "b0":
        return W0_arr.copy()
    if baseline in BASELINE_SIGMA:
        sigma = BASELINE_SIGMA[baseline]
        rng = baseline_rng(seed, K, baseline_index)
        noise = np.exp(sigma * rng.standard_normal(W0_arr.shape))
        W0_hat = np.zeros_like(W0_arr)
        W0_hat[connected] = W0_arr[connected] * noise[connected]
        return W0_hat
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


def score_decoders(
    W_obs: np.ndarray,
    W0_hat: np.ndarray,
    J: np.ndarray,
    candidates: np.ndarray,
    normalize: str,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Run both channel decoders with baseline ``W0_hat`` in place of W0."""
    frac_scores, frac_pred = candidate_odor_decode_channels(
        W_obs, W0_hat, J, candidates, f=F, normalize=normalize
    )
    k_codes = encode_odors(J, candidates, f=F, normalize=normalize)
    bin_scores, bin_pred = candidate_odor_decode_channels_binom(
        W_obs, W0_hat, k_codes
    )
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
    microscopes: tuple[str, ...] = MICROSCOPES,
    baselines: tuple[str, ...] = BASELINES,
) -> list[dict[str, float | int | str]]:
    """Train once; score every (microscope, baseline) with both decoders.

    Biologically: one animal is imaged under exact or noisy EM, then each
    readout is given either the true naive weights or a wrong baseline.

    Returns
    -------
    rows : one dict per (micro, baseline, decoder, odor).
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
    for micro in microscopes:
        W_obs = observe_microscope(micro, W, W0, seed, K)
        for baseline_index, baseline in enumerate(baselines):
            W0_hat = make_W0_hat(
                baseline, baseline_index, W0, W_obs, seed, K
            )
            decoded = score_decoders(W_obs, W0_hat, J, candidates, normalize)
            for decoder in DECODER_NAMES:
                scores, pred = decoded[decoder]
                for i in range(2 * K):
                    rows.append(
                        {
                            "seed": seed,
                            "K": K,
                            "micro": micro,
                            "baseline": baseline,
                            "decoder": decoder,
                            "kind": kinds[i],
                            "true_channel": true_list[i],
                            "pred_channel": int(pred[i]),
                            "score": float(scores[i]),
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


def print_summary(rows: list[dict[str, float | int | str]]) -> None:
    """Print mean AUC per micro, baseline, K, decoder."""
    for micro in MICROSCOPES:
        for baseline in BASELINES:
            for K in sorted({int(r["K"]) for r in rows}):
                for decoder in DECODER_NAMES:
                    seeds = sorted(
                        {
                            int(r["seed"])
                            for r in rows
                            if r["micro"] == micro
                            and r["baseline"] == baseline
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
                            if r["micro"] == micro
                            and r["baseline"] == baseline
                            and int(r["K"]) == K
                            and int(r["seed"]) == seed
                            and r["decoder"] == decoder
                        ]
                        y = np.array(
                            [1 if r["kind"] == "trained" else 0 for r in block]
                        )
                        scores = np.array([float(r["score"]) for r in block])
                        aucs.append(conditioned_auc(y, scores))
                    print(
                        f"micro={micro}, baseline={baseline}, K={K}, "
                        f"decoder={decoder}: AUC = {float(np.mean(aucs)):.4f}",
                        flush=True,
                    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the Figure 13 sweep options."""
    parser = argparse.ArgumentParser(
        description=(
            "Figure 13: unknown naive KC→MBON baseline under exact and "
            "Figure 12 s1 microscopes."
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
    """Load wiring, sweep seeds/K/micro/baseline, write scores."""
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
        f"eta={ETA}, microscopes={list(MICROSCOPES)}, "
        f"baselines={list(BASELINES)}",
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
