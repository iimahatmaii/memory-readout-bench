"""Figure 18: KC-code errors and similar distractors, plus a tolerant floor.

Training, observations, and the four standard decoders match Figure 16 at
eta 0.8. Decoder names map as:

* ``fractional`` / ``binomial`` — Figure 16 baseline ``b0``
* ``model_known`` — Figure 16 baseline ``b0``, decoder ``L16_rates``
* ``model_unknown`` — Figure 16 baseline ``prior_fit``, decoder ``L16_full``
* ``*_tolerant`` — the same model-based decoder with LLR floor ``log(0.05)``

Grid: seeds 5000-5019; K in {80, 160, 320, 640}; observations continuous_s0
and labels_s1; factor ``kc_error`` at 0.00/0.05/0.10/0.20 with random
distractors; factor ``overlap`` at 0.10/0.30/0.50 with eps = 0. The
kc_error 0.00 and overlap 0.10 cells are the same scores written twice.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

from mrb.circuit import F, NORMALIZE_DEGREE, NORMALIZE_NONE, NORMALIZE_ZSCORE, encode_odors, n_active_kcs
from mrb.decoders import (
    FIRING_N_ODORS,
    FIRING_SEED,
    LLR_FLOOR,
    candidate_odor_decode_channels,
    candidate_odor_decode_channels_binom,
    candidate_odor_decode_channels_likelihood,
    candidate_odor_decode_channels_likelihood_prior,
    estimate_kc_firing_probability,
)
from mrb.learning import train_memories_channels
from mrb.odors import sample_glomerular_odors
from mrb.realmbon import load_kc_mbon_channels
from mrb.realwiring import load_pn_types, pn_glomeruli

ETA = 0.8
K_VALUES = [80, 160, 320, 640]
SEED_START = 5000
N_SEEDS = 20
IDENTITY_SEED = 4000
OBS_NAMES = ("continuous_s0", "labels_s1")
EPS_VALUES = (0.0, 0.05, 0.10, 0.20)
OVERLAP_TARGETS = (0.10, 0.30, 0.50)
MISMATCH_STREAM = 1801
CALIBRATION_STREAM = 1802
N_CALIBRATION_PAIRS = 2000
RHO_GRID = np.round(np.arange(0.0, 0.96, 0.05), 2)
TOLERANT_FLOOR = float(np.log(0.05))
NORMALIZE_CHOICES = [NORMALIZE_NONE, NORMALIZE_DEGREE, NORMALIZE_ZSCORE]

DECODER_FRACTIONAL = "fractional"
DECODER_BINOMIAL = "binomial"
DECODER_KNOWN = "model_known"
DECODER_UNKNOWN = "model_unknown"
DECODER_KNOWN_TOL = "model_known_tolerant"
DECODER_UNKNOWN_TOL = "model_unknown_tolerant"
DECODERS = (
    DECODER_FRACTIONAL,
    DECODER_BINOMIAL,
    DECODER_KNOWN,
    DECODER_UNKNOWN,
    DECODER_KNOWN_TOL,
    DECODER_UNKNOWN_TOL,
)
IDENTITY_DECODERS = (
    DECODER_FRACTIONAL,
    DECODER_BINOMIAL,
    DECODER_KNOWN,
    DECODER_UNKNOWN,
)
FIG16_IDENTITY_MAP = {
    DECODER_FRACTIONAL: ("b0", "fractional"),
    DECODER_BINOMIAL: ("b0", "binomial"),
    DECODER_KNOWN: ("b0", "L16_rates"),
    DECODER_UNKNOWN: ("prior_fit", "L16_full"),
}

REPO_ROOT = Path(__file__).resolve().parents[1]
PN_NPZ = REPO_ROOT / "data" / "hemibrain_pn_kc.npz"
MBON_NPZ = REPO_ROOT / "data" / "hemibrain_kc_mbon.npz"
AUC_CSV = REPO_ROOT / "results" / "fig18_auc.csv"
CAL_CSV = REPO_ROOT / "results" / "fig18_rho_calibration.csv"
FIG16_AUC = REPO_ROOT / "results" / "fig16_auc.csv"

AUC_FIELDS = [
    "seed",
    "K",
    "factor",
    "level",
    "obs",
    "decoder",
    "auc",
    "channel_id_accuracy",
    "achieved_overlap",
]
CAL_FIELDS = ["rho", "mean_overlap"]

_FIG16 = None


def fig16():
    """Cached Figure 16 module, for prior_obs_params and Figure 15 helpers."""
    global _FIG16
    if _FIG16 is None:
        path = REPO_ROOT / "scripts" / "fig16_prior_decoder.py"
        spec = importlib.util.spec_from_file_location("fig16_for_fig18", path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        _FIG16 = module
    return _FIG16


def fig15():
    """Figure 15 observation and AUC helpers, through the Figure 16 cache."""
    return fig16().fig15()


def mismatch_rng(seed: int, K: int) -> np.random.Generator:
    """RNG for catalog errors in the candidate KC codes.

    Biologically: the decoder's list of which Kenyon cells an odor fires can
    be wrong. Those mistakes are a separate random process from training and
    from the microscope, so they get their own stream.
    """
    return np.random.default_rng(
        np.random.SeedSequence([int(seed), int(K), MISMATCH_STREAM])
    )


def calibration_rng() -> np.random.Generator:
    """RNG for the held-out odor pairs that map blend weight to KC overlap.

    Biologically: how similar two odors are at the Kenyon-cell layer is
    measured on a separate draw of glomerular patterns, not on the memories
    being decoded, so the calibration cannot reshape the trained animal.
    """
    return np.random.default_rng(np.random.SeedSequence([CALIBRATION_STREAM]))


def assert_coding_level(k_codes: np.ndarray, n_active: int) -> None:
    """Require every KC code to fire exactly the k-WTA count.

    Biologically: APL-like inhibition keeps a fixed number of Kenyon cells
    active for each odor. A catalog that does not respect that count is not
    a valid sparse code in this model.
    """
    codes = np.asarray(k_codes, dtype=float)
    if codes.ndim == 1:
        codes = codes[np.newaxis, :]
    totals = codes.sum(axis=1)
    if not np.allclose(totals, float(n_active), rtol=0.0, atol=0.0):
        raise AssertionError(
            f"KC codes must have exactly {n_active} active cells, "
            f"got sums {np.unique(totals)}"
        )


def encode_candidates(
    J: np.ndarray, candidates: np.ndarray, normalize: str, n_active: int
) -> np.ndarray:
    """Sparse KC codes of candidate odors, checked to fire exactly n_active cells.

    Biologically: the decoder re-encodes each candidate through the same
    PN→KC projection and k-WTA rule used in training.
    """
    k_codes = encode_odors(J, candidates, f=F, normalize=normalize)
    assert_coding_level(k_codes, n_active)
    return k_codes


def sample_nested_swaps(
    k_codes: np.ndarray, rng: np.random.Generator
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Random drop/recruit order of Kenyon cells for each candidate odor.

    Biologically: when the catalog names the wrong cells, some true active
    KCs are omitted and the same number of silent cells are listed instead.
    One order per odor makes smaller error rates a subset of larger ones.
    """
    codes = np.asarray(k_codes, dtype=float)
    if codes.ndim != 2:
        raise ValueError(f"k_codes must be 2-D, got shape {codes.shape}")
    swaps: list[tuple[np.ndarray, np.ndarray]] = []
    for row in codes:
        active = rng.permutation(np.flatnonzero(row > 0.0))
        inactive = rng.permutation(np.flatnonzero(row <= 0.0))
        swaps.append((active, inactive))
    return swaps


def apply_code_mismatch(
    k_codes: np.ndarray,
    swaps: list[tuple[np.ndarray, np.ndarray]],
    eps: float,
    n_active: int,
) -> np.ndarray:
    """Replace a fraction of each odor's true active KCs in the catalog.

    Biologically: the decoder is told a noisy version of which Kenyon cells
    fired. ``eps`` is the fraction of the true active set that is swapped for
    cells that were silent for that odor. The true synaptic footprint is
    unchanged; only the catalog is wrong.
    """
    out = np.asarray(k_codes, dtype=float).copy()
    if out.ndim != 2:
        raise ValueError(f"k_codes must be 2-D, got shape {out.shape}")
    if len(swaps) != out.shape[0]:
        raise ValueError(
            f"swaps length {len(swaps)} != number of codes {out.shape[0]}"
        )
    n_swap = int(round(float(eps) * int(n_active)))
    if n_swap == 0:
        return out
    for i, (active, inactive) in enumerate(swaps):
        if n_swap > int(active.size) or n_swap > int(inactive.size):
            raise ValueError(
                f"need {n_swap} swaps but code {i} has "
                f"{active.size} active and {inactive.size} inactive KCs"
            )
        out[i, np.asarray(active[:n_swap], dtype=int)] = 0.0
        out[i, np.asarray(inactive[:n_swap], dtype=int)] = 1.0
    assert_coding_level(out, n_active)
    return out


def blend_paired_distractors(
    trained: np.ndarray, random_distractors: np.ndarray, rho: float
) -> np.ndarray:
    """Mix each distractor with its paired learned odor at the glomerulus layer.

    Biologically: a similar untrained odor shares receptor/glomerulus activity
    with a learned odor. Because sister PNs of one glomerulus already share a
    value, a convex combination in PN space is a glomerular blend:
    ``(1-rho) * novel + rho * learned``.
    """
    if not (0.0 <= float(rho) <= 1.0):
        raise ValueError(f"rho must be in [0, 1], got {rho}")
    trained_arr = np.asarray(trained, dtype=float)
    random_arr = np.asarray(random_distractors, dtype=float)
    if trained_arr.shape != random_arr.shape:
        raise ValueError(
            f"trained {trained_arr.shape} and distractors {random_arr.shape} "
            "must match"
        )
    return (1.0 - float(rho)) * random_arr + float(rho) * trained_arr


def mean_paired_overlap(
    trained_codes: np.ndarray, distractor_codes: np.ndarray, n_active: int
) -> float:
    """Mean fraction of a learned odor's KCs that also fire for its pair.

    Biologically: two odors are similar at the mushroom-body input layer when
    they share Kenyon cells. The overlap is shared active cells over the
    k-WTA count, averaged across learned–distractor pairs.
    """
    trained_k = np.asarray(trained_codes, dtype=float)
    dist_k = np.asarray(distractor_codes, dtype=float)
    if trained_k.shape != dist_k.shape:
        raise ValueError(
            f"code shapes {trained_k.shape} and {dist_k.shape} must match"
        )
    if int(n_active) < 1:
        raise ValueError(f"n_active must be >= 1, got {n_active}")
    shared = ((trained_k > 0.0) & (dist_k > 0.0)).sum(axis=1).astype(float)
    return float(shared.mean() / float(n_active))


def rho_for_target(
    rho_grid: np.ndarray, mean_overlap: np.ndarray, target: float
) -> float:
    """Blend weight whose calibrated KC overlap matches a target similarity.

    Biologically: the glomerulus-level mix is chosen so that a distractor
    shares a stated fraction of Kenyon cells with the learned odor, as
    measured on held-out pairs.
    """
    rhos = np.asarray(rho_grid, dtype=float).ravel()
    overlaps = np.asarray(mean_overlap, dtype=float).ravel()
    if rhos.size != overlaps.size or rhos.size < 2:
        raise ValueError("rho grid and overlap must be the same length >= 2")
    lo = float(np.min(overlaps))
    hi = float(np.max(overlaps))
    if not (lo <= float(target) <= hi):
        raise ValueError(
            f"target overlap {target} is outside calibrated range [{lo:.4f}, {hi:.4f}]"
        )
    for i in range(int(rhos.size) - 1):
        y0 = float(overlaps[i])
        y1 = float(overlaps[i + 1])
        if (y0 <= float(target) <= y1) or (y1 <= float(target) <= y0):
            if y0 == y1:
                return float(rhos[i])
            t = (float(target) - y0) / (y1 - y0)
            return float(rhos[i] + t * (float(rhos[i + 1]) - float(rhos[i])))
    raise ValueError(f"target overlap {target} cannot be reached on the rho grid")


def calibrate_rho(
    J: np.ndarray, glomeruli: np.ndarray, normalize: str, n_active: int
) -> tuple[np.ndarray, np.ndarray, dict[float, float]]:
    """Map glomerular blend weight to mean KC overlap on held-out odor pairs.

    Biologically: before testing similar distractors on the trained animal,
    a separate odor set tells us which mix of a novel odor with a learned
    odor produces the target Kenyon-cell overlap.
    """
    rng = calibration_rng()
    odors = sample_glomerular_odors(2 * N_CALIBRATION_PAIRS, glomeruli, rng=rng)
    trained_like = odors[:N_CALIBRATION_PAIRS]
    random_like = odors[N_CALIBRATION_PAIRS:]
    trained_codes = encode_candidates(J, trained_like, normalize, n_active)
    mean_overlap = np.empty(RHO_GRID.shape, dtype=float)
    for i, rho in enumerate(RHO_GRID):
        blended = blend_paired_distractors(trained_like, random_like, float(rho))
        dist_codes = encode_candidates(J, blended, normalize, n_active)
        mean_overlap[i] = mean_paired_overlap(trained_codes, dist_codes, n_active)
    rho_by_target = {
        target: rho_for_target(RHO_GRID, mean_overlap, target)
        for target in (0.30, 0.50)
    }
    return RHO_GRID.copy(), mean_overlap, rho_by_target


def write_rho_calibration(
    path: Path, rho_grid: np.ndarray, mean_overlap: np.ndarray
) -> None:
    """Write the held-out blend-weight vs Kenyon-cell overlap curve."""
    rows = [
        {"rho": float(rho), "mean_overlap": float(overlap)}
        for rho, overlap in zip(
            np.asarray(rho_grid, dtype=float).ravel(),
            np.asarray(mean_overlap, dtype=float).ravel(),
        )
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CAL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def load_fig16_identity(
    path: Path,
) -> dict[tuple[int, str, str], tuple[float, float]]:
    """Index Figure 16 eta-0.8 rows that Figure 18 must reproduce.

    Keys are ``(K, obs, fig18_decoder)``; values are ``(auc, channel_id_accuracy)``.
    """
    found: dict[tuple[int, str, str], tuple[float, float]] = {}
    reverse = {pair: name for name, pair in FIG16_IDENTITY_MAP.items()}
    if not path.is_file():
        raise FileNotFoundError(f"Figure 16 AUC file is missing: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if int(row["seed"]) != IDENTITY_SEED:
                continue
            if abs(float(row["eta"]) - ETA) > 1e-12:
                continue
            if row["obs"] not in OBS_NAMES:
                continue
            name = reverse.get((row["baseline"], row["decoder"]))
            if name is None:
                continue
            key = (int(row["K"]), row["obs"], name)
            found[key] = (float(row["auc"]), float(row["channel_id_accuracy"]))
    return found


def check_fig16_identity(
    rows: list[dict[str, object]],
    fig16_index: dict[tuple[int, str, str], tuple[float, float]],
) -> None:
    """Fail if decoders 1-4 disagree with Figure 16 by more than 1e-9."""
    mismatches: list[str] = []
    seen: set[tuple[int, str, str]] = set()
    for row in rows:
        decoder = str(row["decoder"])
        if decoder not in IDENTITY_DECODERS:
            continue
        key = (int(row["K"]), str(row["obs"]), decoder)
        seen.add(key)
        if key not in fig16_index:
            mismatches.append(f"{key} missing from Figure 16")
            continue
        want_auc, want_acc = fig16_index[key]
        d_auc = abs(float(row["auc"]) - want_auc)
        d_acc = abs(float(row["channel_id_accuracy"]) - want_acc)
        if d_auc > 1e-9 or d_acc > 1e-9:
            mismatches.append(
                f"{key} fig18 auc={float(row['auc']):.12g} acc={float(row['channel_id_accuracy']):.12g} "
                f"fig16 auc={want_auc:.12g} acc={want_acc:.12g} "
                f"d_auc={d_auc:.3e} d_acc={d_acc:.3e}"
            )
    expected = {
        (K, obs, decoder)
        for K in K_VALUES
        for obs in OBS_NAMES
        for decoder in IDENTITY_DECODERS
    }
    for key in sorted(expected - seen):
        mismatches.append(f"{key} missing from Figure 18 identity rows")
    if mismatches:
        preview = "\n".join(mismatches[:12])
        raise AssertionError(
            f"{len(mismatches)} Figure 16 identity mismatches (tol 1e-9):\n{preview}"
        )


def expected_keys(
    k_values: list[int],
) -> set[tuple[int, str, str, str, str]]:
    """All (K, factor, level, obs, decoder) keys for one complete seed."""
    keys: set[tuple[int, str, str, str, str]] = set()
    levels = (
        [("kc_error", f"{eps:.2f}") for eps in EPS_VALUES]
        + [("overlap", f"{target:.2f}") for target in OVERLAP_TARGETS]
    )
    for K in k_values:
        for factor, level in levels:
            for obs in OBS_NAMES:
                for decoder in DECODERS:
                    keys.add((int(K), factor, level, obs, decoder))
    return keys


def load_complete_seeds(path: Path, k_values: list[int]) -> set[int]:
    """Seeds that already have every Figure 18 combination."""
    if not path.is_file():
        return set()
    expected = expected_keys(k_values)
    by_seed: dict[int, set[tuple[int, str, str, str, str]]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "decoder" not in reader.fieldnames:
            return set()
        for row in reader:
            key = (
                int(row["K"]),
                row["factor"],
                row["level"],
                row["obs"],
                row["decoder"],
            )
            by_seed.setdefault(int(row["seed"]), set()).add(key)
    return {seed for seed, keys in by_seed.items() if expected <= keys}


def append_csv(
    path: Path, rows: list[dict[str, object]], fieldnames: list[str]
) -> None:
    """Append rows; write the header only if the file is new or empty."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = (not path.is_file()) or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def train_seed_k(
    J: np.ndarray,
    W0: np.ndarray,
    glomeruli: np.ndarray,
    seed: int,
    K: int,
    normalize: str,
    n_active: int,
) -> tuple[np.ndarray, np.ndarray, list[int], np.ndarray, np.ndarray, np.ndarray]:
    """Train K memories with Figure 16's RNG sequence and encode the random catalog.

    Biologically: odors and teaching channels are drawn as in Figure 16, then
    an equal number of novel glomerular odors are drawn from the same stream
    as untrained distractors. Training always uses the true KC codes.
    """
    rng = np.random.default_rng(seed)
    trained_w, memories = train_memories_channels(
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
    k_codes = encode_candidates(J, candidates, normalize, n_active)
    return trained_w, trained, true_channels, distractors, candidates, k_codes


def score_known(
    observed: np.ndarray,
    W0: np.ndarray,
    k_codes: np.ndarray,
    obs: str,
    p_kc: np.ndarray,
    llr_floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Model-based decoder that is told the true naive synapse counts.

    Biologically: this is Figure 16's per-KC-rate likelihood with known W0
    (``L16_rates`` on baseline ``b0``).
    """
    f15 = fig15()
    kind = f15.emission_kind(obs)
    sigma, dropout, ratio = f15.microscope_params(obs)
    scores, pred, _ = candidate_odor_decode_channels_likelihood(
        observed,
        W0,
        k_codes,
        kind=kind,
        eta=ETA,
        sigma=sigma,
        dropout=dropout,
        ratio=ratio,
        llr_floor=llr_floor,
        p=p_kc,
    )
    return scores, pred


def fit_unknown_prior(
    observed: np.ndarray,
    connected: np.ndarray,
    k_codes: np.ndarray,
    obs: str,
    p_kc: np.ndarray,
    llr_floor: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Fit the unknown-baseline prior and score one catalog.

    Biologically: the decoder does not know each contact's naive count, so it
    fits the Figure 16 log-count prior and per-KC hit rates, then scores
    whether the catalog odor was stored in each channel.
    """
    kind, sigma, dropout, ratio = fig16().prior_obs_params(obs, ETA)
    return candidate_odor_decode_channels_likelihood_prior(
        observed,
        connected,
        k_codes,
        kind,
        mode="fit",
        rates="per_kc",
        p=p_kc,
        sigma=sigma,
        dropout=dropout,
        ratio=ratio,
        llr_floor=llr_floor,
    )


def score_unknown_fixed(
    observed: np.ndarray,
    connected: np.ndarray,
    k_codes: np.ndarray,
    obs: str,
    p_kc: np.ndarray,
    llr_floor: float,
    info: dict[str, object],
) -> tuple[np.ndarray, np.ndarray]:
    """Rescore a catalog with a previously fitted unknown-baseline prior.

    Biologically: the naive-count prior is a property of the observed weights,
    not of which Kenyon cells the catalog names, so one fit is reused when
    the catalog is wrong or when the log-likelihood floor is relaxed.
    """
    kind, sigma, dropout, ratio = fig16().prior_obs_params(obs, ETA)
    kwargs: dict[str, object] = {
        "mode": "fit",
        "rates": "per_kc",
        "p": p_kc,
        "sigma": sigma,
        "dropout": dropout,
        "ratio": ratio,
        "llr_floor": llr_floor,
        "fixed_mu": info["mu"],
        "fixed_tau": info["tau"],
        "fixed_lam": info["lam"],
    }
    if kind == "continuous":
        kwargs["fixed_r"] = info["r"]
    scores, pred, _ = candidate_odor_decode_channels_likelihood_prior(
        observed,
        connected,
        k_codes,
        kind,
        **kwargs,
    )
    return scores, pred


def _add_time(times: dict[str, float] | None, name: str, seconds: float) -> None:
    """Accumulate wall time for one named decoder, if timing is enabled."""
    if times is None:
        return
    times[name] = times.get(name, 0.0) + float(seconds)


def _auc_row(
    seed: int,
    K: int,
    factor: str,
    level: str,
    obs: str,
    decoder: str,
    auc: float,
    acc: float,
    achieved_overlap: float,
) -> dict[str, object]:
    """One trained-vs-distractor row for the Figure 18 table."""
    return {
        "seed": seed,
        "K": K,
        "factor": factor,
        "level": level,
        "obs": obs,
        "decoder": decoder,
        "auc": auc,
        "channel_id_accuracy": acc,
        "achieved_overlap": achieved_overlap,
    }


def _write_decoder_rows(
    rows: list[dict[str, object]],
    seed: int,
    K: int,
    keys: list[tuple[str, str]],
    obs: str,
    decoder: str,
    auc: float,
    acc: float,
    achieved_overlap: float,
) -> None:
    """Write the same scores under one or two (factor, level) keys."""
    for factor, level in keys:
        rows.append(
            _auc_row(seed, K, factor, level, obs, decoder, auc, acc, achieved_overlap)
        )


def _condition_keys(condition: dict[str, object]) -> list[tuple[str, str]]:
    """(factor, level) keys, including the shared kc_error 0.00 / overlap 0.10 cell."""
    keys = [(str(condition["factor"]), str(condition["level"]))]
    also = condition.get("also")
    if also is not None:
        factor, level = also
        keys.append((str(factor), str(level)))
    return keys


def catalog_conditions(
    J: np.ndarray,
    trained: np.ndarray,
    distractors: np.ndarray,
    candidates_random: np.ndarray,
    k_true: np.ndarray,
    n_active: int,
    normalize: str,
    seed: int,
    K: int,
    rho_by_target: dict[float, float],
    identity_only: bool,
) -> list[dict[str, object]]:
    """Candidate lists for code-error and similar-distractor conditions.

    Biologically: one catalog uses the true random distractors with a nested
    KC-name error; the other keeps true codes and makes each distractor more
    like its paired learned odor.
    """
    overlap_random = mean_paired_overlap(k_true[:K], k_true[K:], n_active)
    shared = {
        "factor": "kc_error",
        "level": "0.00",
        "also": ("overlap", "0.10"),
        "k_codes": k_true,
        "candidates": candidates_random,
        "achieved_overlap": overlap_random,
    }
    if identity_only:
        return [shared]
    swaps = sample_nested_swaps(k_true, mismatch_rng(seed, K))
    conditions = [shared]
    for eps in EPS_VALUES:
        if eps == 0.0:
            continue
        k_eps = apply_code_mismatch(k_true, swaps, eps, n_active)
        conditions.append(
            {
                "factor": "kc_error",
                "level": f"{eps:.2f}",
                "k_codes": k_eps,
                "candidates": candidates_random,
                "achieved_overlap": overlap_random,
            }
        )
    for target in (0.30, 0.50):
        blended = blend_paired_distractors(
            trained, distractors, float(rho_by_target[target])
        )
        candidates = np.vstack([trained, blended])
        k_codes = encode_candidates(J, candidates, normalize, n_active)
        achieved = mean_paired_overlap(k_codes[:K], k_codes[K:], n_active)
        conditions.append(
            {
                "factor": "overlap",
                "level": f"{target:.2f}",
                "k_codes": k_codes,
                "candidates": candidates,
                "achieved_overlap": achieved,
            }
        )
    return conditions


def score_condition(
    observed: np.ndarray,
    W0: np.ndarray,
    J: np.ndarray,
    connected: np.ndarray,
    candidates: np.ndarray,
    k_codes: np.ndarray,
    obs: str,
    p_kc: np.ndarray,
    true_channels: list[int],
    K: int,
    normalize: str,
    prior_info: dict[str, object],
    unknown_cache: dict[float, tuple[np.ndarray, np.ndarray]],
    decoder_times: dict[str, float] | None,
    decoders: tuple[str, ...],
) -> list[tuple[str, float, float]]:
    """Score the requested catalog decoders on one observation and one code list.

    Biologically: every decoder sees the same observed KC→MBON weights and the
    same (possibly wrong or similar-odor) candidate codes.
    """
    f15 = fig15()
    out: list[tuple[str, float, float]] = []
    for decoder in decoders:
        t0 = time.perf_counter()
        if decoder == DECODER_FRACTIONAL:
            scores, pred = candidate_odor_decode_channels(
                observed,
                W0,
                J,
                candidates,
                f=F,
                normalize=normalize,
                k_active=k_codes,
            )
        elif decoder == DECODER_BINOMIAL:
            scores, pred = candidate_odor_decode_channels_binom(observed, W0, k_codes)
        elif decoder == DECODER_KNOWN:
            scores, pred = score_known(observed, W0, k_codes, obs, p_kc, LLR_FLOOR)
        elif decoder == DECODER_KNOWN_TOL:
            scores, pred = score_known(
                observed, W0, k_codes, obs, p_kc, TOLERANT_FLOOR
            )
        elif decoder == DECODER_UNKNOWN:
            cached = unknown_cache.get(LLR_FLOOR)
            if cached is None:
                scores, pred = score_unknown_fixed(
                    observed, connected, k_codes, obs, p_kc, LLR_FLOOR, prior_info
                )
            else:
                scores, pred = cached
        elif decoder == DECODER_UNKNOWN_TOL:
            cached = unknown_cache.get(TOLERANT_FLOOR)
            if cached is None:
                scores, pred = score_unknown_fixed(
                    observed,
                    connected,
                    k_codes,
                    obs,
                    p_kc,
                    TOLERANT_FLOOR,
                    prior_info,
                )
            else:
                scores, pred = cached
        else:
            raise ValueError(f"unknown decoder {decoder!r}")
        _add_time(decoder_times, decoder, time.perf_counter() - t0)
        auc, acc = f15.auc_and_acc(scores, pred, true_channels, K)
        out.append((decoder, auc, acc))
    return out


def run_one_seed(
    J: np.ndarray,
    W0: np.ndarray,
    glomeruli: np.ndarray,
    seed: int,
    k_values: list[int],
    normalize: str,
    p_kc: np.ndarray,
    rho_by_target: dict[float, float],
    identity_only: bool = False,
    decoder_times: dict[str, float] | None = None,
) -> list[dict[str, object]]:
    """Train each K with default_rng(seed) and score the Figure 18 grid.

    Biologically: one animal (one seed) stores K odors at depression strength
    0.8, then a decoder reads the weights with either a wrong Kenyon-cell
    catalog or distractors that share more Kenyon cells with the memories.
    """
    n_active = n_active_kcs(int(J.shape[0]), F)
    connected = np.asarray(W0, dtype=float) > 0.0
    decoders = IDENTITY_DECODERS if identity_only else DECODERS
    rows: list[dict[str, object]] = []
    for K in k_values:
        trained_w, trained, true_channels, distractors, candidates_random, k_true = (
            train_seed_k(J, W0, glomeruli, seed, K, normalize, n_active)
        )
        conditions = catalog_conditions(
            J,
            trained,
            distractors,
            candidates_random,
            k_true,
            n_active,
            normalize,
            seed,
            K,
            rho_by_target,
            identity_only,
        )
        for obs in OBS_NAMES:
            observed = fig15().observe(obs, trained_w, W0, ETA, seed, K)
            t_fit = time.perf_counter()
            scores_u, pred_u, prior_info = fit_unknown_prior(
                observed, connected, k_true, obs, p_kc, LLR_FLOOR
            )
            _add_time(decoder_times, DECODER_UNKNOWN, time.perf_counter() - t_fit)
            unknown_true: dict[float, tuple[np.ndarray, np.ndarray]] = {
                LLR_FLOOR: (scores_u, pred_u)
            }
            if DECODER_UNKNOWN_TOL in decoders:
                t_tol = time.perf_counter()
                scores_ut, pred_ut = score_unknown_fixed(
                    observed,
                    connected,
                    k_true,
                    obs,
                    p_kc,
                    TOLERANT_FLOOR,
                    prior_info,
                )
                _add_time(
                    decoder_times, DECODER_UNKNOWN_TOL, time.perf_counter() - t_tol
                )
                unknown_true[TOLERANT_FLOOR] = (scores_ut, pred_ut)
            for condition in conditions:
                k_codes = np.asarray(condition["k_codes"], dtype=float)
                candidates = np.asarray(condition["candidates"], dtype=float)
                achieved = float(condition["achieved_overlap"])
                keys = _condition_keys(condition)
                unknown_cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}
                if np.array_equal(k_codes, k_true):
                    unknown_cache = unknown_true
                decoded = score_condition(
                    observed,
                    W0,
                    J,
                    connected,
                    candidates,
                    k_codes,
                    obs,
                    p_kc,
                    true_channels,
                    K,
                    normalize,
                    prior_info,
                    unknown_cache,
                    decoder_times,
                    decoders,
                )
                for decoder, auc, acc in decoded:
                    _write_decoder_rows(
                        rows, seed, K, keys, obs, decoder, auc, acc, achieved
                    )
        print(f"  seed={seed} K={K} done", flush=True)
    return rows


def load_circuit(
    normalize: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Hemibrain PN→KC wiring, naive KC→MBON counts, glomerulus labels, p_kc.

    Biologically: one fly's anatomy and the Kenyon-cell firing probabilities
    under the same glomerular odor family used to store memories.
    """
    f15 = fig15()
    wiring, kc_ids = f15.load_real_min3()
    weights0, type_names, _cov = load_kc_mbon_channels(MBON_NPZ, kc_ids)
    glomeruli = pn_glomeruli(load_pn_types(PN_NPZ))
    if len(glomeruli) != wiring.shape[1]:
        raise ValueError(
            f"glomerulus labels {len(glomeruli)} != PN columns {wiring.shape[1]}"
        )
    if weights0.shape[1] != wiring.shape[0]:
        raise ValueError(
            f"W0 columns {weights0.shape[1]} != J rows {wiring.shape[0]}"
        )
    firing = estimate_kc_firing_probability(
        wiring,
        glomeruli,
        np.random.default_rng(FIRING_SEED),
        n_odors=FIRING_N_ODORS,
        f=F,
        normalize=normalize,
    )
    print(
        f"J {wiring.shape[0]}×{wiring.shape[1]}, {len(type_names)} channels, "
        f"p range {float(firing.min()):.4f}-{float(firing.max()):.4f}, "
        f"normalize={normalize}",
        flush=True,
    )
    return wiring, weights0, glomeruli, firing


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse Figure 18 sweep options, including --timing and --fresh."""
    parser = argparse.ArgumentParser(
        description="Figure 18: KC-code errors and similar distractors."
    )
    parser.add_argument("--seed-start", type=int, default=SEED_START)
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS)
    parser.add_argument("--k-values", type=int, nargs="+", default=list(K_VALUES))
    parser.add_argument(
        "--normalize", choices=NORMALIZE_CHOICES, default=NORMALIZE_DEGREE
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="delete existing fig18 AUC file first",
    )
    parser.add_argument("--auc-out", type=Path, default=AUC_CSV)
    parser.add_argument("--cal-out", type=Path, default=CAL_CSV)
    parser.add_argument("--fig16-auc", type=Path, default=FIG16_AUC)
    parser.add_argument(
        "--timing",
        action="store_true",
        help="seed 5000, K=640, full grid; print seconds per decoder; write nothing",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.n_seeds < 1:
        parser.error("--n-seeds must be >= 1")
    if any(k < 1 for k in args.k_values):
        parser.error("--k-values must be >= 1")
    return args


def run_timing(
    J: np.ndarray,
    W0: np.ndarray,
    glomeruli: np.ndarray,
    normalize: str,
    p_kc: np.ndarray,
    rho_by_target: dict[float, float],
) -> None:
    """Time one seed at K=640 on the full grid; print seconds and write nothing."""
    decoder_times = {name: 0.0 for name in DECODERS}
    t0 = time.perf_counter()
    run_one_seed(
        J,
        W0,
        glomeruli,
        SEED_START,
        [640],
        normalize,
        p_kc,
        rho_by_target,
        identity_only=False,
        decoder_times=decoder_times,
    )
    overall = time.perf_counter() - t0
    print("decoder seconds:", flush=True)
    for name in DECODERS:
        print(f"  {name}: {decoder_times[name]:.3f}", flush=True)
    print(f"overall_sec={overall:.3f}", flush=True)


def run_identity(
    J: np.ndarray,
    W0: np.ndarray,
    glomeruli: np.ndarray,
    normalize: str,
    p_kc: np.ndarray,
    fig16_path: Path,
) -> None:
    """Reproduce Figure 16 eta 0.8 on seed 4000 for decoders 1-4, all K."""
    fig16_index = load_fig16_identity(fig16_path)
    print(f"Figure 16 identity cells loaded: {len(fig16_index)}", flush=True)
    rows = run_one_seed(
        J,
        W0,
        glomeruli,
        IDENTITY_SEED,
        list(K_VALUES),
        normalize,
        p_kc,
        rho_by_target={0.30: 0.0, 0.50: 0.0},
        identity_only=True,
    )
    check_fig16_identity(rows, fig16_index)
    print("fig16_identity=pass", flush=True)


def main(argv: list[str] | None = None) -> None:
    """Run the identity check and the resumable Figure 18 sweep, or --timing."""
    args = parse_args(argv)
    wiring, weights0, glomeruli, firing = load_circuit(args.normalize)
    n_active = n_active_kcs(int(wiring.shape[0]), F)
    print("Calibrating distractor blend weights...", flush=True)
    rho_grid, mean_overlap, rho_by_target = calibrate_rho(
        wiring, glomeruli, args.normalize, n_active
    )
    print(
        f"rho for overlap 0.30={rho_by_target[0.30]:.4f}, "
        f"0.50={rho_by_target[0.50]:.4f}",
        flush=True,
    )

    if args.timing:
        run_timing(wiring, weights0, glomeruli, args.normalize, firing, rho_by_target)
        return

    write_rho_calibration(Path(args.cal_out), rho_grid, mean_overlap)
    print(f"Wrote {args.cal_out}", flush=True)

    if args.fresh:
        auc_path = Path(args.auc_out)
        if auc_path.is_file():
            auc_path.unlink()
            print(f"Deleted {auc_path}", flush=True)

    run_identity(
        wiring, weights0, glomeruli, args.normalize, firing, Path(args.fig16_auc)
    )

    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    k_values = list(args.k_values)
    complete = load_complete_seeds(Path(args.auc_out), k_values)
    todo = [s for s in seeds if s not in complete]
    print(
        f"seeds requested={len(seeds)}, already complete={len(seeds) - len(todo)}, "
        f"to run={len(todo)}, K={k_values}",
        flush=True,
    )
    t0 = time.perf_counter()
    for i, seed in enumerate(todo, start=1):
        t_seed = time.perf_counter()
        rows = run_one_seed(
            wiring,
            weights0,
            glomeruli,
            seed,
            k_values,
            args.normalize,
            firing,
            rho_by_target,
        )
        append_csv(Path(args.auc_out), rows, AUC_FIELDS)
        dt = time.perf_counter() - t_seed
        print(
            f"[{i}/{len(todo)}] seed={seed} done in {dt:.1f}s "
            f"(wall {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    print(f"Wrote {args.auc_out}", flush=True)
    print(f"wall_clock_sec={time.perf_counter() - t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
