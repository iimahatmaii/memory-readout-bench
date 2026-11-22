"""Figure 17: how visible must synaptic depression be for memories to stay readable.

Fractional and binomial decoders use the full grid: eta in {0.5, 0.6, 0.7},
v in {0, 0.25, 0.5, 0.75, 1}, graded and all-or-none, continuous exact and
continuous noisy, baselines b0 and med, K in {80, 160, 320, 640},
seeds 4000-4019. med is the per-channel median of observed anatomical
weights, the same W0_hat as Figure 13/16. They do not use the prior_fit EM
baseline.

The model-based decoder (ignorant, plus the all-or-none oracle) uses a
smaller grid: eta 0.6 at every v, both modes, both observations, both
baselines b0 and prior_fit, K in {160, 640}, seeds 4000-4019; eta 0.5 and
0.7 on that same visibility grid at K = 640 only, seeds 4000-4009. At v = 0
the model-based fit is skipped and its scores are 0.

Training restarts np.random.default_rng(seed) for every (seed, K, eta).
Visibility and measurement use separate generators. v = 1 in both modes is
the trained matrix, so fractional and binomial at eta 0.6, continuous exact,
baseline b0, must match Figure 16 continuous_s0 to 1e-9.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

from mrb.circuit import F, NORMALIZE_DEGREE, encode_odors
from mrb.decoders import (
    FIRING_N_ODORS,
    FIRING_SEED,
    LLR_FLOOR,
    candidate_odor_decode_channels,
    candidate_odor_decode_channels_binom,
    candidate_odor_decode_channels_known_w0,
    candidate_odor_decode_channels_likelihood_prior,
    estimate_kc_firing_probability,
)
from mrb.learning import hit_counts_from_memories, train_memories_channels
from mrb.measurement import apply_degrade_channels, apply_visibility, draw_degrade_channels
from mrb.odors import sample_glomerular_odors
from mrb.realmbon import load_kc_mbon_channels
from mrb.realwiring import load_pn_types, pn_glomeruli

K_VALUES = (80, 160, 320, 640)
SEED_START = 4000
N_SEEDS = 20
ETAS = (0.5, 0.6, 0.7)
VISIBILITIES = (0.0, 0.25, 0.5, 0.75, 1.0)
MODES = ("graded", "all_or_none")
OBS_NAMES = ("continuous_exact", "continuous_noisy")
R_STARTS = (0.05, 0.3, 0.6, 0.85)
# Figure 12 measurement conditions use indices 0-4. 5 is the continuous microscope.
NOISY_COND = 5
# Visibility draws must not reuse a measurement condition index.
VISIBILITY_STREAM = 17

REPO_ROOT = Path(__file__).resolve().parents[1]
PN_NPZ = REPO_ROOT / "data" / "hemibrain_pn_kc.npz"
MBON_NPZ = REPO_ROOT / "data" / "hemibrain_kc_mbon.npz"
AUC_CSV = REPO_ROOT / "results" / "fig17_auc.csv"
FIT_CSV = REPO_ROOT / "results" / "fig17_fit.csv"
TIMING_CSV = REPO_ROOT / "results" / "fig17_timing.csv"
FIG16_AUC = REPO_ROOT / "results" / "fig16_auc.csv"

AUC_FIELDS = [
    "seed",
    "K",
    "eta",
    "v",
    "mode",
    "obs",
    "baseline",
    "decoder",
    "auc",
    "channel_id_accuracy",
]
FIT_FIELDS = [
    "seed",
    "K",
    "eta",
    "v",
    "mode",
    "obs",
    "baseline",
    "r_hat",
    "r_expected",
]
TIMING_FIELDS = [
    "seed",
    "fractional_binomial_sec",
    "model_based_sec",
    "model_eta06_sec",
    "model_other_sec",
    "seconds",
]

_FIG15 = None


def fig15():
    """Cached Figure 15 module, for AUC and the hemibrain loader."""
    global _FIG15
    if _FIG15 is None:
        path = REPO_ROOT / "scripts" / "fig15_likelihood_decoder.py"
        spec = importlib.util.spec_from_file_location("fig15_for_fig17", path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        _FIG15 = module
    return _FIG15


def microscope() -> tuple[float, float]:
    """Figure 12 size-noise scale and miss rate, without binarization."""
    f12 = fig15().fig12()
    return float(f12.SIGMA_MICROSCOPE), float(f12.DROPOUT_MICROSCOPE)


def measurement_rng(seed: int, K: int, cond_index: int) -> np.random.Generator:
    """Microscope generator, independent of training and of visibility."""
    return np.random.default_rng(
        np.random.SeedSequence([int(seed), int(K), int(cond_index)])
    )


def visibility_rng(seed: int, K: int, v_index: int) -> np.random.Generator:
    """Thinning generator. Eta is omitted so the same hits stay paired."""
    return np.random.default_rng(
        np.random.SeedSequence([int(seed), int(K), VISIBILITY_STREAM, int(v_index)])
    )


def model_k_values(seed: int, eta: float) -> tuple[int, ...]:
    """K values at which this seed runs the model-based decoder."""
    if 4000 <= int(seed) <= 4019 and float(eta) == 0.6:
        return (160, 640)
    if 4000 <= int(seed) <= 4009 and float(eta) in (0.5, 0.7):
        return (640,)
    return ()


def in_model_grid(seed: int, K: int, eta: float) -> bool:
    """True when the model-based decoder is required for this cell."""
    return int(K) in model_k_values(seed, eta)


def cell_decoders(seed: int, K: int, eta: float, mode: str) -> list[tuple[str, str]]:
    """(baseline, decoder) rows a finished cell must contain."""
    rows = [
        ("b0", "fractional"),
        ("b0", "binomial"),
        ("med", "fractional"),
        ("med", "binomial"),
    ]
    if in_model_grid(seed, K, eta):
        rows.extend([("b0", "model"), ("prior_fit", "model")])
        if mode == "all_or_none":
            rows.extend([("b0", "oracle"), ("prior_fit", "oracle")])
    return rows


def required_auc_keys(seed: int) -> list[tuple]:
    """Every AUC key this seed must write before it is complete."""
    keys: list[tuple] = []
    for K in K_VALUES:
        for eta in ETAS:
            for mode in MODES:
                required = cell_decoders(seed, K, eta, mode)
                for v in VISIBILITIES:
                    for obs in OBS_NAMES:
                        for baseline, decoder in required:
                            keys.append(
                                (
                                    seed,
                                    K,
                                    float(eta),
                                    float(v),
                                    mode,
                                    obs,
                                    baseline,
                                    decoder,
                                )
                            )
    return keys


def expected_r(eta: float, v: float, mode: str) -> float:
    """Visible per-hit factor the fit should recover when the trace is real."""
    if mode == "graded":
        return (1.0 - float(eta)) ** float(v)
    if mode == "all_or_none":
        return 1.0 - float(eta)
    raise ValueError(f"unknown mode {mode!r}")


def observe_visible(
    obs: str,
    visible: np.ndarray,
    weight0: np.ndarray,
    sigma: float,
    dropout: float,
    z: np.ndarray | None,
    u: np.ndarray | None,
) -> np.ndarray:
    """Exact visible weights, or the continuous microscope applied to them.

    The Gaussian and miss fields are drawn once per ``(seed, K)``. Applying
    the same fields to every visibility matrix keeps the measurement stream
    unchanged while avoiding a redraw.
    """
    if obs == "continuous_exact":
        return np.array(visible, dtype=float, copy=True)
    if obs == "continuous_noisy":
        return apply_degrade_channels(visible, weight0, z, u, sigma, dropout)
    raise ValueError(f"unknown observation {obs!r}")


def median_baseline(observed: np.ndarray, weight0: np.ndarray) -> np.ndarray:
    """Per-channel median of observed anatomical weights (Figure 13/16 med).

    Biologically: without a stored naive size, each compartment's typical
    contact is the median of the weights the microscope sees on that channel.
    Unconnected Kenyon cells stay 0.
    """
    observed_arr = np.asarray(observed, dtype=float)
    weight0_arr = np.asarray(weight0, dtype=float)
    connected = weight0_arr > 0.0
    baseline = np.zeros(weight0_arr.shape, dtype=float)
    for m in range(weight0_arr.shape[0]):
        mask = connected[m]
        if not np.any(mask):
            continue
        baseline[m, mask] = float(np.median(observed_arr[m, mask]))
    return baseline


def log_safe(observed: np.ndarray, weight0: np.ndarray) -> np.ndarray:
    """Copy with nonpositive anatomical weights lifted so log density is defined.

    Simple decoders keep the raw observation. Only the model-based decoder,
    which takes a logarithm, uses this copy. v = 1 identity checks use the raw
    matrix.
    """
    out = np.array(observed, dtype=float, copy=True)
    bad = (np.asarray(weight0, dtype=float) > 0.0) & ~(out > 0.0)
    out[bad] = 1e-300
    return out


def zero_scores(n_odors: int) -> tuple[np.ndarray, np.ndarray]:
    """Flat scores used when v = 0 skips the model-based fit."""
    return np.zeros(n_odors, dtype=float), np.zeros(n_odors, dtype=int)


def append_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    """Append rows, writing the header when the file is new or empty."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = (not path.is_file()) or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def load_existing(path: Path) -> dict[tuple, float]:
    """Map a finished AUC key to its stored AUC."""
    found: dict[tuple, float] = {}
    if not path.is_file():
        return found
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "decoder" not in reader.fieldnames:
            return found
        for row in reader:
            key = (
                int(row["seed"]),
                int(row["K"]),
                float(row["eta"]),
                float(row["v"]),
                row["mode"],
                row["obs"],
                row["baseline"],
                row["decoder"],
            )
            found[key] = float(row["auc"])
    return found


def load_fig16_identity(path: Path) -> dict[tuple[int, int, str], float]:
    """Figure 16 fractional and binomial AUC at eta 0.6, continuous s0, b0."""
    found: dict[tuple[int, int, str], float] = {}
    if not path.is_file():
        raise FileNotFoundError(f"Figure 16 AUC file is missing: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["baseline"] != "b0" or row["obs"] != "continuous_s0":
                continue
            if row["decoder"] not in ("fractional", "binomial"):
                continue
            if abs(float(row["eta"]) - 0.6) > 1e-12:
                continue
            found[(int(row["seed"]), int(row["K"]), row["decoder"])] = float(row["auc"])
    return found


def auc_row(
    seed: int,
    K: int,
    eta: float,
    v: float,
    mode: str,
    obs: str,
    baseline: str,
    decoder: str,
    scores: np.ndarray,
    pred: np.ndarray,
    true_channels: list[int],
) -> dict[str, object]:
    """One AUC row, using the Figure 15 midrank and channel-id definitions."""
    auc, acc = fig15().auc_and_acc(scores, pred, true_channels, K)
    return {
        "seed": seed,
        "K": K,
        "eta": float(eta),
        "v": float(v),
        "mode": mode,
        "obs": obs,
        "baseline": baseline,
        "decoder": decoder,
        "auc": auc,
        "channel_id_accuracy": acc,
    }


def check_identity(
    row: dict[str, object],
    fig16_index: dict[tuple[int, int, str], float],
    mismatches: list[str],
) -> None:
    """Record a Figure 16 mismatch for eta 0.6, exact weights, b0, v = 1."""
    if float(row["eta"]) != 0.6 or float(row["v"]) != 1.0:
        return
    if row["obs"] != "continuous_exact" or row["baseline"] != "b0":
        return
    if row["decoder"] not in ("fractional", "binomial"):
        return
    key = (int(row["seed"]), int(row["K"]), str(row["decoder"]))
    if key not in fig16_index:
        mismatches.append(f"{key} mode={row['mode']} missing from Figure 16")
        return
    diff = abs(float(row["auc"]) - fig16_index[key])
    if diff > 1e-9:
        mismatches.append(
            f"{key} mode={row['mode']} fig17={float(row['auc']):.12g} "
            f"fig16={fig16_index[key]:.12g} diff={diff:.3e}"
        )


def raise_if_mismatched(mismatches: list[str]) -> None:
    """Fail the sweep if the Figure 16 identity check did not hold to 1e-9."""
    if not mismatches:
        return
    preview = "\n".join(mismatches[:8])
    raise AssertionError(
        f"{len(mismatches)} Figure 16 identity mismatches (tol 1e-9):\n{preview}"
    )


def check_stored_identity(
    seed: int,
    existing: dict[tuple, float],
    fig16_index: dict[tuple[int, int, str], float],
) -> None:
    """Re-check v = 1 identity rows already stored for this seed."""
    mismatches: list[str] = []
    for K in K_VALUES:
        for mode in MODES:
            for decoder in ("fractional", "binomial"):
                key = (
                    seed,
                    K,
                    0.6,
                    1.0,
                    mode,
                    "continuous_exact",
                    "b0",
                    decoder,
                )
                if key not in existing:
                    mismatches.append(f"{key} missing from stored AUC")
                    continue
                check_identity(
                    {
                        "seed": seed,
                        "K": K,
                        "eta": 0.6,
                        "v": 1.0,
                        "mode": mode,
                        "obs": "continuous_exact",
                        "baseline": "b0",
                        "decoder": decoder,
                        "auc": existing[key],
                    },
                    fig16_index,
                    mismatches,
                )
    raise_if_mismatched(mismatches)


def fit_row(
    seed: int,
    K: int,
    eta: float,
    v: float,
    mode: str,
    obs: str,
    baseline: str,
    r_hat: float,
) -> dict[str, object]:
    """Fitted visible step next to the step the visibility rule should produce."""
    return {
        "seed": seed,
        "K": K,
        "eta": float(eta),
        "v": float(v),
        "mode": mode,
        "obs": obs,
        "baseline": baseline,
        "r_hat": r_hat,
        "r_expected": expected_r(eta, v, mode),
    }


def score_prior(
    observed: np.ndarray,
    connected: np.ndarray,
    k_codes: np.ndarray,
    firing: np.ndarray,
    dropout: float,
    hit_visibility: float | None,
    fixed: dict[str, object] | None,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """L16_full continuous fit, or a second score at a known visibility."""
    kwargs = dict(
        kind="continuous",
        mode="fit",
        rates="per_kc",
        p=firing,
        dropout=float(dropout),
        llr_floor=LLR_FLOOR,
        r_starts=R_STARTS,
        hit_visibility=hit_visibility,
    )
    if fixed is not None:
        kwargs["fixed_mu"] = fixed["mu"]
        kwargs["fixed_tau"] = fixed["tau"]
        kwargs["fixed_lam"] = fixed["lam"]
        kwargs["fixed_r"] = fixed["r"]
    return candidate_odor_decode_channels_likelihood_prior(
        observed, connected, k_codes, **kwargs
    )


def run_one_seed(
    wiring: np.ndarray,
    weight0: np.ndarray,
    glomeruli: np.ndarray,
    seed: int,
    firing: np.ndarray,
    fig16_index: dict[tuple[int, int, str], float],
    existing: dict[tuple, float],
    sigma: float,
    dropout: float,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, float]]:
    """Train each (K, eta) once and score every visibility cell for this seed."""
    connected = np.asarray(weight0, dtype=float) > 0.0
    n_channels = int(weight0.shape[0])
    auc_rows: list[dict[str, object]] = []
    fit_rows: list[dict[str, object]] = []
    mismatches: list[str] = []
    timing = {
        "fractional_binomial_sec": 0.0,
        "model_based_sec": 0.0,
        "model_eta06_sec": 0.0,
        "model_other_sec": 0.0,
    }

    for K in K_VALUES:
        z, u = draw_degrade_channels(
            weight0.shape,
            measurement_rng(seed, K, NOISY_COND),
            sigma,
            dropout,
        )
        for eta in ETAS:
            rng = np.random.default_rng(seed)
            trained, memories = train_memories_channels(
                wiring,
                n_memories=K,
                W0=weight0,
                rng=rng,
                eta=float(eta),
                f=F,
                normalize=NORMALIZE_DEGREE,
                glomeruli=glomeruli,
            )
            trained_odors = np.stack([odor for odor, _ in memories], axis=0)
            true_channels = [int(channel) for _, channel in memories]
            distractors = sample_glomerular_odors(K, glomeruli, rng=rng)
            candidates = np.vstack([trained_odors, distractors])
            k_codes = encode_odors(wiring, candidates, f=F, normalize=NORMALIZE_DEGREE)
            hits = hit_counts_from_memories(
                wiring,
                memories,
                n_channels=n_channels,
                f=F,
                normalize=NORMALIZE_DEGREE,
                codes=k_codes[:K],
            )
            model_here = in_model_grid(seed, K, eta)

            for mode in MODES:
                for v_index, v in enumerate(VISIBILITIES):
                    visible = apply_visibility(
                        trained,
                        weight0,
                        hits,
                        eta=float(eta),
                        v=float(v),
                        mode=mode,
                        rng=visibility_rng(seed, K, v_index),
                    )
                    for obs in OBS_NAMES:
                        required = cell_decoders(seed, K, eta, mode)
                        cell_keys = [
                            (seed, K, float(eta), float(v), mode, obs, baseline, decoder)
                            for baseline, decoder in required
                        ]
                        if all(key in existing for key in cell_keys):
                            for baseline, decoder in required:
                                stored = {
                                    "seed": seed,
                                    "K": K,
                                    "eta": float(eta),
                                    "v": float(v),
                                    "mode": mode,
                                    "obs": obs,
                                    "baseline": baseline,
                                    "decoder": decoder,
                                    "auc": existing[
                                        (seed, K, float(eta), float(v), mode, obs, baseline, decoder)
                                    ],
                                }
                                check_identity(stored, fig16_index, mismatches)
                            continue

                        obs_dropout = dropout if obs == "continuous_noisy" else 0.0
                        obs_sigma = sigma if obs == "continuous_noisy" else 0.0
                        t_frac = time.perf_counter()
                        observed = observe_visible(
                            obs, visible, weight0, sigma, dropout, z, u
                        )
                        frac_b, pred_b = candidate_odor_decode_channels(
                            observed,
                            weight0,
                            wiring,
                            candidates,
                            f=F,
                            normalize=NORMALIZE_DEGREE,
                            k_active=k_codes,
                        )
                        bin_b, pred_bin_b = candidate_odor_decode_channels_binom(
                            observed, weight0, k_codes
                        )
                        med_base = median_baseline(observed, weight0)
                        frac_m, pred_m = candidate_odor_decode_channels(
                            observed,
                            med_base,
                            wiring,
                            candidates,
                            f=F,
                            normalize=NORMALIZE_DEGREE,
                            k_active=k_codes,
                        )
                        bin_m, pred_bin_m = candidate_odor_decode_channels_binom(
                            observed, med_base, k_codes
                        )
                        simple = {
                            ("b0", "fractional"): (frac_b, pred_b),
                            ("b0", "binomial"): (bin_b, pred_bin_b),
                            ("med", "fractional"): (frac_m, pred_m),
                            ("med", "binomial"): (bin_m, pred_bin_m),
                        }
                        cell_auc: list[dict[str, object]] = []
                        for (baseline, decoder), (scores, pred) in simple.items():
                            row = auc_row(
                                seed, K, eta, v, mode, obs, baseline, decoder,
                                scores, pred, true_channels,
                            )
                            cell_auc.append(row)
                            check_identity(row, fig16_index, mismatches)
                        timing["fractional_binomial_sec"] += time.perf_counter() - t_frac

                        cell_fit: list[dict[str, object]] = []
                        if model_here:
                            t_model = time.perf_counter()
                            n_odors = int(k_codes.shape[0])
                            if float(v) == 0.0:
                                z_scores, z_pred = zero_scores(n_odors)
                                for baseline in ("b0", "prior_fit"):
                                    cell_auc.append(
                                        auc_row(
                                            seed, K, eta, v, mode, obs, baseline, "model",
                                            z_scores, z_pred, true_channels,
                                        )
                                    )
                                    if mode == "all_or_none":
                                        cell_auc.append(
                                            auc_row(
                                                seed, K, eta, v, mode, obs, baseline, "oracle",
                                                z_scores, z_pred, true_channels,
                                            )
                                        )
                            else:
                                safe = log_safe(observed, weight0)
                                prior_scores, prior_pred, prior_info = score_prior(
                                    safe,
                                    connected,
                                    k_codes,
                                    firing,
                                    obs_dropout,
                                    None,
                                    None,
                                )
                                b_scores, b_pred, b_info = candidate_odor_decode_channels_known_w0(
                                    safe,
                                    weight0,
                                    k_codes,
                                    firing,
                                    sigma=obs_sigma,
                                    dropout=obs_dropout,
                                    r_starts=R_STARTS,
                                )
                                cell_fit.append(
                                    fit_row(
                                        seed, K, eta, v, mode, obs, "b0", float(b_info["r"])
                                    )
                                )
                                cell_fit.append(
                                    fit_row(
                                        seed, K, eta, v, mode, obs, "prior_fit",
                                        float(prior_info["r"]),
                                    )
                                )
                                model_scores = {
                                    "b0": (b_scores, b_pred, b_info),
                                    "prior_fit": (prior_scores, prior_pred, prior_info),
                                }
                                for baseline, (scores, pred, _info) in model_scores.items():
                                    cell_auc.append(
                                        auc_row(
                                            seed, K, eta, v, mode, obs, baseline, "model",
                                            scores, pred, true_channels,
                                        )
                                    )
                                if mode == "all_or_none":
                                    for baseline, (scores, pred, info) in model_scores.items():
                                        if float(v) == 1.0:
                                            o_scores, o_pred = scores, pred
                                        elif baseline == "b0":
                                            o_scores, o_pred, _ = (
                                                candidate_odor_decode_channels_known_w0(
                                                    safe,
                                                    weight0,
                                                    k_codes,
                                                    firing,
                                                    sigma=obs_sigma,
                                                    dropout=obs_dropout,
                                                    hit_visibility=float(v),
                                                    fitted=info,
                                                )
                                            )
                                        else:
                                            o_scores, o_pred, _ = score_prior(
                                                safe,
                                                connected,
                                                k_codes,
                                                firing,
                                                obs_dropout,
                                                float(v),
                                                info,
                                            )
                                        cell_auc.append(
                                            auc_row(
                                                seed, K, eta, v, mode, obs, baseline, "oracle",
                                                o_scores, o_pred, true_channels,
                                            )
                                        )
                            spent = time.perf_counter() - t_model
                            timing["model_based_sec"] += spent
                            if float(eta) == 0.6:
                                timing["model_eta06_sec"] += spent
                            else:
                                timing["model_other_sec"] += spent

                        append_csv(AUC_CSV, cell_auc, AUC_FIELDS)
                        append_csv(FIT_CSV, cell_fit, FIT_FIELDS)
                        auc_rows.extend(cell_auc)
                        fit_rows.extend(cell_fit)
                        for row in cell_auc:
                            existing[
                                (
                                    seed,
                                    K,
                                    float(eta),
                                    float(v),
                                    mode,
                                    obs,
                                    str(row["baseline"]),
                                    str(row["decoder"]),
                                )
                            ] = float(row["auc"])
            raise_if_mismatched(mismatches)
    return auc_rows, fit_rows, timing


def report_fitted_r(fit_rows: list[dict[str, object]], seed: int) -> None:
    """Print the exact-b0 step at eta 0.6, K = 640. No AUC."""
    print("fig16_identity=pass", flush=True)
    wanted = [
        row
        for row in fit_rows
        if int(row["seed"]) == seed
        and int(row["K"]) == 640
        and float(row["eta"]) == 0.6
        and row["obs"] == "continuous_exact"
        and row["baseline"] == "b0"
    ]
    by_key = {(str(row["mode"]), float(row["v"])): row for row in wanted}
    for mode in MODES:
        for v in VISIBILITIES:
            target = expected_r(0.6, v, mode)
            row = by_key.get((mode, float(v)))
            if row is None:
                print(
                    f"r mode={mode} v={v} r_hat=skipped r_expected={target:.6g}",
                    flush=True,
                )
            else:
                print(
                    f"r mode={mode} v={v} r_hat={float(row['r_hat']):.6g} "
                    f"r_expected={target:.6g}",
                    flush=True,
                )


def projected_seconds(setup_sec: float, timing: dict[str, float]) -> float:
    """Full 20-seed projection from one heavy seed's split times.

    Every seed pays the fractional/binomial grid (b0 and med, no EM).
    Seeds 4000-4019 pay the eta 0.6 model grid. Seeds 4000-4009 also pay
    eta 0.5 and 0.7 at K = 640.
    """
    return (
        setup_sec
        + 20.0 * timing["fractional_binomial_sec"]
        + 20.0 * timing["model_eta06_sec"]
        + 10.0 * timing["model_other_sec"]
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the sweep range. The visibility grid itself is fixed."""
    parser = argparse.ArgumentParser(description="Figure 17 visibility sweep.")
    parser.add_argument("--seed-start", type=int, default=SEED_START)
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS)
    parser.add_argument("--fresh", action="store_true", help="delete existing fig17 outputs first")
    parser.add_argument("--fig16-auc", type=Path, default=FIG16_AUC)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.n_seeds < 1:
        parser.error("--n-seeds must be >= 1")
    return args


def main(argv: list[str] | None = None) -> None:
    """Run or resume Figure 17. Completed cells are not recomputed."""
    args = parse_args(argv)
    if args.fresh:
        for path in (AUC_CSV, FIT_CSV, TIMING_CSV):
            if path.is_file():
                path.unlink()
                print(f"Deleted {path}", flush=True)

    t_setup = time.perf_counter()
    sigma, dropout = microscope()
    f15 = fig15()
    wiring, kc_ids = f15.load_real_min3()
    weight0, type_names, _cov = load_kc_mbon_channels(MBON_NPZ, kc_ids)
    glomeruli = pn_glomeruli(load_pn_types(PN_NPZ))
    if len(glomeruli) != wiring.shape[1]:
        raise ValueError(
            f"glomerulus labels {len(glomeruli)} != PN columns {wiring.shape[1]}"
        )
    if weight0.shape[1] != wiring.shape[0]:
        raise ValueError(
            f"W0 columns {weight0.shape[1]} != J rows {wiring.shape[0]}"
        )
    firing = estimate_kc_firing_probability(
        wiring,
        glomeruli,
        np.random.default_rng(FIRING_SEED),
        n_odors=FIRING_N_ODORS,
        f=F,
        normalize=NORMALIZE_DEGREE,
    )
    setup_sec = time.perf_counter() - t_setup
    print(
        f"J {wiring.shape[0]}×{wiring.shape[1]}, {len(type_names)} channels, "
        f"setup_sec={setup_sec:.1f}",
        flush=True,
    )
    fig16_index = load_fig16_identity(Path(args.fig16_auc))
    existing = load_existing(AUC_CSV)
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    print(f"seeds={seeds[0]}..{seeds[-1]} ({len(seeds)})", flush=True)
    detail = len(seeds) == 1

    for seed in seeds:
        t_seed = time.perf_counter()
        if all(key in existing for key in required_auc_keys(seed)):
            check_stored_identity(seed, existing, fig16_index)
            elapsed = time.perf_counter() - t_seed
            print(
                f"seed={seed} skipped (resume) wall_sec={elapsed:.1f} identity=pass",
                flush=True,
            )
            continue
        _auc_rows, fit_rows, timing = run_one_seed(
            wiring,
            weight0,
            glomeruli,
            seed,
            firing,
            fig16_index,
            existing,
            sigma,
            dropout,
        )
        elapsed = time.perf_counter() - t_seed
        append_csv(
            TIMING_CSV,
            [
                {
                    "seed": seed,
                    "fractional_binomial_sec": timing["fractional_binomial_sec"],
                    "model_based_sec": timing["model_based_sec"],
                    "model_eta06_sec": timing["model_eta06_sec"],
                    "model_other_sec": timing["model_other_sec"],
                    "seconds": elapsed,
                }
            ],
            TIMING_FIELDS,
        )
        print(
            f"seed={seed} wall_sec={elapsed:.1f} identity=pass",
            flush=True,
        )
        if detail:
            projected = projected_seconds(setup_sec, timing)
            print(
                f"fractional_binomial_sec={timing['fractional_binomial_sec']:.1f}",
                flush=True,
            )
            print(f"model_based_sec={timing['model_based_sec']:.1f}", flush=True)
            print(f"model_eta06_sec={timing['model_eta06_sec']:.1f}", flush=True)
            print(f"model_other_sec={timing['model_other_sec']:.1f}", flush=True)
            print(f"seed_wall_sec={elapsed:.1f}", flush=True)
            print(f"setup_sec={setup_sec:.1f}", flush=True)
            print(f"projected_sweep_sec={projected:.1f}", flush=True)
            report_fitted_r(fit_rows, seed)


if __name__ == "__main__":
    main()
