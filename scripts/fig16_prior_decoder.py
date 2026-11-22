"""Figure 16: unknown baseline prior and per-KC background hit rates.

Grid: eta in {0.6, 0.8, 0.95}; observations continuous s0, labels s0/s1/s2;
baselines b0, med, prior_fit, prior_ref; K in {80, 160, 320, 640};
seeds 4000-4049. Training uses default_rng(seed) for every eta.
Measurement RNG matches Figure 12. Fractional, binomial, and L15 on b0 and
med are checked against results/fig15_auc.csv.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

from mrb.circuit import F, NORMALIZE_DEGREE, NORMALIZE_NONE, NORMALIZE_ZSCORE, encode_odors
from mrb.decoders import (
    FIRING_N_ODORS,
    FIRING_SEED,
    LLR_FLOOR,
    candidate_odor_decode_channels,
    candidate_odor_decode_channels_binom,
    candidate_odor_decode_channels_likelihood,
    candidate_odor_decode_channels_likelihood_prior,
    estimate_kc_firing_probability,
    reference_log_w0,
)
from mrb.learning import train_memories_channels
from mrb.odors import sample_glomerular_odors
from mrb.realmbon import load_kc_mbon_channels
from mrb.realwiring import load_pn_types, pn_glomeruli

K_VALUES = [80, 160, 320, 640]
SEED_START = 4000
N_SEEDS = 50
ETAS = (0.6, 0.8, 0.95)
OBS_NAMES = ("continuous_s0", "labels_s0", "labels_s1", "labels_s2")
SHARED_DECODERS = ("fractional", "binomial", "L15")
DECODERS_BY_BASELINE = {
    "b0": ("fractional", "binomial", "L15", "L16_rates"),
    "med": ("fractional", "binomial", "L15", "L16_rates"),
    "prior_fit": ("L16_full", "L16_baseline"),
    "prior_ref": ("L16_full", "L16_baseline"),
}
FIG15_DECODER = {
    "fractional": "fractional",
    "binomial": "binomial",
    "L15": "likelihood_oracle",
}

REPO_ROOT = Path(__file__).resolve().parents[1]
PN_NPZ = REPO_ROOT / "data" / "hemibrain_pn_kc.npz"
MBON_NPZ = REPO_ROOT / "data" / "hemibrain_kc_mbon.npz"
AUC_CSV = REPO_ROOT / "results" / "fig16_auc.csv"
FIT_CSV = REPO_ROOT / "results" / "fig16_fit.csv"
W0_CSV = REPO_ROOT / "results" / "fig16_w0_lognormal.csv"
TIMING_CSV = REPO_ROOT / "results" / "fig16_timing.csv"
FIG15_AUC = REPO_ROOT / "results" / "fig15_auc.csv"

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
FIT_FIELDS = [
    "seed",
    "K",
    "eta",
    "obs",
    "baseline",
    "decoder",
    "r_hat",
    "median_abs_mu_err",
    "median_abs_tau_err",
    "n_channels",
]
W0_FIELDS = ["channel", "n", "mu", "s", "ks", "pvalue"]
TIMING_FIELDS = ["seed", "K_values", "seconds"]
NORMALIZE_CHOICES = [NORMALIZE_NONE, NORMALIZE_DEGREE, NORMALIZE_ZSCORE]

_FIG15 = None


def fig15():
    """Cached Figure 15 module, so observation and AUC code stay shared."""
    global _FIG15
    if _FIG15 is None:
        path = REPO_ROOT / "scripts" / "fig15_likelihood_decoder.py"
        spec = importlib.util.spec_from_file_location("fig15_for_fig16", path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        _FIG15 = module
    return _FIG15


def prior_obs_params(obs: str, eta: float) -> tuple[str, float, float, float]:
    """(kind, sigma, dropout, ratio) for the Figure 16 prior emission.

    Labels s0 uses the ratio the observation was actually built with,
    ``1 - eta``. Labels s1 and s2 use the Figure 12 microscope. sigma is
    the true measurement scale; prior_fit does not use it.
    """
    f12 = fig15().fig12()
    if obs == "continuous_s0":
        return "continuous", 0.0, 0.0, float(f12.RATIO)
    if obs == "labels_s0":
        return "labels", 0.0, 0.0, 1.0 - float(eta)
    if obs == "labels_s1":
        return "labels", float(f12.SIGMA_MICROSCOPE), float(f12.DROPOUT_MICROSCOPE), float(f12.RATIO)
    if obs == "labels_s2":
        return (
            "labels",
            2.0 * float(f12.SIGMA_MICROSCOPE),
            2.0 * float(f12.DROPOUT_MICROSCOPE),
            float(f12.RATIO),
        )
    raise ValueError(f"unknown observation {obs!r}")


def measurement_sigma(obs: str) -> float:
    """True log-noise scale, used only to score fitted spread against."""
    _, sigma, _, _ = prior_obs_params(obs, eta=0.8)
    return float(sigma)


def write_w0_lognormal(W0: np.ndarray, type_names: np.ndarray, path: Path) -> None:
    """KS of each channel's log synapse counts against its own normal."""
    mu, spread, counts = reference_log_w0(W0)
    rows: list[dict[str, object]] = []
    for m, name in enumerate(type_names.tolist()):
        n = int(counts[m])
        if n < 3 or not np.isfinite(spread[m]) or spread[m] <= 0.0:
            continue
        y = np.log(W0[m, W0[m] > 0.0])
        loc = float(mu[m])
        scale = float(spread[m])

        def cdf(x: np.ndarray, loc: float = loc, scale: float = scale) -> np.ndarray:
            return stats.norm.cdf(x, loc=loc, scale=scale)

        result = stats.kstest(y, cdf)
        rows.append(
            {
                "channel": name,
                "n": n,
                "mu": loc,
                "s": scale,
                "ks": float(result.statistic),
                "pvalue": float(result.pvalue),
            }
        )
    append_csv(path, rows, W0_FIELDS, overwrite=True)


def load_fig15_auc(path: Path) -> dict[tuple[int, int, float, str, str, str], float]:
    """Map shared Figure 15 cells onto Figure 16 decoder names."""
    out: dict[tuple[int, int, float, str, str, str], float] = {}
    if not path.is_file():
        return out
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["baseline"] not in ("b0", "med"):
                continue
            if row["decoder"] not in ("fractional", "binomial", "likelihood_oracle"):
                continue
            decoder = "L15" if row["decoder"] == "likelihood_oracle" else row["decoder"]
            key = (
                int(row["seed"]),
                int(row["K"]),
                float(row["eta"]),
                row["obs"],
                row["baseline"],
                decoder,
            )
            out[key] = float(row["auc"])
    return out


def expected_overall_keys(
    k_values: list[int], etas: tuple[float, ...]
) -> set[tuple[int, float, str, str, str]]:
    """All (K, eta, obs, baseline, decoder) keys for one complete seed."""
    keys: set[tuple[int, float, str, str, str]] = set()
    for K in k_values:
        for eta in etas:
            for obs in OBS_NAMES:
                for baseline, decoders in DECODERS_BY_BASELINE.items():
                    for decoder in decoders:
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
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "decoder" not in reader.fieldnames:
            return set()
        for row in reader:
            key = (
                int(row["K"]),
                float(row["eta"]),
                row["obs"],
                row["baseline"],
                row["decoder"],
            )
            by_seed.setdefault(int(row["seed"]), set()).add(key)
    return {seed for seed, keys in by_seed.items() if expected <= keys}


def append_csv(
    path: Path,
    rows: list[dict[str, object]],
    fieldnames: list[str],
    overwrite: bool = False,
) -> None:
    """Append rows, or replace the file when ``overwrite`` is set."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = overwrite or (not path.is_file()) or path.stat().st_size == 0
    mode = "w" if overwrite else "a"
    with path.open(mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def _fit_error_row(
    seed: int,
    K: int,
    eta: float,
    obs: str,
    baseline: str,
    decoder: str,
    info: dict[str, object],
    mu_ref: np.ndarray,
    s_ref: np.ndarray,
    counts: np.ndarray,
) -> dict[str, object]:
    """Median absolute error of the fitted prior against the true log counts."""
    mu = np.asarray(info["mu"], dtype=float)
    tau = np.asarray(info["tau"], dtype=float)
    sigma = measurement_sigma(obs)
    target = np.sqrt(np.asarray(s_ref, dtype=float) ** 2 + sigma**2)
    ok = (np.asarray(counts) >= 2) & np.isfinite(mu) & np.isfinite(mu_ref) & np.isfinite(tau)
    if not np.any(ok):
        med_mu = float("nan")
        med_tau = float("nan")
        n_ch = 0
    else:
        med_mu = float(np.median(np.abs(mu[ok] - np.asarray(mu_ref, dtype=float)[ok])))
        med_tau = float(np.median(np.abs(tau[ok] - target[ok])))
        n_ch = int(np.sum(ok))
    r_hat = float(info["r"])
    return {
        "seed": seed,
        "K": K,
        "eta": float(eta),
        "obs": obs,
        "baseline": baseline,
        "decoder": decoder,
        "r_hat": "" if not np.isfinite(r_hat) else r_hat,
        "median_abs_mu_err": med_mu,
        "median_abs_tau_err": med_tau,
        "n_channels": n_ch,
    }


def run_one_seed(
    J: np.ndarray,
    W0: np.ndarray,
    glomeruli: np.ndarray,
    seed: int,
    k_values: list[int],
    etas: tuple[float, ...],
    normalize: str,
    p_kc: np.ndarray,
    mu_ref: np.ndarray,
    s_ref: np.ndarray,
    counts: np.ndarray,
    fig15_index: dict[tuple[int, int, float, str, str, str], float],
    llr_floor: float = LLR_FLOOR,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Train each (K, eta) with default_rng(seed) and score the Figure 16 grid."""
    f15 = fig15()
    auc_rows: list[dict[str, object]] = []
    fit_rows: list[dict[str, object]] = []
    mismatches: list[str] = []
    connected = np.asarray(W0, dtype=float) > 0.0
    prior_seconds = 0.0

    for K in k_values:
        for eta in etas:
            rng = np.random.default_rng(seed)
            trained_w, memories = train_memories_channels(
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
                observed = f15.observe(obs, trained_w, W0, float(eta), seed, K)
                for baseline in ("b0", "med"):
                    w0_hat = f15.make_W0_hat(baseline, W0, observed)
                    frac_scores, frac_pred = candidate_odor_decode_channels(
                        observed, w0_hat, J, candidates, f=F, normalize=normalize
                    )
                    bin_scores, bin_pred = candidate_odor_decode_channels_binom(
                        observed, w0_hat, k_codes
                    )
                    like_scores, like_pred, _ = f15.score_likelihood(
                        observed, w0_hat, k_codes, obs, float(eta), llr_floor
                    )
                    kind = f15.emission_kind(obs)
                    sigma, dropout, ratio = f15.microscope_params(obs)
                    rate_scores, rate_pred, _ = candidate_odor_decode_channels_likelihood(
                        observed,
                        w0_hat,
                        k_codes,
                        kind=kind,
                        eta=float(eta),
                        sigma=sigma,
                        dropout=dropout,
                        ratio=ratio,
                        llr_floor=llr_floor,
                        p=p_kc,
                    )
                    decoded = {
                        "fractional": (frac_scores, frac_pred),
                        "binomial": (bin_scores, bin_pred),
                        "L15": (like_scores, like_pred),
                        "L16_rates": (rate_scores, rate_pred),
                    }
                    for decoder, (scores, pred) in decoded.items():
                        auc, acc = f15.auc_and_acc(scores, pred, true_channels, K)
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
                        if decoder in SHARED_DECODERS:
                            key = (seed, K, float(eta), obs, baseline, decoder)
                            if key in fig15_index:
                                diff = abs(float(auc) - fig15_index[key])
                                if diff > 1e-9:
                                    mismatches.append(
                                        f"{key} fig16={auc:.12g} fig15={fig15_index[key]:.12g} "
                                        f"diff={diff:.3e}"
                                    )

                kind, sigma, dropout, ratio = prior_obs_params(obs, float(eta))
                t_prior = time.perf_counter()
                for baseline, mode in (("prior_fit", "fit"), ("prior_ref", "ref")):
                    for decoder, rates in (
                        ("L16_full", "per_kc"),
                        ("L16_baseline", "channel"),
                    ):
                        scores, pred, info = candidate_odor_decode_channels_likelihood_prior(
                            observed,
                            connected,
                            k_codes,
                            kind,
                            mode=mode,
                            rates=rates,
                            p=p_kc,
                            mu_ref=mu_ref,
                            s_ref=s_ref,
                            sigma=sigma,
                            dropout=dropout,
                            ratio=ratio,
                            llr_floor=llr_floor,
                        )
                        auc, acc = f15.auc_and_acc(scores, pred, true_channels, K)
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
                        fit_rows.append(
                            _fit_error_row(
                                seed,
                                K,
                                float(eta),
                                obs,
                                baseline,
                                decoder,
                                info,
                                mu_ref,
                                s_ref,
                                counts,
                            )
                        )
                prior_seconds += time.perf_counter() - t_prior
            print(f"  seed={seed} K={K} eta={eta} done", flush=True)
    print(f"  prior_em_score_sec={prior_seconds:.1f}", flush=True)

    if mismatches:
        preview = "\n".join(mismatches[:8])
        raise AssertionError(
            f"{len(mismatches)} shared cells differ from Figure 15 by more than 1e-9:\n"
            f"{preview}"
        )
    return auc_rows, fit_rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse Figure 16 sweep options, including --fresh resume reset."""
    parser = argparse.ArgumentParser(
        description="Figure 16: baseline prior and per-KC hit rates."
    )
    parser.add_argument("--seed-start", type=int, default=SEED_START)
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS)
    parser.add_argument("--k-values", type=int, nargs="+", default=list(K_VALUES))
    parser.add_argument("--normalize", choices=NORMALIZE_CHOICES, default=NORMALIZE_DEGREE)
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="delete existing fig16 AUC, fit, and timing files first",
    )
    parser.add_argument("--auc-out", type=Path, default=AUC_CSV)
    parser.add_argument("--fit-out", type=Path, default=FIT_CSV)
    parser.add_argument("--w0-out", type=Path, default=W0_CSV)
    parser.add_argument("--timing-out", type=Path, default=TIMING_CSV)
    parser.add_argument("--fig15-auc", type=Path, default=FIG15_AUC)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.n_seeds < 1:
        parser.error("--n-seeds must be >= 1")
    if any(k < 1 for k in args.k_values):
        parser.error("--k-values must be >= 1")
    return args


def main(argv: list[str] | None = None) -> None:
    """Run or resume the Figure 16 sweep."""
    args = parse_args(argv)
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    etas = ETAS
    k_values = list(args.k_values)

    if args.fresh:
        for path in (args.auc_out, args.fit_out, args.timing_out):
            if Path(path).is_file():
                Path(path).unlink()
                print(f"Deleted {path}", flush=True)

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
    write_w0_lognormal(weights0, type_names, Path(args.w0_out))
    print(f"Wrote {args.w0_out}", flush=True)

    mu_ref, s_ref, counts = reference_log_w0(weights0)
    firing = estimate_kc_firing_probability(
        wiring,
        glomeruli,
        np.random.default_rng(FIRING_SEED),
        n_odors=FIRING_N_ODORS,
        f=F,
        normalize=args.normalize,
    )
    print(
        f"J {wiring.shape[0]}×{wiring.shape[1]}, {len(type_names)} channels, "
        f"p range {float(firing.min()):.4f}-{float(firing.max()):.4f}, "
        f"normalize={args.normalize}",
        flush=True,
    )
    fig15_index = load_fig15_auc(Path(args.fig15_auc))
    print(f"Figure 15 shared cells loaded: {len(fig15_index)}", flush=True)

    complete = load_complete_seeds(Path(args.auc_out), k_values, etas)
    todo = [s for s in seeds if s not in complete]
    print(
        f"seeds requested={len(seeds)}, already complete={len(seeds) - len(todo)}, "
        f"to run={len(todo)}, K={k_values}, etas={list(etas)}",
        flush=True,
    )

    t0 = time.perf_counter()
    for i, seed in enumerate(todo, start=1):
        t_seed = time.perf_counter()
        auc_rows, fit_rows = run_one_seed(
            wiring,
            weights0,
            glomeruli,
            seed,
            k_values,
            etas,
            args.normalize,
            firing,
            mu_ref,
            s_ref,
            counts,
            fig15_index,
        )
        append_csv(Path(args.auc_out), auc_rows, AUC_FIELDS)
        append_csv(Path(args.fit_out), fit_rows, FIT_FIELDS)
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
    print(f"Wrote {args.fit_out}", flush=True)
    print(f"Wrote {args.timing_out}", flush=True)
    print(f"wall_clock_sec={time.perf_counter() - t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
