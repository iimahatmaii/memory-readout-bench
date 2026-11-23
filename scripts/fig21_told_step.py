"""Figure 21: 1-of-32 identification when the decoder is told the visible step.

Repeats Figure 20's Experiment 01 scoring (name the trained odor out of 32)
under graded visibility, on the same flies, panel, microscope, and noisy
continuous observation. Model-based decoders either fit the visible per-hit
factor from the weights (Figure 20's call) or are told the true visible
step (1-eta)^v, or the physiological step 1-eta that assumes full visibility.

Writes results/fig21_trials.csv after each complete (seed, K). Identity
check: fitted trial rows on seed 5000, K=20 must match Figure 20.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

from mrb.decoders import candidate_odor_decode_channels_known_w0
from mrb.decoders import candidate_odor_decode_channels_likelihood_prior
from mrb.measurement import draw_degrade_channels

ETAS = (0.6, 0.9)
VISIBILITIES = (0.5, 0.75, 1.0)
K_VALUES = (1, 20, 160)
SEED_START = 5000
N_SEEDS = 20
N_SEEDS_K1 = 100
MODE = "graded"
OBS = "continuous_noisy"

DECODER_MODEL_B0 = "model_b0"
DECODER_MODEL_PRIOR = "model_prior_fit"
DECODERS = (DECODER_MODEL_B0, DECODER_MODEL_PRIOR)

R_FITTED = "fitted"
R_TOLD_TRUE = "told_true"
R_TOLD_PHYSIOLOGY = "told_physiology"
R_SOURCES = (R_FITTED, R_TOLD_TRUE, R_TOLD_PHYSIOLOGY)

IDENTITY_SEED = 5000
IDENTITY_K = 20
TIMING_SEED = 5000
TIMING_K = 160

REPO_ROOT = Path(__file__).resolve().parents[1]
TRIALS_CSV = REPO_ROOT / "results" / "fig21_trials.csv"
FIG20_TRIALS = REPO_ROOT / "results" / "fig20_trials.csv"

TRIAL_FIELDS = [
    "seed",
    "K",
    "eta",
    "v",
    "decoder",
    "r_source",
    "trial",
    "correct_credit",
    "rank",
    "r_used",
]

_FIG20 = None


def fig20():
    """Cached Figure 20 module: same flies, panel, visibility, and scoring."""
    global _FIG20
    if _FIG20 is None:
        path = REPO_ROOT / "scripts" / "fig20_visibility_identification.py"
        spec = importlib.util.spec_from_file_location("fig20_for_fig21", path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        _FIG20 = module
    return _FIG20


def fig17():
    """Cached Figure 17 module: microscope, expected_r, and the fitted prior call."""
    return fig20().fig17()


def identification_credit(
    scores_32: np.ndarray, trained_index: int = 0
) -> tuple[float, int]:
    """Rank of the trained odor among 32, with fractional credit on ties.

    Biologically: the decoder names the odor with the highest memory score.
    Rank is 1 plus the number of odors that score strictly higher. Ties at
    the top split credit equally.
    """
    return fig20().identification_credit(scores_32, trained_index)


def sample_panel(glomeruli: np.ndarray, seed: int, K: int) -> np.ndarray:
    """Draw the 31 untrained glomerular odors for one (seed, K) panel.

    Biologically: the same 31 odors as Figure 19a and Figure 20 at this
    (seed, K), one Uniform[0, 1) value per glomerulus.
    """
    return fig20().sample_panel(glomeruli, seed, K)


def seeds_for_k(
    K: int, seed_start: int, n_seeds: int, n_seeds_k1: int
) -> list[int]:
    """Seed list for one K: 100 flies at K=1 so that cell has 100 trials.

    Biologically: K=1 is a single trained odor, so extra animals replace
    the extra trials that larger K get from rotating which memory is named.
    """
    return fig20().seeds_for_k(K, seed_start, n_seeds, n_seeds_k1)


def expected_n_rows(K: int) -> int:
    """Number of trial rows for one complete (seed, K) block.

    Biologically: each of the K learned odors is identified once per
    depression strength, visibility, model decoder, and told or fitted step.
    """
    return (
        int(K)
        * len(ETAS)
        * len(VISIBILITIES)
        * len(DECODERS)
        * len(R_SOURCES)
    )


def r_for_source(eta: float, v: float, r_source: str) -> float | None:
    """Visible per-hit factor this decoder is told, or None if it must fit r.

    Biologically: fitted estimates the shrink from this fly's synapses.
    told_true is the shrink graded visibility actually writes, (1-eta)^v.
    told_physiology is 1-eta, as if every pairing were fully visible in EM.
    """
    if r_source == R_FITTED:
        return None
    if r_source == R_TOLD_TRUE:
        return float(fig17().expected_r(eta, v, MODE))
    if r_source == R_TOLD_PHYSIOLOGY:
        return 1.0 - float(eta)
    raise ValueError(f"unknown r_source {r_source!r}")


def score_prior_told(
    observed: np.ndarray,
    connected: np.ndarray,
    k_codes: np.ndarray,
    firing: np.ndarray,
    dropout: float,
    known_r: float | None,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Unknown-W0 continuous decoder with an optional told visible step.

    Biologically: the same L16_full fit as Figure 20 (naive sizes unknown,
    per-KC firing rates, one shared r), except r can be given instead of
    estimated from the observed KC→MBON synapses. ``known_r is None`` is
    the Figure 20 call.
    """
    f17 = fig17()
    return candidate_odor_decode_channels_likelihood_prior(
        observed,
        connected,
        k_codes,
        kind="continuous",
        mode="fit",
        rates="per_kc",
        p=firing,
        dropout=float(dropout),
        llr_floor=f17.LLR_FLOOR,
        r_starts=f17.R_STARTS,
        hit_visibility=None,
        known_r=known_r,
    )


def load_complete_seed_k(trials_path: Path, k_values: list[int]) -> set[tuple[int, int]]:
    """(seed, K) pairs that already have every identification trial.

    Biologically: a finished animal at load K has named every learned odor
    at every depression strength, visibility, decoder, and told or fitted
    step in the sweep.
    """
    if not trials_path.is_file():
        return set()
    wanted = {int(K): expected_n_rows(int(K)) for K in k_values}
    trial_counts: dict[tuple[int, int], int] = {}
    with trials_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "r_source" not in reader.fieldnames:
            return set()
        for row in reader:
            key = (int(row["seed"]), int(row["K"]))
            trial_counts[key] = trial_counts.get(key, 0) + 1
    complete: set[tuple[int, int]] = set()
    for (seed, K), n in trial_counts.items():
        if K in wanted and n >= wanted[K]:
            complete.add((seed, K))
    return complete


def load_seed_k_rows(
    trials_path: Path, seed: int, K: int
) -> list[dict[str, object]]:
    """Trial rows already written for one animal at load K."""
    rows: list[dict[str, object]] = []
    with trials_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if int(row["seed"]) == int(seed) and int(row["K"]) == int(K):
                rows.append(dict(row))
    return rows


def train_seed_k(
    J: np.ndarray,
    W0: np.ndarray,
    glomeruli: np.ndarray,
    seed: int,
    K: int,
    eta: float,
):
    """Train K memories at this depression strength and count the hits.

    Biologically: one animal stores K odors; each pairing weakens one MBON
    channel at the odor's Kenyon cells.
    """
    return fig20().train_seed_k(J, W0, glomeruli, seed, K, eta)


def identification_codes(
    J: np.ndarray,
    trained_odors: np.ndarray,
    trained_codes: np.ndarray,
    panel: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """PN patterns and true KC codes of the K learned odors plus the 31 panel.

    Biologically: the decoder is told the Kenyon-cell ensemble of every odor
    on the 32-odor list.
    """
    return fig20().identification_codes(J, trained_odors, trained_codes, panel)


def visible_and_observed(
    trained: np.ndarray,
    W0: np.ndarray,
    hits: np.ndarray,
    eta: float,
    v: float,
    seed: int,
    K: int,
    sigma: float,
    dropout: float,
    z: np.ndarray | None,
    u: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Graded visible weights, then the continuous microscope.

    Biologically: EM may record only a fraction v of each pairing's
    weakening. The same microscope noise fields are applied at every v.
    """
    return fig20().visible_and_observed(
        trained,
        W0,
        hits,
        eta,
        v,
        seed,
        K,
        OBS,
        sigma,
        dropout,
        z,
        u,
    )


def _add_time(
    times: dict[tuple[str, str], float] | None,
    decoder: str,
    r_source: str,
    seconds: float,
) -> None:
    """Accumulate wall time for one (decoder, r_source), if timing is enabled."""
    if times is None:
        return
    key = (decoder, r_source)
    times[key] = times.get(key, 0.0) + float(seconds)


def fit_and_score(
    observed: np.ndarray,
    W0: np.ndarray,
    k_codes: np.ndarray,
    firing: np.ndarray,
    sigma: float,
    dropout: float,
    eta: float,
    v: float,
    r_source: str,
    decoder_times: dict[tuple[str, str], float] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Score the catalog with W0 known and unknown, fitting or holding r.

    Biologically: the model-based decoder either estimates the visible
    per-hit factor from this fly's KC→MBON weights, or is told that
    factor and still estimates the other parameters. The fit does not
    use the candidate list.
    """
    f17 = fig17()
    connected = np.asarray(W0, dtype=float) > 0.0
    obs_sigma = float(sigma)
    obs_dropout = float(dropout)
    safe = f17.log_safe(observed, W0)

    t0 = time.perf_counter()
    if r_source == R_FITTED:
        b_scores, _b_pred, b_info = candidate_odor_decode_channels_known_w0(
            safe,
            W0,
            k_codes,
            firing,
            sigma=obs_sigma,
            dropout=obs_dropout,
            r_starts=f17.R_STARTS,
        )
    else:
        r_told = r_for_source(eta, v, r_source)
        assert r_told is not None
        b_scores, _b_pred, b_info = candidate_odor_decode_channels_known_w0(
            safe,
            W0,
            k_codes,
            firing,
            sigma=obs_sigma,
            dropout=obs_dropout,
            r_starts=f17.R_STARTS,
            known_r=r_told,
        )
    _add_time(decoder_times, DECODER_MODEL_B0, r_source, time.perf_counter() - t0)

    t0 = time.perf_counter()
    if r_source == R_FITTED:
        p_scores, _p_pred, p_info = f17.score_prior(
            safe,
            connected,
            k_codes,
            firing,
            obs_dropout,
            None,
            None,
        )
    else:
        r_told = r_for_source(eta, v, r_source)
        assert r_told is not None
        p_scores, _p_pred, p_info = score_prior_told(
            safe,
            connected,
            k_codes,
            firing,
            obs_dropout,
            r_told,
        )
    _add_time(decoder_times, DECODER_MODEL_PRIOR, r_source, time.perf_counter() - t0)

    scores = {
        DECODER_MODEL_B0: np.asarray(b_scores, dtype=float).ravel(),
        DECODER_MODEL_PRIOR: np.asarray(p_scores, dtype=float).ravel(),
    }
    r_used = {
        DECODER_MODEL_B0: float(b_info["r"]),
        DECODER_MODEL_PRIOR: float(p_info["r"]),
    }
    return scores, r_used


def _trial_row(
    seed: int,
    K: int,
    eta: float,
    v: float,
    decoder: str,
    r_source: str,
    trial: int,
    correct_credit: float,
    rank: int,
    r_used: float,
) -> dict[str, object]:
    """One identification trial: one trained odor, one decoder, one told or fitted step.

    Biologically: this is one Experiment 01 attempt, naming one stored odor
    out of 32 against the fly's other memories sitting in the weights.
    """
    return {
        "seed": seed,
        "K": K,
        "eta": float(eta),
        "v": float(v),
        "decoder": decoder,
        "r_source": r_source,
        "trial": trial,
        "correct_credit": float(correct_credit),
        "rank": int(rank),
        "r_used": repr(float(r_used)),
    }


def run_one_seed_k(
    J: np.ndarray,
    W0: np.ndarray,
    glomeruli: np.ndarray,
    seed: int,
    K: int,
    firing: np.ndarray,
    sigma: float,
    dropout: float,
    decoder_times: dict[tuple[str, str], float] | None = None,
) -> list[dict[str, object]]:
    """Train K memories and identify each learned odor among the same 31 panel.

    Biologically: one animal stores K odors. Each learned odor in turn is
    the Experiment 01 trained odor. The decoder ranks it against a fixed
    panel of 31 untrained odors, seeing only a fraction v of the weakening,
    with r either fitted or told.
    """
    f17 = fig17()
    z, u = draw_degrade_channels(
        W0.shape,
        f17.measurement_rng(seed, K, f17.NOISY_COND),
        sigma,
        dropout,
    )
    panel = sample_panel(glomeruli, seed, K)
    trial_rows: list[dict[str, object]] = []
    for eta in ETAS:
        trained_w, trained_odors, trained_codes, _memories, hits = train_seed_k(
            J, W0, glomeruli, seed, K, eta
        )
        _candidates, k_id = identification_codes(
            J, trained_odors, trained_codes, panel
        )
        for v in VISIBILITIES:
            _visible, observed = visible_and_observed(
                trained_w,
                W0,
                hits,
                eta,
                v,
                seed,
                K,
                sigma,
                dropout,
                z,
                u,
            )
            for r_source in R_SOURCES:
                scored, r_used = fit_and_score(
                    observed,
                    W0,
                    k_id,
                    firing,
                    sigma,
                    dropout,
                    eta,
                    v,
                    r_source,
                    decoder_times,
                )
                for decoder, scores in scored.items():
                    for trial in range(int(K)):
                        scores_32 = np.concatenate(
                            [scores[trial : trial + 1], scores[int(K) :]]
                        )
                        credit, rank = identification_credit(scores_32, 0)
                        trial_rows.append(
                            _trial_row(
                                seed,
                                K,
                                eta,
                                v,
                                decoder,
                                r_source,
                                trial,
                                credit,
                                rank,
                                r_used[decoder],
                            )
                        )
    print(f"  seed={seed} K={K} done", flush=True)
    return trial_rows


def check_fig20_fitted_identity(
    trial_rows: list[dict[str, object]], fig20_path: Path
) -> None:
    """Require fitted 1-of-32 ranks on seed 5000, K=20 to match Figure 20.

    Biologically: the fitted decoder is the same animal, the same panel,
    and the same noisy weights as Figure 20; telling it nothing extra must
    not change which odor it names.
    """
    if not fig20_path.is_file():
        raise FileNotFoundError(f"Figure 20 trials file is missing: {fig20_path}")
    stored: dict[tuple[float, float, str, int], tuple[float, int]] = {}
    with fig20_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if int(row["seed"]) != IDENTITY_SEED:
                continue
            if int(row["K"]) != IDENTITY_K:
                continue
            if row["decoder"] not in DECODERS:
                continue
            v = float(row["v"])
            if not any(abs(v - vis) < 1e-12 for vis in VISIBILITIES):
                continue
            key = (float(row["eta"]), v, row["decoder"], int(row["trial"]))
            stored[key] = (float(row["correct_credit"]), int(row["rank"]))
    fitted = [
        row
        for row in trial_rows
        if str(row["r_source"]) == R_FITTED
        and int(row["seed"]) == IDENTITY_SEED
        and int(row["K"]) == IDENTITY_K
    ]
    expected_n = (
        IDENTITY_K * len(ETAS) * len(VISIBILITIES) * len(DECODERS)
    )
    if len(fitted) != expected_n:
        raise AssertionError(
            f"identity expected {expected_n} fitted rows, got {len(fitted)}"
        )
    mismatches: list[str] = []
    for row in fitted:
        key = (
            float(row["eta"]),
            float(row["v"]),
            str(row["decoder"]),
            int(row["trial"]),
        )
        if key not in stored:
            mismatches.append(f"{key} missing from Figure 20 trials")
            continue
        credit20, rank20 = stored[key]
        credit = float(row["correct_credit"])
        rank = int(row["rank"])
        if credit != credit20 or rank != rank20:
            mismatches.append(
                f"{key} fig21 credit={credit!r} rank={rank} "
                f"fig20 credit={credit20!r} rank={rank20}"
            )
    if mismatches:
        preview = "\n".join(mismatches[:8])
        raise AssertionError(
            f"{len(mismatches)} Figure 20 fitted identity mismatches:\n{preview}"
        )
    print("fig20_fitted_identity=pass", flush=True)


def projected_seconds(
    timing_sec: float,
    k_values: list[int],
    seed_start: int,
    n_seeds: int,
    n_seeds_k1: int,
) -> float:
    """Full-sweep wall time from one K=160 timing run (both eta, all v).

    Biologically: this is a cost estimate, not a fly quantity. The timed
    job is one animal at 160 memories; the sweep repeats that grid on many
    (seed, K) flies. K=1 scores fewer odors, but the EM fit is on the same
    synapses, so this projection is a conservative upper bound.
    """
    n_jobs = sum(
        len(seeds_for_k(K, seed_start, n_seeds, n_seeds_k1)) for K in k_values
    )
    return float(timing_sec) * float(n_jobs)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse Figure 21 sweep options, including --timing and --fresh."""
    parser = argparse.ArgumentParser(
        description="Figure 21: 1-of-32 identification with a told visible step."
    )
    parser.add_argument("--seed-start", type=int, default=SEED_START)
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS)
    parser.add_argument("--n-seeds-k1", type=int, default=N_SEEDS_K1)
    parser.add_argument("--k-values", type=int, nargs="+", default=list(K_VALUES))
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="delete existing fig21 trials file first",
    )
    parser.add_argument("--trials-out", type=Path, default=TRIALS_CSV)
    parser.add_argument("--fig20-trials", type=Path, default=FIG20_TRIALS)
    parser.add_argument(
        "--timing",
        action="store_true",
        help="seed 5000, K=160, both eta, all v; print seconds; write nothing",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.n_seeds < 1:
        parser.error("--n-seeds must be >= 1")
    if args.n_seeds_k1 < 1:
        parser.error("--n-seeds-k1 must be >= 1")
    if any(k < 1 for k in args.k_values):
        parser.error("--k-values must be >= 1")
    return args


def run_timing(
    J: np.ndarray,
    W0: np.ndarray,
    glomeruli: np.ndarray,
    firing: np.ndarray,
    sigma: float,
    dropout: float,
    k_values: list[int],
    seed_start: int,
    n_seeds: int,
    n_seeds_k1: int,
) -> None:
    """Time one seed at K=160, both eta, all v; write nothing.

    Biologically: this is one moderately loaded fly and a 32-odor panel,
    used only to measure how long each decoder takes when r is fitted or
    told.
    """
    decoder_times = {(d, s): 0.0 for d in DECODERS for s in R_SOURCES}
    t0 = time.perf_counter()
    run_one_seed_k(
        J,
        W0,
        glomeruli,
        TIMING_SEED,
        TIMING_K,
        firing,
        sigma,
        dropout,
        decoder_times=decoder_times,
    )
    overall = time.perf_counter() - t0
    n_jobs = sum(
        len(seeds_for_k(K, seed_start, n_seeds, n_seeds_k1)) for K in k_values
    )
    projected = projected_seconds(
        overall, k_values, seed_start, n_seeds, n_seeds_k1
    )
    print("decoder seconds:", flush=True)
    for decoder in DECODERS:
        for r_source in R_SOURCES:
            print(
                f"  {decoder} {r_source}: {decoder_times[(decoder, r_source)]:.3f}",
                flush=True,
            )
    print(f"overall_sec={overall:.3f}", flush=True)
    print(
        f"timing seed={TIMING_SEED} K={TIMING_K} eta={list(ETAS)} "
        f"v={list(VISIBILITIES)}",
        flush=True,
    )
    print(f"projected_jobs={n_jobs}", flush=True)
    print(f"projected_sweep_sec={projected:.1f}", flush=True)


def main(argv: list[str] | None = None) -> None:
    """Run the Figure 20 identity check and the resumable Figure 21 sweep, or --timing."""
    args = parse_args(argv)
    t_setup = time.perf_counter()
    f17 = fig17()
    sigma, dropout = f17.microscope()
    wiring, weights0, glomeruli, firing, type_names = fig20().load_circuit()
    setup_sec = time.perf_counter() - t_setup
    print(
        f"J {wiring.shape[0]}×{wiring.shape[1]}, {len(type_names)} channels, "
        f"setup_sec={setup_sec:.1f}",
        flush=True,
    )

    if args.timing:
        run_timing(
            wiring,
            weights0,
            glomeruli,
            firing,
            sigma,
            dropout,
            list(args.k_values),
            args.seed_start,
            args.n_seeds,
            args.n_seeds_k1,
        )
        return

    if args.fresh:
        path = Path(args.trials_out)
        if path.is_file():
            path.unlink()
            print(f"Deleted {path}", flush=True)

    k_values = list(args.k_values)
    complete = load_complete_seed_k(Path(args.trials_out), k_values)
    identity_key = (IDENTITY_SEED, IDENTITY_K)
    if identity_key in complete:
        identity_rows = load_seed_k_rows(
            Path(args.trials_out), IDENTITY_SEED, IDENTITY_K
        )
        check_fig20_fitted_identity(identity_rows, Path(args.fig20_trials))
    else:
        identity_rows = run_one_seed_k(
            wiring,
            weights0,
            glomeruli,
            IDENTITY_SEED,
            IDENTITY_K,
            firing,
            sigma,
            dropout,
        )
        check_fig20_fitted_identity(identity_rows, Path(args.fig20_trials))
        if IDENTITY_K in k_values:
            f17.append_csv(Path(args.trials_out), identity_rows, TRIAL_FIELDS)
            complete.add(identity_key)

    jobs: list[tuple[int, int]] = []
    for K in k_values:
        for seed in seeds_for_k(
            K, args.seed_start, args.n_seeds, args.n_seeds_k1
        ):
            if (seed, int(K)) not in complete:
                jobs.append((seed, int(K)))
    n_requested = sum(
        len(seeds_for_k(K, args.seed_start, args.n_seeds, args.n_seeds_k1))
        for K in k_values
    )
    print(
        f"jobs requested={n_requested}, already complete={len(complete)}, "
        f"to run={len(jobs)}, K={k_values}",
        flush=True,
    )
    t0 = time.perf_counter()
    for i, (seed, K) in enumerate(jobs, start=1):
        t_job = time.perf_counter()
        trial_rows = run_one_seed_k(
            wiring,
            weights0,
            glomeruli,
            seed,
            K,
            firing,
            sigma,
            dropout,
        )
        f17.append_csv(Path(args.trials_out), trial_rows, TRIAL_FIELDS)
        dt = time.perf_counter() - t_job
        print(
            f"[{i}/{len(jobs)}] seed={seed} K={K} done in {dt:.1f}s "
            f"(wall {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    print(f"Wrote {args.trials_out}", flush=True)
    print(f"wall_clock_sec={time.perf_counter() - t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
