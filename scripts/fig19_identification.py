"""Figure 19a: 1-of-32 odor identification (Experiment 01 scoring).

Training matches Figure 18 (default_rng(seed), eta 0.8). Each learned odor is
in turn the trained odor; the other learned odors are unknown background. A
fixed panel of 31 untrained odors is drawn from stream 1901. KC-code error
uses Figure 18 nested swaps on stream 1902. Writes per-trial ranks to
results/fig19_trials.csv.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

ETA = 0.8
K_VALUES = [1, 20, 80, 160, 320, 640]
SEED_START = 5000
N_SEEDS = 20
N_SEEDS_K1 = 200
IDENTITY_K = 80
OBS_NAMES = ("continuous_s0", "labels_s1")
EPS_VALUES = (0.0, 0.10)
N_PANEL = 31
N_CHOICES = 32
PANEL_STREAM = 1901
MISMATCH_STREAM = 1902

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

REPO_ROOT = Path(__file__).resolve().parents[1]
TRIALS_CSV = REPO_ROOT / "results" / "fig19_trials.csv"

TRIAL_FIELDS = [
    "seed",
    "K",
    "obs",
    "eps",
    "decoder",
    "trial",
    "correct_credit",
    "rank",
]

_FIG18 = None


def fig18():
    """Cached Figure 18 module: training, mismatch, and the six decoders."""
    global _FIG18
    if _FIG18 is None:
        path = REPO_ROOT / "scripts" / "fig18_robustness.py"
        spec = importlib.util.spec_from_file_location("fig18_for_fig19", path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        _FIG18 = module
    return _FIG18


def panel_rng(seed: int, K: int) -> np.random.Generator:
    """RNG for the 31 untrained odors in the identification panel.

    Biologically: the decoder is given a list of odors the fly might have
    learned. Those untrained panel odors are a separate draw from the
    memories that were actually stored and from microscope noise.
    """
    return np.random.default_rng(
        np.random.SeedSequence([int(seed), int(K), PANEL_STREAM])
    )


def mismatch_rng(seed: int, K: int) -> np.random.Generator:
    """RNG for catalog errors in the 32 candidate KC codes.

    Biologically: the decoder's list of which Kenyon cells an odor fires can
    be wrong. Those mistakes are a separate random process from training,
    from the panel, and from Figure 18's own mismatch stream.
    """
    return np.random.default_rng(
        np.random.SeedSequence([int(seed), int(K), MISMATCH_STREAM])
    )


def sample_panel(glomeruli: np.ndarray, seed: int, K: int) -> np.ndarray:
    """Draw the 31 untrained glomerular odors for one (seed, K) panel.

    Biologically: sister PNs of one glomerulus share a receptor channel, so
    each panel odor is one Uniform[0, 1) value per glomerulus, copied to
    every PN of that glomerulus. The same 31 odors are used for every
    learned odor of this animal.
    """
    f18 = fig18()
    return f18.sample_glomerular_odors(N_PANEL, glomeruli, rng=panel_rng(seed, K))


def identification_catalog(
    J: np.ndarray,
    trained: np.ndarray,
    trained_codes: np.ndarray,
    panel: np.ndarray,
    normalize: str,
    n_active: int,
) -> tuple[np.ndarray, np.ndarray]:
    """PN patterns and true KC codes of the K learned odors plus the 31 panel.

    Biologically: the decoder is told the Kenyon-cell ensemble of every odor
    on the 32-odor list. Learned odors keep the codes used in training;
    panel odors are encoded through the same PN→KC projection and k-WTA rule.

    Returns
    -------
    candidates : glomerular PN patterns, shape (K + 31, n_pn).
    k_codes : binary KC codes, shape (K + 31, n_kc), exactly n_active ones
        per row.
    """
    f18 = fig18()
    k_panel = f18.encode_candidates(J, panel, normalize, n_active)
    candidates = np.vstack(
        [np.asarray(trained, dtype=float), np.asarray(panel, dtype=float)]
    )
    k_codes = np.vstack(
        [np.asarray(trained_codes, dtype=float), k_panel]
    )
    return candidates, k_codes


def identification_credit(
    scores_32: np.ndarray, trained_index: int = 0
) -> tuple[float, int]:
    """Rank of the trained odor among 32, with fractional credit on ties.

    Biologically: the decoder names the odor with the highest memory score.
    Rank is 1 plus the number of odors that score strictly higher. If several
    odors share the top score and the trained odor is among them, credit is
    split equally (1 / n_at_max). If any odor scores higher, credit is 0.

    Parameters
    ----------
    scores_32 : decoder scores for the 32 candidates.
    trained_index : which entry is the trained odor (0 when that odor is
        placed first).

    Returns
    -------
    correct_credit : 1 / n_at_max if the trained odor is tied at the top,
        else 0.
    rank : competition rank of the trained odor (1 = uniquely first or tied
        for first).
    """
    scores = np.asarray(scores_32, dtype=float).ravel()
    if scores.size < 2:
        raise ValueError(f"need at least 2 candidate scores, got {scores.size}")
    idx = int(trained_index)
    if idx < 0 or idx >= scores.size:
        raise ValueError(f"trained_index {idx} out of range for {scores.size} scores")
    target = float(scores[idx])
    n_better = int(np.sum(scores > target))
    rank = 1 + n_better
    if n_better > 0:
        return 0.0, rank
    n_at_max = int(np.sum(scores == target))
    if n_at_max < 1:
        raise AssertionError("trained odor missing from its own score list")
    return 1.0 / float(n_at_max), rank


def identification_bits(p: float, n: int = N_CHOICES) -> float:
    """Bits of a 1-of-n identification with success probability p.

    Biologically: naming one odor from a panel of 32 is worth log2(32) = 5
    bits if always correct, and 0 bits at chance (p = 1/32). Errors are
    treated as uniform over the other n-1 odors. 0 * log 0 is defined as 0.

    bits = log2(n) + p log2(p) + (1-p) log2((1-p)/(n-1)).
    """
    p_val = float(p)
    n_val = int(n)
    if n_val < 2:
        raise ValueError(f"n must be >= 2, got {n_val}")
    if not (0.0 <= p_val <= 1.0):
        raise ValueError(f"p must be in [0, 1], got {p_val}")
    term_p = 0.0 if p_val == 0.0 else p_val * float(np.log2(p_val))
    q = 1.0 - p_val
    term_q = 0.0 if q == 0.0 else q * float(np.log2(q / float(n_val - 1)))
    return float(np.log2(n_val) + term_p + term_q)


def _add_time(times: dict[str, float] | None, name: str, seconds: float) -> None:
    """Accumulate wall time for one named decoder, if timing is enabled."""
    if times is None:
        return
    times[name] = times.get(name, 0.0) + float(seconds)


def score_decoders(
    observed: np.ndarray,
    W0: np.ndarray,
    J: np.ndarray,
    connected: np.ndarray,
    candidates: np.ndarray,
    k_codes: np.ndarray,
    obs: str,
    p_kc: np.ndarray,
    normalize: str,
    prior_info: dict[str, object],
    decoder_times: dict[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """Score the six Figure 18 decoders on one catalog.

    Biologically: every decoder sees the same observed KC→MBON weights and
    the same (possibly wrong) candidate Kenyon-cell codes. Each odor's score
    is the max over the 36 MBON channels. The unknown-baseline prior is the
    one already fitted on this animal, not re-fit to this candidate list.
    """
    f18 = fig18()
    out: dict[str, np.ndarray] = {}
    for decoder in DECODERS:
        t0 = time.perf_counter()
        if decoder == DECODER_FRACTIONAL:
            scores, _pred = f18.candidate_odor_decode_channels(
                observed,
                W0,
                J,
                candidates,
                f=f18.F,
                normalize=normalize,
                k_active=k_codes,
            )
        elif decoder == DECODER_BINOMIAL:
            scores, _pred = f18.candidate_odor_decode_channels_binom(
                observed, W0, k_codes
            )
        elif decoder == DECODER_KNOWN:
            scores, _pred = f18.score_known(
                observed, W0, k_codes, obs, p_kc, f18.LLR_FLOOR
            )
        elif decoder == DECODER_KNOWN_TOL:
            scores, _pred = f18.score_known(
                observed, W0, k_codes, obs, p_kc, f18.TOLERANT_FLOOR
            )
        elif decoder == DECODER_UNKNOWN:
            scores, _pred = f18.score_unknown_fixed(
                observed,
                connected,
                k_codes,
                obs,
                p_kc,
                f18.LLR_FLOOR,
                prior_info,
            )
        elif decoder == DECODER_UNKNOWN_TOL:
            scores, _pred = f18.score_unknown_fixed(
                observed,
                connected,
                k_codes,
                obs,
                p_kc,
                f18.TOLERANT_FLOOR,
                prior_info,
            )
        else:
            raise ValueError(f"unknown decoder {decoder!r}")
        _add_time(decoder_times, decoder, time.perf_counter() - t0)
        out[decoder] = np.asarray(scores, dtype=float).ravel()
    return out


def _trial_row(
    seed: int,
    K: int,
    obs: str,
    eps: float,
    decoder: str,
    trial: int,
    correct_credit: float,
    rank: int,
) -> dict[str, object]:
    """One identification trial: one trained odor, one decoder, one catalog."""
    return {
        "seed": seed,
        "K": K,
        "obs": obs,
        "eps": f"{float(eps):.2f}",
        "decoder": decoder,
        "trial": trial,
        "correct_credit": float(correct_credit),
        "rank": int(rank),
    }


def run_one_seed_k(
    J: np.ndarray,
    W0: np.ndarray,
    glomeruli: np.ndarray,
    seed: int,
    K: int,
    normalize: str,
    p_kc: np.ndarray,
    decoder_times: dict[str, float] | None = None,
) -> list[dict[str, object]]:
    """Train K memories and identify each learned odor among the same 31 panel.

    Biologically: one animal stores K odors at depression strength 0.8. Each
    learned odor in turn is treated as the Experiment 01 trained odor; the
    other K-1 memories are unknown background in the weights. The decoder
    ranks that odor against a fixed panel of 31 untrained odors.
    """
    f18 = fig18()
    n_active = f18.n_active_kcs(int(J.shape[0]), f18.F)
    connected = np.asarray(W0, dtype=float) > 0.0
    trained_w, trained, _channels, _dist, _cand18, k_true = f18.train_seed_k(
        J, W0, glomeruli, seed, K, normalize, n_active
    )
    panel = sample_panel(glomeruli, seed, K)
    trained_codes = np.asarray(k_true[:K], dtype=float)
    candidates, k_id = identification_catalog(
        J, trained, trained_codes, panel, normalize, n_active
    )
    swaps = f18.sample_nested_swaps(k_id, mismatch_rng(seed, K))
    rows: list[dict[str, object]] = []
    for obs in OBS_NAMES:
        observed = f18.fig15().observe(obs, trained_w, W0, ETA, seed, K)
        t_fit = time.perf_counter()
        _scores_u, _pred_u, prior_info = f18.fit_unknown_prior(
            observed, connected, k_true, obs, p_kc, f18.LLR_FLOOR
        )
        _add_time(decoder_times, DECODER_UNKNOWN, time.perf_counter() - t_fit)
        for eps in EPS_VALUES:
            k_eps = f18.apply_code_mismatch(k_id, swaps, eps, n_active)
            scored = score_decoders(
                observed,
                W0,
                J,
                connected,
                candidates,
                k_eps,
                obs,
                p_kc,
                normalize,
                prior_info,
                decoder_times,
            )
            for decoder, scores in scored.items():
                for trial in range(K):
                    scores_32 = np.concatenate(
                        [scores[trial : trial + 1], scores[K:]]
                    )
                    credit, rank = identification_credit(scores_32, 0)
                    rows.append(
                        _trial_row(
                            seed, K, obs, eps, decoder, trial, credit, rank
                        )
                    )
    print(f"  seed={seed} K={K} done", flush=True)
    return rows


def check_fig18_identity(
    J: np.ndarray,
    W0: np.ndarray,
    glomeruli: np.ndarray,
    normalize: str,
    p_kc: np.ndarray,
) -> None:
    """Require learned-odor scores to match Figure 18 on seed 5000, K=80, eps 0.

    Biologically: a learned odor's memory score is a property of its Kenyon-
    cell code and the observed weights, not of which other odors sit on the
    list. Fractional, binomial, and known-baseline model scores therefore
    cannot depend on the candidate list; the unknown-baseline model is scored
    with the same fitted prior as Figure 18.
    """
    f18 = fig18()
    seed = SEED_START
    K = IDENTITY_K
    n_active = f18.n_active_kcs(int(J.shape[0]), f18.F)
    connected = np.asarray(W0, dtype=float) > 0.0
    trained_w, trained, _ch, _dist, candidates_18, k_true = f18.train_seed_k(
        J, W0, glomeruli, seed, K, normalize, n_active
    )
    panel = sample_panel(glomeruli, seed, K)
    trained_codes = np.asarray(k_true[:K], dtype=float)
    candidates_19, k_id = identification_catalog(
        J, trained, trained_codes, panel, normalize, n_active
    )
    if not np.array_equal(k_id[:K], trained_codes):
        raise AssertionError("identification catalog did not keep the learned codes")
    mismatches: list[str] = []
    for obs in OBS_NAMES:
        observed = f18.fig15().observe(obs, trained_w, W0, ETA, seed, K)
        _s, _p, prior_info = f18.fit_unknown_prior(
            observed, connected, k_true, obs, p_kc, f18.LLR_FLOOR
        )
        scores_18 = score_decoders(
            observed,
            W0,
            J,
            connected,
            candidates_18,
            k_true,
            obs,
            p_kc,
            normalize,
            prior_info,
        )
        scores_19 = score_decoders(
            observed,
            W0,
            J,
            connected,
            candidates_19,
            k_id,
            obs,
            p_kc,
            normalize,
            prior_info,
        )
        for decoder in DECODERS:
            a = scores_18[decoder][:K]
            b = scores_19[decoder][:K]
            delta = np.max(np.abs(a - b)) if a.size else 0.0
            if delta > 1e-9:
                mismatches.append(
                    f"{obs} {decoder} max |fig18-fig19|={delta:.3e}"
                )
    if mismatches:
        preview = "\n".join(mismatches)
        raise AssertionError(
            f"{len(mismatches)} Figure 18 identity mismatches (tol 1e-9):\n{preview}"
        )
    print("fig18_identity=pass", flush=True)


def expected_n_rows(K: int) -> int:
    """Number of trial rows for one complete (seed, K) block.

    Biologically: each of the K learned odors is identified once per
    observation, code-error rate, and decoder.
    """
    return int(K) * len(OBS_NAMES) * len(EPS_VALUES) * len(DECODERS)


def load_complete_seed_k(path: Path, k_values: list[int]) -> set[tuple[int, int]]:
    """(seed, K) pairs that already have every identification trial."""
    if not path.is_file():
        return set()
    wanted = {int(K): expected_n_rows(int(K)) for K in k_values}
    counts: dict[tuple[int, int], int] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "trial" not in reader.fieldnames:
            return set()
        for row in reader:
            key = (int(row["seed"]), int(row["K"]))
            counts[key] = counts.get(key, 0) + 1
    complete: set[tuple[int, int]] = set()
    for (seed, K), n in counts.items():
        if K in wanted and n >= wanted[K]:
            complete.add((seed, K))
    return complete


def seeds_for_k(K: int, seed_start: int, n_seeds: int, n_seeds_k1: int) -> list[int]:
    """Seed list for one K: 200 seeds at K=1 so that cell also has 200 trials.

    Biologically: K=1 is a single trained odor (the actual Experiment 01
    load), so extra animals replace the extra trials that larger K get from
    rotating which memory is the trained odor.
    """
    n = int(n_seeds_k1) if int(K) == 1 else int(n_seeds)
    start = int(seed_start)
    return list(range(start, start + n))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse Figure 19 sweep options, including --timing and --fresh."""
    parser = argparse.ArgumentParser(
        description="Figure 19a: 1-of-32 odor identification."
    )
    parser.add_argument("--seed-start", type=int, default=SEED_START)
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS)
    parser.add_argument("--n-seeds-k1", type=int, default=N_SEEDS_K1)
    parser.add_argument("--k-values", type=int, nargs="+", default=list(K_VALUES))
    f18 = fig18()
    parser.add_argument(
        "--normalize",
        choices=f18.NORMALIZE_CHOICES,
        default=f18.NORMALIZE_DEGREE,
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="delete existing fig19 trials file first",
    )
    parser.add_argument("--trials-out", type=Path, default=TRIALS_CSV)
    parser.add_argument(
        "--timing",
        action="store_true",
        help="seed 5000, K=640; print seconds per decoder; write nothing",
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
    normalize: str,
    p_kc: np.ndarray,
) -> None:
    """Time one seed at K=640 on both observations and both eps; write nothing.

    Biologically: this is one heavily loaded fly and a 32-odor panel, used
    only to measure how long each decoder takes to name the trained odor.
    """
    decoder_times = {name: 0.0 for name in DECODERS}
    t0 = time.perf_counter()
    run_one_seed_k(
        J,
        W0,
        glomeruli,
        SEED_START,
        640,
        normalize,
        p_kc,
        decoder_times=decoder_times,
    )
    overall = time.perf_counter() - t0
    print("decoder seconds:", flush=True)
    for name in DECODERS:
        print(f"  {name}: {decoder_times[name]:.3f}", flush=True)
    print(f"overall_sec={overall:.3f}", flush=True)


def main(argv: list[str] | None = None) -> None:
    """Run the identity check and the resumable Figure 19 sweep, or --timing."""
    args = parse_args(argv)
    f18 = fig18()
    wiring, weights0, glomeruli, firing = f18.load_circuit(args.normalize)

    if args.timing:
        run_timing(wiring, weights0, glomeruli, args.normalize, firing)
        return

    if args.fresh:
        trials_path = Path(args.trials_out)
        if trials_path.is_file():
            trials_path.unlink()
            print(f"Deleted {trials_path}", flush=True)

    check_fig18_identity(
        wiring, weights0, glomeruli, args.normalize, firing
    )

    k_values = list(args.k_values)
    complete = load_complete_seed_k(Path(args.trials_out), k_values)
    jobs: list[tuple[int, int]] = []
    for K in k_values:
        for seed in seeds_for_k(
            K, args.seed_start, args.n_seeds, args.n_seeds_k1
        ):
            if (seed, int(K)) not in complete:
                jobs.append((seed, int(K)))
    print(
        f"jobs requested={sum(len(seeds_for_k(K, args.seed_start, args.n_seeds, args.n_seeds_k1)) for K in k_values)}, "
        f"already complete={len(complete)}, to run={len(jobs)}, K={k_values}",
        flush=True,
    )
    t0 = time.perf_counter()
    for i, (seed, K) in enumerate(jobs, start=1):
        t_job = time.perf_counter()
        rows = run_one_seed_k(
            wiring,
            weights0,
            glomeruli,
            seed,
            K,
            args.normalize,
            firing,
        )
        f18.append_csv(Path(args.trials_out), rows, TRIAL_FIELDS)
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
