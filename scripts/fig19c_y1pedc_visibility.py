"""Figure 19c: 1-of-32 DoOR identification vs graded EM visibility on γ1pedc.

Repeats Figure 19b's Experiment 01 (name the trained real odor out of 32)
under Figure 20's graded visibility model. Each fly stores K-1 random
glomerular background memories, then one trained DoOR pairing either in
MBON11 (γ1pedc) or on a random channel of the 36. Observation is continuous
noisy weights only. Writes results/fig19c_trials.csv.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

from mrb.circuit import F, NORMALIZE_DEGREE, n_active_kcs
from mrb.learning import apply_depression_channel, init_W_channels
from mrb.measurement import draw_degrade_channels
from mrb.odors import sample_glomerular_odors

ETAS = (0.6, 0.9)
VISIBILITIES = (0.5, 0.75, 1.0)
K_VALUES = (1, 160)
SEED_START = 6000
N_SEEDS = 96
N_CHOICES = 32
MODE = "graded"
OBS = "continuous_noisy"

DECODER_BINOMIAL = "binomial"
DECODER_MODEL_B0 = "model_b0"
DECODER_MODEL_PRIOR = "model_prior_fit"
DECODERS = (DECODER_BINOMIAL, DECODER_MODEL_B0, DECODER_MODEL_PRIOR)

ROUTING_ANY = "any"
ROUTING_Y1PEDC = "y1pedc"
ROUTINGS = (ROUTING_ANY, ROUTING_Y1PEDC)

TIMING_SEED = 6000
TIMING_K = 160

REPO_ROOT = Path(__file__).resolve().parents[1]
TRIALS_CSV = REPO_ROOT / "results" / "fig19c_trials.csv"

TRIAL_FIELDS = [
    "seed",
    "K",
    "eta",
    "v",
    "routing",
    "decoder",
    "trained_odor",
    "trained_channel",
    "correct_credit",
    "rank",
    "r_hat",
]

_FIG19B = None
_FIG20 = None


def fig19b():
    """Cached Figure 19b module: DoOR panel, background stream, and routing."""
    global _FIG19B
    if _FIG19B is None:
        path = REPO_ROOT / "scripts" / "fig19b_real_odors.py"
        spec = importlib.util.spec_from_file_location("fig19b_for_fig19c", path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        _FIG19B = module
    return _FIG19B


def fig20():
    """Cached Figure 20 module: graded visibility, microscope, and decoder calls."""
    global _FIG20
    if _FIG20 is None:
        path = REPO_ROOT / "scripts" / "fig20_visibility_identification.py"
        spec = importlib.util.spec_from_file_location("fig20_for_fig19c", path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        _FIG20 = module
    return _FIG20


def fig17():
    """Cached Figure 17 module, via Figure 20: microscope fields and observe_visible."""
    return fig20().fig17()


def sample_background(
    J: np.ndarray,
    W0: np.ndarray,
    glomeruli: np.ndarray,
    seed: int,
    K: int,
    normalize: str,
    n_active: int,
) -> tuple[np.ndarray, list[int]]:
    """K-1 background KC codes and teaching channels from stream 1951.

    Biologically: a lab fly's synapses already carry an unknown history of
    random glomerular pairings on random MBON channels. The draw order matches
    Figure 19b (odors, then channels, then Kenyon-cell codes) so the same
    memories sit in the weights before the Experiment 01 pairing. At K=1
    there is no background.
    """
    f19b = fig19b()
    n_kc = int(J.shape[0])
    n_bg = int(K) - 1
    if n_bg < 1:
        return np.zeros((0, n_kc), dtype=float), []
    rng = f19b.background_rng(seed, K)
    odors = sample_glomerular_odors(n_bg, glomeruli, rng=rng)
    n_channels = int(W0.shape[0])
    channels = [int(rng.integers(0, n_channels)) for _ in range(n_bg)]
    k_codes = f19b.fig18().encode_candidates(J, odors, normalize, n_active)
    return k_codes, channels


def hits_from_codes(
    k_codes: np.ndarray,
    channels: list[int],
    n_channels: int,
    n_kc: int,
) -> np.ndarray:
    """How many stored odors hit each KC→MBON contact.

    Biologically: each memory fires a sparse Kenyon-cell set and teaches one
    compartment. The hit count is how many of those pairings included that
    Kenyon cell on that channel, which Figure 17's graded visibility rule
    needs to know how much of the weakening EM can see.
    """
    hits = np.zeros((int(n_channels), int(n_kc)), dtype=int)
    if not channels:
        return hits
    codes = np.asarray(k_codes, dtype=float)
    if codes.ndim == 1:
        codes = codes[np.newaxis, :]
    if codes.shape[0] != len(channels):
        raise ValueError(
            f"codes {codes.shape[0]} != channels {len(channels)}"
        )
    if codes.shape[1] != int(n_kc):
        raise ValueError(
            f"codes width {codes.shape[1]} != n_kc {int(n_kc)}"
        )
    for i, channel in enumerate(channels):
        hits[int(channel), codes[i] > 0.0] += 1
    return hits


def train_weights(
    W0: np.ndarray,
    k_bg: np.ndarray,
    ch_bg: list[int],
    k_trained: np.ndarray,
    ch: int,
    eta: float,
) -> np.ndarray:
    """Apply background pairings, then the trained memory, at this eta.

    Biologically: unknown memories the fly stored first, then the Experiment
    01 odor-shock pairing last. Each pairing multiplies the taught channel's
    synapses at the odor's Kenyon cells by (1 - eta).
    """
    W = init_W_channels(W0)
    codes = np.asarray(k_bg, dtype=float)
    for i, channel in enumerate(ch_bg):
        W = apply_depression_channel(W, codes[i], channel, eta=float(eta))
    W = apply_depression_channel(W, k_trained, ch, eta=float(eta))
    return W


def measurement_fields(
    W0: np.ndarray,
    seed: int,
    K: int,
    sigma: float,
    dropout: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Figure 20 microscope noise fields for this (seed, K).

    Biologically: typical-EM size noise and missed contacts are a property of
    imaging this fly, not of how strong the pairing was or which compartment
    was taught. One draw is reused at every eta, visibility, and routing.
    """
    f17 = fig17()
    return draw_degrade_channels(
        W0.shape,
        f17.measurement_rng(seed, K, f17.NOISY_COND),
        sigma,
        dropout,
    )


def _stack_codes_channels(
    k_bg: np.ndarray,
    ch_bg: list[int],
    k_trained: np.ndarray,
    ch: int,
) -> tuple[np.ndarray, list[int]]:
    """Background codes and channels with the trained memory appended last.

    Biologically: unknown pairings sit in the weights first; the Experiment
    01 odor-shock pairing is the last hit on its channel's Kenyon cells.
    """
    trained = np.asarray(k_trained, dtype=float).ravel()
    if len(ch_bg) < 1:
        return trained[np.newaxis, :], [int(ch)]
    codes = np.vstack([np.asarray(k_bg, dtype=float), trained[np.newaxis, :]])
    return codes, list(ch_bg) + [int(ch)]


def run_one_seed_k(
    J: np.ndarray,
    W0: np.ndarray,
    glomeruli: np.ndarray,
    p_kc: np.ndarray,
    type_names: np.ndarray,
    mbon11_idx: int,
    door_pn: np.ndarray,
    door_names: list[str],
    seed: int,
    K: int,
    normalize: str,
    sigma: float,
    dropout: float,
    routing_times: dict[str, float] | None = None,
    decoder_times: dict[str, float] | None = None,
) -> list[dict[str, object]]:
    """One fly: both etas, all visibilities, both routings, three decoders.

    Biologically: the same animal's unknown background and the same EM noise
    sit under every cell. The trained DoOR odor is named out of 32 after
    only a fraction v of each pairing's weakening is visible in synapse size,
    with the teaching signal either in γ1pedc or on a random MBON channel.
    """
    f19b = fig19b()
    f20 = fig20()
    n_active = n_active_kcs(int(J.shape[0]), F)
    n_channels = int(W0.shape[0])
    n_kc = int(W0.shape[1])
    k_bg, ch_bg = sample_background(
        J, W0, glomeruli, seed, K, normalize, n_active
    )
    k_catalog = f19b.fig18().encode_candidates(
        J, door_pn, normalize, n_active
    )
    trained_index = f19b.trained_odor_index(seed)
    trained_name = door_names[trained_index]
    k_trained = k_catalog[trained_index]
    z, u = measurement_fields(W0, seed, K, sigma, dropout)
    ppl1_dummy = np.zeros(0, dtype=int)

    channels_by_routing: dict[str, int] = {}
    hits_by_routing: dict[str, np.ndarray] = {}
    for routing in ROUTINGS:
        ch = f19b.trained_channel_index(
            seed, K, routing, ppl1_dummy, mbon11_idx, n_channels
        )
        channels_by_routing[routing] = ch
        codes, chans = _stack_codes_channels(k_bg, ch_bg, k_trained, ch)
        hits_by_routing[routing] = hits_from_codes(
            codes, chans, n_channels, n_kc
        )

    rows: list[dict[str, object]] = []
    for eta in ETAS:
        W_bg = init_W_channels(W0)
        for i, channel in enumerate(ch_bg):
            W_bg = apply_depression_channel(
                W_bg, k_bg[i], channel, eta=float(eta)
            )
        for routing in ROUTINGS:
            t0 = time.perf_counter()
            ch = channels_by_routing[routing]
            W = apply_depression_channel(
                W_bg, k_trained, ch, eta=float(eta)
            )
            hits = hits_by_routing[routing]
            ch_name = str(type_names[ch])
            for v in VISIBILITIES:
                _visible, observed = f20.visible_and_observed(
                    W,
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
                scored, r_hats = f20.fit_and_score(
                    observed,
                    W0,
                    k_catalog,
                    p_kc,
                    OBS,
                    sigma,
                    dropout,
                    decoder_times,
                )
                for decoder, scores in scored.items():
                    credit, rank = f19b.fig19().identification_credit(
                        scores, trained_index
                    )
                    r_hat: object = ""
                    if decoder in r_hats:
                        r_hat = float(r_hats[decoder])
                    rows.append(
                        {
                            "seed": int(seed),
                            "K": int(K),
                            "eta": float(eta),
                            "v": float(v),
                            "routing": routing,
                            "decoder": decoder,
                            "trained_odor": trained_name,
                            "trained_channel": ch_name,
                            "correct_credit": float(credit),
                            "rank": int(rank),
                            "r_hat": r_hat,
                        }
                    )
            if routing_times is not None:
                routing_times[routing] = routing_times.get(
                    routing, 0.0
                ) + (time.perf_counter() - t0)
    print(f"  seed={seed} K={K} done", flush=True)
    return rows


def expected_n_rows() -> int:
    """Trial rows for one complete (seed, K): 2 eta × 3 v × 2 routing × 3 decoders."""
    return len(ETAS) * len(VISIBILITIES) * len(ROUTINGS) * len(DECODERS)


def load_complete_seed_k(
    path: Path, k_values: list[int]
) -> set[tuple[int, int]]:
    """(seed, K) pairs that already have every identification trial.

    Biologically: a finished animal at load K has named the trained odor at
    every depression strength, visibility, routing, and decoder in the sweep.
    """
    if not path.is_file():
        return set()
    wanted = expected_n_rows()
    allowed_k = {int(K) for K in k_values}
    counts: dict[tuple[int, int], int] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "routing" not in reader.fieldnames:
            return set()
        for row in reader:
            key = (int(row["seed"]), int(row["K"]))
            counts[key] = counts.get(key, 0) + 1
    complete: set[tuple[int, int]] = set()
    for (seed, K), n in counts.items():
        if K in allowed_k and n >= wanted:
            complete.add((seed, K))
    return complete


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse Figure 19c sweep options, including --timing and --fresh."""
    parser = argparse.ArgumentParser(
        description=(
            "Figure 19c: real-odor identification vs graded EM visibility "
            "on γ1pedc."
        )
    )
    parser.add_argument("--seed-start", type=int, default=SEED_START)
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS)
    parser.add_argument(
        "--k-values", type=int, nargs="+", default=list(K_VALUES)
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="delete existing fig19c trials file first",
    )
    parser.add_argument("--trials-out", type=Path, default=TRIALS_CSV)
    parser.add_argument(
        "--timing",
        action="store_true",
        help="seed 6000, K=160, all eta, v, routings; print seconds; write nothing",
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
    p_kc: np.ndarray,
    type_names: np.ndarray,
    mbon11_idx: int,
    door_pn: np.ndarray,
    door_names: list[str],
    normalize: str,
    sigma: float,
    dropout: float,
) -> None:
    """Time seed 6000 at K=160 on both routings and all cells; write nothing.

    Biologically: this is one heavily loaded fly and a 32-odor DoOR panel,
    used only to measure how long each routing and decoder takes when only
    part of the weakening is visible.
    """
    routing_times = {name: 0.0 for name in ROUTINGS}
    decoder_times = {name: 0.0 for name in DECODERS}
    t0 = time.perf_counter()
    run_one_seed_k(
        J,
        W0,
        glomeruli,
        p_kc,
        type_names,
        mbon11_idx,
        door_pn,
        door_names,
        TIMING_SEED,
        TIMING_K,
        normalize,
        sigma,
        dropout,
        routing_times=routing_times,
        decoder_times=decoder_times,
    )
    overall = time.perf_counter() - t0
    n_jobs = N_SEEDS * len(K_VALUES)
    projected = overall * float(n_jobs)
    print("routing seconds:", flush=True)
    for name in ROUTINGS:
        print(f"  {name}: {routing_times[name]:.3f}", flush=True)
    print("decoder seconds:", flush=True)
    for name in DECODERS:
        print(f"  {name}: {decoder_times[name]:.3f}", flush=True)
    print(f"overall_sec={overall:.3f}", flush=True)
    print(f"projected_sweep_sec={projected:.1f}", flush=True)


def main(argv: list[str] | None = None) -> None:
    """Run the resumable Figure 19c sweep, or --timing."""
    args = parse_args(argv)
    f19b = fig19b()
    f17 = fig17()
    sigma, dropout = f17.microscope()
    wiring, weights0, glomeruli, firing, type_names = f19b.load_circuit(
        NORMALIZE_DEGREE
    )
    _names, _comp, _ppl1_idx, mbon11_idx = f19b.mbon_channel_table(
        f19b.MBON_NPZ
    )
    door_pn, door_names = f19b.load_door_pn(glomeruli)

    if args.timing:
        run_timing(
            wiring,
            weights0,
            glomeruli,
            firing,
            type_names,
            mbon11_idx,
            door_pn,
            door_names,
            NORMALIZE_DEGREE,
            sigma,
            dropout,
        )
        return

    if args.fresh:
        trials_path = Path(args.trials_out)
        if trials_path.is_file():
            trials_path.unlink()
            print(f"Deleted {trials_path}", flush=True)

    k_values = list(args.k_values)
    complete = load_complete_seed_k(Path(args.trials_out), k_values)
    jobs: list[tuple[int, int]] = []
    for K in k_values:
        for seed in f19b.seeds_for_k(K, args.seed_start, args.n_seeds):
            if (seed, int(K)) not in complete:
                jobs.append((seed, int(K)))
    n_requested = sum(
        len(f19b.seeds_for_k(K, args.seed_start, args.n_seeds))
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
        rows = run_one_seed_k(
            wiring,
            weights0,
            glomeruli,
            firing,
            type_names,
            mbon11_idx,
            door_pn,
            door_names,
            seed,
            K,
            NORMALIZE_DEGREE,
            sigma,
            dropout,
        )
        f17.append_csv(Path(args.trials_out), rows, TRIAL_FIELDS)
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
