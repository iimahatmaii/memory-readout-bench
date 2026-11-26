"""Figure 19e: Figure 19c's design with the trained memory in α3 (MBON14).

Figure 19c names the trained real odor out of 32 under graded EM visibility,
with the memory in γ1pedc (MBON11). γ1pedc holds a short-term memory; the
24-hour aversive trace that Experiment 01 targets sits in α3 (Huang et al.
2024; Aso & Rubin 2016). This script reruns the same flies with the trained
pairing written into MBON14 (α3) or, optionally, MBON18 (α2sc) instead.

Everything except the trained channel is Figure 19c's: seeds 6000-6095,
K = 1 and 160, eta 0.6 and 0.9, visibility 0.5 / 0.75 / 1, noisy sizes, the
same background memories, microscope noise and visibility draws, and the
same three decoders. Rows are therefore paired by fly with
results/fig19c_trials.csv. For α3 the swept step means the visible
depression after a whole repeated-training protocol, not after one pairing.

One routing per run, one trials file per routing:
results/fig19e_trials_<routing>.csv. Two routings can run at the same time
in two terminals. Resumable: finished (seed, K) flies are skipped.

Modes:
  --check-identity  rerun three Figure 19c flies with the memory in γ1pedc
                    and compare every row with results/fig19c_trials.csv;
                    prints PASS or FAIL and no α3 result.
  --timing          time one fly at K = 1 and one at K = 160 on the chosen
                    routing; prints seconds only and writes nothing.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

from mrb.circuit import NORMALIZE_DEGREE, n_active_kcs, F
from mrb.learning import apply_depression_channel, init_W_channels

ROUTING_A3 = "a3"
ROUTING_A2SC = "a2sc"
ROUTING_Y1PEDC = "y1pedc"
ROUTING_TYPES = {
    ROUTING_A3: "MBON14",
    ROUTING_A2SC: "MBON18",
    ROUTING_Y1PEDC: "MBON11",
}
ROUTING_COMPARTMENTS = {
    ROUTING_A3: ["a3"],
    ROUTING_A2SC: ["a2"],
    ROUTING_Y1PEDC: ["y1", "pedc"],
}
SWEEP_ROUTINGS = (ROUTING_A3, ROUTING_A2SC)

IDENTITY_JOBS = ((6000, 1), (6001, 1), (6002, 160))
TIMING_SEED = 6000

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG19C_TRIALS = REPO_ROOT / "results" / "fig19c_trials.csv"

_FIG19C = None


def fig19c():
    """Cached Figure 19c module: grid constants, background, noise, hits."""
    global _FIG19C
    if _FIG19C is None:
        path = REPO_ROOT / "scripts" / "fig19c_y1pedc_visibility.py"
        spec = importlib.util.spec_from_file_location("fig19c_for_fig19e", path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        _FIG19C = module
    return _FIG19C


def trials_path(routing: str) -> Path:
    """Default trials file for one routing."""
    return REPO_ROOT / "results" / f"fig19e_trials_{routing}.csv"


def channel_for_routing(
    routing: str,
    type_names: np.ndarray,
    compartments: list[list[str]] | None = None,
) -> int:
    """Row of W0 that receives the trained pairing for this routing.

    Biologically: α3 is read through MBON-α3 (MBON14), α2sc through MBON18,
    γ1pedc through MBON-γ1pedc>α/β (MBON11). If the hemibrain compartment
    table is given, the type's dendritic compartments must be the expected
    ones, so a renamed or reordered type list cannot silently move the memory.
    """
    if routing not in ROUTING_TYPES:
        raise ValueError(f"unknown routing {routing!r}")
    names = [str(n) for n in np.asarray(type_names).ravel()]
    wanted = ROUTING_TYPES[routing]
    if names.count(wanted) != 1:
        raise ValueError(f"{wanted} found {names.count(wanted)} times")
    idx = names.index(wanted)
    if compartments is not None:
        got = list(compartments[idx])
        if got != ROUTING_COMPARTMENTS[routing]:
            raise ValueError(
                f"{wanted} compartments {got} != {ROUTING_COMPARTMENTS[routing]}"
            )
    return int(idx)


def run_one_seed_k(
    J: np.ndarray,
    W0: np.ndarray,
    glomeruli: np.ndarray,
    p_kc: np.ndarray,
    type_names: np.ndarray,
    channel: int,
    routing: str,
    door_pn: np.ndarray,
    door_names: list[str],
    seed: int,
    K: int,
    normalize: str,
    sigma: float,
    dropout: float,
    decoder_times: dict[str, float] | None = None,
) -> list[dict[str, object]]:
    """One fly, one trained channel: both etas, all visibilities, three decoders.

    Biologically: the same animal as in Figure 19c (same unknown background,
    same trained odor, same EM noise and visibility draws), with the
    Experiment 01 odor-shock memory written into `channel` instead.
    The order of operations matches Figure 19c's run_one_seed_k exactly,
    which the identity check confirms on γ1pedc.
    """
    f19c = fig19c()
    f19b = f19c.fig19b()
    f20 = f19c.fig20()
    n_active = n_active_kcs(int(J.shape[0]), F)
    n_channels = int(W0.shape[0])
    n_kc = int(W0.shape[1])
    k_bg, ch_bg = f19c.sample_background(
        J, W0, glomeruli, seed, K, normalize, n_active
    )
    k_catalog = f19b.fig18().encode_candidates(J, door_pn, normalize, n_active)
    trained_index = f19b.trained_odor_index(seed)
    trained_name = door_names[trained_index]
    k_trained = k_catalog[trained_index]
    z, u = f19c.measurement_fields(W0, seed, K, sigma, dropout)
    ch = int(channel)
    codes, chans = f19c._stack_codes_channels(k_bg, ch_bg, k_trained, ch)
    hits = f19c.hits_from_codes(codes, chans, n_channels, n_kc)
    ch_name = str(type_names[ch])

    rows: list[dict[str, object]] = []
    for eta in f19c.ETAS:
        W = init_W_channels(W0)
        for i, bg_channel in enumerate(ch_bg):
            W = apply_depression_channel(W, k_bg[i], bg_channel, eta=float(eta))
        W = apply_depression_channel(W, k_trained, ch, eta=float(eta))
        for v in f19c.VISIBILITIES:
            _visible, observed = f20.visible_and_observed(
                W, W0, hits, eta, v, seed, K, f19c.OBS, sigma, dropout, z, u
            )
            scored, r_hats = f20.fit_and_score(
                observed, W0, k_catalog, p_kc, f19c.OBS, sigma, dropout,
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
    return rows


def expected_n_rows() -> int:
    """Rows for one finished fly and routing: 2 eta x 3 v x 3 decoders = 18."""
    f19c = fig19c()
    return len(f19c.ETAS) * len(f19c.VISIBILITIES) * len(f19c.DECODERS)


def load_complete_seed_k(
    path: Path, routing: str, k_values: list[int]
) -> set[tuple[int, int]]:
    """(seed, K) flies that already have all 18 rows for this routing."""
    if not path.is_file():
        return set()
    allowed = {int(k) for k in k_values}
    counts: dict[tuple[int, int], int] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("routing") != routing:
                continue
            key = (int(row["seed"]), int(row["K"]))
            counts[key] = counts.get(key, 0) + 1
    want = expected_n_rows()
    return {key for key, n in counts.items() if key[1] in allowed and n >= want}


def _cell_key(row: dict[str, object]) -> tuple[int, int, float, float, str]:
    return (
        int(row["seed"]),
        int(row["K"]),
        round(float(row["eta"]), 9),
        round(float(row["v"]), 9),
        str(row["decoder"]),
    )


def compare_identity(
    new_rows: list[dict[str, object]],
    ref_rows: list[dict[str, str]],
    tol: float = 1e-9,
) -> list[str]:
    """Differences between rerun γ1pedc rows and Figure 19c's stored rows.

    Returns a list of problems; empty means identical (credit, rank, odor,
    channel exact; fitted step within tol).
    """
    ref = {}
    for row in ref_rows:
        if row["routing"] != ROUTING_Y1PEDC:
            continue
        ref[_cell_key(row)] = row
    problems: list[str] = []
    for row in new_rows:
        key = _cell_key(row)
        if key not in ref:
            problems.append(f"missing in fig19c: {key}")
            continue
        old = ref[key]
        if str(row["trained_odor"]) != old["trained_odor"]:
            problems.append(f"odor differs at {key}")
        if str(row["trained_channel"]) != old["trained_channel"]:
            problems.append(f"channel differs at {key}")
        if abs(float(row["correct_credit"]) - float(old["correct_credit"])) > 0.0:
            problems.append(f"credit differs at {key}")
        if int(row["rank"]) != int(float(old["rank"])):
            problems.append(f"rank differs at {key}")
        new_r, old_r = row["r_hat"], old["r_hat"]
        if (new_r == "") != (old_r == ""):
            problems.append(f"r_hat presence differs at {key}")
        elif new_r != "" and abs(float(new_r) - float(old_r)) > tol:
            problems.append(f"r_hat differs at {key}: {new_r} vs {old_r}")
    return problems


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse Figure 19e options."""
    f19c = fig19c()
    parser = argparse.ArgumentParser(
        description="Figure 19e: Figure 19c's design with the memory in α3."
    )
    parser.add_argument(
        "--routing", choices=list(SWEEP_ROUTINGS), default=ROUTING_A3
    )
    parser.add_argument("--seed-start", type=int, default=f19c.SEED_START)
    parser.add_argument("--n-seeds", type=int, default=f19c.N_SEEDS)
    parser.add_argument(
        "--k-values", type=int, nargs="+", default=list(f19c.K_VALUES)
    )
    parser.add_argument("--trials-out", type=Path, default=None)
    parser.add_argument("--fresh", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--timing", action="store_true")
    mode.add_argument("--check-identity", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if args.n_seeds < 1:
        parser.error("--n-seeds must be >= 1")
    if any(k < 1 for k in args.k_values):
        parser.error("--k-values must be >= 1")
    if args.trials_out is None:
        args.trials_out = trials_path(args.routing)
    return args


def _load_everything():
    f19c = fig19c()
    f19b = f19c.fig19b()
    sigma, dropout = f19c.fig17().microscope()
    wiring, weights0, glomeruli, firing, type_names = f19b.load_circuit(
        NORMALIZE_DEGREE
    )
    names_tbl, compartments, _ppl1, _m11 = f19b.mbon_channel_table(f19b.MBON_NPZ)
    if [str(n) for n in names_tbl] != [str(n) for n in type_names]:
        raise ValueError("MBON type order differs between tables")
    door_pn, door_names = f19b.load_door_pn(glomeruli)
    return (
        wiring, weights0, glomeruli, firing, type_names, compartments,
        door_pn, door_names, sigma, dropout,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the sweep, the identity check, or the timing run."""
    args = parse_args(argv)
    f19c = fig19c()
    (J, W0, glomeruli, firing, type_names, compartments,
     door_pn, door_names, sigma, dropout) = _load_everything()

    def one(routing: str, seed: int, K: int, times=None):
        ch = channel_for_routing(routing, type_names, compartments)
        return run_one_seed_k(
            J, W0, glomeruli, firing, type_names, ch, routing, door_pn,
            door_names, seed, K, NORMALIZE_DEGREE, sigma, dropout, times,
        )

    if args.check_identity:
        with FIG19C_TRIALS.open(newline="", encoding="utf-8") as handle:
            ref_rows = list(csv.DictReader(handle))
        new_rows: list[dict[str, object]] = []
        for seed, K in IDENTITY_JOBS:
            t0 = time.perf_counter()
            new_rows.extend(one(ROUTING_Y1PEDC, seed, K))
            print(f"  γ1pedc seed={seed} K={K} rerun in "
                  f"{time.perf_counter() - t0:.1f}s", flush=True)
        problems = compare_identity(new_rows, ref_rows)
        if problems:
            for p in problems[:20]:
                print("  " + p, flush=True)
            print(f"IDENTITY FAIL ({len(problems)} problems in "
                  f"{len(new_rows)} rows)", flush=True)
            return 1
        print(f"IDENTITY PASS ({len(new_rows)} rows match "
              f"results/fig19c_trials.csv)", flush=True)
        return 0

    if args.timing:
        secs = {}
        for K in (1, 160):
            t0 = time.perf_counter()
            one(args.routing, TIMING_SEED, K)
            secs[K] = time.perf_counter() - t0
            print(f"K={K}: {secs[K]:.1f} s for one fly", flush=True)
        n = f19c.N_SEEDS
        total = n * (secs[1] + secs[160])
        print(f"projected sweep for {args.routing} ({n} flies x K 1 and 160): "
              f"{total:.0f} s = {total / 3600.0:.1f} h", flush=True)
        return 0

    out = Path(args.trials_out)
    if args.fresh and out.is_file():
        out.unlink()
        print(f"Deleted {out}", flush=True)
    k_values = [int(k) for k in args.k_values]
    complete = load_complete_seed_k(out, args.routing, k_values)
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    jobs = [(s, K) for K in k_values for s in seeds if (s, K) not in complete]
    print(f"routing={args.routing} ({ROUTING_TYPES[args.routing]}), "
          f"flies requested={len(seeds) * len(k_values)}, "
          f"already complete={len(complete)}, to run={len(jobs)}", flush=True)
    t0 = time.perf_counter()
    for i, (seed, K) in enumerate(jobs, start=1):
        t_job = time.perf_counter()
        rows = one(args.routing, seed, K)
        f19c.fig17().append_csv(out, rows, f19c.TRIAL_FIELDS)
        print(f"[{i}/{len(jobs)}] seed={seed} K={K} done in "
              f"{time.perf_counter() - t_job:.1f}s "
              f"(wall {time.perf_counter() - t0:.1f}s)", flush=True)
    print(f"Wrote {out}", flush=True)
    print(f"wall_clock_sec={time.perf_counter() - t0:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
