"""Figure 20: 1-of-32 identification when only part of the weakening is visible.

Repeats Figure 19a's Experiment 01 scoring (name the trained odor out of 32)
under Figure 17's graded visibility model. Training is default_rng(seed) with
degree normalization, at eta in {0.6, 0.9}. The sweep observes continuous
noisy weights only (OBS_SWEEP). Identity check (b) still scores both exact
and noisy observations against Figure 17's AUC.

Each learned odor in turn is ranked against the same 31 untrained panel
odors as Figure 19a for that (seed, K). No KC-code errors. The unknown-W0
prior is fitted once per (seed, K, eta, v, obs) on the observed weights,
then used to score all K + 31 candidates.

Writes results/fig20_trials.csv and results/fig20_fit.csv after each
complete (seed, K). A crash that leaves trials without matching fit rows
requires --fresh.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

from mrb.circuit import F, NORMALIZE_DEGREE, encode_odors, n_active_kcs
from mrb.decoders import (
    FIRING_N_ODORS,
    FIRING_SEED,
    candidate_odor_decode_channels_binom,
    candidate_odor_decode_channels_known_w0,
    estimate_kc_firing_probability,
)
from mrb.learning import hit_counts_from_memories, train_memories_channels
from mrb.measurement import apply_visibility, draw_degrade_channels
from mrb.odors import sample_glomerular_odors
from mrb.realmbon import load_kc_mbon_channels
from mrb.realwiring import load_pn_types, pn_glomeruli

ETAS = (0.6, 0.9)
VISIBILITIES = (0.25, 0.5, 0.75, 1.0)
K_VALUES = (1, 20, 160, 640)
SEED_START = 5000
N_SEEDS = 20
N_SEEDS_K1 = 100
MODE = "graded"
OBS_SWEEP = ("continuous_noisy",)
IDENTITY_SEED = 4000
IDENTITY_K = 160
IDENTITY_ETA = 0.6
V1_SEED = 5000
V1_K = 20
V1_ETA = 0.6
TIMING_SEED = 5000
TIMING_K = 640
TIMING_ETA = 0.6

DECODER_BINOMIAL = "binomial"
DECODER_MODEL_B0 = "model_b0"
DECODER_MODEL_PRIOR = "model_prior_fit"
DECODERS = (DECODER_BINOMIAL, DECODER_MODEL_B0, DECODER_MODEL_PRIOR)
FIT_DECODERS = (DECODER_MODEL_B0, DECODER_MODEL_PRIOR)

REPO_ROOT = Path(__file__).resolve().parents[1]
PN_NPZ = REPO_ROOT / "data" / "hemibrain_pn_kc.npz"
MBON_NPZ = REPO_ROOT / "data" / "hemibrain_kc_mbon.npz"
TRIALS_CSV = REPO_ROOT / "results" / "fig20_trials.csv"
FIT_CSV = REPO_ROOT / "results" / "fig20_fit.csv"
FIG17_AUC = REPO_ROOT / "results" / "fig17_auc.csv"

TRIAL_FIELDS = [
    "seed",
    "K",
    "eta",
    "v",
    "obs",
    "decoder",
    "trial",
    "correct_credit",
    "rank",
]
FIT_FIELDS = [
    "seed",
    "K",
    "eta",
    "v",
    "obs",
    "decoder",
    "r_hat",
    "r_expected",
]

_FIG17 = None
_FIG19 = None


def fig17():
    """Cached Figure 17 module: visibility, microscope, and model decoder calls."""
    global _FIG17
    if _FIG17 is None:
        path = REPO_ROOT / "scripts" / "fig17_visibility.py"
        spec = importlib.util.spec_from_file_location("fig17_for_fig20", path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        _FIG17 = module
    return _FIG17


def fig19():
    """Cached Figure 19 module: 31-odor panel and 1-of-32 credit."""
    global _FIG19
    if _FIG19 is None:
        path = REPO_ROOT / "scripts" / "fig19_identification.py"
        spec = importlib.util.spec_from_file_location("fig19_for_fig20", path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        _FIG19 = module
    return _FIG19


def identification_credit(
    scores_32: np.ndarray, trained_index: int = 0
) -> tuple[float, int]:
    """Rank of the trained odor among 32, with fractional credit on ties.

    Biologically: the decoder names the odor with the highest memory score.
    Rank is 1 plus the number of odors that score strictly higher. If several
    odors share the top score and the trained odor is among them, credit is
    split equally (1 / n_at_max). If any odor scores higher, credit is 0.
    """
    return fig19().identification_credit(scores_32, trained_index)


def identification_bits(p: float, n: int | None = None) -> float:
    """Bits of a 1-of-n identification with success probability p.

    Biologically: naming one odor from a panel of 32 is worth 5 bits if
    always correct and 0 bits at chance (p = 1/32). Errors are treated as
    uniform over the other n-1 odors. 0 * log 0 is defined as 0.
    """
    if n is None:
        return fig19().identification_bits(p)
    return fig19().identification_bits(p, n)


def sample_panel(glomeruli: np.ndarray, seed: int, K: int) -> np.ndarray:
    """Draw the 31 untrained glomerular odors for one (seed, K) panel.

    Biologically: sister PNs of one glomerulus share a receptor channel, so
    each panel odor is one Uniform[0, 1) value per glomerulus, copied to
    every PN of that glomerulus. The same 31 odors are used for every
    learned odor of this animal, and they match Figure 19a at this (seed, K).
    """
    return fig19().sample_panel(glomeruli, seed, K)


def seeds_for_k(
    K: int, seed_start: int, n_seeds: int, n_seeds_k1: int
) -> list[int]:
    """Seed list for one K: 100 flies at K=1 so that cell has 100 trials.

    Biologically: K=1 is a single trained odor (the actual Experiment 01
    load), so extra animals replace the extra trials that larger K get from
    rotating which memory is the trained odor.
    """
    n = int(n_seeds_k1) if int(K) == 1 else int(n_seeds)
    start = int(seed_start)
    return list(range(start, start + n))


def expected_n_rows(K: int) -> int:
    """Number of trial rows for one complete (seed, K) block.

    Biologically: each of the K learned odors is identified once per
    depression strength, visibility, swept observation, and decoder.
    """
    return (
        int(K)
        * len(ETAS)
        * len(VISIBILITIES)
        * len(OBS_SWEEP)
        * len(DECODERS)
    )


def expected_n_fit_rows() -> int:
    """Fit rows for one complete (seed, K): one r per model decoder cell.

    Biologically: the visible step is a property of the observed weights of
    one animal, not of how many learned odors we then try to name.
    """
    return len(ETAS) * len(VISIBILITIES) * len(OBS_SWEEP) * len(FIT_DECODERS)


def load_complete_seed_k(
    trials_path: Path, fit_path: Path, k_values: list[int]
) -> set[tuple[int, int]]:
    """(seed, K) pairs that already have every identification trial and fit.

    Biologically: a finished animal at load K has named every learned odor
    at every depression strength and visibility in the sweep, and has a
    fitted visible step for each model decoder on those same weights.
    """
    if not trials_path.is_file():
        return set()
    wanted = {int(K): expected_n_rows(int(K)) for K in k_values}
    n_fit_wanted = expected_n_fit_rows()
    trial_counts: dict[tuple[int, int], int] = {}
    with trials_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "trial" not in reader.fieldnames:
            return set()
        for row in reader:
            key = (int(row["seed"]), int(row["K"]))
            trial_counts[key] = trial_counts.get(key, 0) + 1
    fit_counts: dict[tuple[int, int], int] = {}
    if fit_path.is_file():
        with fit_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is not None and "r_hat" in reader.fieldnames:
                for row in reader:
                    key = (int(row["seed"]), int(row["K"]))
                    fit_counts[key] = fit_counts.get(key, 0) + 1
    complete: set[tuple[int, int]] = set()
    for (seed, K), n in trial_counts.items():
        if K not in wanted or n < wanted[K]:
            continue
        n_fit = fit_counts.get((seed, K), 0)
        if n_fit < n_fit_wanted:
            raise RuntimeError(
                f"(seed={seed}, K={K}) has {n} trial rows but {n_fit} fit rows "
                f"(need {n_fit_wanted}); pass --fresh"
            )
        complete.add((seed, K))
    return complete


def train_seed_k(
    J: np.ndarray,
    W0: np.ndarray,
    glomeruli: np.ndarray,
    seed: int,
    K: int,
    eta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[np.ndarray, int]], np.ndarray]:
    """Train K memories at this depression strength and count the hits.

    Biologically: one animal stores K odors; each pairing weakens one MBON
    channel at the odor's Kenyon cells. The hit count is how many stored
    odors used each contact, which Figure 17's visibility rule needs.
    """
    rng = np.random.default_rng(seed)
    trained_w, memories = train_memories_channels(
        J,
        n_memories=K,
        W0=W0,
        rng=rng,
        eta=float(eta),
        f=F,
        normalize=NORMALIZE_DEGREE,
        glomeruli=glomeruli,
    )
    trained_odors = np.stack([odor for odor, _ in memories], axis=0)
    trained_codes = encode_odors(
        J, trained_odors, f=F, normalize=NORMALIZE_DEGREE
    )
    hits = hit_counts_from_memories(
        J,
        memories,
        n_channels=int(W0.shape[0]),
        f=F,
        normalize=NORMALIZE_DEGREE,
        codes=trained_codes,
    )
    return trained_w, trained_odors, trained_codes, memories, hits


def identification_codes(
    J: np.ndarray,
    trained_odors: np.ndarray,
    trained_codes: np.ndarray,
    panel: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """PN patterns and true KC codes of the K learned odors plus the 31 panel.

    Biologically: the decoder is told the Kenyon-cell ensemble of every odor
    on the 32-odor list. Learned odors keep the codes used in training;
    panel odors are encoded through the same PN→KC projection and k-WTA rule.
    """
    n_active = n_active_kcs(int(J.shape[0]), F)
    return fig19().identification_catalog(
        J, trained_odors, trained_codes, panel, NORMALIZE_DEGREE, n_active
    )


def visible_and_observed(
    trained: np.ndarray,
    W0: np.ndarray,
    hits: np.ndarray,
    eta: float,
    v: float,
    seed: int,
    K: int,
    obs: str,
    sigma: float,
    dropout: float,
    z: np.ndarray | None,
    u: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Graded visible weights, then exact copy or the continuous microscope.

    Biologically: EM may record only a fraction v of each pairing's
    weakening. The same microscope noise fields are applied at every v so
    that changing visibility does not redraw the measurement.
    """
    f17 = fig17()
    v_index = f17.VISIBILITIES.index(float(v))
    visible = apply_visibility(
        trained,
        W0,
        hits,
        eta=float(eta),
        v=float(v),
        mode=MODE,
        rng=f17.visibility_rng(seed, K, v_index),
    )
    observed = f17.observe_visible(obs, visible, W0, sigma, dropout, z, u)
    return visible, observed


def _add_time(times: dict[str, float] | None, name: str, seconds: float) -> None:
    """Accumulate wall time for one named decoder, if timing is enabled."""
    if times is None:
        return
    times[name] = times.get(name, 0.0) + float(seconds)


def _obs_noise(obs: str, sigma: float, dropout: float) -> tuple[float, float]:
    """Microscope scale given to the model-based decoder for this observation.

    Biologically: exact sizes have no measurement noise; typical EM noise
    uses Figure 12's continuous microscope.
    """
    if obs == "continuous_noisy":
        return float(sigma), float(dropout)
    if obs == "continuous_exact":
        return 0.0, 0.0
    raise ValueError(f"unknown observation {obs!r}")


def fit_and_score(
    observed: np.ndarray,
    W0: np.ndarray,
    k_codes: np.ndarray,
    firing: np.ndarray,
    obs: str,
    sigma: float,
    dropout: float,
    decoder_times: dict[str, float] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Fit the visible step on this animal's weights and score the catalog.

    Biologically: the binomial decoder counts how many of an odor's contacts
    look weakened. The model-based decoder fits one per-hit factor r from
    the observed KC→MBON weights (with W0 known, or with a lognormal prior
    when W0 is unknown) and then scores whether each candidate was stored.
    The fit does not use the candidate list.
    """
    f17 = fig17()
    connected = np.asarray(W0, dtype=float) > 0.0
    obs_sigma, obs_dropout = _obs_noise(obs, sigma, dropout)
    t0 = time.perf_counter()
    bin_scores, _pred_bin = candidate_odor_decode_channels_binom(
        observed, W0, k_codes
    )
    _add_time(decoder_times, DECODER_BINOMIAL, time.perf_counter() - t0)

    safe = f17.log_safe(observed, W0)
    t0 = time.perf_counter()
    b_scores, _b_pred, b_info = candidate_odor_decode_channels_known_w0(
        safe,
        W0,
        k_codes,
        firing,
        sigma=obs_sigma,
        dropout=obs_dropout,
        r_starts=f17.R_STARTS,
    )
    _add_time(decoder_times, DECODER_MODEL_B0, time.perf_counter() - t0)

    t0 = time.perf_counter()
    p_scores, _p_pred, p_info = f17.score_prior(
        safe,
        connected,
        k_codes,
        firing,
        obs_dropout,
        None,
        None,
    )
    _add_time(decoder_times, DECODER_MODEL_PRIOR, time.perf_counter() - t0)

    scores = {
        DECODER_BINOMIAL: np.asarray(bin_scores, dtype=float).ravel(),
        DECODER_MODEL_B0: np.asarray(b_scores, dtype=float).ravel(),
        DECODER_MODEL_PRIOR: np.asarray(p_scores, dtype=float).ravel(),
    }
    r_hats = {
        DECODER_MODEL_B0: float(b_info["r"]),
        DECODER_MODEL_PRIOR: float(p_info["r"]),
    }
    return scores, r_hats


def _trial_row(
    seed: int,
    K: int,
    eta: float,
    v: float,
    obs: str,
    decoder: str,
    trial: int,
    correct_credit: float,
    rank: int,
) -> dict[str, object]:
    """One identification trial: one trained odor, one decoder, one catalog.

    Biologically: this is one Experiment 01 attempt, naming one stored odor
    out of 32 against the fly's other memories sitting in the weights.
    """
    return {
        "seed": seed,
        "K": K,
        "eta": float(eta),
        "v": float(v),
        "obs": obs,
        "decoder": decoder,
        "trial": trial,
        "correct_credit": float(correct_credit),
        "rank": int(rank),
    }


def _fit_row(
    seed: int,
    K: int,
    eta: float,
    v: float,
    obs: str,
    decoder: str,
    r_hat: float,
) -> dict[str, object]:
    """Fitted visible step next to the step the graded visibility rule writes.

    Biologically: if EM records a fraction v of each pairing, the per-hit
    factor should be (1-eta)^v. The decoder estimates that factor from the
    observed weights of this animal.
    """
    return {
        "seed": seed,
        "K": K,
        "eta": float(eta),
        "v": float(v),
        "obs": obs,
        "decoder": decoder,
        "r_hat": float(r_hat),
        "r_expected": fig17().expected_r(eta, v, MODE),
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
    decoder_times: dict[str, float] | None = None,
    etas: tuple[float, ...] | None = None,
    observations: tuple[str, ...] | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Train K memories and identify each learned odor among the same 31 panel.

    Biologically: one animal stores K odors. Each learned odor in turn is
    the Experiment 01 trained odor; the other memories are unknown
    background. The decoder ranks that odor against a fixed panel of 31
    untrained odors, seeing only a fraction v of the weakening.
    """
    eta_grid = ETAS if etas is None else etas
    obs_grid = OBS_SWEEP if observations is None else observations
    f17 = fig17()
    z, u = draw_degrade_channels(
        W0.shape,
        f17.measurement_rng(seed, K, f17.NOISY_COND),
        sigma,
        dropout,
    )
    panel = sample_panel(glomeruli, seed, K)
    trial_rows: list[dict[str, object]] = []
    fit_rows: list[dict[str, object]] = []
    for eta in eta_grid:
        trained_w, trained_odors, trained_codes, _memories, hits = train_seed_k(
            J, W0, glomeruli, seed, K, eta
        )
        _candidates, k_id = identification_codes(
            J, trained_odors, trained_codes, panel
        )
        for v in VISIBILITIES:
            for obs in obs_grid:
                _visible, observed = visible_and_observed(
                    trained_w,
                    W0,
                    hits,
                    eta,
                    v,
                    seed,
                    K,
                    obs,
                    sigma,
                    dropout,
                    z,
                    u,
                )
                scored, r_hats = fit_and_score(
                    observed,
                    W0,
                    k_id,
                    firing,
                    obs,
                    sigma,
                    dropout,
                    decoder_times,
                )
                for decoder, r_hat in r_hats.items():
                    fit_rows.append(
                        _fit_row(seed, K, eta, v, obs, decoder, r_hat)
                    )
                for decoder, scores in scored.items():
                    for trial in range(int(K)):
                        scores_32 = np.concatenate(
                            [scores[trial : trial + 1], scores[int(K) :]]
                        )
                        credit, rank = identification_credit(scores_32, 0)
                        trial_rows.append(
                            _trial_row(
                                seed, K, eta, v, obs, decoder, trial, credit, rank
                            )
                        )
    print(f"  seed={seed} K={K} done", flush=True)
    return trial_rows, fit_rows


def check_v1_identity(
    J: np.ndarray, W0: np.ndarray, glomeruli: np.ndarray
) -> None:
    """Require v = 1 visible weights to equal the trained matrix.

    Biologically: if every pairing's weakening is structurally visible, EM
    sees the trained KC→MBON weights, not a restated product.
    """
    trained_w, _odors, _codes, _memories, hits = train_seed_k(
        J, W0, glomeruli, V1_SEED, V1_K, V1_ETA
    )
    visible, _observed = visible_and_observed(
        trained_w,
        W0,
        hits,
        V1_ETA,
        1.0,
        V1_SEED,
        V1_K,
        "continuous_exact",
        0.0,
        0.0,
        None,
        None,
    )
    if not np.array_equal(visible, trained_w):
        raise AssertionError(
            "v=1 visible weights do not equal the trained weights"
        )
    print("v1_identity=pass", flush=True)


def load_fig17_model_auc(path: Path) -> dict[tuple[float, str, str], float]:
    """Figure 17 model AUC at seed 4000, K=160, eta 0.6, graded.

    Biologically: those rows are the same animal and the same visibility
    rule this figure uses; they score learned odors against untrained
    distractors rather than a 32-odor name.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Figure 17 AUC file is missing: {path}")
    found: dict[tuple[float, str, str], float] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if int(row["seed"]) != IDENTITY_SEED:
                continue
            if int(row["K"]) != IDENTITY_K:
                continue
            if abs(float(row["eta"]) - IDENTITY_ETA) > 1e-12:
                continue
            if row["mode"] != MODE:
                continue
            if row["decoder"] != "model":
                continue
            if row["baseline"] not in ("b0", "prior_fit"):
                continue
            found[
                (float(row["v"]), row["obs"], row["baseline"])
            ] = float(row["auc"])
    return found


def check_fig17_auc_identity(
    J: np.ndarray,
    W0: np.ndarray,
    glomeruli: np.ndarray,
    firing: np.ndarray,
    sigma: float,
    dropout: float,
    fig17_auc: Path,
) -> None:
    """Recompute Figure 17's trained-vs-distractor AUC on seed 4000, K=160.

    Biologically: a learned odor's memory score is a property of its Kenyon-
    cell code and the observed weights, not of which other odors sit on an
    identification panel. Scoring Figure 17's K distractors with the same
    decoder calls must reproduce its model-based AUC.
    """
    f17 = fig17()
    stored = load_fig17_model_auc(fig17_auc)
    rng = np.random.default_rng(IDENTITY_SEED)
    trained_w, memories = train_memories_channels(
        J,
        n_memories=IDENTITY_K,
        W0=W0,
        rng=rng,
        eta=float(IDENTITY_ETA),
        f=F,
        normalize=NORMALIZE_DEGREE,
        glomeruli=glomeruli,
    )
    trained_odors = np.stack([odor for odor, _ in memories], axis=0)
    true_channels = [int(channel) for _, channel in memories]
    distractors = sample_glomerular_odors(IDENTITY_K, glomeruli, rng=rng)
    candidates = np.vstack([trained_odors, distractors])
    k_codes = encode_odors(J, candidates, f=F, normalize=NORMALIZE_DEGREE)
    hits = hit_counts_from_memories(
        J,
        memories,
        n_channels=int(W0.shape[0]),
        f=F,
        normalize=NORMALIZE_DEGREE,
        codes=k_codes[:IDENTITY_K],
    )
    z, u = draw_degrade_channels(
        W0.shape,
        f17.measurement_rng(IDENTITY_SEED, IDENTITY_K, f17.NOISY_COND),
        sigma,
        dropout,
    )
    connected = np.asarray(W0, dtype=float) > 0.0
    mismatches: list[str] = []
    for v in VISIBILITIES:
        v_index = f17.VISIBILITIES.index(float(v))
        visible = apply_visibility(
            trained_w,
            W0,
            hits,
            eta=float(IDENTITY_ETA),
            v=float(v),
            mode=MODE,
            rng=f17.visibility_rng(IDENTITY_SEED, IDENTITY_K, v_index),
        )
        for obs in f17.OBS_NAMES:
            observed = f17.observe_visible(
                obs, visible, W0, sigma, dropout, z, u
            )
            safe = f17.log_safe(observed, W0)
            obs_sigma, obs_dropout = _obs_noise(obs, sigma, dropout)
            b_scores, b_pred, _b_info = candidate_odor_decode_channels_known_w0(
                safe,
                W0,
                k_codes,
                firing,
                sigma=obs_sigma,
                dropout=obs_dropout,
                r_starts=f17.R_STARTS,
            )
            p_scores, p_pred, _p_info = f17.score_prior(
                safe,
                connected,
                k_codes,
                firing,
                obs_dropout,
                None,
                None,
            )
            for baseline, scores, pred in (
                ("b0", b_scores, b_pred),
                ("prior_fit", p_scores, p_pred),
            ):
                auc, _acc = f17.fig15().auc_and_acc(
                    scores, pred, true_channels, IDENTITY_K
                )
                key = (float(v), obs, baseline)
                if key not in stored:
                    mismatches.append(f"{key} missing from Figure 17 AUC")
                    continue
                diff = abs(float(auc) - stored[key])
                if diff > 1e-9:
                    mismatches.append(
                        f"{key} fig20={float(auc):.12g} "
                        f"fig17={stored[key]:.12g} diff={diff:.3e}"
                    )
    if mismatches:
        preview = "\n".join(mismatches[:8])
        raise AssertionError(
            f"{len(mismatches)} Figure 17 AUC identity mismatches "
            f"(tol 1e-9):\n{preview}"
        )
    print("fig17_auc_identity=pass", flush=True)


def projected_seconds(
    timing_sec: float,
    k_values: list[int],
    seed_start: int,
    n_seeds: int,
    n_seeds_k1: int,
) -> float:
    """Full-sweep wall time from one K=640, eta=0.6 timing run.

    Biologically: this is a cost estimate, not a fly quantity. The timed job
    is one heavily loaded animal at one depression strength; the sweep
    repeats that visibility grid at two eta and many (seed, K) flies.
    K=1 and K=20 score fewer odors, but the EM fit is on the same synapses,
    so this projection is a conservative upper bound.
    """
    n_jobs = sum(
        len(seeds_for_k(K, seed_start, n_seeds, n_seeds_k1)) for K in k_values
    )
    return float(timing_sec) * float(len(ETAS)) * float(n_jobs)


def load_circuit() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Hemibrain wiring, naive KC→MBON counts, glomerulus labels, firing rates.

    Biologically: one fly's anatomy and how often each Kenyon cell fires
    under the same glomerular odor family used to store memories.
    """
    f17 = fig17()
    wiring, kc_ids = f17.fig15().load_real_min3()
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
        normalize=NORMALIZE_DEGREE,
    )
    return wiring, weights0, glomeruli, firing, list(type_names)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse Figure 20 sweep options, including --timing and --fresh."""
    parser = argparse.ArgumentParser(
        description="Figure 20: 1-of-32 identification vs EM visibility."
    )
    parser.add_argument("--seed-start", type=int, default=SEED_START)
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS)
    parser.add_argument("--n-seeds-k1", type=int, default=N_SEEDS_K1)
    parser.add_argument("--k-values", type=int, nargs="+", default=list(K_VALUES))
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="delete existing fig20 trials and fit files first",
    )
    parser.add_argument("--trials-out", type=Path, default=TRIALS_CSV)
    parser.add_argument("--fit-out", type=Path, default=FIT_CSV)
    parser.add_argument("--fig17-auc", type=Path, default=FIG17_AUC)
    parser.add_argument(
        "--timing",
        action="store_true",
        help="seed 5000, K=640, eta 0.6, all v, OBS_SWEEP; print seconds; write nothing",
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
    """Time one seed at K=640, eta 0.6, all v, the swept observation; write nothing.

    Biologically: this is one heavily loaded fly and a 32-odor panel, used
    only to measure how long each decoder takes to name the trained odor
    when only part of the weakening is visible.
    """
    decoder_times = {name: 0.0 for name in DECODERS}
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
        etas=(TIMING_ETA,),
        observations=OBS_SWEEP,
    )
    overall = time.perf_counter() - t0
    n_jobs = sum(
        len(seeds_for_k(K, seed_start, n_seeds, n_seeds_k1)) for K in k_values
    )
    projected = projected_seconds(
        overall, k_values, seed_start, n_seeds, n_seeds_k1
    )
    print("decoder seconds:", flush=True)
    for name in DECODERS:
        print(f"  {name}: {decoder_times[name]:.3f}", flush=True)
    print(f"overall_sec={overall:.3f}", flush=True)
    print(
        f"timing seed={TIMING_SEED} K={TIMING_K} eta={TIMING_ETA} "
        f"v={list(VISIBILITIES)} obs={list(OBS_SWEEP)}",
        flush=True,
    )
    print(
        f"projected_jobs={n_jobs} projected_etas={len(ETAS)}",
        flush=True,
    )
    print(f"projected_sweep_sec={projected:.1f}", flush=True)


def main(argv: list[str] | None = None) -> None:
    """Run the identity checks and the resumable Figure 20 sweep, or --timing."""
    args = parse_args(argv)
    t_setup = time.perf_counter()
    f17 = fig17()
    sigma, dropout = f17.microscope()
    wiring, weights0, glomeruli, firing, type_names = load_circuit()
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
        for path in (Path(args.trials_out), Path(args.fit_out)):
            if path.is_file():
                path.unlink()
                print(f"Deleted {path}", flush=True)

    check_v1_identity(wiring, weights0, glomeruli)
    check_fig17_auc_identity(
        wiring,
        weights0,
        glomeruli,
        firing,
        sigma,
        dropout,
        Path(args.fig17_auc),
    )

    k_values = list(args.k_values)
    complete = load_complete_seed_k(
        Path(args.trials_out), Path(args.fit_out), k_values
    )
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
        f"to run={len(jobs)}, K={k_values}, obs={list(OBS_SWEEP)}",
        flush=True,
    )
    t0 = time.perf_counter()
    for i, (seed, K) in enumerate(jobs, start=1):
        t_job = time.perf_counter()
        trial_rows, fit_rows = run_one_seed_k(
            wiring,
            weights0,
            glomeruli,
            seed,
            K,
            firing,
            sigma,
            dropout,
        )
        f17.append_csv(Path(args.fit_out), fit_rows, FIT_FIELDS)
        f17.append_csv(Path(args.trials_out), trial_rows, TRIAL_FIELDS)
        dt = time.perf_counter() - t_job
        print(
            f"[{i}/{len(jobs)}] seed={seed} K={K} done in {dt:.1f}s "
            f"(wall {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    print(f"Wrote {args.trials_out}", flush=True)
    print(f"Wrote {args.fit_out}", flush=True)
    print(f"wall_clock_sec={time.perf_counter() - t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
