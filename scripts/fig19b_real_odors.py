"""Figure 19b: 1-of-32 identification with real DoOR odors and shock channels.

Each fly stores K-1 random glomerular background memories on random channels,
then one trained memory at eta 0.8. Conditions compare random vs DoOR odors
and whether the decoder searches only PPL1 (shock) compartments. Observation
is labels_s1; KC codes are exact (eps 0). Writes results/fig19b_trials.csv.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import re
import sys
import time
from pathlib import Path

import numpy as np

from mrb.circuit import F, n_active_kcs
from mrb.learning import apply_depression_channel, init_W_channels
from mrb.odors import sample_glomerular_odors
from mrb.realmbon import load_kc_mbon_channels

ETA = 0.8
K_VALUES = [1, 20, 160]
SEED_START = 6000
N_SEEDS = 96
N_CHOICES = 32
N_PANEL = 31
OBS = "labels_s1"
N_CHANNELS = 36

BACKGROUND_STREAM = 1951
TRAINED_CHANNEL_STREAM = 1952
RANDOM_ODOR_STREAM = 1953
MICROSCOPE_STREAM = 1954
OVERLAP_STREAM = 1955

COND_RANDOM_ANY_ALL = "random_any_all"
COND_DOOR_ANY_ALL = "door_any_all"
COND_DOOR_PPL1_ALL = "door_ppl1_all"
COND_DOOR_PPL1_PPL1 = "door_ppl1_ppl1"
COND_DOOR_Y1PEDC_ALL = "door_y1pedc_all"
COND_DOOR_Y1PEDC_Y1PEDC = "door_y1pedc_y1pedc"
CONDITIONS = (
    COND_RANDOM_ANY_ALL,
    COND_DOOR_ANY_ALL,
    COND_DOOR_PPL1_ALL,
    COND_DOOR_PPL1_PPL1,
    COND_DOOR_Y1PEDC_ALL,
    COND_DOOR_Y1PEDC_Y1PEDC,
)

DECODER_BINOMIAL = "binomial"
DECODER_KNOWN = "model_known"
DECODER_UNKNOWN = "model_unknown"
DECODERS = (DECODER_BINOMIAL, DECODER_KNOWN, DECODER_UNKNOWN)

ROUTING_ANY = "any"
ROUTING_PPL1 = "ppl1"
ROUTING_Y1PEDC = "y1pedc"
SEARCH_ALL = "all"
SEARCH_PPL1 = "ppl1"
SEARCH_Y1PEDC = "y1pedc"

CONDITION_SPEC = {
    COND_RANDOM_ANY_ALL: ("random", ROUTING_ANY, SEARCH_ALL),
    COND_DOOR_ANY_ALL: ("door", ROUTING_ANY, SEARCH_ALL),
    COND_DOOR_PPL1_ALL: ("door", ROUTING_PPL1, SEARCH_ALL),
    COND_DOOR_PPL1_PPL1: ("door", ROUTING_PPL1, SEARCH_PPL1),
    COND_DOOR_Y1PEDC_ALL: ("door", ROUTING_Y1PEDC, SEARCH_ALL),
    COND_DOOR_Y1PEDC_Y1PEDC: ("door", ROUTING_Y1PEDC, SEARCH_Y1PEDC),
}

PPL1_TOKENS = frozenset({"y1", "pedc", "y2", "a'1", "a'2", "a2", "a3", "a'3"})
COMPARTMENT_TOKENS = (
    "pedc",
    "calyx",
    "a'3",
    "a'2",
    "a'1",
    "B'2",
    "B'1",
    "a3",
    "a2",
    "a1",
    "y5",
    "y4",
    "y3",
    "y2",
    "y1",
    "B2",
    "B1",
)
_COMPARTMENT_BY_LENGTH = tuple(
    sorted(COMPARTMENT_TOKENS, key=len, reverse=True)
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MBON_NPZ = REPO_ROOT / "data" / "hemibrain_kc_mbon.npz"
PANEL_CSV = REPO_ROOT / "data" / "door_panel_32.csv"
TRIALS_CSV = REPO_ROOT / "results" / "fig19b_trials.csv"
OVERLAP_CSV = REPO_ROOT / "results" / "fig19b_overlap.csv"

TRIAL_FIELDS = [
    "seed",
    "K",
    "condition",
    "decoder",
    "trained_odor",
    "trained_channel",
    "correct_credit",
    "rank",
]
OVERLAP_FIELDS = ["odor_a", "odor_b", "overlap"]

_FIG18 = None
_DOOR = None
_FIG19 = None


def fig18():
    """Cached Figure 18 module: circuit, encoding, and the three decoders."""
    global _FIG18
    if _FIG18 is None:
        path = REPO_ROOT / "scripts" / "fig18_robustness.py"
        spec = importlib.util.spec_from_file_location("fig18_for_fig19b", path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        _FIG18 = module
    return _FIG18


def fig19():
    """Cached Figure 19a module, for identification_credit."""
    global _FIG19
    if _FIG19 is None:
        path = REPO_ROOT / "scripts" / "fig19_identification.py"
        spec = importlib.util.spec_from_file_location("fig19_for_fig19b", path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        _FIG19 = module
    return _FIG19


def door_odors():
    """Cached DoOR panel loader."""
    global _DOOR
    if _DOOR is None:
        path = REPO_ROOT / "scripts" / "door_odors.py"
        spec = importlib.util.spec_from_file_location("door_odors_for_fig19b", path)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(module)
        _DOOR = module
    return _DOOR


def background_rng(seed: int, K: int) -> np.random.Generator:
    """RNG for K-1 background odors and their teaching channels.

    Biologically: unknown memories the fly stored before the Experiment 01
    pairing. Shared across C1-C6 so only the trained odor and channel change.
    """
    return np.random.default_rng(
        np.random.SeedSequence([int(seed), int(K), BACKGROUND_STREAM])
    )


def trained_channel_rng(seed: int, K: int) -> np.random.Generator:
    """RNG for which MBON channel receives the trained pairing."""
    return np.random.default_rng(
        np.random.SeedSequence([int(seed), int(K), TRAINED_CHANNEL_STREAM])
    )


def random_odor_rng(seed: int, K: int) -> np.random.Generator:
    """RNG for C1's trained random odor and its 31-odor panel."""
    return np.random.default_rng(
        np.random.SeedSequence([int(seed), int(K), RANDOM_ODOR_STREAM])
    )


def overlap_rng() -> np.random.Generator:
    """RNG for the random-glomerular overlap summary draw."""
    return np.random.default_rng(
        np.random.SeedSequence([0, 0, OVERLAP_STREAM])
    )


def parse_dendritic_string(instance: str) -> str:
    """Dendritic compartment text from an MBON instance name.

    Biologically: neuPrint puts the dendritic lobe in the first parentheses,
    before ``>`` if the name also lists the axon (e.g. MBON11(y1pedc>a/B)).
    Cell-body tags such as (ADM05) come later and are ignored.
    """
    groups = re.findall(r"\(([^)]*)\)", str(instance))
    if not groups:
        return ""
    return groups[0].split(">")[0]


def tokenize_compartments(dendritic: str) -> list[str]:
    """Split a hemibrain dendritic string into lobe compartment tokens.

    Biologically: compound names such as y1pedc (γ1pedc) and y2a'1 (γ2α'1)
    name several PPL1-targeted compartments. Tokens use hemibrain spelling
    (y=γ, a=α, B=β). Leftover suffixes (a, m, p, sc, ...) are skipped.
    """
    text = str(dendritic)
    found: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        matched = False
        for tok in _COMPARTMENT_BY_LENGTH:
            if text.startswith(tok, i):
                found.append(tok)
                i += len(tok)
                matched = True
                break
        if not matched:
            i += 1
    return found


def channel_is_ppl1(compartments: list[str]) -> bool:
    """True if any dendritic compartment is a PPL1 (aversive/shock) target.

    Biologically: Aso et al. 2014 Table 1, the six PPL1 dopamine types target
    γ1pedc, γ1, γ2α'1, α'3, α'2α2 and α3, i.e. the set
    {γ1, pedc, γ2, α'1, α'2, α2, α3, α'3}.
    """
    return any(tok in PPL1_TOKENS for tok in compartments)


def mbon_channel_table(
    path: Path,
) -> tuple[np.ndarray, list[list[str]], np.ndarray, int]:
    """36 MBON types, dendritic compartments, PPL1 indices, MBON11 index.

    Biologically: sister cells of one type share a compartment. Compartments
    of every instance of the type are unioned. MBON11 is γ1pedc, the
    best-studied shock compartment (Hige et al. 2015).
    """
    data = np.load(path)
    types = np.asarray(data["mbon_types"]).astype(str).ravel()
    instances = np.asarray(data["mbon_instances"]).astype(str).ravel()
    type_names = np.array(sorted(set(types.tolist())), dtype=str)
    compartments: list[list[str]] = []
    ppl1: list[int] = []
    mbon11 = -1
    for i, name in enumerate(type_names.tolist()):
        tokens: list[str] = []
        for instance in instances[types == name]:
            dend = parse_dendritic_string(instance)
            for tok in tokenize_compartments(dend):
                if tok not in tokens:
                    tokens.append(tok)
        compartments.append(tokens)
        if channel_is_ppl1(tokens):
            ppl1.append(i)
        if name == "MBON11":
            mbon11 = i
    if mbon11 < 0:
        raise ValueError("MBON11 missing from type names")
    return type_names, compartments, np.asarray(ppl1, dtype=int), int(mbon11)


def trained_odor_index(seed: int) -> int:
    """Which of the 32 DoOR odors this fly is trained on."""
    return (int(seed) - SEED_START) % N_CHOICES


def trained_channel_index(
    seed: int,
    K: int,
    routing: str,
    ppl1_idx: np.ndarray,
    mbon11_idx: int,
    n_channels: int,
) -> int:
    """Channel that receives the trained pairing for this condition.

    Biologically: C1/C2 pick any of the 36 MBON types; C3/C4 pick a PPL1
    shock compartment; C5/C6 use MBON11 (γ1pedc) only.
    """
    if routing == ROUTING_Y1PEDC:
        return int(mbon11_idx)
    rng = trained_channel_rng(seed, K)
    if routing == ROUTING_ANY:
        return int(rng.integers(0, int(n_channels)))
    if routing == ROUTING_PPL1:
        n_ppl1 = int(ppl1_idx.size)
        return int(ppl1_idx[int(rng.integers(0, n_ppl1))])
    raise ValueError(f"unknown routing {routing!r}")


def search_rows(
    search: str,
    n_channels: int,
    ppl1_idx: np.ndarray,
    mbon11_idx: int,
) -> np.ndarray:
    """Channel rows the decoder is allowed to take a max over."""
    if search == SEARCH_ALL:
        return np.arange(int(n_channels), dtype=int)
    if search == SEARCH_PPL1:
        return np.asarray(ppl1_idx, dtype=int)
    if search == SEARCH_Y1PEDC:
        return np.asarray([int(mbon11_idx)], dtype=int)
    raise ValueError(f"unknown search {search!r}")


def train_background(
    J: np.ndarray,
    W0: np.ndarray,
    glomeruli: np.ndarray,
    seed: int,
    K: int,
    normalize: str,
    n_active: int,
) -> np.ndarray:
    """Apply K-1 random glomerular memories on random channels of all 36.

    Biologically: a lab fly's synapses already carry an unknown history.
    These background pairings are identical across C1-C6 for a given
    (seed, K). At K=1 there is no background.
    """
    f18 = fig18()
    W = init_W_channels(W0)
    n_bg = int(K) - 1
    if n_bg < 1:
        return W
    rng = background_rng(seed, K)
    odors = sample_glomerular_odors(n_bg, glomeruli, rng=rng)
    n_channels = int(W.shape[0])
    channels = [int(rng.integers(0, n_channels)) for _ in range(n_bg)]
    k_codes = f18.encode_candidates(J, odors, normalize, n_active)
    for i in range(n_bg):
        W = apply_depression_channel(W, k_codes[i], channels[i], eta=ETA)
    return W


def c1_trained_and_panel(
    glomeruli: np.ndarray, seed: int, K: int
) -> tuple[np.ndarray, np.ndarray]:
    """C1 trained random odor and its 31 untrained glomerular panel.

    Biologically: the decoder names one odor from a list of 32 random
    glomerular patterns, as in Figure 19a, but drawn from stream 1953.
    """
    odors = sample_glomerular_odors(
        N_CHOICES, glomeruli, rng=random_odor_rng(seed, K)
    )
    return odors[0], odors[1:]


def observe_labels_s1(
    W: np.ndarray, W0: np.ndarray, seed: int, K: int
) -> np.ndarray:
    """Typical-EM binary labels of which KC→MBON synapses look weakened.

    Biologically: v=1, so every depressed synapse is a small-size label,
    with the Figure 12 microscope (σ=0.52, 11% dropout). Stream 1954 is
    shared across C1-C6; which synapses are actually depressed still
    follows this condition's trained weights.
    """
    f12 = fig18().fig15().fig12()
    return f12.observe_W("s1", MICROSCOPE_STREAM, W, W0, seed, K)


def slice_prior(info: dict[str, object], rows: np.ndarray) -> dict[str, object]:
    """Per-channel unknown-baseline parameters restricted to search rows S.

    Biologically: the log-count prior is fitted on all 36 observed channels.
    Scoring a subset uses that same prior on those rows only; it is not re-fit.
    """
    idx = np.asarray(rows, dtype=int)
    return {
        "mu": np.asarray(info["mu"], dtype=float)[idx],
        "tau": np.asarray(info["tau"], dtype=float)[idx],
        "lam": np.asarray(info["lam"], dtype=float)[idx],
        "r": info["r"],
        "loglik": info["loglik"],
    }


def score_decoders_on_rows(
    observed: np.ndarray,
    W0: np.ndarray,
    connected: np.ndarray,
    k_codes: np.ndarray,
    p_kc: np.ndarray,
    prior_info: dict[str, object],
    rows: np.ndarray,
    decoder_times: dict[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """Score binomial, model_known, and model_unknown on channel rows S.

    Biologically: each odor's score is the max over the searched MBON
    channels. The unknown-baseline prior was already fitted on all 36.
    Calls the same Figure 18 helpers that Figure 19a's score_decoders uses.
    """
    f18 = fig18()
    idx = np.asarray(rows, dtype=int)
    obs_s = np.asarray(observed, dtype=float)[idx]
    w0_s = np.asarray(W0, dtype=float)[idx]
    conn_s = np.asarray(connected)[idx]
    info_s = slice_prior(prior_info, idx)
    out: dict[str, np.ndarray] = {}

    t0 = time.perf_counter()
    scores, _pred = f18.candidate_odor_decode_channels_binom(
        obs_s, w0_s, k_codes
    )
    if decoder_times is not None:
        decoder_times[DECODER_BINOMIAL] = decoder_times.get(
            DECODER_BINOMIAL, 0.0
        ) + (time.perf_counter() - t0)
    out[DECODER_BINOMIAL] = np.asarray(scores, dtype=float).ravel()

    t0 = time.perf_counter()
    scores, _pred = f18.score_known(
        obs_s, w0_s, k_codes, OBS, p_kc, f18.LLR_FLOOR
    )
    if decoder_times is not None:
        decoder_times[DECODER_KNOWN] = decoder_times.get(
            DECODER_KNOWN, 0.0
        ) + (time.perf_counter() - t0)
    out[DECODER_KNOWN] = np.asarray(scores, dtype=float).ravel()

    t0 = time.perf_counter()
    scores, _pred = f18.score_unknown_fixed(
        obs_s,
        conn_s,
        k_codes,
        OBS,
        p_kc,
        f18.LLR_FLOOR,
        info_s,
    )
    if decoder_times is not None:
        decoder_times[DECODER_UNKNOWN] = decoder_times.get(
            DECODER_UNKNOWN, 0.0
        ) + (time.perf_counter() - t0)
    out[DECODER_UNKNOWN] = np.asarray(scores, dtype=float).ravel()
    return out


def encode_one(
    J: np.ndarray, odor: np.ndarray, normalize: str, n_active: int
) -> np.ndarray:
    """KC code of one odor, checked to fire exactly n_active cells."""
    return fig18().encode_candidates(
        J, np.asarray(odor, dtype=float)[np.newaxis, :], normalize, n_active
    )[0]


def run_one_condition(
    J: np.ndarray,
    W0: np.ndarray,
    glomeruli: np.ndarray,
    p_kc: np.ndarray,
    type_names: np.ndarray,
    ppl1_idx: np.ndarray,
    mbon11_idx: int,
    door_pn: np.ndarray,
    door_names: list[str],
    seed: int,
    K: int,
    condition: str,
    normalize: str,
    n_active: int,
    W_bg: np.ndarray,
    decoder_times: dict[str, float] | None = None,
) -> list[dict[str, object]]:
    """Train the designated memory, observe labels, identify among 32 odors."""
    f18 = fig18()
    odor_kind, routing, search = CONDITION_SPEC[condition]
    n_channels = int(W0.shape[0])
    ch = trained_channel_index(
        seed, K, routing, ppl1_idx, mbon11_idx, n_channels
    )
    if odor_kind == "random":
        trained_odor, panel = c1_trained_and_panel(glomeruli, seed, K)
        catalog_pn = np.vstack(
            [trained_odor[np.newaxis, :], np.asarray(panel, dtype=float)]
        )
        trained_index = 0
        trained_name = "random"
        k_trained = encode_one(J, trained_odor, normalize, n_active)
        k_codes = f18.encode_candidates(J, catalog_pn, normalize, n_active)
    else:
        trained_index = trained_odor_index(seed)
        trained_name = door_names[trained_index]
        trained_odor = np.asarray(door_pn[trained_index], dtype=float)
        k_trained = encode_one(J, trained_odor, normalize, n_active)
        k_codes = f18.encode_candidates(J, door_pn, normalize, n_active)

    W = apply_depression_channel(W_bg, k_trained, ch, eta=ETA)
    observed = observe_labels_s1(W, W0, seed, K)
    connected = np.asarray(W0, dtype=float) > 0.0
    t_fit = time.perf_counter()
    _s, _p, prior_info = f18.fit_unknown_prior(
        observed, connected, k_codes, OBS, p_kc, f18.LLR_FLOOR
    )
    if decoder_times is not None:
        decoder_times[DECODER_UNKNOWN] = decoder_times.get(
            DECODER_UNKNOWN, 0.0
        ) + (time.perf_counter() - t_fit)
    rows = search_rows(search, n_channels, ppl1_idx, mbon11_idx)
    scored = score_decoders_on_rows(
        observed,
        W0,
        connected,
        k_codes,
        p_kc,
        prior_info,
        rows,
        decoder_times=decoder_times,
    )
    credit_fn = fig19().identification_credit
    out: list[dict[str, object]] = []
    ch_name = str(type_names[ch])
    for decoder, scores in scored.items():
        credit, rank = credit_fn(scores, trained_index)
        out.append(
            {
                "seed": int(seed),
                "K": int(K),
                "condition": condition,
                "decoder": decoder,
                "trained_odor": trained_name,
                "trained_channel": ch_name,
                "correct_credit": float(credit),
                "rank": int(rank),
            }
        )
    return out


def run_one_seed_k(
    J: np.ndarray,
    W0: np.ndarray,
    glomeruli: np.ndarray,
    p_kc: np.ndarray,
    type_names: np.ndarray,
    ppl1_idx: np.ndarray,
    mbon11_idx: int,
    door_pn: np.ndarray,
    door_names: list[str],
    seed: int,
    K: int,
    normalize: str,
    condition_times: dict[str, float] | None = None,
    decoder_times: dict[str, float] | None = None,
) -> list[dict[str, object]]:
    """One fly: shared background, then all six identification conditions."""
    n_active = n_active_kcs(int(J.shape[0]), F)
    W_bg = train_background(
        J, W0, glomeruli, seed, K, normalize, n_active
    )
    rows: list[dict[str, object]] = []
    for condition in CONDITIONS:
        t0 = time.perf_counter()
        rows.extend(
            run_one_condition(
                J,
                W0,
                glomeruli,
                p_kc,
                type_names,
                ppl1_idx,
                mbon11_idx,
                door_pn,
                door_names,
                seed,
                K,
                condition,
                normalize,
                n_active,
                W_bg,
                decoder_times=decoder_times,
            )
        )
        if condition_times is not None:
            condition_times[condition] = condition_times.get(
                condition, 0.0
            ) + (time.perf_counter() - t0)
    print(f"  seed={seed} K={K} done", flush=True)
    return rows


def pairwise_overlap(k_codes: np.ndarray) -> np.ndarray:
    """Shared active Kenyon cells / n_active for every unordered pair."""
    codes = np.asarray(k_codes, dtype=float)
    active = codes > 0.0
    n_active = int(active[0].sum())
    n = int(active.shape[0])
    out = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            shared = float(np.sum(active[i] & active[j])) / float(n_active)
            out[i, j] = shared
            out[j, i] = shared
    return out


def write_overlap_csv(
    J: np.ndarray,
    glomeruli: np.ndarray,
    door_pn: np.ndarray,
    door_names: list[str],
    normalize: str,
    n_active: int,
    path: Path,
) -> None:
    """KC-code overlap of the DoOR panel, a random panel, and the Hige pair.

    Biologically: two random model odors share about 10% of active KCs;
    3-octanol and 4-methylcyclohexanol share about 30% in vivo (Hige et al.
    2015). This table checks the model's real-odor codes, it is not a fit.
    """
    f18 = fig18()
    k_door = f18.encode_candidates(J, door_pn, normalize, n_active)
    pair = pairwise_overlap(k_door)
    n = len(door_names)
    rows: list[dict[str, object]] = []
    tri: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            val = float(pair[i, j])
            tri.append(val)
            rows.append(
                {
                    "odor_a": door_names[i],
                    "odor_b": door_names[j],
                    "overlap": val,
                }
            )
    rows.append(
        {
            "odor_a": "door_panel_mean",
            "odor_b": "",
            "overlap": float(np.mean(tri)) if tri else float("nan"),
        }
    )
    random_pn = sample_glomerular_odors(
        N_CHOICES, glomeruli, rng=overlap_rng()
    )
    k_rand = f18.encode_candidates(J, random_pn, normalize, n_active)
    rand_pair = pairwise_overlap(k_rand)
    rand_tri = [
        float(rand_pair[i, j])
        for i in range(N_CHOICES)
        for j in range(i + 1, N_CHOICES)
    ]
    rows.append(
        {
            "odor_a": "random_glomerular_mean",
            "odor_b": "",
            "overlap": float(np.mean(rand_tri)),
        }
    )
    try:
        i_oct = door_names.index("3-octanol")
        i_mch = door_names.index("4-methylcyclohexanol")
        rows.append(
            {
                "odor_a": "3-octanol",
                "odor_b": "4-methylcyclohexanol",
                "overlap": float(pair[i_oct, i_mch]),
            }
        )
    except ValueError as exc:
        raise ValueError("Hige pair missing from DoOR panel") from exc
    f18.append_csv(path, rows, OVERLAP_FIELDS)
    print(f"Wrote {path}", flush=True)


def expected_n_rows() -> int:
    """Trial rows for one complete (seed, K): 6 conditions × 3 decoders."""
    return len(CONDITIONS) * len(DECODERS)


def load_complete_seed_k(path: Path, k_values: list[int]) -> set[tuple[int, int]]:
    """(seed, K) pairs that already have every identification trial."""
    if not path.is_file():
        return set()
    wanted = expected_n_rows()
    allowed_k = {int(K) for K in k_values}
    counts: dict[tuple[int, int], int] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "condition" not in reader.fieldnames:
            return set()
        for row in reader:
            key = (int(row["seed"]), int(row["K"]))
            counts[key] = counts.get(key, 0) + 1
    complete: set[tuple[int, int]] = set()
    for (seed, K), n in counts.items():
        if K in allowed_k and n >= wanted:
            complete.add((seed, K))
    return complete


def seeds_for_k(K: int, seed_start: int, n_seeds: int) -> list[int]:
    """96 animal seeds at every K, starting at 6000."""
    del K
    start = int(seed_start)
    return list(range(start, start + int(n_seeds)))


def load_circuit(
    normalize: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Hemibrain wiring, W0, glomeruli, p_kc, and MBON type names."""
    f18 = fig18()
    wiring, weights0, glomeruli, firing = f18.load_circuit(normalize)
    kc_ids = f18.fig15().load_real_min3()[1]
    _w0, type_names, _cov = load_kc_mbon_channels(MBON_NPZ, kc_ids)
    if type_names.shape[0] != weights0.shape[0]:
        raise ValueError(
            f"type_names {type_names.shape[0]} != W0 rows {weights0.shape[0]}"
        )
    return wiring, weights0, glomeruli, firing, type_names


def load_door_pn(glomeruli: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """PN-space 32-odor DoOR panel aligned to hemibrain PN columns."""
    door = door_odors()
    names, _keys, glom_values, glom_names = door.load_panel_csv(PANEL_CSV)
    expected = door.hemibrain_glomerulus_names(glomeruli).tolist()
    if glom_names != expected:
        raise ValueError(
            "door_panel_32.csv glomerulus columns do not match hemibrain labels"
        )
    pn = door.glomerular_to_pn(glom_values, glomeruli)
    return pn, names


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse Figure 19b sweep options, including --timing and --fresh."""
    parser = argparse.ArgumentParser(
        description="Figure 19b: real DoOR odors and shock-compartment search."
    )
    parser.add_argument("--seed-start", type=int, default=SEED_START)
    parser.add_argument("--n-seeds", type=int, default=N_SEEDS)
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
        help="delete existing fig19b trials file first",
    )
    parser.add_argument("--trials-out", type=Path, default=TRIALS_CSV)
    parser.add_argument(
        "--timing",
        action="store_true",
        help="seed 6000, K=160, all six conditions; print seconds; write nothing",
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
    ppl1_idx: np.ndarray,
    mbon11_idx: int,
    door_pn: np.ndarray,
    door_names: list[str],
    normalize: str,
) -> None:
    """Time seed 6000 at K=160 on all six conditions; write nothing."""
    condition_times = {name: 0.0 for name in CONDITIONS}
    decoder_times = {name: 0.0 for name in DECODERS}
    t0 = time.perf_counter()
    run_one_seed_k(
        J,
        W0,
        glomeruli,
        p_kc,
        type_names,
        ppl1_idx,
        mbon11_idx,
        door_pn,
        door_names,
        SEED_START,
        160,
        normalize,
        condition_times=condition_times,
        decoder_times=decoder_times,
    )
    overall = time.perf_counter() - t0
    print("condition seconds:", flush=True)
    for name in CONDITIONS:
        print(f"  {name}: {condition_times[name]:.3f}", flush=True)
    print("decoder seconds:", flush=True)
    for name in DECODERS:
        print(f"  {name}: {decoder_times[name]:.3f}", flush=True)
    n_jobs = N_SEEDS * len(K_VALUES)
    projected = overall * float(n_jobs)
    print(f"overall_sec={overall:.3f}", flush=True)
    print(f"projected_sweep_sec={projected:.1f}", flush=True)


def main(argv: list[str] | None = None) -> None:
    """Run the resumable Figure 19b sweep, or --timing."""
    args = parse_args(argv)
    wiring, weights0, glomeruli, firing, type_names = load_circuit(
        args.normalize
    )
    _names, _comp, ppl1_idx, mbon11_idx = mbon_channel_table(MBON_NPZ)
    door_pn, door_names = load_door_pn(glomeruli)

    if args.timing:
        run_timing(
            wiring,
            weights0,
            glomeruli,
            firing,
            type_names,
            ppl1_idx,
            mbon11_idx,
            door_pn,
            door_names,
            args.normalize,
        )
        return

    if args.fresh:
        trials_path = Path(args.trials_out)
        if trials_path.is_file():
            trials_path.unlink()
            print(f"Deleted {trials_path}", flush=True)

    overlap_path = OVERLAP_CSV
    if not overlap_path.is_file():
        n_active = n_active_kcs(int(wiring.shape[0]), F)
        write_overlap_csv(
            wiring,
            glomeruli,
            door_pn,
            door_names,
            args.normalize,
            n_active,
            overlap_path,
        )

    k_values = list(args.k_values)
    complete = load_complete_seed_k(Path(args.trials_out), k_values)
    jobs: list[tuple[int, int]] = []
    for K in k_values:
        for seed in seeds_for_k(K, args.seed_start, args.n_seeds):
            if (seed, int(K)) not in complete:
                jobs.append((seed, int(K)))
    n_requested = sum(
        len(seeds_for_k(K, args.seed_start, args.n_seeds)) for K in k_values
    )
    print(
        f"jobs requested={n_requested}, already complete={len(complete)}, "
        f"to run={len(jobs)}, K={k_values}",
        flush=True,
    )
    t0 = time.perf_counter()
    f18 = fig18()
    for i, (seed, K) in enumerate(jobs, start=1):
        t_job = time.perf_counter()
        rows = run_one_seed_k(
            wiring,
            weights0,
            glomeruli,
            firing,
            type_names,
            ppl1_idx,
            mbon11_idx,
            door_pn,
            door_names,
            seed,
            K,
            args.normalize,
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
