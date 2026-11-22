"""Three-factor dopamine-gated depression at KC→MBON synapses."""

from __future__ import annotations

import numpy as np

from mrb.circuit import (
    F,
    N_KC,
    NORMALIZE_NONE,
    NORMALIZE_ZSCORE,
    encode_odors,
    kc_input_stats,
    sample_odors,
)
from mrb.odors import sample_glomerular_odors

# Row indices of W: approach MBON vs avoid MBON (PROJECT_SPEC).
APPROACH = 0
AVOID = 1

ETA = 0.8  # default depression strength

PUNISH = "punish"
REWARD = "reward"


def init_W(n_kc: int = N_KC) -> np.ndarray:
    """Create naive KC→MBON weights before learning.

    Biologically: in the untrained mushroom body, KC→MBON synapses start strong;
    learning weakens (depresses) selected synapses rather than potentiating from zero.
    Row 0 is the approach MBON compartment; row 1 is the avoid compartment.

    Parameters
    ----------
    n_kc : number of Kenyon cells (columns of W).

    Returns
    -------
    W : array of shape (2, n_kc), all entries 1.
    """
    return np.ones((2, n_kc), dtype=float)


def apply_depression(
    W: np.ndarray,
    k: np.ndarray,
    valence: str,
    eta: float = ETA,
) -> np.ndarray:
    """Apply three-factor depression for one odor–dopamine pairing.

    Biologically: dopamine (valence) × KC spikes (eligibility) depresses KC→MBON
    synapses in the matching compartment. Punishment depresses approach weights
    so the odor becomes aversive; reward depresses avoid weights so it becomes
    appetitive. Update: W[compartment, i] *= (1 - eta) for each active KC i.

    Parameters
    ----------
    W : KC→MBON weights, shape (2, n_kc). Not modified in place.
    k : binary KC population code for the conditioned odor, shape (n_kc,).
    valence : ``"punish"`` (depress approach) or ``"reward"`` (depress avoid).
    eta : fractional depression per pairing in (0, 1].

    Returns
    -------
    W_new : updated weights, same shape as ``W``.
    """
    if valence not in (PUNISH, REWARD):
        raise ValueError(f"valence must be '{PUNISH}' or '{REWARD}', got {valence!r}")
    if not (0.0 < eta <= 1.0):
        raise ValueError(f"eta must be in (0, 1], got {eta}")

    W_new = W.copy()
    active = np.asarray(k, dtype=float) > 0
    row = APPROACH if valence == PUNISH else AVOID
    W_new[row, active] *= 1.0 - eta
    return W_new


def behavior_valence(W: np.ndarray, k: np.ndarray) -> float:
    """Read out behavioral valence from MBON drive difference.

    Biologically: approach and avoid MBONs compete. Positive values mean net
    avoidance (avoid drive exceeds approach drive).

    valence(odor) = W[avoid]·k − W[approach]·k

    Parameters
    ----------
    W : KC→MBON weights, shape (2, n_kc).
    k : binary KC code, shape (n_kc,).

    Returns
    -------
    v : scalar; positive → avoid, negative → approach.
    """
    k = np.asarray(k, dtype=float)
    return float(W[AVOID] @ k - W[APPROACH] @ k)


def train_memories(
    J: np.ndarray,
    n_memories: int,
    rng: np.random.Generator | None = None,
    eta: float = ETA,
    f: float = F,
    normalize: str = NORMALIZE_NONE,
    glomeruli: np.ndarray | None = None,
) -> tuple[np.ndarray, list[tuple[np.ndarray, str]]]:
    """Train K random odor memories with random punish/reward valence.

    Biologically: each trial pairs an odor (KC sparse code) with a dopamine
    teaching signal. Synapses are updated in sequence; later odors see an
    already partially depressed weight matrix. By default each PN draws its
    own Uniform[0, 1) activity. If ``glomeruli`` is given, sister PNs of one
    glomerulus share a single draw (``sample_glomerular_odors``).

    Parameters
    ----------
    J : PN→KC connectivity, shape (n_kc, n_pn).
    n_memories : number of conditioned odors K.
    rng : seeded NumPy Generator for odors and valence draws.
    eta : depression strength passed to ``apply_depression``.
    f : KC coding level for ``encode_odors``.
    normalize : KC input normalization passed to ``encode_odors``.
    glomeruli : optional glomerulus label per PN column. ``None`` keeps
        independent PN odors (Figures 1–8).

    Returns
    -------
    W : final KC→MBON weights after all K pairings, shape (2, n_kc).
    memories : list of (odor PN pattern, valence) pairs in training order.
    """
    if rng is None:
        raise ValueError("rng (np.random.Generator) must be provided explicitly")
    if n_memories < 0:
        raise ValueError(f"n_memories must be >= 0, got {n_memories}")

    n_kc, n_pn = J.shape
    W = init_W(n_kc)
    memories: list[tuple[np.ndarray, str]] = []

    if n_memories == 0:
        return W, memories

    # Z-score stats depend only on J; compute once per wiring, not per odor.
    ref_mean = ref_std = None
    if normalize == NORMALIZE_ZSCORE:
        ref_mean, ref_std = kc_input_stats(
            J, n_ref=2000, rng=np.random.default_rng(12345)
        )

    if glomeruli is None:
        odors = sample_odors(n_memories, n_pn=n_pn, rng=rng)
    else:
        labels = np.asarray(glomeruli, dtype=str).ravel()
        if labels.shape != (n_pn,):
            raise ValueError(
                f"glomeruli must have length n_pn={n_pn}, got {labels.shape}"
            )
        odors = sample_glomerular_odors(n_memories, labels, rng=rng)
    for i in range(n_memories):
        valence = str(rng.choice([PUNISH, REWARD]))
        odor = odors[i]
        k = encode_odors(
            J, odor, f=f, normalize=normalize, ref_mean=ref_mean, ref_std=ref_std
        )
        W = apply_depression(W, k, valence, eta=eta)
        memories.append((odor, valence))

    return W, memories


def init_W_channels(W0: np.ndarray) -> np.ndarray:
    """Copy anatomical KC→MBON channel weights as the naive matrix.

    Biologically: real MBON channels do not start at weight 1. Each row is one
    MBON type's synapse counts from the Kenyon cells. Learning only depresses
    this matrix; the copy is the untrained state.

    Parameters
    ----------
    W0 : synapse-count weights, shape (n_channels, n_kc).

    Returns
    -------
    W : float array, same shape as ``W0``, not aliased to the input.
    """
    W0 = np.asarray(W0, dtype=float)
    if W0.ndim != 2:
        raise ValueError(f"W0 must be 2-D (n_channels, n_kc), got shape {W0.shape}")
    return W0.copy()


def apply_depression_channel(
    W: np.ndarray,
    k: np.ndarray,
    channel: int,
    eta: float = ETA,
) -> np.ndarray:
    """Depress one MBON channel at the Kenyon cells active for this odor.

    Biologically: one dopamine compartment is the teaching signal for this
    memory. Only that channel's KC synapses change:
    ``W[channel, i] *= (1 - eta)`` for each active KC ``i``. Other channels
    are left as they were. ``W`` is not modified in place.

    Parameters
    ----------
    W : KC→MBON weights, shape (n_channels, n_kc).
    k : binary KC code, shape (n_kc,).
    channel : row index of the channel that receives the teaching signal.
    eta : fractional depression per pairing in (0, 1].

    Returns
    -------
    W_new : updated weights, same shape as ``W``.
    """
    W = np.asarray(W, dtype=float)
    if W.ndim != 2:
        raise ValueError(f"W must be 2-D, got shape {W.shape}")
    if not (0.0 < eta <= 1.0):
        raise ValueError(f"eta must be in (0, 1], got {eta}")
    n_channels, n_kc = W.shape
    channel_i = int(channel)
    if channel_i < 0 or channel_i >= n_channels:
        raise ValueError(
            f"channel must be in [0, {n_channels}), got {channel}"
        )
    k = np.asarray(k, dtype=float).ravel()
    if k.shape != (n_kc,):
        raise ValueError(f"k must have shape ({n_kc},), got {k.shape}")

    W_new = W.copy()
    active = k > 0.0
    W_new[channel_i, active] *= 1.0 - eta
    return W_new


def train_memories_channels(
    J: np.ndarray,
    n_memories: int,
    W0: np.ndarray,
    rng: np.random.Generator | None = None,
    eta: float = ETA,
    f: float = F,
    normalize: str = NORMALIZE_NONE,
    glomeruli: np.ndarray | None = None,
) -> tuple[np.ndarray, list[tuple[np.ndarray, int]]]:
    """Train K odors, each depressing one randomly chosen MBON channel.

    Biologically: each trial pairs an odor's KC code with dopamine in a single
    compartment. The compartment index is drawn uniformly with replacement, so
    the memory's valence is that channel index rather than punish versus reward.
    Weights start at the anatomical counts ``W0``.

    Parameters
    ----------
    J : PN→KC connectivity, shape (n_kc, n_pn).
    n_memories : number of conditioned odors K.
    W0 : naive channel weights, shape (n_channels, n_kc), columns aligned with
        rows of ``J``.
    rng : seeded NumPy Generator for odors and channel draws.
    eta : depression strength passed to ``apply_depression_channel``.
    f : KC coding level for ``encode_odors``.
    normalize : KC input normalization passed to ``encode_odors``.
    glomeruli : optional glomerulus label per PN column. ``None`` draws
        independent PN odors.

    Returns
    -------
    W : weights after all K pairings, shape (n_channels, n_kc).
    memories : list of (odor PN pattern, channel index) in training order.
    """
    if rng is None:
        raise ValueError("rng (np.random.Generator) must be provided explicitly")
    if n_memories < 0:
        raise ValueError(f"n_memories must be >= 0, got {n_memories}")

    n_kc, n_pn = J.shape
    W = init_W_channels(W0)
    if W.shape[1] != n_kc:
        raise ValueError(
            f"W0 columns {W.shape[1]} != J rows {n_kc}"
        )
    memories: list[tuple[np.ndarray, int]] = []
    if n_memories == 0 or W.shape[0] == 0:
        if n_memories > 0 and W.shape[0] == 0:
            raise ValueError("W0 has no channels to assign")
        return W, memories

    ref_mean = ref_std = None
    if normalize == NORMALIZE_ZSCORE:
        ref_mean, ref_std = kc_input_stats(
            J, n_ref=2000, rng=np.random.default_rng(12345)
        )

    if glomeruli is None:
        odors = sample_odors(n_memories, n_pn=n_pn, rng=rng)
    else:
        labels = np.asarray(glomeruli, dtype=str).ravel()
        if labels.shape != (n_pn,):
            raise ValueError(
                f"glomeruli must have length n_pn={n_pn}, got {labels.shape}"
            )
        odors = sample_glomerular_odors(n_memories, labels, rng=rng)

    n_channels = W.shape[0]
    for i in range(n_memories):
        channel = int(rng.integers(0, n_channels))
        odor = odors[i]
        k = encode_odors(
            J, odor, f=f, normalize=normalize, ref_mean=ref_mean, ref_std=ref_std
        )
        W = apply_depression_channel(W, k, channel, eta=eta)
        memories.append((odor, channel))

    return W, memories


def hit_counts_from_memories(
    J: np.ndarray,
    memories: list[tuple[np.ndarray, int]],
    n_channels: int,
    f: float = F,
    normalize: str = NORMALIZE_NONE,
    codes: np.ndarray | None = None,
) -> np.ndarray:
    """Count how many stored odors depressed each KC→MBON contact.

    Biologically: each memory fires one sparse KC set and teaches one
    compartment. The hit count is how many of those odors included that
    Kenyon cell on that channel. Re-encoding the stored odors does not draw
    random numbers, so the training generator is left unchanged.

    Parameters
    ----------
    J : PN→KC connectivity, shape (n_kc, n_pn).
    memories : (odor, channel) pairs from ``train_memories_channels``.
    n_channels : number of MBON channels. Needed when some channels were
        never taught.
    f : KC coding level passed to ``encode_odors``.
    normalize : KC input normalization passed to ``encode_odors``.
    codes : optional precomputed KC codes for the stored odors, shape
        (n_memories, n_kc). When given, encoding is skipped. Same codes as
        ``encode_odors`` on those odors.

    Returns
    -------
    hits : integer array, shape (n_channels, n_kc).
    """
    n_kc = int(J.shape[0])
    n_ch = int(n_channels)
    if n_ch < 1:
        raise ValueError(f"n_channels must be >= 1, got {n_channels}")
    hits = np.zeros((n_ch, n_kc), dtype=int)
    if not memories:
        return hits
    if codes is None:
        odors = np.stack([np.asarray(odor, dtype=float) for odor, _ in memories], axis=0)
        codes = encode_odors(J, odors, f=f, normalize=normalize)
    else:
        codes = np.asarray(codes, dtype=float)
        if codes.ndim != 2:
            raise ValueError(f"codes must be 2-D, got shape {codes.shape}")
    if codes.shape != (len(memories), n_kc):
        raise ValueError(
            f"encoded memories have shape {codes.shape}, expected {(len(memories), n_kc)}"
        )
    for i, (_, channel) in enumerate(memories):
        channel_i = int(channel)
        if channel_i < 0 or channel_i >= n_ch:
            raise ValueError(f"channel must be in [0, {n_ch}), got {channel}")
        active = np.asarray(codes[i], dtype=float) > 0.0
        hits[channel_i, active] += 1
    return hits
