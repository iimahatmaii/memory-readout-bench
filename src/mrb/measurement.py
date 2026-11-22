"""EM measurement model for observable KC→MBON synapse weights."""

from __future__ import annotations

import numpy as np


def degrade(
    W: np.ndarray,
    rng: np.random.Generator | None = None,
    dropout: float = 0.0,
    sigma: float = 0.0,
    floor: float = 0.0,
) -> np.ndarray:
    """Model what EM can observe of the true KC→MBON weight matrix.

    Biologically: electron microscopy recovers synapse *sizes*, not true synaptic
    efficacies. Size-to-weight conversion is noisy (``sigma``), small synapses
    sit near a detection floor (``floor``), and some synapses are simply missed
    (``dropout``); a missed synapse is treated as naive/untouched (weight 1).

    Operations are applied in fixed order: multiplicative log-normal noise, then
    lower clipping, then dropout-to-1. The input ``W`` is never modified.

    Parameters
    ----------
    W : true KC→MBON weights, shape (2, n_kc). Row 0 = approach, row 1 = avoid.
    rng : seeded NumPy Generator; required whenever stochastic steps can run.
    dropout : probability each synapse is unobserved and replaced by 1.0.
    sigma : scale of log-normal size-to-weight noise; 0 skips the noise step.
    floor : minimum observable weight; 0 skips clipping.

    Returns
    -------
    W_obs : degraded observation of ``W``, same shape.
    """
    if rng is None:
        raise ValueError("rng (np.random.Generator) must be provided explicitly")
    if not (0.0 <= dropout <= 1.0):
        raise ValueError(f"dropout must be in [0, 1], got {dropout}")
    if sigma < 0.0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    if floor < 0.0:
        raise ValueError(f"floor must be >= 0, got {floor}")

    W_obs = np.array(W, dtype=float, copy=True)

    # (1) Noisy size-to-weight mapping: multiplicative log-normal noise.
    if sigma > 0.0:
        W_obs *= np.exp(sigma * rng.standard_normal(W_obs.shape))

    # (2) Limited dynamic range: clip observable size from below.
    if floor > 0.0:
        np.maximum(W_obs, floor, out=W_obs)

    # (3) Unobserved synapses assumed untouched (naive weight 1).
    if dropout > 0.0:
        missed = rng.random(W_obs.shape) < dropout
        W_obs[missed] = 1.0

    return W_obs


def degrade_binary(
    W: np.ndarray,
    rng: np.random.Generator | None = None,
    sigma: float = 0.52,
    ratio: float = 0.224,
    dropout: float = 0.0,
) -> np.ndarray:
    """Model EM that only recovers depressed vs naive, not continuous weight.

    Biologically: EM often cannot resolve graded synapse size into continuous
    efficacy. Here every depressed synapse (true weight < 1) is observed as a
    single relative size ``ratio``, and untouched synapses stay at 1. Multiplicative
    log-normal noise then corrupts that binary map, and unobserved synapses are
    filled in as naive weight 1 (``dropout``). The input ``W`` is never modified.

    Operations: (1) binarize to ``{ratio, 1}``, (2) multiply by
    ``exp(sigma · N(0,1))``, (3) set each entry to 1 with probability ``dropout``.

    Parameters
    ----------
    W : true KC→MBON weights, shape (2, n_kc). Row 0 = approach, row 1 = avoid.
    rng : seeded NumPy Generator; required.
    sigma : scale of log-normal size noise after binarization.
    ratio : observed size assigned to every depressed synapse (true W < 1).
    dropout : probability each synapse is unobserved and replaced by 1.0.

    Returns
    -------
    W_obs : binary-then-noisy observation of ``W``, same shape.
    """
    if rng is None:
        raise ValueError("rng (np.random.Generator) must be provided explicitly")
    if not (0.0 <= dropout <= 1.0):
        raise ValueError(f"dropout must be in [0, 1], got {dropout}")
    if sigma < 0.0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    if ratio < 0.0:
        raise ValueError(f"ratio must be >= 0, got {ratio}")

    W_arr = np.asarray(W, dtype=float)
    # (1) Binary observed state: depressed → ratio, naive (W == 1) → 1.0.
    W_obs = np.where(W_arr < 1.0, ratio, 1.0).astype(float, copy=False)

    # (2) Multiplicative log-normal size noise.
    if sigma > 0.0:
        W_obs = W_obs * np.exp(sigma * rng.standard_normal(W_obs.shape))

    # (3) Unobserved synapses assumed untouched (naive weight 1).
    if dropout > 0.0:
        missed = rng.random(W_obs.shape) < dropout
        W_obs = W_obs.copy()
        W_obs[missed] = 1.0

    return W_obs


def degrade_binary_channels(
    W: np.ndarray,
    W0: np.ndarray,
    rng: np.random.Generator | None = None,
    sigma: float = 0.52,
    ratio: float = 0.2,
    dropout: float = 0.0,
) -> np.ndarray:
    """Binary-then-noisy EM observation of anatomical KC→MBON channels.

    Biologically: each channel's naive weight is the synapse count ``W0``.
    Learning only depresses some of those contacts. EM is modeled as seeing
    only two size states — depressed contacts as ``ratio * W0``, untouched
    contacts as ``W0`` — then multiplicative log-normal size noise and a
    chance that a contact is missed and filled back in as naive ``W0``.
    Contacts with ``W0 == 0`` stay exactly 0 (no anatomy to observe).
    ``W`` and ``W0`` are never modified.

    Operations where ``W0 > 0``: (1) binarize depressed (``W < W0``) to
    ``ratio * W0`` and naive to ``W0``, (2) multiply by
    ``exp(sigma · N(0,1))``, (3) restore each entry to ``W0`` with
    probability ``dropout``.

    Parameters
    ----------
    W : true post-learning weights, shape (n_channels, n_kc).
    W0 : naive anatomical weights, same shape as ``W``.
    rng : seeded NumPy Generator; required.
    sigma : scale of log-normal size noise after binarization; 0 skips noise.
    ratio : relative observed size for depressed contacts (default 0.2 =
        ``1 - eta`` for the project's depression strength).
    dropout : probability each entry is unobserved and replaced by ``W0``.

    Returns
    -------
    W_obs : observed weights, same shape as ``W``.
    """
    if rng is None:
        raise ValueError("rng (np.random.Generator) must be provided explicitly")
    if not (0.0 <= dropout <= 1.0):
        raise ValueError(f"dropout must be in [0, 1], got {dropout}")
    if sigma < 0.0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    if ratio < 0.0:
        raise ValueError(f"ratio must be >= 0, got {ratio}")

    W_arr = np.asarray(W, dtype=float)
    W0_arr = np.asarray(W0, dtype=float)
    if W_arr.shape != W0_arr.shape:
        raise ValueError(
            f"W and W0 must share shape, got {W_arr.shape} and {W0_arr.shape}"
        )

    connected = W0_arr > 0.0
    depressed = connected & (W_arr < W0_arr)
    W_obs = np.zeros(W_arr.shape, dtype=float)
    # (1) Binary relative sizes on anatomical contacts only.
    W_obs[depressed] = ratio * W0_arr[depressed]
    W_obs[connected & ~depressed] = W0_arr[connected & ~depressed]

    # (2) Multiplicative log-normal size noise (zeros stay zero).
    if sigma > 0.0:
        W_obs = W_obs * np.exp(sigma * rng.standard_normal(W_obs.shape))
        W_obs[~connected] = 0.0

    # (3) Unobserved contacts filled back as naive anatomy.
    if dropout > 0.0:
        missed = rng.random(W_obs.shape) < dropout
        W_obs = W_obs.copy()
        W_obs[missed] = W0_arr[missed]

    return W_obs


def apply_visibility(
    W: np.ndarray,
    W0: np.ndarray,
    hits: np.ndarray,
    eta: float,
    v: float,
    mode: str,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """EM-visible weights after functional KC→MBON depression.

    Biologically: one pairing multiplies synaptic strength by ``(1 - eta)``,
    but electron microscopy may record only part of that change. In graded
    mode every hit is shrunk by ``(1 - eta) ** v``, so a contact with ``h``
    hits is seen as ``W0 * ((1 - eta) ** v) ** h``. In all-or-none mode each
    hit is kept independently with probability ``v``, and the visible weight
    is ``W0 * (1 - eta) ** h_visible``. ``v = 1`` returns the trained weights
    unchanged. ``v = 0`` returns the naive weights. Absent contacts stay 0.

    Parameters
    ----------
    W : trained weights, shape (n_channels, n_kc). Returned as-is when ``v``
        is 1, so the result matches training bit for bit.
    W0 : naive anatomical weights, same shape.
    hits : integer pairings per contact, same shape.
    eta : functional depression strength in (0, 1].
    v : visibility in [0, 1].
    mode : ``'graded'`` or ``'all_or_none'``.
    rng : Generator used only for all-or-none thinning when ``0 < v < 1``.
        Draws are ``binomial(hits, v)`` on contacts that exist and were hit.
        Training must use a different Generator.

    Returns
    -------
    W_visible : same shape as ``W``.
    """
    if mode not in ("graded", "all_or_none"):
        raise ValueError(f"mode must be 'graded' or 'all_or_none', got {mode!r}")
    if not (0.0 < float(eta) <= 1.0):
        raise ValueError(f"eta must be in (0, 1], got {eta}")
    if not (0.0 <= float(v) <= 1.0):
        raise ValueError(f"v must be in [0, 1], got {v}")
    W_arr = np.asarray(W, dtype=float)
    W0_arr = np.asarray(W0, dtype=float)
    hit_arr = np.asarray(hits)
    if W_arr.shape != W0_arr.shape or W_arr.ndim != 2:
        raise ValueError(
            f"W and W0 must share shape (n_channels, n_kc), got {W_arr.shape} and {W0_arr.shape}"
        )
    if hit_arr.shape != W_arr.shape:
        raise ValueError(f"hits shape {hit_arr.shape} != W shape {W_arr.shape}")
    if np.any(hit_arr < 0):
        raise ValueError("hits must be nonnegative")

    if float(v) == 1.0:
        return np.array(W_arr, dtype=float, copy=True)
    if float(v) == 0.0:
        return np.array(W0_arr, dtype=float, copy=True)

    connected = W0_arr > 0.0
    visible = np.array(W0_arr, dtype=float, copy=True)
    if mode == "graded":
        step = (1.0 - float(eta)) ** float(v)
        visible[connected] = W0_arr[connected] * np.power(
            step, np.asarray(hit_arr[connected], dtype=float)
        )
    else:
        if not isinstance(rng, np.random.Generator):
            raise TypeError("all-or-none visibility requires an np.random.Generator")
        kept = np.zeros(hit_arr.shape, dtype=int)
        mask = connected & (hit_arr > 0)
        kept[mask] = rng.binomial(np.asarray(hit_arr[mask], dtype=int), float(v))
        visible[connected] = W0_arr[connected] * np.power(
            1.0 - float(eta), np.asarray(kept[connected], dtype=float)
        )
    # A long hit train can underflow to 0. Keep a positive size so log-density
    # decoders can still read the contact. v = 1 never reaches this line.
    underflow = connected & ~(visible > 0.0)
    visible[underflow] = 1e-300
    visible[~connected] = 0.0
    return visible


def degrade_channels(
    W: np.ndarray,
    W0: np.ndarray,
    rng: np.random.Generator | None = None,
    sigma: float = 0.52,
    dropout: float = 0.11,
) -> np.ndarray:
    """Continuous EM noise on channel weights, without binarizing size.

    Biologically: the microscope multiplies the visible weight by log-normal
    size noise, then sometimes misses the contact and fills it back in as the
    naive count ``W0``. Depressed and naive contacts are not collapsed to two
    labels first. Contacts with no anatomy stay absent.

    Operations where ``W0 > 0``: (1) multiply by ``exp(sigma · N(0, 1))``,
    (2) restore each entry to ``W0`` with probability ``dropout``.

    Parameters
    ----------
    W : visible weights, shape (n_channels, n_kc).
    W0 : naive anatomical weights, same shape.
    rng : seeded NumPy Generator; required.
    sigma : log-normal size-noise scale. 0 skips the noise draw.
    dropout : probability each entry is replaced by ``W0``.

    Returns
    -------
    W_obs : observed weights, same shape as ``W``.
    """
    if rng is None:
        raise ValueError("rng (np.random.Generator) must be provided explicitly")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be an np.random.Generator")
    if not (0.0 <= dropout <= 1.0):
        raise ValueError(f"dropout must be in [0, 1], got {dropout}")
    if sigma < 0.0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")

    W_arr = np.asarray(W, dtype=float)
    W0_arr = np.asarray(W0, dtype=float)
    if W_arr.shape != W0_arr.shape or W_arr.ndim != 2:
        raise ValueError(
            f"W and W0 must share shape (n_channels, n_kc), got {W_arr.shape} and {W0_arr.shape}"
        )

    if sigma == 0.0 and dropout == 0.0:
        return np.array(W_arr, dtype=float, copy=True)

    z, u = draw_degrade_channels(W_arr.shape, rng, sigma, dropout)
    return apply_degrade_channels(W_arr, W0_arr, z, u, sigma, dropout)


def draw_degrade_channels(
    shape: tuple[int, ...],
    rng: np.random.Generator,
    sigma: float,
    dropout: float,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The two microscope draws, in the same order ``degrade_channels`` uses.

    Biologically: size noise and missed synapses are properties of the
    reconstruction, not of how much learning is visible. A fresh generator
    seeded by ``(seed, K, condition)`` yields the same pair every time, so
    one draw can be applied to every visibility matrix at that ``K``.

    Parameters
    ----------
    shape : weight-matrix shape ``(n_channels, n_kc)``.
    rng : measurement generator. Consumed as ``standard_normal`` then
        ``random`` when both steps run.
    sigma : log-normal scale. 0 skips the Gaussian draw.
    dropout : miss probability. 0 skips the uniform draw.

    Returns
    -------
    z, u : Gaussian field and uniform field, or ``None`` when that step is off.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be an np.random.Generator")
    z = rng.standard_normal(shape) if float(sigma) > 0.0 else None
    u = rng.random(shape) if float(dropout) > 0.0 else None
    return z, u


def apply_degrade_channels(
    W: np.ndarray,
    W0: np.ndarray,
    z: np.ndarray | None,
    u: np.ndarray | None,
    sigma: float,
    dropout: float,
) -> np.ndarray:
    """Apply pre-drawn size noise and misses to a visible weight matrix.

    Same formula as ``degrade_channels``: multiply by ``exp(sigma · z)``,
    then restore entries with ``u < dropout`` to ``W0``. Structural zeros stay
    0. ``W`` and ``W0`` are not modified.

    Parameters
    ----------
    W : visible weights, shape (n_channels, n_kc).
    W0 : naive anatomical weights, same shape.
    z : Gaussian field from ``draw_degrade_channels``, or ``None``.
    u : uniform field from ``draw_degrade_channels``, or ``None``.
    sigma : log-normal scale used when ``z`` was drawn.
    dropout : miss probability used when ``u`` was drawn.

    Returns
    -------
    W_obs : observed weights, same shape as ``W``.
    """
    if not (0.0 <= dropout <= 1.0):
        raise ValueError(f"dropout must be in [0, 1], got {dropout}")
    if sigma < 0.0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    W_arr = np.asarray(W, dtype=float)
    W0_arr = np.asarray(W0, dtype=float)
    if W_arr.shape != W0_arr.shape or W_arr.ndim != 2:
        raise ValueError(
            f"W and W0 must share shape (n_channels, n_kc), got {W_arr.shape} and {W0_arr.shape}"
        )
    if sigma == 0.0 and dropout == 0.0:
        return np.array(W_arr, dtype=float, copy=True)

    connected = W0_arr > 0.0
    W_obs = np.array(W_arr, dtype=float, copy=True)
    if sigma > 0.0:
        if z is None or np.asarray(z).shape != W_obs.shape:
            raise ValueError("size noise requires z with the weight-matrix shape")
        W_obs = W_obs * np.exp(float(sigma) * np.asarray(z, dtype=float))
        W_obs[~connected] = 0.0
    if dropout > 0.0:
        if u is None or np.asarray(u).shape != W_obs.shape:
            raise ValueError("dropout requires u with the weight-matrix shape")
        missed = np.asarray(u, dtype=float) < float(dropout)
        W_obs = np.array(W_obs, dtype=float, copy=True)
        W_obs[missed] = W0_arr[missed]
    W_obs[~connected] = 0.0
    return W_obs
