"""Tests for real KC→MBON channels. Existing 2-compartment functions stay put."""

from pathlib import Path

import numpy as np

from mrb.circuit import build_J, encode_odors, sample_odors
from mrb.decoders import candidate_odor_decode, candidate_odor_decode_channels
from mrb.learning import (
    ETA,
    apply_depression,
    apply_depression_channel,
    init_W,
    init_W_channels,
    train_memories,
    train_memories_channels,
)
from mrb.realmbon import load_kc_mbon_channels
from mrb.realwiring import load_real_J

REPO = Path(__file__).resolve().parents[1]
PN_NPZ = REPO / "data" / "hemibrain_pn_kc.npz"
MBON_NPZ = REPO / "data" / "hemibrain_kc_mbon.npz"


def _filtered_kc_ids():
    """KC body ids in the same order as J after min_synapses=3."""
    data = np.load(PN_NPZ)
    kc_ids = np.asarray(data["kc_ids"], dtype=np.int64).ravel()
    J = load_real_J(PN_NPZ, binarize=True, min_synapses=3)
    keep = np.any(J != 0.0, axis=1)
    return J[keep], kc_ids[keep]


def test_load_kc_mbon_shapes_and_row_alignment():
    J, kc_ids_kept = _filtered_kc_ids()
    W0, names, coverage = load_kc_mbon_channels(MBON_NPZ, kc_ids_kept)

    assert W0.shape == (36, J.shape[0])
    assert J.shape[0] == 1750
    assert names.shape == (36,)
    assert coverage.shape == (36,)
    assert list(names.tolist()) == sorted(names.tolist())
    assert np.all((coverage >= 0.0) & (coverage <= 1.0))

    raw = np.load(MBON_NPZ)
    counts = np.asarray(raw["counts"], dtype=float)
    src_ids = np.asarray(raw["kc_ids"], dtype=np.int64).ravel()
    types = np.asarray(raw["mbon_types"]).astype(str)
    id_to_row = {int(b): i for i, b in enumerate(src_ids.tolist())}
    row_idx = np.array([id_to_row[int(b)] for b in kc_ids_kept.tolist()])
    cols = np.flatnonzero(types == str(names[0]))
    manual = counts[row_idx][:, cols].sum(axis=1)
    assert np.allclose(W0[0], manual)
    assert coverage[0] == float(np.mean(W0[0] > 0.0))


def test_load_kc_mbon_follows_caller_kc_order(tmp_path):
    counts = np.array(
        [[1.0, 2.0, 0.0], [0.0, 0.0, 5.0], [3.0, 4.0, 0.0]],
        dtype=float,
    )
    np.savez(
        tmp_path / "kc_mbon.npz",
        counts=counts,
        kc_ids=np.array([10, 20, 30]),
        mbon_types=np.array(["B", "B", "A"]),
    )
    W0, names, coverage = load_kc_mbon_channels(
        tmp_path / "kc_mbon.npz", np.array([30, 10])
    )
    assert list(names.tolist()) == ["A", "B"]
    assert np.allclose(W0, [[0.0, 0.0], [7.0, 3.0]])
    assert np.allclose(coverage, [0.0, 1.0])


def test_single_odor_fractional_drop_is_eta_on_its_channel_only():
    rng = np.random.default_rng(0)
    n_kc, n_pn, n_ch = 40, 12, 4
    J = build_J(n_kc=n_kc, n_pn=n_pn, c=3, rng=rng)
    W0 = rng.random((n_ch, n_kc)) + 0.5
    odor = sample_odors(1, n_pn=n_pn, rng=rng)[0]
    k = encode_odors(J, odor, f=0.1)
    channel = 2
    W = apply_depression_channel(init_W_channels(W0), k, channel, eta=ETA)

    assert np.allclose(W[channel, k > 0], W0[channel, k > 0] * (1.0 - ETA))
    assert np.allclose(W[channel, k == 0], W0[channel, k == 0])
    for m in range(n_ch):
        if m != channel:
            assert np.allclose(W[m], W0[m])
    assert not np.shares_memory(W, W0)

    # Own channel: every active KC has W0 > 0, so the fractional drop is eta.
    den = float(k @ W0[channel])
    assert den > 0.0
    own = 1.0 - float(k @ W[channel]) / den
    assert own == np.float64(ETA) or abs(own - ETA) < 1e-12
    for m in range(n_ch):
        if m == channel:
            continue
        other = 1.0 - float(k @ W[m]) / float(k @ W0[m])
        assert abs(other) < 1e-12

    scores, pred = candidate_odor_decode_channels(W, W0, J, odor, f=0.1)
    assert scores.shape == (1,)
    assert abs(float(scores[0]) - ETA) < 1e-12
    assert int(pred[0]) == channel

    # A channel with no synapses on these KCs contributes a drop of 0.
    W0_gap = W0.copy()
    W0_gap[1] = 0.0
    W_gap = apply_depression_channel(init_W_channels(W0_gap), k, 0, eta=ETA)
    scores_gap, pred_gap = candidate_odor_decode_channels(
        W_gap, W0_gap, J, odor, f=0.1
    )
    assert abs(float(scores_gap[0]) - ETA) < 1e-12
    assert int(pred_gap[0]) == 0
    silent = apply_depression_channel(init_W_channels(W0_gap), k, 1, eta=ETA)
    # Channel 1 stays all zeros, so its fractional drop is defined as 0 and
    # the max over untouched channels is also 0.
    scores_silent, _ = candidate_odor_decode_channels(silent, W0_gap, J, odor, f=0.1)
    assert float(scores_silent[0]) == 0.0


def test_train_memories_channels_draws_one_channel():
    rng = np.random.default_rng(1)
    J = build_J(n_kc=30, n_pn=8, c=3, rng=rng)
    W0 = np.ones((5, 30))
    W, memories = train_memories_channels(
        J, n_memories=1, W0=W0, rng=np.random.default_rng(2), eta=ETA, f=0.1
    )
    assert len(memories) == 1
    odor, channel = memories[0]
    assert 0 <= channel < 5
    k = encode_odors(J, odor, f=0.1)
    assert np.allclose(W[channel, k > 0], 1.0 - ETA)
    for m in range(5):
        if m != channel:
            assert np.all(W[m] == 1.0)


def test_existing_two_compartment_functions_unchanged():
    W = init_W(4)
    assert W.shape == (2, 4)
    assert np.all(W == 1.0)

    k = np.array([1.0, 0.0, 1.0, 0.0])
    W_punish = apply_depression(W, k, "punish", eta=0.5)
    assert np.allclose(W_punish[0], [0.5, 1.0, 0.5, 1.0])
    assert np.allclose(W_punish[1], np.ones(4))
    assert np.all(W == 1.0)

    rng = np.random.default_rng(0)
    J = build_J(n_kc=30, n_pn=8, c=3, rng=rng)
    W2, memories = train_memories(J, n_memories=2, rng=np.random.default_rng(1))
    assert W2.shape == (2, 30)
    assert all(v in ("punish", "reward") for _, v in memories)

    odors = np.stack([odor for odor, _ in memories], axis=0)
    scores, pred = candidate_odor_decode(W2, J, odors)
    assert scores.shape == (2,)
    assert set(pred) <= {"punish", "reward"}
