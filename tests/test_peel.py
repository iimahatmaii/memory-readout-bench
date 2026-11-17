"""Tests for peel decoding and matched-cosine assignment metrics."""

import numpy as np

from mrb.circuit import build_J, encode_odors, n_active_kcs, sample_odors
from mrb.decoders import peel_decode, top_k_kc_code
from mrb.learning import train_memories
from mrb.metrics import matched_cosine


def test_peel_decode_k1_high_matched_cosine():
    """K=1, perfect W: peel recovers the single odor above matched cosine 0.8."""
    rng = np.random.default_rng(0)
    J = build_J(rng=rng)
    W, memories = train_memories(J, n_memories=1, rng=rng)
    assert len(memories) == 1
    true_odor, valence = memories[0]

    peel_rng = np.random.default_rng(1)
    estimates = peel_decode(W, J, rng=peel_rng)
    recovered = estimates[valence]
    assert len(recovered) >= 1
    assert matched_cosine(recovered, [true_odor]) > 0.8


def test_peel_decode_k0_empty_lists():
    """K=0 (no learning): both valence lists are empty."""
    rng = np.random.default_rng(2)
    J = build_J(rng=rng)
    W, memories = train_memories(J, n_memories=0, rng=rng)
    assert memories == []

    estimates = peel_decode(W, J, rng=np.random.default_rng(3))
    assert estimates["punish"] == []
    assert estimates["reward"] == []


def test_matched_cosine_self_is_one():
    """Matched cosine of a set of odors with itself is 1.0."""
    rng = np.random.default_rng(4)
    odors = sample_odors(5, n_pn=50, rng=rng)
    assert matched_cosine(odors, odors) == 1.0


def test_top_k_kc_code_matches_encode_odors():
    """Fast argpartition top-k yields the same KC set as encode_odors."""
    rng = np.random.default_rng(5)
    J = build_J(rng=rng)
    odors = sample_odors(20, n_pn=J.shape[1], rng=rng)
    k = n_active_kcs(J.shape[0])

    for odor in odors:
        fast = top_k_kc_code(J, odor, k=k)
        slow = encode_odors(J, odor)
        assert np.array_equal(fast, slow)


def test_peel_decode_does_not_mutate_W():
    """peel_decode works on a copy of each compartment row; W is unchanged."""
    rng = np.random.default_rng(6)
    J = build_J(rng=rng)
    W, _ = train_memories(J, n_memories=3, rng=rng)
    W_before = W.copy()

    peel_decode(W, J, rng=np.random.default_rng(7))
    assert np.array_equal(W, W_before)
