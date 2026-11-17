"""Tests for blind odor reconstruction and centered-cosine metrics."""

import numpy as np

from mrb.circuit import build_J, sample_odors
from mrb.decoders import blind_decode
from mrb.learning import train_memories
from mrb.metrics import centered_cosine, rank_percentile


def test_blind_decode_k1_high_similarity_and_rank():
    """K=1, perfect W: reconstruction matches the true odor closely."""
    rng = np.random.default_rng(0)
    J = build_J(rng=rng)
    W, memories = train_memories(J, n_memories=1, rng=rng)
    assert len(memories) == 1
    true_odor, valence = memories[0]

    estimates = blind_decode(W, J)
    estimate = estimates[valence]
    assert estimate is not None

    assert centered_cosine(estimate, true_odor) > 0.8

    distractors = sample_odors(100, n_pn=J.shape[1], rng=rng)
    assert rank_percentile(estimate, true_odor, distractors) > 0.95


def test_blind_decode_k0_both_none():
    """K=0 (no learning): no depressed synapses → both estimates None."""
    rng = np.random.default_rng(1)
    J = build_J(rng=rng)
    W, memories = train_memories(J, n_memories=0, rng=rng)
    assert memories == []
    assert np.all(W == 1.0)

    estimates = blind_decode(W, J)
    assert estimates["punish"] is None
    assert estimates["reward"] is None


def test_centered_cosine_self_and_negative():
    """Centered cosine of a vector with itself is 1; with its negative is -1."""
    rng = np.random.default_rng(2)
    a = rng.standard_normal(50)
    assert centered_cosine(a, a) == 1.0
    assert centered_cosine(a, -a) == -1.0
