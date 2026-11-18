"""Tests for three-factor learning rule and behavior readout."""

import numpy as np
import pytest

from mrb.circuit import F, N_KC, build_J, encode_odors, sample_odors
from mrb.learning import (
    APPROACH,
    AVOID,
    ETA,
    PUNISH,
    REWARD,
    apply_depression,
    behavior_valence,
    init_W,
    train_memories,
)


def test_init_W_shape_and_naive_weights():
    W = init_W(N_KC)
    assert W.shape == (2, N_KC)
    assert np.all(W == 1.0)


def test_apply_depression_punish_and_reward():
    W = init_W(n_kc=5)
    k = np.array([1.0, 0.0, 1.0, 0.0, 0.0])

    W_punish = apply_depression(W, k, PUNISH, eta=0.5)
    assert np.allclose(W_punish[APPROACH], [0.5, 1.0, 0.5, 1.0, 1.0])
    assert np.allclose(W_punish[AVOID], np.ones(5))
    assert np.all(W == 1.0)  # input not mutated

    W_reward = apply_depression(W, k, REWARD, eta=0.5)
    assert np.allclose(W_reward[AVOID], [0.5, 1.0, 0.5, 1.0, 1.0])
    assert np.allclose(W_reward[APPROACH], np.ones(5))


# --- Test 3: analytic depressed-fraction check ---


def test_depressed_fraction_matches_analytic():
    rng = np.random.default_rng(0)
    J = build_J(rng=rng)
    n_memories = 80
    W, memories = train_memories(J, n_memories, rng=rng, eta=ETA, f=F)

    k_punish = sum(v == PUNISH for _, v in memories)
    k_reward = sum(v == REWARD for _, v in memories)
    assert k_punish + k_reward == n_memories

    frac_approach = float(np.mean(W[APPROACH] < 1.0))
    frac_avoid = float(np.mean(W[AVOID] < 1.0))

    expected_approach = 1.0 - (1.0 - F) ** k_punish
    expected_avoid = 1.0 - (1.0 - F) ** k_reward

    # Independent Bernoulli(f) approximation; allow a few percentage points.
    assert abs(frac_approach - expected_approach) < 0.03
    assert abs(frac_avoid - expected_avoid) < 0.03


# --- Test 5: behavior check ---


def test_behavior_punished_odor_positive_distractors_near_zero():
    rng = np.random.default_rng(1)
    J = build_J(rng=rng)
    conditioned = sample_odors(1, rng=rng)[0]
    distractors = sample_odors(50, rng=rng)

    k_cond = encode_odors(J, conditioned, f=F)
    k_dist = encode_odors(J, distractors, f=F)

    W = apply_depression(init_W(J.shape[0]), k_cond, PUNISH, eta=ETA)

    v_cond = behavior_valence(W, k_cond)
    v_dist = np.array([behavior_valence(W, k) for k in k_dist])

    assert v_cond > 0.0
    # Distractors share only about f (5%) of their KCs with the conditioned
    # odor, so their average valence is a small fraction of v_cond.
    assert np.mean(np.abs(v_dist)) < 0.1 * v_cond


def test_train_memories_glomerular_odors_share_sister_pn_values():
    """With glomeruli set, each stored odor is constant across sister PNs."""
    rng = np.random.default_rng(3)
    J = build_J(n_kc=20, n_pn=4, c=2, rng=rng)
    glomeruli = np.array(["DA1", "DA1", "VA1d", "VA1d"])
    _, memories = train_memories(
        J, n_memories=6, rng=np.random.default_rng(4), glomeruli=glomeruli
    )
    assert len(memories) == 6
    for odor, valence in memories:
        assert odor.shape == (4,)
        assert valence in (PUNISH, REWARD)
        assert odor[0] == odor[1]
        assert odor[2] == odor[3]
        assert odor[0] != odor[2]


def test_train_memories_returns_W_and_pairs():
    rng = np.random.default_rng(2)
    J = build_J(rng=rng)
    W, memories = train_memories(J, n_memories=5, rng=rng)

    assert W.shape == (2, N_KC)
    assert len(memories) == 5
    for odor, valence in memories:
        assert odor.shape == (J.shape[1],)
        assert valence in (PUNISH, REWARD)
