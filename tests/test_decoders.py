"""Tests for candidate-odor decoder and metrics (spec test 4)."""

import numpy as np

from mrb.circuit import build_J, sample_odors
from mrb.decoders import candidate_odor_decode
from mrb.learning import PUNISH, REWARD, train_memories
from mrb.metrics import conditioned_auc, valence_accuracy


# --- Test 4: sanity extremes for candidate decoder ---


def test_candidate_decoder_auc_k1_perfect_k0_chance():
    rng = np.random.default_rng(0)
    J = build_J(rng=rng)
    n_distractors = 40

    # K = 1, no noise: the single conditioned odor must rank above all distractors.
    W_k1, memories = train_memories(J, n_memories=1, rng=rng)
    assert len(memories) == 1
    conditioned_odor, true_valence = memories[0]
    distractors = sample_odors(n_distractors, n_pn=J.shape[1], rng=rng)

    candidates_k1 = np.vstack([conditioned_odor[np.newaxis, :], distractors])
    scores_k1, pred_valences_k1 = candidate_odor_decode(W_k1, J, candidates_k1)
    y_k1 = np.array([1] + [0] * n_distractors)

    assert conditioned_auc(y_k1, scores_k1) == 1.0
    assert pred_valences_k1[0] == true_valence
    assert valence_accuracy([true_valence], [pred_valences_k1[0]]) == 1.0

    # K = 0 (no learning): all weights naive → scores identical → AUC ≈ chance.
    W_k0, memories_k0 = train_memories(J, n_memories=0, rng=rng)
    assert memories_k0 == []
    assert np.all(W_k0 == 1.0)

    labeled = sample_odors(10, n_pn=J.shape[1], rng=rng)
    unlabeled = sample_odors(n_distractors, n_pn=J.shape[1], rng=rng)
    candidates_k0 = np.vstack([labeled, unlabeled])
    scores_k0, _ = candidate_odor_decode(W_k0, J, candidates_k0)
    y_k0 = np.array([1] * len(labeled) + [0] * n_distractors)

    assert abs(conditioned_auc(y_k0, scores_k0) - 0.5) < 0.1


def test_valence_accuracy_basic():
    true = [PUNISH, REWARD, PUNISH]
    pred = [PUNISH, PUNISH, PUNISH]
    assert valence_accuracy(true, pred) == 2 / 3

def test_candidate_decoder_works_at_moderate_load():
    rng = np.random.default_rng(3)
    J = build_J(rng=rng)
    W, memories = train_memories(J, n_memories=20, rng=rng)
    conditioned = np.array([odor for odor, _ in memories])
    distractors = sample_odors(100, n_pn=J.shape[1], rng=rng)

    scores, pred = candidate_odor_decode(W, J, np.vstack([conditioned, distractors]))
    y = np.array([1] * 20 + [0] * 100)

    assert conditioned_auc(y, scores) > 0.95
    true_valences = [v for _, v in memories]
    assert valence_accuracy(true_valences, pred[:20]) > 0.95