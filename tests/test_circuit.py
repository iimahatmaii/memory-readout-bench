"""Tests for circuit construction, shapes, seeds, and coding level."""

import numpy as np
import pytest

from mrb.circuit import (
    C,
    F,
    N_KC,
    N_PN,
    build_J,
    build_degree_matched_J,
    encode_odors,
    n_active_kcs,
    sample_odors,
)


# --- Test 1: shapes & seeds ---


def test_build_J_shape_and_degree():
    rng = np.random.default_rng(0)
    J = build_J(n_kc=N_KC, n_pn=N_PN, c=C, rng=rng)
    assert J.shape == (N_KC, N_PN)
    assert np.array_equal(J.sum(axis=1), np.full(N_KC, C))
    assert set(np.unique(J)).issubset({0.0, 1.0})


def test_sample_odors_shape_nonnegative():
    rng = np.random.default_rng(1)
    n_odors = 10
    odors = sample_odors(n_odors, n_pn=N_PN, rng=rng)
    assert odors.shape == (n_odors, N_PN)
    assert np.all(odors >= 0)


def test_encode_odors_shapes():
    rng = np.random.default_rng(2)
    J = build_J(rng=rng)
    odors = sample_odors(5, rng=rng)
    k_batch = encode_odors(J, odors, f=F)
    assert k_batch.shape == (5, N_KC)

    k_single = encode_odors(J, odors[0], f=F)
    assert k_single.shape == (N_KC,)
    assert np.array_equal(k_single, k_batch[0])


def test_same_seed_identical_results():
    def run(seed: int):
        rng = np.random.default_rng(seed)
        J = build_J(rng=rng)
        odors = sample_odors(8, rng=rng)
        k = encode_odors(J, odors, f=F)
        return J, odors, k

    J_a, odors_a, k_a = run(42)
    J_b, odors_b, k_b = run(42)
    assert np.array_equal(J_a, J_b)
    assert np.array_equal(odors_a, odors_b)
    assert np.array_equal(k_a, k_b)

    J_c, _, _ = run(43)
    assert not np.array_equal(J_a, J_c)


def test_build_J_requires_rng():
    with pytest.raises(ValueError, match="rng"):
        build_J(rng=None)


# --- Test 2: coding level ---


def test_coding_level_exact():
    rng = np.random.default_rng(7)
    J = build_J(rng=rng)
    odors = sample_odors(20, rng=rng)
    k = encode_odors(J, odors, f=F)

    expected = n_active_kcs(N_KC, F)
    assert expected == round(F * N_KC)
    active_counts = k.sum(axis=1)
    assert np.array_equal(active_counts, np.full(20, expected))


def test_build_degree_matched_J_preserves_degrees():
    """Each KC keeps its prescribed PN-partner count; partners are random."""
    rng = np.random.default_rng(11)
    degrees = np.array([1, 3, 0, 5, 2], dtype=int)
    n_pn = 8
    J = build_degree_matched_J(degrees, n_pn=n_pn, rng=rng)
    assert J.shape == (5, n_pn)
    assert np.array_equal(J.sum(axis=1), degrees.astype(float))
    assert set(np.unique(J)).issubset({0.0, 1.0})


def test_build_degree_matched_J_same_seed_identical():
    degrees = np.array([2, 4, 1], dtype=int)
    n_pn = 6
    J_a = build_degree_matched_J(degrees, n_pn=n_pn, rng=np.random.default_rng(99))
    J_b = build_degree_matched_J(degrees, n_pn=n_pn, rng=np.random.default_rng(99))
    J_c = build_degree_matched_J(degrees, n_pn=n_pn, rng=np.random.default_rng(100))
    assert np.array_equal(J_a, J_b)
    assert not np.array_equal(J_a, J_c)


def test_build_degree_matched_J_requires_rng():
    with pytest.raises(ValueError, match="rng"):
        build_degree_matched_J(np.array([2, 2]), n_pn=5, rng=None)
