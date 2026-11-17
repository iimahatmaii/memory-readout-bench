"""Tests for circuit construction, shapes, seeds, and coding level."""

import numpy as np
import pytest

from mrb.circuit import (
    C,
    F,
    N_KC,
    N_PN,
    NORMALIZE_DEGREE,
    NORMALIZE_NONE,
    NORMALIZE_ZSCORE,
    build_J,
    build_degree_matched_J,
    encode_odors,
    kc_input_stats,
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


# --- Input normalization ---


def test_encode_odors_default_identical_to_raw_sum_kwta():
    """Default (and normalize='none') match pre-normalization raw-sum k-WTA."""
    rng = np.random.default_rng(21)
    J = build_J(n_kc=100, n_pn=20, c=4, rng=rng)
    odors = sample_odors(15, n_pn=20, rng=rng)

    # Hand-rolled previous behavior: drive = odors @ J.T, then top-k by drive.
    drive = odors @ J.T
    n_odors, n_kc = drive.shape
    k_winners = n_active_kcs(n_kc, F)
    order = np.lexsort(
        (np.broadcast_to(np.arange(n_kc), drive.shape), drive),
        axis=1,
    )
    winners = order[:, -k_winners:]
    k_legacy = np.zeros_like(drive, dtype=float)
    k_legacy[np.arange(n_odors)[:, np.newaxis], winners] = 1.0

    k_default = encode_odors(J, odors, f=F)
    k_none = encode_odors(J, odors, f=F, normalize=NORMALIZE_NONE)
    assert np.array_equal(k_default, k_legacy)
    assert np.array_equal(k_none, k_legacy)


def test_kc_input_stats_shape_and_seed():
    """Reference mean/SD are per-KC and identical under the same seed."""
    rng_j = np.random.default_rng(3)
    J = build_J(n_kc=40, n_pn=10, c=3, rng=rng_j)
    mean_a, std_a = kc_input_stats(J, n_ref=200, rng=np.random.default_rng(12345))
    mean_b, std_b = kc_input_stats(J, n_ref=200, rng=np.random.default_rng(12345))
    assert mean_a.shape == (40,)
    assert std_a.shape == (40,)
    assert np.allclose(mean_a, mean_b)
    assert np.allclose(std_a, std_b)
    assert np.all(std_a >= 0.0)


def test_zscore_equalizes_activation_vs_unequal_degree():
    """On unequal in-degree J, z-score makes KC activation rates more uniform.

    Biologically: raw summed drive lets high-degree KCs win k-WTA far more
    often; z-scoring each KC's input against its own reference distribution
    should roughly equalize how often each cell is among the winners.
    """
    rng = np.random.default_rng(55)
    n_kc, n_pn = 60, 30
    # Half the KCs get 2 partners, half get 20 — extreme degree imbalance.
    degrees = np.array([2] * (n_kc // 2) + [20] * (n_kc - n_kc // 2), dtype=int)
    J = build_degree_matched_J(degrees, n_pn=n_pn, rng=rng)

    n_odors = 400
    odors = sample_odors(n_odors, n_pn=n_pn, rng=rng)
    f = 0.1  # 6 winners per odor

    codes_none = encode_odors(J, odors, f=f, normalize=NORMALIZE_NONE)
    codes_z = encode_odors(J, odors, f=f, normalize=NORMALIZE_ZSCORE)

    frac_none = codes_none.mean(axis=0)  # fraction of odors activating each KC
    frac_z = codes_z.mean(axis=0)

    # Z-score should shrink cross-KC variance of activation rates.
    assert frac_z.std() < 0.5 * frac_none.std()
    # And keep every KC closer to the target coding level f.
    assert np.abs(frac_z - f).mean() < np.abs(frac_none - f).mean()


def test_degree_normalize_zero_partner_drive():
    """Degree normalization leaves zero-partner KCs at drive 0 (never win alone)."""
    rng = np.random.default_rng(8)
    degrees = np.array([0, 3, 3], dtype=int)
    J = build_degree_matched_J(degrees, n_pn=5, rng=rng)
    odors = sample_odors(20, n_pn=5, rng=rng)
    # Only one winner: the zero-partner KC must not win when others have input.
    codes = encode_odors(J, odors, f=1.0 / 3.0, normalize=NORMALIZE_DEGREE)
    assert codes.shape == (20, 3)
    assert np.all(codes[:, 0] == 0.0)
