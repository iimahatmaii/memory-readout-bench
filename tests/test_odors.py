"""Tests for correlated and glomerular odor generation."""

import numpy as np
import pytest

from mrb.circuit import N_PN, build_J, encode_odors
from mrb.odors import correlated_odors, sample_glomerular_odors


def _mean_pairwise_kc_overlap(codes: np.ndarray) -> float:
    """Mean fraction of active KCs shared between distinct odor pairs.

    Each code has exactly 100 ones (project-scale k-WTA). Pairwise overlap is
    ``(k_i · k_j) / 100``.
    """
    n = codes.shape[0]
    n_active = 100
    total = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += float(codes[i] @ codes[j]) / n_active
            count += 1
    return total / count


def test_correlated_odors_shape():
    """Output shape is (n, n_pn) matching the base length."""
    rng = np.random.default_rng(0)
    base = rng.random(N_PN)
    odors = correlated_odors(7, rho=0.3, base=base, rng=rng)
    assert odors.shape == (7, N_PN)


def test_correlated_odors_nonnegative():
    """All PN entries stay nonnegative for rho in [0, 1] and nonnegative base."""
    rng = np.random.default_rng(1)
    base = rng.random(N_PN)
    odors = correlated_odors(20, rho=0.5, base=base, rng=rng)
    assert np.all(odors >= 0.0)


def test_correlated_odors_rho0_mean_near_half():
    """With rho=0, odors are Uniform[0,1); mean ≈ 0.5 for large n."""
    rng = np.random.default_rng(2)
    base = rng.random(N_PN)
    odors = correlated_odors(2000, rho=0.0, base=base, rng=rng)
    assert abs(float(odors.mean()) - 0.5) < 0.02


def test_correlated_odors_rho1_equals_base():
    """With rho=1, every row is exactly the shared base pattern."""
    rng = np.random.default_rng(3)
    base = rng.random(N_PN)
    odors = correlated_odors(10, rho=1.0, base=base, rng=rng)
    for i in range(odors.shape[0]):
        assert np.array_equal(odors[i], base)


def test_correlated_odors_same_seed_identical():
    """Same seed and arguments reproduce the same odor matrix."""
    base = np.random.default_rng(99).random(N_PN)
    a = correlated_odors(5, rho=0.4, base=base, rng=np.random.default_rng(42))
    b = correlated_odors(5, rho=0.4, base=base, rng=np.random.default_rng(42))
    assert np.array_equal(a, b)


def test_glomerular_odors_same_glomerulus_identical():
    """PNs that share a glomerulus receive the same Uniform[0, 1) value."""
    glomeruli = np.array(["DA1", "VP1d", "DA1", "VP1d", "DL1"])
    odors = sample_glomerular_odors(25, glomeruli, rng=np.random.default_rng(7))
    assert odors.shape == (25, 5)
    assert np.all(odors >= 0.0)
    assert np.all(odors < 1.0)
    # Sister PNs: columns 0 and 2 are DA1; columns 1 and 3 are VP1d.
    assert np.array_equal(odors[:, 0], odors[:, 2])
    assert np.array_equal(odors[:, 1], odors[:, 3])
    # Distinct glomeruli are separate draws.
    assert not np.array_equal(odors[:, 0], odors[:, 1])
    assert not np.array_equal(odors[:, 0], odors[:, 4])
    assert not np.array_equal(odors[:, 1], odors[:, 4])


def test_glomerular_odors_one_uniform_per_sorted_glomerulus():
    """Each odor draws one value per glomerulus, in sorted-label order."""
    glomeruli = np.array(["VP1d", "DA1", "VP1d"])
    odors = sample_glomerular_odors(4, glomeruli, rng=np.random.default_rng(11))
    # np.unique sorts labels: column 0 of the draw is DA1, column 1 is VP1d.
    values = np.random.default_rng(11).random((4, 2))
    expected = np.column_stack([values[:, 1], values[:, 0], values[:, 1]])
    assert np.array_equal(odors, expected)
    assert np.array_equal(odors[:, 0], odors[:, 2])


def test_glomerular_odors_same_seed_identical():
    """Same seed and glomerulus labels reproduce the same odor matrix."""
    glomeruli = np.array(["A", "B", "A"])
    a = sample_glomerular_odors(5, glomeruli, rng=np.random.default_rng(1))
    b = sample_glomerular_odors(5, glomeruli, rng=np.random.default_rng(1))
    assert np.array_equal(a, b)


def test_glomerular_odors_requires_rng():
    with pytest.raises(ValueError):
        sample_glomerular_odors(2, np.array(["DA1", "VA1d"]), rng=None)


def test_correlated_odors_higher_rho_higher_kc_overlap():
    """Mean pairwise KC-code overlap rises with odor-family correlation rho."""
    rng = np.random.default_rng(4)
    J = build_J(rng=rng)
    base = rng.random(N_PN)

    odors_low = correlated_odors(50, rho=0.25, base=base, rng=rng)
    odors_high = correlated_odors(50, rho=0.75, base=base, rng=rng)

    codes_low = encode_odors(J, odors_low)
    codes_high = encode_odors(J, odors_high)

    overlap_low = _mean_pairwise_kc_overlap(codes_low)
    overlap_high = _mean_pairwise_kc_overlap(codes_high)
    assert overlap_high > overlap_low
