"""Tests for the EM measurement / weight-degradation model."""

import numpy as np

from mrb.measurement import degrade, degrade_binary


def test_degrade_identity_when_all_params_zero():
    rng = np.random.default_rng(0)
    W = rng.random((2, 50))
    W_obs = degrade(W, rng=np.random.default_rng(1), dropout=0.0, sigma=0.0, floor=0.0)
    assert np.array_equal(W_obs, W)


def test_degrade_does_not_mutate_input():
    rng = np.random.default_rng(0)
    W = rng.uniform(0.01, 0.5, size=(2, 100))
    W_copy = W.copy()
    _ = degrade(W, rng=rng, dropout=0.3, sigma=0.5, floor=0.1)
    assert np.array_equal(W, W_copy)


def test_degrade_same_seed_identical_output():
    W = np.random.default_rng(0).uniform(0.01, 0.5, size=(2, 200))
    out_a = degrade(W, rng=np.random.default_rng(7), dropout=0.2, sigma=0.4, floor=0.05)
    out_b = degrade(W, rng=np.random.default_rng(7), dropout=0.2, sigma=0.4, floor=0.05)
    assert np.array_equal(out_a, out_b)


def test_degrade_floor_enforces_minimum():
    rng = np.random.default_rng(1)
    W = rng.uniform(0.0, 0.1, size=(2, 500))  # many entries below 0.2
    W_obs = degrade(W, rng=rng, floor=0.2)
    assert W_obs.min() >= 0.2


def test_degrade_dropout_fraction_near_half():
    # Start with no 1.0 entries so the fraction at 1.0 is exactly the dropout rate.
    W = np.full((2, 5000), 0.5)
    W_obs = degrade(W, rng=np.random.default_rng(2), dropout=0.5)
    frac_ones = float(np.mean(W_obs == 1.0))
    assert abs(frac_ones - 0.5) < 0.03


def test_degrade_binary_values_are_ratio_or_one_when_noise_off():
    ratio = 0.224
    W = np.array([[1.0, 0.2, 1.0, 0.04], [0.2, 1.0, 0.04, 1.0]])
    W_obs = degrade_binary(
        W, rng=np.random.default_rng(0), sigma=0.0, ratio=ratio, dropout=0.0
    )
    unique = set(np.unique(W_obs).tolist())
    assert unique <= {ratio, 1.0}
    assert np.all(W_obs[W < 1.0] == ratio)
    assert np.all(W_obs[W == 1.0] == 1.0)


def test_degrade_binary_does_not_mutate_input():
    rng = np.random.default_rng(0)
    W = rng.choice([1.0, 0.2, 0.04], size=(2, 100))
    W_copy = W.copy()
    _ = degrade_binary(W, rng=rng, sigma=0.52, ratio=0.224, dropout=0.11)
    assert np.array_equal(W, W_copy)


def test_degrade_binary_same_seed_identical_output():
    W = np.random.default_rng(0).choice([1.0, 0.2, 0.04], size=(2, 200))
    out_a = degrade_binary(
        W, rng=np.random.default_rng(7), sigma=0.52, ratio=0.224, dropout=0.11
    )
    out_b = degrade_binary(
        W, rng=np.random.default_rng(7), sigma=0.52, ratio=0.224, dropout=0.11
    )
    assert np.array_equal(out_a, out_b)


def test_degrade_binary_dropout_fraction_near_half():
    # All depressed so after binarization every entry is ratio; fraction at 1.0
    # then equals the dropout rate when sigma=0.
    W = np.full((2, 5000), 0.2)
    W_obs = degrade_binary(
        W, rng=np.random.default_rng(2), sigma=0.0, ratio=0.224, dropout=0.5
    )
    frac_ones = float(np.mean(W_obs == 1.0))
    assert abs(frac_ones - 0.5) < 0.03
