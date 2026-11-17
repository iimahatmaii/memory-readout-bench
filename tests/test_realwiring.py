"""Tests for loading real PN→KC wiring; offline, no neuPrint token needed."""

from pathlib import Path

import numpy as np
import pytest

from mrb.realwiring import drop_zero_partner_kcs, load_real_J


def _write_synthetic_npz(tmp_path: Path) -> Path:
    """Write a tiny (n_kc, n_pn) count matrix with known ids for tests."""
    # rows = KCs, columns = PNs (same orientation as build_J)
    counts = np.array(
        [
            [0.0, 2.0, 5.0],
            [1.0, 0.0, 0.0],
            [3.0, 3.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    kc_ids = np.array([101, 102, 103, 104], dtype=np.int64)
    pn_ids = np.array([201, 202, 203], dtype=np.int64)
    path = tmp_path / "hemibrain_pn_kc.npz"
    np.savez(path, counts=counts, kc_ids=kc_ids, pn_ids=pn_ids)
    return path


def test_load_real_J_shape_and_orientation(tmp_path: Path):
    path = _write_synthetic_npz(tmp_path)
    J = load_real_J(path, binarize=True, min_synapses=1)
    assert J.shape == (4, 3)  # (n_kc, n_pn)
    assert J.dtype == float


def test_load_real_J_binarize_default(tmp_path: Path):
    path = _write_synthetic_npz(tmp_path)
    J = load_real_J(path)
    expected = np.array(
        [
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    assert np.array_equal(J, expected)
    assert set(np.unique(J)).issubset({0.0, 1.0})


def test_load_real_J_min_synapses_threshold(tmp_path: Path):
    path = _write_synthetic_npz(tmp_path)
    J = load_real_J(path, binarize=True, min_synapses=3)
    # Only edges with count >= 3 survive: (0,2)=5, (2,0)=3, (2,1)=3
    expected = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    assert np.array_equal(J, expected)


def test_load_real_J_counts_when_not_binarized(tmp_path: Path):
    path = _write_synthetic_npz(tmp_path)
    J = load_real_J(path, binarize=False, min_synapses=2)
    expected = np.array(
        [
            [0.0, 2.0, 5.0],
            [0.0, 0.0, 0.0],  # 1 < min_synapses
            [3.0, 3.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    assert np.array_equal(J, expected)


def test_load_real_J_missing_counts_key(tmp_path: Path):
    path = tmp_path / "bad.npz"
    np.savez(path, kc_ids=np.array([1]), pn_ids=np.array([2]))
    with pytest.raises(KeyError):
        load_real_J(path)


def test_drop_zero_partner_kcs_removes_empty_rows(tmp_path: Path):
    path = _write_synthetic_npz(tmp_path)
    J = load_real_J(path, binarize=True, min_synapses=1)
    J_kept = drop_zero_partner_kcs(J)
    # Synthetic matrix has one all-zero KC row (index 3).
    assert J_kept.shape == (3, 3)
    assert np.all(J_kept.sum(axis=1) > 0)


def test_drop_zero_partner_kcs_after_threshold(tmp_path: Path):
    path = _write_synthetic_npz(tmp_path)
    J = load_real_J(path, binarize=True, min_synapses=3)
    J_kept = drop_zero_partner_kcs(J)
    # Rows 1 and 3 are empty after threshold 3.
    assert J_kept.shape == (2, 3)
    assert np.array_equal(
        J_kept,
        np.array(
            [
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
            ]
        ),
    )
