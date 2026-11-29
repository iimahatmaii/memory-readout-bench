"""Tests for Figure 22: the weak-contact picture (no new simulation)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
MBON_NPZ = REPO / "data" / "hemibrain_kc_mbon.npz"
CHECK_CSV = REPO / "results" / "check_weak_contact_tail.csv"


def _load():
    path = REPO / "scripts" / "fig22_weak_contacts.py"
    spec = importlib.util.spec_from_file_location("fig22_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_tail_summary_counts_singles_against_lognormal() -> None:
    """A pile at 1 synapse is counted, and a smooth curve expects fewer there.

    Biologically: the summary must separate the single-synapse contacts from
    the bulk and say how many a lognormal of the same spread would give.
    """
    f = _load()
    counts = np.array([1.0] * 20 + [10.0, 12.0, 13.0, 14.0, 16.0] * 20)
    s = f.tail_summary(counts)
    assert s["contacts"] == 120
    assert s["single"] == 20
    assert s["one_to_four"] == 20
    assert s["median"] == 12.5
    assert s["expected_single"] < s["single"]


@pytest.mark.skipif(not MBON_NPZ.is_file(), reason="needs hemibrain KC→MBON data")
def test_mbon11_numbers_match_the_record() -> None:
    """MBON11 has 1,526 contacts, 202 with 1-4 synapses (README, book Ch 38).

    Biologically: the figure must describe the same output neuron and the
    same starting sizes the Figure 19c decoder used.
    """
    f = _load()
    s = f.tail_summary(f.mbon11_counts())
    assert s["contacts"] == 1526
    assert s["one_to_four"] == 202
    assert s["median"] == 13.0
    assert s["single"] == 81
    assert s["expected_single"] < 20


@pytest.mark.skipif(not CHECK_CSV.is_file(), reason="needs the weak-contact check CSV")
def test_check_cells_reproduce_the_logged_result() -> None:
    """2 of 10 flies at a 60% shrink with real sizes, 10 of 10 with smooth ones.

    Biologically: the re-plotted numbers must equal the logged check, and the
    fitted step with real sizes must stay near 0.12 even when nothing is visible.
    """
    f = _load()
    cells = f.check_cells()
    real = {round(r[0], 2): r for r in cells["real"]}
    smooth = {round(r[0], 2): r for r in cells["lognormal"]}
    assert set(real) == set(smooth) == {0.0, 0.37, 0.6, 0.68, 0.9}
    assert real[0.6][2] == 2 and smooth[0.6][2] == 10
    assert all(r[3] == 10 for r in cells["real"])
    assert all(0.10 < r[1] < 0.14 for r in cells["real"])


def test_make_figure_writes_png(tmp_path: Path) -> None:
    """The figure is written from any counts and check cells without error."""
    f = _load()
    rng = np.random.default_rng(0)
    counts = np.concatenate([np.ones(30), np.round(np.exp(rng.normal(2.6, 0.4, 300)))])
    cells = {
        "real": [(0.0, 0.12, 1, 10), (0.6, 0.12, 2, 10), (0.9, 0.11, 10, 10)],
        "lognormal": [(0.0, 0.55, 1, 10), (0.6, 0.52, 10, 10), (0.9, 0.30, 10, 10)],
    }
    out = f.make_figure(counts, cells, tmp_path / "fig22.png")
    assert out.is_file() and out.stat().st_size > 10_000
