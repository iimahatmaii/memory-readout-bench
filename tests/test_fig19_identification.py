"""Tests for Figure 19a 1-of-32 identification scoring."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
PN_NPZ = REPO / "data" / "hemibrain_pn_kc.npz"
MBON_NPZ = REPO / "data" / "hemibrain_kc_mbon.npz"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_fig19():
    return _load_module(
        REPO / "scripts" / "fig19_identification.py", "fig19_under_test"
    )


def _load_fig19_summary():
    return _load_module(
        REPO / "scripts" / "fig19_summary.py", "fig19_summary_under_test"
    )


def _load_fig13():
    return _load_module(
        REPO / "scripts" / "fig13_unknown_baseline.py", "fig13_for_fig19_test"
    )


def _binary_codes(
    n_odors: int, n_kc: int, n_active: int, rng: np.random.Generator
) -> np.ndarray:
    """Exactly n_active ones per row."""
    codes = np.zeros((n_odors, n_kc), dtype=float)
    for i in range(n_odors):
        idx = rng.choice(n_kc, size=n_active, replace=False)
        codes[i, idx] = 1.0
    return codes


def test_panel_and_mismatch_streams_independent_of_fig12_fig13_fig18():
    """No Figure 19 purpose-tag stream may reuse a microscope, baseline, or Fig 18 stream."""
    fig19 = _load_fig19()
    fig18 = fig19.fig18()
    fig13 = _load_fig13()
    fig12 = fig13.fig12()
    assert fig19.PANEL_STREAM == 1901
    assert fig19.MISMATCH_STREAM == 1902
    for seed in (4000, 5000):
        for K in (80, 640):
            z_panel = fig19.panel_rng(seed, K).standard_normal(5000)
            z_mis = fig19.mismatch_rng(seed, K).standard_normal(5000)
            extras = [(z_panel, "panel"), (z_mis, "mismatch")]
            for c in range(len(fig12.CONDITIONS)):
                z_m = fig12.measurement_rng(seed, K, c).standard_normal(5000)
                for z_extra, name in extras:
                    assert not np.allclose(z_extra, z_m), name
                    assert abs(np.corrcoef(z_extra, z_m)[0, 1]) < 0.1, name
            for b in range(len(fig13.BASELINES)):
                z_b = fig13.baseline_rng(seed, K, b).standard_normal(5000)
                for z_extra, name in extras:
                    assert not np.allclose(z_extra, z_b), name
                    assert abs(np.corrcoef(z_extra, z_b)[0, 1]) < 0.1, name
            z_fig18_mis = fig18.mismatch_rng(seed, K).standard_normal(5000)
            z_cal = fig18.calibration_rng().standard_normal(5000)
            for z_other, other_name in (
                (z_fig18_mis, "fig18_mismatch"),
                (z_cal, "fig18_calibration"),
            ):
                for z_extra, name in extras:
                    assert not np.allclose(z_extra, z_other), f"{name} vs {other_name}"
                    assert abs(np.corrcoef(z_extra, z_other)[0, 1]) < 0.1, (
                        f"{name} vs {other_name}"
                    )


def test_identification_bits_endpoints():
    fig19 = _load_fig19()
    assert fig19.identification_bits(1.0) == pytest.approx(5.0, abs=1e-12)
    assert fig19.identification_bits(1.0 / 32.0) == pytest.approx(0.0, abs=1e-12)
    bits_zero = fig19.identification_bits(0.0)
    assert np.isfinite(bits_zero)
    expected_zero = float(np.log2(32.0) + np.log2(1.0 / 31.0))
    assert bits_zero == pytest.approx(expected_zero, abs=1e-12)


def test_identification_tie_credit():
    fig19 = _load_fig19()
    unique = np.array([3.0, 1.0, 2.0, 0.5])
    credit, rank = fig19.identification_credit(unique, 0)
    assert credit == 1.0 and rank == 1

    tied = np.array([5.0, 5.0, 1.0, 5.0])
    credit, rank = fig19.identification_credit(tied, 0)
    assert credit == pytest.approx(1.0 / 3.0) and rank == 1

    beaten = np.array([2.0, 3.0, 1.0, 0.0])
    credit, rank = fig19.identification_credit(beaten, 0)
    assert credit == 0.0 and rank == 2


def test_eps_zero_leaves_identification_codes_unchanged():
    fig19 = _load_fig19()
    fig18 = fig19.fig18()
    rng = np.random.default_rng(0)
    n_active = 20
    K = 5
    codes = _binary_codes(K + fig19.N_PANEL, 40, n_active, rng)
    swaps = fig18.sample_nested_swaps(codes, np.random.default_rng(1))
    out = fig18.apply_code_mismatch(codes, swaps, 0.0, n_active)
    assert np.array_equal(out, codes)


def test_flies_for_p001_perfect_and_chance():
    summary = _load_fig19_summary()
    assert summary.flies_for_p001(1.0) == 2
    assert summary.flies_for_p001(1.0 / 32.0) is None
    perfect = summary.summarize(
        [
            {
                "K": "1",
                "obs": "continuous_s0",
                "eps": "0.00",
                "decoder": "fractional",
                "correct_credit": "1.0",
                "rank": "1",
            }
        ]
    )
    assert perfect[0]["flies_for_p001"] == 2
    chance = summary.summarize(
        [
            {
                "K": "1",
                "obs": "continuous_s0",
                "eps": "0.00",
                "decoder": "fractional",
                "correct_credit": str(1.0 / 32.0),
                "rank": "1",
            }
        ]
    )
    assert chance[0]["flies_for_p001"] == ""


@pytest.fixture(scope="module")
def hemibrain():
    """Load hemibrain wiring and Figure 16 firing probabilities once."""
    if not PN_NPZ.is_file() or not MBON_NPZ.is_file():
        pytest.skip("hemibrain data files missing")
    fig19 = _load_fig19()
    f18 = fig19.fig18()
    J, W0, glomeruli, p_kc = f18.load_circuit(f18.NORMALIZE_DEGREE)
    return fig19, J, W0, glomeruli, p_kc


def test_identity_learned_scores_match_fig18(hemibrain):
    fig19, J, W0, glomeruli, p_kc = hemibrain
    fig19.check_fig18_identity(J, W0, glomeruli, fig19.fig18().NORMALIZE_DEGREE, p_kc)
