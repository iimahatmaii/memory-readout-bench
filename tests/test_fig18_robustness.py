"""Tests for Figure 18 KC-code mismatch, similar distractors, and identity."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
PN_NPZ = REPO / "data" / "hemibrain_pn_kc.npz"
MBON_NPZ = REPO / "data" / "hemibrain_kc_mbon.npz"
FIG16_AUC = REPO / "results" / "fig16_auc.csv"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_fig18():
    return _load_module(REPO / "scripts" / "fig18_robustness.py", "fig18_under_test")


def _load_fig13():
    return _load_module(
        REPO / "scripts" / "fig13_unknown_baseline.py", "fig13_for_fig18_test"
    )


def _binary_codes(n_odors: int, n_kc: int, n_active: int, rng: np.random.Generator) -> np.ndarray:
    """Exactly n_active ones per row."""
    codes = np.zeros((n_odors, n_kc), dtype=float)
    for i in range(n_odors):
        idx = rng.choice(n_kc, size=n_active, replace=False)
        codes[i, idx] = 1.0
    return codes


def test_eps_zero_returns_codes_unchanged():
    fig18 = _load_fig18()
    rng = np.random.default_rng(0)
    n_active = 20
    codes = _binary_codes(6, 40, n_active, rng)
    swaps = fig18.sample_nested_swaps(codes, np.random.default_rng(1))
    out = fig18.apply_code_mismatch(codes, swaps, 0.0, n_active)
    assert np.array_equal(out, codes)


def test_mismatch_is_nested_across_eps():
    fig18 = _load_fig18()
    rng = np.random.default_rng(2)
    n_active = 20
    codes = _binary_codes(5, 50, n_active, rng)
    swaps = fig18.sample_nested_swaps(codes, np.random.default_rng(3))
    c05 = fig18.apply_code_mismatch(codes, swaps, 0.05, n_active)
    c10 = fig18.apply_code_mismatch(codes, swaps, 0.10, n_active)
    c20 = fig18.apply_code_mismatch(codes, swaps, 0.20, n_active)
    lost_05 = (codes > 0.0) & (c05 == 0.0)
    lost_10 = (codes > 0.0) & (c10 == 0.0)
    lost_20 = (codes > 0.0) & (c20 == 0.0)
    gained_05 = (codes == 0.0) & (c05 > 0.0)
    gained_10 = (codes == 0.0) & (c10 > 0.0)
    gained_20 = (codes == 0.0) & (c20 > 0.0)
    assert np.all(lost_05 <= lost_10) and np.all(lost_10 <= lost_20)
    assert np.all(gained_05 <= gained_10) and np.all(gained_10 <= gained_20)


def test_perturbed_codes_keep_n_active_and_swap_count():
    fig18 = _load_fig18()
    rng = np.random.default_rng(4)
    n_active = 20
    codes = _binary_codes(8, 60, n_active, rng)
    swaps = fig18.sample_nested_swaps(codes, np.random.default_rng(5))
    for eps in (0.0, 0.05, 0.10, 0.20):
        out = fig18.apply_code_mismatch(codes, swaps, eps, n_active)
        n_swap = int(round(eps * n_active))
        assert np.allclose(out.sum(axis=1), n_active)
        changed = np.sum(out != codes, axis=1)
        assert np.all(changed == 2 * n_swap)


def test_mismatch_and_calibration_streams_independent_of_fig12_and_fig13():
    """No Figure 18 purpose-tag stream may reuse a microscope or baseline stream."""
    fig18 = _load_fig18()
    fig13 = _load_fig13()
    fig12 = fig13.fig12()
    assert fig18.MISMATCH_STREAM == 1801
    assert fig18.CALIBRATION_STREAM == 1802
    for seed in (4000, 4001, 5000):
        for K in (80, 640):
            for c in range(len(fig12.CONDITIONS)):
                z_m = fig12.measurement_rng(seed, K, c).standard_normal(5000)
                z_cal = fig18.calibration_rng().standard_normal(5000)
                z_mis = fig18.mismatch_rng(seed, K).standard_normal(5000)
                for z_extra, name in ((z_cal, "calibration"), (z_mis, "mismatch")):
                    assert not np.allclose(z_extra, z_m), name
                    assert abs(np.corrcoef(z_extra, z_m)[0, 1]) < 0.1, name
            for b in range(len(fig13.BASELINES)):
                z_b = fig13.baseline_rng(seed, K, b).standard_normal(5000)
                z_cal = fig18.calibration_rng().standard_normal(5000)
                z_mis = fig18.mismatch_rng(seed, K).standard_normal(5000)
                for z_extra, name in ((z_cal, "calibration"), (z_mis, "mismatch")):
                    assert not np.allclose(z_extra, z_b), name
                    assert abs(np.corrcoef(z_extra, z_b)[0, 1]) < 0.1, name


def test_rho_zero_reproduces_random_distractors():
    fig18 = _load_fig18()
    rng = np.random.default_rng(6)
    trained = rng.random((7, 11))
    random_d = rng.random((7, 11))
    blended = fig18.blend_paired_distractors(trained, random_d, 0.0)
    assert np.array_equal(blended, random_d)


@pytest.fixture(scope="module")
def hemibrain():
    """Load hemibrain wiring and Figure 16 firing probabilities once."""
    if not PN_NPZ.is_file() or not MBON_NPZ.is_file():
        pytest.skip("hemibrain data files missing")
    fig18 = _load_fig18()
    J, W0, glomeruli, p_kc = fig18.load_circuit(fig18.NORMALIZE_DEGREE)
    return fig18, J, W0, glomeruli, p_kc


@pytest.mark.skipif(not FIG16_AUC.is_file(), reason="fig16_auc.csv missing")
def test_identity_against_fig16_seed4000(hemibrain):
    fig18, J, W0, glomeruli, p_kc = hemibrain
    fig18.run_identity(J, W0, glomeruli, fig18.NORMALIZE_DEGREE, p_kc, FIG16_AUC)


def test_prior_reuse_matches_fresh_fit(hemibrain):
    """Fitted prior parameters do not depend on the candidate KC catalog."""
    fig18, J, W0, glomeruli, p_kc = hemibrain
    if not PN_NPZ.is_file() or not MBON_NPZ.is_file():
        pytest.skip("hemibrain data files missing")
    n_active = fig18.n_active_kcs(int(J.shape[0]), fig18.F)
    trained_w, _trained, _ch, _dist, _cand, k_true = fig18.train_seed_k(
        J, W0, glomeruli, 4000, 80, fig18.NORMALIZE_DEGREE, n_active
    )
    swaps = fig18.sample_nested_swaps(k_true, fig18.mismatch_rng(4000, 80))
    k_eps = fig18.apply_code_mismatch(k_true, swaps, 0.05, n_active)
    connected = np.asarray(W0, dtype=float) > 0.0
    for obs in fig18.OBS_NAMES:
        observed = fig18.fig15().observe(obs, trained_w, W0, fig18.ETA, 4000, 80)
        _scores0, _pred0, info = fig18.fit_unknown_prior(
            observed, connected, k_true, obs, p_kc, fig18.LLR_FLOOR
        )
        reused, _pred_r = fig18.score_unknown_fixed(
            observed, connected, k_eps, obs, p_kc, fig18.LLR_FLOOR, info
        )
        fresh, _pred_f, _info_f = fig18.fit_unknown_prior(
            observed, connected, k_eps, obs, p_kc, fig18.LLR_FLOOR
        )
        assert np.allclose(reused, fresh, rtol=0.0, atol=1e-9)
