"""Tests for the paired real-minus-null AUC summary."""

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest


def _load_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "paired_real_vs_null.py"
    spec = importlib.util.spec_from_file_location("paired_real_vs_null_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _row(wiring, normalize, K, seed, auc):
    return {
        "wiring": wiring,
        "normalize": normalize,
        "K": K,
        "seed": seed,
        "conditioned_auc": auc,
    }


def test_paired_differences_subtract_real_minus_null_in_seed_order():
    """Pair on seed index: real AUC minus degree-matched AUC, seeds sorted."""
    mod = _load_script()
    rows = [
        _row("degree_matched", "none", 40, 10, 0.1),
        _row("real_min3", "none", 40, 2, 0.5),
        _row("real_min3", "none", 40, 10, 0.3),
        _row("degree_matched", "none", 40, 2, 0.4),
        _row("real_min3", "degree", 40, 2, 0.9),
        _row("degree_matched", "degree", 40, 2, 0.8),
    ]
    diffs = mod.paired_differences(rows, "none", 40)
    assert np.allclose(diffs, [0.1, 0.2])


def test_paired_differences_reject_unmatched_or_duplicate_seeds():
    """A missing or repeated animal cannot be paired."""
    mod = _load_script()
    missing = [
        _row("real_min3", "none", 40, 0, 0.5),
        _row("real_min3", "none", 40, 1, 0.6),
        _row("degree_matched", "none", 40, 0, 0.4),
    ]
    with pytest.raises(ValueError, match="seeds do not match"):
        mod.paired_differences(missing, "none", 40)

    duplicate = [
        _row("real_min3", "none", 40, 0, 0.5),
        _row("real_min3", "none", 40, 0, 0.6),
        _row("degree_matched", "none", 40, 0, 0.4),
    ]
    with pytest.raises(ValueError, match="duplicate seed"):
        mod.paired_differences(duplicate, "none", 40)


def test_t_interval_uses_sample_se_and_n_minus_1():
    """Interval is mean ± t_0.975,n-1 * (sample SD / sqrt(n)), not a z interval."""
    mod = _load_script()
    diffs = np.array([0.1, 0.2, 0.0, -0.1])
    out = mod.mean_se_t_interval(diffs)
    se = float(np.std(diffs, ddof=1) / np.sqrt(4))
    # scipy.stats.t.ppf(0.975, df=3). A normal 0.975 critical value is ~1.96.
    tcrit = 3.1824463052837078
    assert out["n"] == 4
    assert out["df"] == 3
    assert out["mean_diff"] == pytest.approx(0.05)
    assert out["se"] == pytest.approx(se)
    assert out["ci_low"] == pytest.approx(0.05 - tcrit * se)
    assert out["ci_high"] == pytest.approx(0.05 + tcrit * se)
    z = 1.959963984540054
    assert abs(out["ci_low"] - (0.05 - z * se)) > 1e-3

    flat = np.array([0.2, 0.2, 0.2])
    flat_out = mod.mean_se_t_interval(flat)
    assert flat_out["se"] == pytest.approx(0.0)
    assert flat_out["ci_low"] == pytest.approx(0.2)
    assert flat_out["ci_high"] == pytest.approx(0.2)

    with pytest.raises(ValueError, match="at least 2"):
        mod.mean_se_t_interval(np.array([0.4]))


def test_summarize_keeps_requested_k_and_normalize_order():
    """Only K in {40, 80, 160, 320, 640}, normalization order none, degree, zscore."""
    mod = _load_script()
    rows = []
    for normalize in ("zscore", "none", "degree"):
        for K in (1, 40, 80):
            for seed in (0, 1):
                rows.append(_row("real_min3", normalize, K, seed, 0.6))
                rows.append(_row("degree_matched", normalize, K, seed, 0.5))
    summaries = mod.summarize_paired(rows, source="toy.csv", k_values=[40, 80])
    assert [(s["normalize"], s["K"]) for s in summaries] == [
        ("none", 40),
        ("none", 80),
        ("degree", 40),
        ("degree", 80),
        ("zscore", 40),
        ("zscore", 80),
    ]
    assert all(s["mean_diff"] == pytest.approx(0.1) for s in summaries)
    assert all(s["source"] == "toy.csv" for s in summaries)


def test_save_and_format_roundtrip(tmp_path):
    """The printed table and the CSV carry the same paired summary."""
    mod = _load_script()
    rows = []
    for seed, real_auc, null_auc in ((0, 0.8, 0.5), (1, 0.4, 0.3)):
        rows.append(_row("real_min3", "none", 40, seed, real_auc))
        rows.append(_row("degree_matched", "none", 40, seed, null_auc))
    summaries = mod.summarize_paired(rows, source="toy.csv", k_values=[40])
    text = mod.format_summary_table("toy.csv", summaries)
    assert "toy.csv: real_min3 minus degree_matched" in text
    assert "0.200000" in text

    out = tmp_path / "paired.csv"
    mod.save_paired_csv(summaries, out)
    saved = list(csv.DictReader(out.open(newline="")))
    assert list(saved[0]) == mod.FIELDNAMES
    assert saved[0]["source"] == "toy.csv"
    assert int(saved[0]["K"]) == 40
    assert int(saved[0]["df"]) == 1
    assert float(saved[0]["mean_diff"]) == pytest.approx(0.2)


def test_saved_figure_csvs_match_known_paired_means():
    """Figure 8 and Figure 9 seeds reproduce two checked paired means."""
    mod = _load_script()
    fig8 = mod.summarize_paired(
        mod.load_auc_rows(mod.REPO_ROOT / "results" / "fig8.csv"),
        source="fig8.csv",
    )
    fig9 = mod.summarize_paired(
        mod.load_auc_rows(mod.REPO_ROOT / "results" / "fig9.csv"),
        source="fig9.csv",
    )
    assert len(fig8) == 15
    assert len(fig9) == 10
    assert all(row["n"] == 20 and row["df"] == 19 for row in fig8 + fig9)

    fig9_none_160 = next(
        row for row in fig9 if row["normalize"] == "none" and row["K"] == 160
    )
    assert fig9_none_160["mean_diff"] == pytest.approx(0.015684375)
    assert fig9_none_160["ci_low"] < 0.0 < fig9_none_160["ci_high"]

    fig8_z_40 = next(
        row for row in fig8 if row["normalize"] == "zscore" and row["K"] == 40
    )
    assert fig8_z_40["mean_diff"] == pytest.approx(0.0)
    assert fig8_z_40["se"] == pytest.approx(0.0)
