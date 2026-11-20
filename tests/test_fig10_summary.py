"""Tests for the Figure 10 summary statistics."""

import importlib.util
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def _load():
    path = Path(__file__).resolve().parents[1] / "scripts" / "fig10_summary.py"
    spec = importlib.util.spec_from_file_location("fig10_summary_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_roc_auc_matches_sklearn_and_counts_ties_as_half():
    summary = _load()
    rng = np.random.default_rng(0)
    scores = rng.random(40)
    y = rng.integers(0, 2, size=40)
    # Guarantee both classes.
    y[0] = 1
    y[1] = 0
    assert abs(summary.roc_auc(y, scores) - roc_auc_score(y, scores)) < 1e-12

    # Two positives at 1 and 0, one negative at 0: the tie is half a win.
    tied = summary.roc_auc(np.array([1, 1, 0]), np.array([1.0, 0.0, 0.0]))
    assert abs(tied - 0.75) < 1e-12


def test_mean_t_interval_zero_spread_is_the_mean():
    summary = _load()
    mean, low, high = summary.mean_t_interval(np.array([0.5, 0.5, 0.5, 0.5]))
    assert mean == 0.5
    assert abs(low - 0.5) < 1e-12
    assert abs(high - 0.5) < 1e-12


def test_spearman_perfect_and_constant():
    summary = _load()
    assert summary.spearman_r(np.array([0.1, 0.2, 0.4]), np.array([0.2, 0.5, 0.9])) == 1.0
    assert np.isnan(summary.spearman_r(np.array([0.5, 0.5, 0.5]), np.array([0.1, 0.2, 0.3])))


def test_summarize_separates_seeds_and_pools_distractors_by_channel():
    """One easy channel and one harder channel, two seeds, one memory load."""
    summary = _load()
    # seed, K, kind, true_channel, pred_channel, score
    rows = [
        (0, 10, "trained", 0, 0, 0.05),
        (0, 10, "distractor", -1, 0, 0.0),
        (1, 10, "trained", 1, 1, 1.0),
        (1, 10, "distractor", -1, 0, 0.1),
    ]
    names = np.array(["low", "high"])
    coverage = np.array([0.1, 0.9])
    summary_rows, channel_rows = summary.summarize(rows, names, coverage)

    assert [r["seed"] for r in summary_rows] == [0, 1]
    assert all(r["conditioned_auc"] == 1.0 for r in summary_rows)
    assert summary_rows[0]["channel_id_accuracy"] == 1.0

    by_name = {r["mbon_type"]: r for r in channel_rows}
    # Channel 0 score 0.05 beats distractor 0.0 and loses to 0.1.
    assert by_name["low"]["n_trained"] == 1
    assert by_name["low"]["channel_auc"] == 0.5
    # Channel 1 score 1.0 beats both pooled distractors.
    assert by_name["high"]["channel_auc"] == 1.0
    assert abs(by_name["low"]["spearman_r"] - 1.0) < 1e-12
    assert abs(by_name["high"]["spearman_r"] - 1.0) < 1e-12
