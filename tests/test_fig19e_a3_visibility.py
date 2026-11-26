"""Tests for Figure 19e: Figure 19c's design with the memory in α3 (MBON14)."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
MBON_NPZ = REPO / "data" / "hemibrain_kc_mbon.npz"


def _load(name: str):
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(not MBON_NPZ.is_file(), reason="needs hemibrain KC→MBON data")
def test_routings_hit_the_right_compartments() -> None:
    """α3 is MBON14, α2sc is MBON18, γ1pedc is MBON11, by hemibrain compartment.

    Biologically: the 24-hour aversive trace is read through MBON-α3; the
    channel must be found by name and confirmed by its dendritic compartment.
    """
    f19e = _load("fig19e_a3_visibility")
    f19b = f19e.fig19c().fig19b()
    names, compartments, _ppl1, mbon11 = f19b.mbon_channel_table(MBON_NPZ)
    a3 = f19e.channel_for_routing("a3", names, compartments)
    a2sc = f19e.channel_for_routing("a2sc", names, compartments)
    y1 = f19e.channel_for_routing("y1pedc", names, compartments)
    assert str(names[a3]) == "MBON14" and compartments[a3] == ["a3"]
    assert str(names[a2sc]) == "MBON18" and compartments[a2sc] == ["a2"]
    assert y1 == mbon11
    assert len({a3, a2sc, y1}) == 3


def test_channel_lookup_rejects_wrong_compartment_and_unknown_routing() -> None:
    """A type whose compartments do not match is refused, not silently used."""
    f19e = _load("fig19e_a3_visibility")
    names = np.array(["MBON11", "MBON14", "MBON18"])
    good = [["y1", "pedc"], ["a3"], ["a2"]]
    assert f19e.channel_for_routing("a3", names, good) == 1
    bad = [["y1", "pedc"], ["a2"], ["a2"]]
    with pytest.raises(ValueError):
        f19e.channel_for_routing("a3", names, bad)
    with pytest.raises(ValueError):
        f19e.channel_for_routing("b2", names, good)
    with pytest.raises(ValueError):
        f19e.channel_for_routing("a3", np.array(["MBON11", "MBON18"]), None)


def test_grid_is_figure_19c() -> None:
    """Same flies, loads, depression strengths, visibilities and decoders."""
    f19e = _load("fig19e_a3_visibility")
    f19c = f19e.fig19c()
    assert f19c.ETAS == (0.6, 0.9)
    assert f19c.VISIBILITIES == (0.5, 0.75, 1.0)
    assert f19c.K_VALUES == (1, 160)
    assert f19c.SEED_START == 6000 and f19c.N_SEEDS == 96
    assert f19e.expected_n_rows() == 18
    args = f19e.parse_args([])
    assert args.routing == "a3"
    assert args.trials_out == REPO / "results" / "fig19e_trials_a3.csv"
    assert f19e.parse_args(["--routing", "a2sc"]).trials_out.name == (
        "fig19e_trials_a2sc.csv"
    )
    for seed, K in f19e.IDENTITY_JOBS:
        assert 6000 <= seed < 6096 and K in (1, 160)


def _row(seed, K, eta, v, routing, decoder, credit, rank=1, r_hat=""):
    return {
        "seed": str(seed), "K": str(K), "eta": str(eta), "v": str(v),
        "routing": routing, "decoder": decoder, "trained_odor": "odor",
        "trained_channel": "MBON11", "correct_credit": str(credit),
        "rank": str(rank), "r_hat": str(r_hat),
    }


def test_compare_identity_flags_differences() -> None:
    """The identity check passes on equal rows and catches any change."""
    f19e = _load("fig19e_a3_visibility")
    ref = [
        _row(6000, 1, 0.6, 0.5, "y1pedc", "model_b0", 1.0, 1, 0.7),
        _row(6000, 1, 0.6, 0.5, "y1pedc", "binomial", 1.0, 1, ""),
        _row(6000, 1, 0.6, 0.5, "any", "binomial", 0.0, 5, ""),
    ]
    new = [
        {**_row(6000, 1, 0.6, 0.5, "y1pedc", "model_b0", 1.0, 1, 0.7),
         "r_hat": 0.7},
        {**_row(6000, 1, 0.6, 0.5, "y1pedc", "binomial", 1.0, 1, ""),
         "r_hat": ""},
    ]
    assert f19e.compare_identity(new, ref) == []
    changed = [dict(new[0], rank=2), new[1]]
    assert any("rank" in p for p in f19e.compare_identity(changed, ref))
    changed = [dict(new[0], r_hat=0.71), new[1]]
    assert any("r_hat" in p for p in f19e.compare_identity(changed, ref))
    missing = [dict(new[0], seed=6001)]
    assert any("missing" in p for p in f19e.compare_identity(missing, ref))


def test_resume_counts_rows_per_routing(tmp_path: Path) -> None:
    """A fly is complete only with all 18 rows for this routing."""
    f19e = _load("fig19e_a3_visibility")
    f19c = f19e.fig19c()
    path = tmp_path / "trials.csv"
    rows = []
    for eta in f19c.ETAS:
        for v in f19c.VISIBILITIES:
            for dec in f19c.DECODERS:
                rows.append(_row(6000, 1, eta, v, "a3", dec, 1.0))
    rows += [_row(6001, 1, 0.6, 0.5, "a3", "binomial", 1.0)]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=f19c.TRIAL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    assert f19e.load_complete_seed_k(path, "a3", [1, 160]) == {(6000, 1)}
    assert f19e.load_complete_seed_k(path, "a2sc", [1, 160]) == set()
    assert f19e.load_complete_seed_k(path, "a3", [160]) == set()


def test_summary_cells_and_paired_contrasts(tmp_path: Path) -> None:
    """Summary reports shrink, true step, median fitted step; contrasts pair flies."""
    s = _load("fig19e_summary")
    rows = []
    for seed, a3, y1 in ((6000, 1.0, 1.0), (6001, 1.0, 0.0), (6002, 0.0, 0.0)):
        rows.append(_row(seed, 1, 0.6, 1.0, "a3", "model_prior_fit", a3, 1, 0.4))
        rows.append(_row(seed, 1, 0.6, 1.0, "y1pedc", "model_prior_fit", y1, 1, 0.12))
    summary = s.summarize(rows)
    a3 = [r for r in summary if r["routing"] == "a3"][0]
    assert a3["visible_shrink"] == pytest.approx(0.6)
    assert a3["true_step"] == pytest.approx(0.4)
    assert a3["median_r_hat"] == pytest.approx(0.4)
    assert a3["p_correct"] == pytest.approx(2.0 / 3.0)
    assert a3["min_flies_80pct_power"] != ""
    con = s.contrasts(rows)
    assert len(con) == 1
    assert con[0]["contrast"] == "a3-y1pedc"
    assert con[0]["n_flies"] == 3
    assert con[0]["mean_diff"] == pytest.approx(1.0 / 3.0)


def test_load_all_needs_a3_and_takes_only_reference_routings(tmp_path: Path) -> None:
    """Without the α3 file the summary stops; Figure 19c contributes γ1pedc and any."""
    s = _load("fig19e_summary")
    ref = tmp_path / "fig19c_trials.csv"
    fields = list(_row(0, 1, 0.6, 1.0, "a3", "binomial", 1.0).keys())
    with ref.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(_row(6000, 1, 0.6, 1.0, "y1pedc", "binomial", 1.0))
        writer.writerow(_row(6000, 1, 0.6, 1.0, "any", "binomial", 0.0))
    with pytest.raises(FileNotFoundError):
        s.load_all(tmp_path, ref)
    with (tmp_path / "fig19e_trials_a3.csv").open("w", newline="", encoding="utf-8") as h:
        writer = csv.DictWriter(h, fieldnames=fields)
        writer.writeheader()
        writer.writerow(_row(6000, 1, 0.6, 1.0, "a3", "binomial", 1.0))
    rows = s.load_all(tmp_path, ref)
    assert sorted(r["routing"] for r in rows) == ["a3", "any", "y1pedc"]
