"""Tests for glomerular-count printing and PN type-name cleanup."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


def _load_script(filename: str, module_name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_print_glomerulus_counts(capsys):
    """Report the number of glomeruli and the PN count of each."""
    fig9 = _load_script("fig9_glomerular_odors.py", "fig9_glomerular_odors_under_test")
    glomeruli = np.array(["VP1d", "DA1", "DA1", "VP1d", "DA1"])
    fig9.print_glomerulus_counts(glomeruli)
    out = capsys.readouterr().out
    assert "number of glomeruli: 2" in out
    assert "number of PNs: 5" in out
    assert "DA1: 3 PNs" in out
    assert "VP1d: 2 PNs" in out


def test_parse_args_defaults_match_published_sweep():
    """Empty CLI keeps the published seed/K/normalize defaults and fig9.csv."""
    fig9 = _load_script("fig9_glomerular_odors.py", "fig9_parse_args_defaults")
    args = fig9.parse_args([])
    assert args.customized is False
    assert args.seed_start == fig9.SEED_START == 0
    assert args.n_seeds == fig9.N_SEEDS == 20
    assert args.k_values == fig9.K_VALUES
    assert args.normalize == fig9.NORMALIZE_NAMES
    assert args.out == fig9.RESULTS_CSV


def test_parse_args_custom_requires_out_and_skips_defaults():
    """Any option requires --out and marks the run as customized."""
    fig9 = _load_script("fig9_glomerular_odors.py", "fig9_parse_args_custom")
    with pytest.raises(SystemExit):
        fig9.parse_args(["--n-seeds", "1"])
    args = fig9.parse_args(
        [
            "--seed-start",
            "20",
            "--n-seeds",
            "1",
            "--k-values",
            "80",
            "160",
            "--normalize",
            "degree",
            "--out",
            "results/timing_test.csv",
        ]
    )
    assert args.customized is True
    assert args.seed_start == 20
    assert args.n_seeds == 1
    assert args.k_values == [80, 160]
    assert args.normalize == ["degree"]
    assert args.out == Path("results/timing_test.csv")
    assert args.out != fig9.RESULTS_CSV


def test_pn_type_name_skips_missing_and_strips():
    fetch = _load_script("fetch_hemibrain_pn_kc.py", "fetch_hemibrain_pn_kc_under_test")
    assert fetch._pn_type_name(None) is None
    assert fetch._pn_type_name(float("nan")) is None
    assert fetch._pn_type_name("nan") is None
    assert fetch._pn_type_name("<NA>") is None
    assert fetch._pn_type_name("  DA1_lPN ") == "DA1_lPN"
