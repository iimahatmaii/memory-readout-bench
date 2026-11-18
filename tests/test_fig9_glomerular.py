"""Tests for glomerular-count printing and PN type-name cleanup."""

import importlib.util
from pathlib import Path

import numpy as np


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


def test_pn_type_name_skips_missing_and_strips():
    fetch = _load_script("fetch_hemibrain_pn_kc.py", "fetch_hemibrain_pn_kc_under_test")
    assert fetch._pn_type_name(None) is None
    assert fetch._pn_type_name(float("nan")) is None
    assert fetch._pn_type_name("nan") is None
    assert fetch._pn_type_name("<NA>") is None
    assert fetch._pn_type_name("  DA1_lPN ") == "DA1_lPN"
