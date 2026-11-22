"""Smoke test for Figures 10–13 drawing script."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "make_figures_10_to_13.py"
RESULTS = REPO / "results"

REQUIRED = [
    "fig10_summary.csv",
    "fig10_by_channel.csv",
    "fig11_summary.csv",
    "fig11_paired.csv",
    "fig11_by_channel.csv",
    "fig12_summary.csv",
    "fig12_by_channel.csv",
    "fig13_summary.csv",
    "fig13_by_channel.csv",
]
PNGS = [
    "fig10_real_kc_mbon.png",
    "fig11_binomial_decoder.png",
    "fig12_noisy_readout.png",
    "fig13_unknown_baseline.png",
]


def test_make_figures_writes_four_pngs(tmp_path: Path):
    missing = [name for name in REQUIRED if not (RESULTS / name).is_file()]
    if missing:
        import pytest

        pytest.skip(f"missing results CSVs: {missing}")

    out_dir = tmp_path / "figures"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--out-dir",
            str(out_dir),
            "--results-dir",
            str(RESULTS),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    for name in PNGS:
        path = out_dir / name
        assert path.is_file(), name
        assert path.stat().st_size > 10_000, f"{name} too small: {path.stat().st_size}"


SCRIPT_14_16 = REPO / "scripts" / "make_figures_14_to_16.py"
REQUIRED_14_16 = [
    "fig14_summary.csv",
    "fig15_summary.csv",
    "fig16_summary.csv",
    "fig17_summary.csv",
]
PNGS_14_16 = [
    "fig14_stacking.png",
    "fig15_likelihood.png",
    "fig16_no_baseline.png",
    "fig16_eta.png",
    "fig17_visibility.png",
]


def test_make_figures_14_to_16_writes_pngs(tmp_path: Path):
    missing = [name for name in REQUIRED_14_16 if not (RESULTS / name).is_file()]
    if missing:
        import pytest

        pytest.skip(f"missing results CSVs: {missing}")

    out_dir = tmp_path / "figures"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_14_16),
            "--out-dir",
            str(out_dir),
            "--results-dir",
            str(RESULTS),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    for name in PNGS_14_16:
        path = out_dir / name
        assert path.is_file(), name
        assert path.stat().st_size > 10_000, f"{name} too small: {path.stat().st_size}"
