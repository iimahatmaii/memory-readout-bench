"""Tests for scripts/fly_power.py (fly counts for Experiment 01)."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fly_power.py"
_spec = importlib.util.spec_from_file_location("fly_power", SCRIPT)
fly_power = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fly_power)


def test_one_fly_can_never_be_convincing():
    # Biologically: guessing names one fly's odor 1 time in 32, far above 0.001.
    assert fly_power.critical_count(1) is None
    assert fly_power.min_accuracy(1) is None


def test_two_correct_of_two_clears_the_bar():
    # Guessing names both of two flies with probability 1/1024, below 0.001.
    assert fly_power.critical_count(2) == 2
    assert fly_power.min_accuracy(2) == pytest.approx(0.8 ** 0.5, abs=1e-6)


def test_readme_fly_counts():
    assert fly_power.min_flies(0.91) == 2
    assert fly_power.min_flies(0.81) == 4
    assert fly_power.min_flies(0.63) == 6
    assert fly_power.min_flies(0.33) == 19


def test_adding_a_fly_can_lower_power():
    # Three flies need 3 of 3 correct, so at 91% accuracy they do worse than two.
    assert fly_power.power(3, 0.91) < fly_power.power(2, 0.91)


def test_power_at_chance_stays_below_alpha():
    # A decoder that only guesses must clear the bar less than 0.1% of the time.
    for n in (2, 4, 6, 10, 19):
        assert fly_power.power(n, 1.0 / 32.0) < 0.001
