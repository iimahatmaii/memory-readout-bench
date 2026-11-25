"""Fly counts for Experiment 01: how many trained flies give a convincing result.

Biologically: in the challenge's fly experiment each trained fly is decoded
once, and the decoder names its trained odor out of 32. If the decoder is
right with probability p in each fly, the number of flies named correctly is
binomial. A study is convincing when that number would be very unlikely by
guessing (one-sided exact binomial test against 1/32 at p < 0.001), and it is
well powered when that happens at least 80% of the time.

This prints, for each number of flies, the evidence bar and the smallest
per-fly accuracy that gives 80% power, and, for the accuracies quoted in the
README, the smallest number of flies that works. The test is discrete, so
adding a fly can lower the power: the smallest number that works is not a
threshold above which every larger study also works.

Usage:  python scripts/fly_power.py
"""

from __future__ import annotations

from scipy.optimize import brentq
from scipy.stats import binom

CHANCE = 1.0 / 32.0
ALPHA = 0.001
TARGET_POWER = 0.8


def critical_count(n_flies: int, chance: float = CHANCE, alpha: float = ALPHA) -> int | None:
    """Fewest correct flies out of n that guessing reaches with probability below alpha.

    Biologically: the evidence bar for "the decoder read the memory" in a study
    of n flies. None when even n correct out of n is not unlikely enough.
    """
    for c in range(n_flies + 1):
        if binom.sf(c - 1, n_flies, chance) < alpha:
            return c
    return None


def power(n_flies: int, p_correct: float, chance: float = CHANCE, alpha: float = ALPHA) -> float:
    """Probability that n flies, each named correctly with probability p, clear the bar."""
    c = critical_count(n_flies, chance, alpha)
    if c is None:
        return 0.0
    return float(binom.sf(c - 1, n_flies, p_correct))


def min_flies(p_correct: float, target: float = TARGET_POWER, max_flies: int = 200) -> int | None:
    """Smallest number of flies whose power reaches the target at this per-fly accuracy."""
    for n in range(1, max_flies + 1):
        if power(n, p_correct) >= target:
            return n
    return None


def min_accuracy(n_flies: int, target: float = TARGET_POWER) -> float | None:
    """Smallest per-fly accuracy at which n flies reach the target power."""
    if critical_count(n_flies) is None:
        return None
    return float(brentq(lambda p: power(n_flies, p) - target, 1e-9, 1.0 - 1e-12))


def main() -> None:
    print("flies | correct flies needed | smallest accuracy for 80% power")
    for n in range(1, 21):
        c = critical_count(n)
        p = min_accuracy(n)
        bar = "-" if c is None else str(c)
        acc = "-" if p is None else f"{p:.3f}"
        print(f"{n:5d} | {bar:>20} | {acc:>8}")
    print()
    print("accuracy -> smallest number of flies with 80% power")
    for p in (0.95, 0.91, 0.81, 0.77, 0.69, 0.63, 0.58, 0.51, 0.40, 0.33):
        print(f"  {p:.2f} -> {min_flies(p)}")


if __name__ == "__main__":
    main()
