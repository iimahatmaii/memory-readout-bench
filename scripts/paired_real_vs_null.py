"""Paired real-minus-null conditioned AUC from saved Figure 8 and Figure 9 CSVs.

No new simulations. For each file, each KC input-normalization mode, and each
K in {40, 80, 160, 320, 640}, pair seeds and summarize real hemibrain wiring
minus the degree-matched null: mean, standard error, and a 95% Student-t
interval with n-1 degrees of freedom.

Reads results/fig8.csv and results/fig9.csv. Writes results/paired_real_vs_null.csv.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

# Memory loads at which the two wirings are compared. Lower K values stay
# near a ceiling, so they are not in this table.
K_VALUES = [40, 80, 160, 320, 640]

WIRING_REAL = "real_min3"
WIRING_NULL = "degree_matched"

# Printed and saved in the order used by the figure scripts.
NORMALIZE_ORDER = ("none", "degree", "zscore")

REQUIRED_COLUMNS = ("wiring", "normalize", "K", "seed", "conditioned_auc")

FIELDNAMES = [
    "source",
    "normalize",
    "K",
    "n",
    "df",
    "mean_diff",
    "se",
    "ci_low",
    "ci_high",
]

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_CSVS = [
    REPO_ROOT / "results" / "fig8.csv",
    REPO_ROOT / "results" / "fig9.csv",
]
RESULTS_CSV = REPO_ROOT / "results" / "paired_real_vs_null.csv"


def load_auc_rows(path: Path) -> list[dict[str, str]]:
    """Read per-seed conditioned AUC rows from a saved figure CSV.

    Biologically, each row is one simulated animal: real hemibrain PN→KC
    wiring or a degree-matched random wiring, one KC input normalization,
    a memory count K, and how well the candidate-odor decoder separated
    dopamine-paired odors from distractors (conditioned ROC-AUC).

    Parameters
    ----------
    path : CSV with columns wiring, normalize, K, seed, conditioned_auc.

    Returns
    -------
    rows : one dict per animal, values still strings as stored in the file.
    """
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no header")
        missing = [c for c in REQUIRED_COLUMNS if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"{path} is missing columns {missing}")
        return list(reader)


def paired_differences(
    rows: list[dict[str, str]],
    normalize: str,
    K: int,
) -> np.ndarray:
    """Real-wiring AUC minus degree-matched AUC at the same seed index.

    Biologically, seed i was run once with fixed hemibrain PN partners and
    once with a degree-matched redraw. That redraw consumes the seed before
    odors and valences are drawn, so the two AUCs are not scores of one
    shared odor set. A positive difference means the real-wiring run at
    that seed scored a higher conditioned-odor AUC than the null run.

    Parameters
    ----------
    rows : rows from ``load_auc_rows`` (or the same keys).
    normalize : KC input normalization name, such as ``none`` or ``degree``.
    K : number of dopamine-paired odor memories.

    Returns
    -------
    differences : shape (n_seeds,), sorted by seed. Entry i is
        conditioned AUC of ``real_min3`` minus ``degree_matched``.
    """
    real: dict[int, float] = {}
    null: dict[int, float] = {}
    for row in rows:
        if row["normalize"] != normalize or int(row["K"]) != int(K):
            continue
        seed = int(row["seed"])
        auc = float(row["conditioned_auc"])
        wiring = row["wiring"]
        if wiring == WIRING_REAL:
            bucket = real
        elif wiring == WIRING_NULL:
            bucket = null
        else:
            continue
        if seed in bucket:
            raise ValueError(
                f"duplicate seed {seed} for wiring={wiring}, "
                f"normalize={normalize}, K={K}"
            )
        bucket[seed] = auc

    if not real or not null:
        raise ValueError(
            f"no real/null pair for normalize={normalize}, K={K}"
        )
    if set(real) != set(null):
        only_real = sorted(set(real) - set(null))
        only_null = sorted(set(null) - set(real))
        raise ValueError(
            f"seeds do not match for normalize={normalize}, K={K}: "
            f"only real {only_real}, only null {only_null}"
        )
    seeds = sorted(real)
    return np.array([real[s] - null[s] for s in seeds], dtype=float)


def mean_se_t_interval(differences: np.ndarray) -> dict[str, float | int]:
    """Mean paired AUC gap, its standard error, and a 95% t interval.

    Biologically, this is how far conditioned-odor AUC in the real-wiring
    runs sat above the degree-matched runs, averaged over seed indices.
    The interval uses Student's t with n-1 degrees of freedom, so a small
    set of seeds widens it. It does not require the two runs to have used
    the same odors.

    Parameters
    ----------
    differences : per-seed real-minus-null conditioned AUC.

    Returns
    -------
    summary : ``n``, ``df`` (n-1), ``mean_diff``, ``se`` (sample SD / sqrt(n)),
        ``ci_low``, and ``ci_high``. The interval is mean ± t_0.975,df * se.
    """
    diffs = np.asarray(differences, dtype=float)
    n = int(diffs.shape[0])
    if diffs.ndim != 1 or n < 2:
        raise ValueError("t interval needs at least 2 paired seeds")
    mean = float(np.mean(diffs))
    se = float(np.std(diffs, ddof=1) / np.sqrt(n))
    df = n - 1
    tcrit = float(student_t.ppf(0.975, df))
    half = tcrit * se
    return {
        "n": n,
        "df": df,
        "mean_diff": mean,
        "se": se,
        "ci_low": mean - half,
        "ci_high": mean + half,
    }


def summarize_paired(
    rows: list[dict[str, str]],
    source: str,
    k_values: list[int] | None = None,
) -> list[dict[str, float | int | str]]:
    """Paired real-minus-null summary for every normalization and requested K.

    Biologically, each returned row asks whether real hemibrain PN→KC
    partners change candidate-odor AUC relative to the degree-matched null
    at that memory load and that KC input normalization.

    Parameters
    ----------
    rows : per-seed AUC table from one figure CSV.
    source : label stored with the summary, usually the CSV file name.
    k_values : memory counts to include. Default is ``K_VALUES``.

    Returns
    -------
    summaries : one dict per (normalize, K), with keys in ``FIELDNAMES``.
    """
    if k_values is None:
        k_values = K_VALUES
    found = {row["normalize"] for row in rows}
    modes = [name for name in NORMALIZE_ORDER if name in found]
    modes.extend(sorted(found - set(modes)))
    summaries: list[dict[str, float | int | str]] = []
    for normalize in modes:
        for K in k_values:
            diffs = paired_differences(rows, normalize, K)
            stats = mean_se_t_interval(diffs)
            summaries.append(
                {
                    "source": source,
                    "normalize": normalize,
                    "K": int(K),
                    **stats,
                }
            )
    return summaries


def format_summary_table(
    source: str,
    summaries: list[dict[str, float | int | str]],
) -> str:
    """Format one text table of paired AUC gaps for a single CSV.

    Biologically, each line is the mean extra (or lost) conditioned-odor
    decodability of real wiring versus the degree-matched null, with the
    uncertainty across seeds.

    Parameters
    ----------
    source : file name printed above the table.
    summaries : rows from ``summarize_paired`` for that file only.

    Returns
    -------
    table : multiline string, one header and one row per summary.
    """
    lines = [
        f"{source}: real_min3 minus degree_matched conditioned AUC "
        "(95% t interval, df = n - 1)",
        (
            f"{'normalize':<12} {'K':>5} {'n':>4} {'mean':>12} "
            f"{'se':>12} {'ci_low':>12} {'ci_high':>12}"
        ),
    ]
    for row in summaries:
        lines.append(
            f"{row['normalize']:<12} {int(row['K']):5d} {int(row['n']):4d} "
            f"{float(row['mean_diff']):12.6f} {float(row['se']):12.6f} "
            f"{float(row['ci_low']):12.6f} {float(row['ci_high']):12.6f}"
        )
    return "\n".join(lines)


def save_paired_csv(
    summaries: list[dict[str, float | int | str]],
    path: Path = RESULTS_CSV,
) -> None:
    """Write paired AUC summaries to CSV.

    Biologically, the file stores, for each saved experiment and each
    normalization and memory load, how much real PN→KC wiring shifted
    conditioned-odor AUC relative to the degree-matched null.

    Parameters
    ----------
    summaries : concatenated rows from ``summarize_paired``.
    path : output CSV. Parent directories are created if needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in summaries:
            writer.writerow(
                {
                    "source": row["source"],
                    "normalize": row["normalize"],
                    "K": int(row["K"]),
                    "n": int(row["n"]),
                    "df": int(row["df"]),
                    "mean_diff": f"{float(row['mean_diff']):.10f}",
                    "se": f"{float(row['se']):.10f}",
                    "ci_low": f"{float(row['ci_low']):.10f}",
                    "ci_high": f"{float(row['ci_high']):.10f}",
                }
            )


def main() -> None:
    """Print one paired-AUC table per saved figure CSV and write the summary file.

    Draws no new odors or wirings. The seeds already stored in the CSVs are
    the animals being compared.
    """
    all_summaries: list[dict[str, float | int | str]] = []
    for path in SOURCE_CSVS:
        rows = load_auc_rows(path)
        summaries = summarize_paired(rows, source=path.name)
        print(format_summary_table(path.name, summaries))
        print()
        all_summaries.extend(summaries)
    save_paired_csv(all_summaries, RESULTS_CSV)
    print(f"Wrote {RESULTS_CSV}")


if __name__ == "__main__":
    main()
