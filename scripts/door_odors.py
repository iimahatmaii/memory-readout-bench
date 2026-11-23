"""DoOR consensus glomerular responses for the Figure 19b odor panel.

Source: DoOR.data (https://github.com/ropensci/DoOR.data), commit
db323a496577c4b4a72b5c2fcd1859e07521ffb5, license CC BY-SA 4.0.
Münch & Galizia 2016, Sci Rep 6:21841.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
import urllib.request
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from mrb.circuit import F, n_active_kcs
from mrb.realwiring import (
    drop_zero_partner_kcs,
    load_pn_types,
    load_real_J,
    pn_glomeruli,
)

DOOR_COMMIT = "db323a496577c4b4a72b5c2fcd1859e07521ffb5"
DOOR_BASE_URL = (
    "https://raw.githubusercontent.com/ropensci/DoOR.data/"
    f"{DOOR_COMMIT}/data/"
)
DOOR_SHA256 = {
    "door_response_matrix.csv": (
        "bc2aa5414ff54d3a1399f5fe171e154bcadc754bcf323a3c27711a54f70848e2"
    ),
    "door_mappings.csv": (
        "1197c492e769b1b587c907c5b750ffa2507d7e6c9fe9dfcb2ee8603871e00912"
    ),
    "odor.csv": (
        "a31d1841cf90ce23ec149760a5efa38eae02de7820bb2300c3a7dba221745940"
    ),
}
REQUIRED_ODORS = ("benzaldehyde", "3-octanol", "4-methylcyclohexanol")
EXCLUDE_ODORS = ("oil", "water")
N_PANEL = 32
MIN_SYNAPSES = 3

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "door_raw"
PN_NPZ = REPO_ROOT / "data" / "hemibrain_pn_kc.npz"
PANEL_CSV = REPO_ROOT / "data" / "door_panel_32.csv"
PANEL_META_CSV = REPO_ROOT / "results" / "fig19b_panel.csv"

PANEL_HEADER_COMMENT = (
    "# DoOR consensus glomerular responses "
    "(Münch & Galizia 2016 Sci Rep 6:21841)\n"
    f"# Source: https://github.com/ropensci/DoOR.data commit {DOOR_COMMIT}\n"
    "# License: CC BY-SA 4.0\n"
    "# Values: SFR-subtracted, clipped at 0, receptors averaged within "
    "glomerulus; unmatched/NA = 0\n"
)

PANEL_META_FIELDS = [
    "name",
    "InChIKey",
    "n_measured",
    "n_na_covered",
    "n_glomeruli_positive",
    "n_kc_positive",
    "tie_at_threshold",
]


def sha256_file(path: Path) -> str:
    """Hex digest of a file, used to pin the DoOR download."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_door_file(path: Path, expected: str) -> None:
    """Refuse a DoOR file whose bytes do not match the pinned sha256.

    Biologically: the panel is a published consensus of receptor recordings.
    A changed file would silently swap which chemicals the fly is trained on.
    """
    got = sha256_file(path)
    if got != expected:
        raise ValueError(
            f"{path.name} sha256 {got} != pinned {expected}"
        )


def fetch_door(dest_dir: Path, timeout: int = 60) -> None:
    """Download the three pinned DoOR.data CSVs into dest_dir.

    Biologically: these files are the receptor-odor response atlas used to
    build real glomerular odor patterns. A hash mismatch aborts so a silent
    upstream edit cannot change the trained chemicals.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in DOOR_SHA256.items():
        dest = dest_dir / name
        url = DOOR_BASE_URL + name
        print(f"Fetching {url}", flush=True)
        with urllib.request.urlopen(url, timeout=timeout) as response:
            data = response.read()
        dest.write_bytes(data)
        verify_door_file(dest, expected)
        print(f"  wrote {dest} ({len(data)} bytes, hash ok)", flush=True)


def read_semicolon_csv(path: Path) -> list[list[str]]:
    """Read a DoOR CSV (semicolon-separated, quoted fields)."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle, delimiter=";"))


def parse_door_float(text: str) -> float:
    """DoOR numeric cell: NA is missing (not zero drive)."""
    if text in ("NA", "na", ""):
        return float("nan")
    return float(text)


def load_odor_names(odor_rows: list[list[str]]) -> dict[str, str]:
    """Map InChIKey to odor name from odor.csv.

    Biologically: DoOR indexes chemicals by InChIKey; the decoder report uses
    the common name (benzaldehyde, 3-octanol, ...). Field 0 is an unnamed
    row index, so the name is field 2 and the InChIKey is field 3.
    """
    names: dict[str, str] = {}
    for row in odor_rows[1:]:
        if len(row) < 4:
            continue
        names[row[3]] = row[2]
    return names


def receptor_glomerulus_map(
    mapping_rows: list[list[str]],
    hemibrain_gloms: Sequence[str],
    receptor_columns: Sequence[str] | None = None,
) -> dict[str, str]:
    """Response-matrix receptor -> exact hemibrain glomerulus, if any.

    Biologically: each olfactory receptor neuron type innervates one
    antennal-lobe glomerulus. Mapping field 0 is an unnamed index, field 1 is
    the receptor, field 4 is the glomerulus. Only receptors that appear as
    DoOR response-matrix columns count as measured. Compound labels (DL2d/v,
    VC3, VP1) that do not match a hemibrain name exactly are left unmatched
    so those glomeruli get zero drive.
    """
    allowed = set(str(g) for g in hemibrain_gloms)
    allowed_receptors = (
        None
        if receptor_columns is None
        else set(str(r) for r in receptor_columns)
    )
    rec_to_glom: dict[str, str] = {}
    for row in mapping_rows[1:]:
        if len(row) < 5:
            continue
        receptor = row[1]
        glomerulus = row[4]
        if receptor in ("", "?"):
            continue
        if allowed_receptors is not None and receptor not in allowed_receptors:
            continue
        if glomerulus not in allowed:
            continue
        rec_to_glom[receptor] = glomerulus
    return rec_to_glom


def sfr_subtract_clip(values: np.ndarray, sfr: np.ndarray) -> np.ndarray:
    """Subtract spontaneous firing rate and clip inhibition at 0.

    Biologically: DoOR consensus responses are relative to spontaneous
    firing. A value below SFR is inhibition and does not drive projection
    neurons in this model. Missing SFR is treated as 0 (no spontaneous rate
    recorded). Missing odor values stay missing (NA), not zero.
    """
    values = np.asarray(values, dtype=float)
    sfr_arr = np.asarray(sfr, dtype=float)
    sfr_fill = np.where(np.isnan(sfr_arr), 0.0, sfr_arr)
    adj = values - sfr_fill
    return np.where(np.isnan(values), np.nan, np.clip(adj, 0.0, None))


def glomerulus_drive(
    receptor_row: np.ndarray,
    receptor_names: Sequence[str],
    rec_to_glom: dict[str, str],
    hemibrain_gloms: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """One odor's drive on each hemibrain glomerulus, and a measured mask.

    Biologically: sister receptors of one glomerulus are averaged
    (``nanmean`` of SFR-subtracted, clipped values). Glomeruli with no DoOR
    receptor, and receptors that were not measured (NA), contribute 0 drive.
    The measured mask is True when at least one mapped receptor had a
    non-NA value, even if that value clipped to 0.
    """
    gloms = [str(g) for g in hemibrain_gloms]
    n_glom = len(gloms)
    grouped: dict[str, list[int]] = {g: [] for g in gloms}
    for i, rec in enumerate(receptor_names):
        dest = rec_to_glom.get(str(rec))
        if dest is not None:
            grouped[dest].append(int(i))
    row = np.asarray(receptor_row, dtype=float).ravel()
    drive = np.zeros(n_glom, dtype=float)
    measured = np.zeros(n_glom, dtype=bool)
    for j, glom in enumerate(gloms):
        idxs = grouped[glom]
        if not idxs:
            continue
        parts = row[np.array(idxs, dtype=int)]
        if np.all(np.isnan(parts)):
            continue
        measured[j] = True
        drive[j] = float(np.nanmean(parts))
    return drive, measured


def hemibrain_glomerulus_names(glomeruli: np.ndarray) -> np.ndarray:
    """Sorted unique hemibrain glomerulus labels (PN type prefix order)."""
    labels = np.asarray(glomeruli, dtype=str).ravel()
    uniq = np.unique(labels)
    return uniq


def load_hemibrain_glomeruli() -> np.ndarray:
    """55 glomerulus names from hemibrain PN type prefixes, sorted."""
    return hemibrain_glomerulus_names(pn_glomeruli(load_pn_types(PN_NPZ)))


def load_filtered_J() -> tuple[np.ndarray, np.ndarray]:
    """Hemibrain PN→KC wiring used in Figures 9–19, plus glomerulus labels.

    Biologically: min_synapses=3 and Kenyon cells with no PN partners dropped,
    matching the circuit the memories are stored on.
    """
    J_full = load_real_J(PN_NPZ, binarize=True, min_synapses=MIN_SYNAPSES)
    J = drop_zero_partner_kcs(J_full)
    glomeruli = pn_glomeruli(load_pn_types(PN_NPZ))
    if glomeruli.shape[0] != J.shape[1]:
        raise ValueError(
            f"glomerulus labels {glomeruli.shape[0]} != PN columns {J.shape[1]}"
        )
    return J, glomeruli


def degree_normalized_drive(J: np.ndarray, pn_odors: np.ndarray) -> np.ndarray:
    """Per-KC drive after dividing by PN partner count.

    Biologically: a Kenyon cell with more claws would otherwise win k-WTA
    just by summing more inputs. Degree normalization is the stand-in used
    in Figures 9–19.
    """
    J_arr = np.asarray(J, dtype=float)
    odors = np.asarray(pn_odors, dtype=float)
    if odors.ndim == 1:
        odors = odors[np.newaxis, :]
    drive = odors @ J_arr.T
    degrees = (J_arr > 0.0).sum(axis=1).astype(float)
    safe = degrees > 0.0
    drive[:, safe] = drive[:, safe] / degrees[safe]
    drive[:, ~safe] = 0.0
    return drive


def kc_code_diagnostics(
    J: np.ndarray, pn_odors: np.ndarray, n_active: int
) -> tuple[np.ndarray, np.ndarray]:
    """How many KCs a real odor drives, and whether k-WTA is tied at the cut.

    Biologically: an 88-cell Kenyon-cell code is well-defined only if at
    least 88 cells have positive drive and the 88th and 89th drives are not
    exactly equal (the model otherwise breaks the tie by KC index).
    """
    drive = degree_normalized_drive(J, pn_odors)
    n_kc_positive = np.sum(drive > 0.0, axis=1).astype(int)
    if drive.shape[1] < int(n_active) + 1:
        raise ValueError(
            f"need at least {int(n_active) + 1} KCs to test the k-WTA tie, "
            f"got {drive.shape[1]}"
        )
    ranked = np.sort(drive, axis=1)[:, ::-1]
    tie = ranked[:, int(n_active) - 1] == ranked[:, int(n_active)]
    return n_kc_positive, tie


def glomerular_to_pn(
    glom_values: np.ndarray, glomeruli: np.ndarray
) -> np.ndarray:
    """Copy each glomerulus value onto every PN of that glomerulus.

    Biologically: sister uniglomerular PNs share a receptor channel, so they
    receive the same odor drive. Same broadcast as ``sample_glomerular_odors``.
    ``glom_values`` columns must follow sorted unique glomerulus labels.
    """
    values = np.asarray(glom_values, dtype=float)
    if values.ndim == 1:
        values = values[np.newaxis, :]
    labels = np.asarray(glomeruli, dtype=str).ravel()
    uniq, inverse = np.unique(labels, return_inverse=True)
    if values.shape[1] != int(uniq.shape[0]):
        raise ValueError(
            f"glom_values width {values.shape[1]} != {int(uniq.shape[0])} "
            "sorted glomeruli"
        )
    return values[:, inverse]


def _odor_records(
    raw_dir: Path,
    hemibrain_gloms: Sequence[str],
) -> list[dict[str, object]]:
    """SFR-subtracted glomerular drives for every DoOR odor except SFR."""
    response_rows = read_semicolon_csv(raw_dir / "door_response_matrix.csv")
    mapping_rows = read_semicolon_csv(raw_dir / "door_mappings.csv")
    odor_rows = read_semicolon_csv(raw_dir / "odor.csv")
    if len(response_rows) < 3:
        raise ValueError("response matrix too short")
    receptors = response_rows[0]
    if response_rows[1][0] != "SFR":
        raise ValueError(
            f"expected SFR as the first data row, got {response_rows[1][0]!r}"
        )
    sfr = np.array(
        [parse_door_float(x) for x in response_rows[1][1:]], dtype=float
    )
    names = load_odor_names(odor_rows)
    rec_to_glom = receptor_glomerulus_map(
        mapping_rows, hemibrain_gloms, receptor_columns=receptors
    )
    covered = {
        g for g in hemibrain_gloms if g in set(rec_to_glom.values())
    }
    n_covered = len(covered)
    records: list[dict[str, object]] = []
    glom_index = {str(g): i for i, g in enumerate(hemibrain_gloms)}
    for row in response_rows[2:]:
        key = row[0]
        values = np.array([parse_door_float(x) for x in row[1:]], dtype=float)
        clipped = sfr_subtract_clip(values, sfr)
        drive, measured = glomerulus_drive(
            clipped, receptors, rec_to_glom, hemibrain_gloms
        )
        n_measured = int(measured.sum())
        n_na_covered = 0
        for glom in covered:
            if not bool(measured[glom_index[str(glom)]]):
                n_na_covered += 1
        records.append(
            {
                "name": names.get(key, key),
                "inchikey": key,
                "drive": drive,
                "measured": measured,
                "n_measured": n_measured,
                "n_na_covered": n_na_covered,
                "n_covered": n_covered,
            }
        )
    return records


def select_panel_32(
    records: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Force the three named odors; fill 29 by coverage, then InChIKey.

    Biologically: benzaldehyde is the challenge's example odor; 3-octanol and
    4-methylcyclohexanol are the classic shock-conditioning pair. The rest of
    the 32 are the DoOR odors with the most measured hemibrain glomeruli,
    excluding the solvent controls oil and water.
    """
    by_name = {str(r["name"]): r for r in records}
    missing = [n for n in REQUIRED_ODORS if n not in by_name]
    if missing:
        raise ValueError(f"required odors missing from DoOR: {missing}")
    required = [by_name[n] for n in REQUIRED_ODORS]
    required_keys = {str(r["inchikey"]) for r in required}
    rest = [
        r
        for r in records
        if str(r["name"]) not in EXCLUDE_ODORS
        and str(r["inchikey"]) not in required_keys
    ]
    rest.sort(key=lambda r: (-int(r["n_measured"]), str(r["inchikey"])))
    n_fill = N_PANEL - len(REQUIRED_ODORS)
    if len(rest) < n_fill:
        raise ValueError(
            f"need {n_fill} fill odors, only {len(rest)} candidates"
        )
    return required + rest[:n_fill]


def write_panel_csv(
    path: Path,
    panel: list[dict[str, object]],
    hemibrain_gloms: Sequence[str],
) -> None:
    """Commit-ready 32 x 55 glomerular drive matrix with a source comment."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["name", "InChIKey", *[str(g) for g in hemibrain_gloms]]
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(PANEL_HEADER_COMMENT)
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec in panel:
            drive = np.asarray(rec["drive"], dtype=float).ravel()
            row = {
                "name": rec["name"],
                "InChIKey": rec["inchikey"],
            }
            for i, glom in enumerate(hemibrain_gloms):
                row[str(glom)] = f"{float(drive[i]):.10g}"
            writer.writerow(row)


def load_panel_csv(
    path: Path,
) -> tuple[list[str], list[str], np.ndarray, list[str]]:
    """Read the committed 32-odor glomerular panel.

    Returns
    -------
    names, keys, values, glomerulus_names
        ``values`` has shape (32, 55) in the file's glomerulus-column order,
        which is sorted hemibrain labels.
    """
    with path.open(encoding="utf-8", newline="") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    reader = csv.DictReader(lines)
    if reader.fieldnames is None:
        raise ValueError(f"{path} has no header")
    gloms = [c for c in reader.fieldnames if c not in ("name", "InChIKey")]
    names: list[str] = []
    keys: list[str] = []
    rows: list[list[float]] = []
    for row in reader:
        names.append(row["name"])
        keys.append(row["InChIKey"])
        rows.append([float(row[g]) for g in gloms])
    values = np.asarray(rows, dtype=float)
    if values.shape[0] != N_PANEL:
        raise ValueError(
            f"{path} has {values.shape[0]} odors, expected {N_PANEL}"
        )
    return names, keys, values, gloms


def write_panel_meta(
    path: Path,
    panel: list[dict[str, object]],
    n_kc_positive: np.ndarray,
    tie_at_threshold: np.ndarray,
) -> None:
    """Per-odor coverage and k-WTA diagnostics for the 32-odor panel."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PANEL_META_FIELDS)
        writer.writeheader()
        for i, rec in enumerate(panel):
            drive = np.asarray(rec["drive"], dtype=float).ravel()
            writer.writerow(
                {
                    "name": rec["name"],
                    "InChIKey": rec["inchikey"],
                    "n_measured": int(rec["n_measured"]),
                    "n_na_covered": int(rec["n_na_covered"]),
                    "n_glomeruli_positive": int(np.sum(drive > 0.0)),
                    "n_kc_positive": int(n_kc_positive[i]),
                    "tie_at_threshold": bool(tie_at_threshold[i]),
                }
            )


def build_and_write_panel(
    raw_dir: Path = RAW_DIR,
    panel_path: Path = PANEL_CSV,
    meta_path: Path = PANEL_META_CSV,
) -> list[dict[str, object]]:
    """Build the 32-odor panel from DoOR raw files and write both CSVs."""
    for name, expected in DOOR_SHA256.items():
        verify_door_file(raw_dir / name, expected)
    J, glomeruli = load_filtered_J()
    hemibrain_gloms = hemibrain_glomerulus_names(glomeruli)
    records = _odor_records(raw_dir, hemibrain_gloms.tolist())
    panel = select_panel_32(records)
    pn = glomerular_to_pn(
        np.stack([np.asarray(r["drive"], dtype=float) for r in panel], axis=0),
        glomeruli,
    )
    n_active = n_active_kcs(int(J.shape[0]), F)
    n_kc_pos, tie = kc_code_diagnostics(J, pn, n_active)
    write_panel_csv(panel_path, panel, hemibrain_gloms.tolist())
    write_panel_meta(meta_path, panel, n_kc_pos, tie)
    print(f"Wrote {panel_path}", flush=True)
    print(f"Wrote {meta_path}", flush=True)
    print(
        f"n_active={n_active}, n_kc_positive "
        f"{int(n_kc_pos.min())}-{int(n_kc_pos.max())}, "
        f"ties={int(np.sum(tie))}",
        flush=True,
    )
    return panel


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse DoOR panel-builder options."""
    parser = argparse.ArgumentParser(
        description="Build the Figure 19b 32-odor DoOR panel."
    )
    parser.add_argument(
        "--write-panel",
        action="store_true",
        help="write data/door_panel_32.csv and results/fig19b_panel.csv",
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    return parser.parse_args(sys.argv[1:] if argv is None else argv)


def main(argv: list[str] | None = None) -> None:
    """Write the derived 32-odor panel, or print usage."""
    args = parse_args(argv)
    if not args.write_panel:
        print("Pass --write-panel after fetching data/door_raw/.", flush=True)
        sys.exit(2)
    raw_dir = Path(args.raw_dir)
    if not raw_dir.is_dir():
        print(f"Missing {raw_dir}; run scripts/fetch_door.py first.", flush=True)
        sys.exit(1)
    build_and_write_panel(raw_dir=raw_dir)


if __name__ == "__main__":
    main()
