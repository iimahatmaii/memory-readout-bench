"""Fetch hemibrain KC → MBON synapse counts from neuPrint.

Reads KC body IDs from data/hemibrain_pn_kc.npz and the auth token only from
the NEUPRINT_TOKEN environment variable. Writes data/hemibrain_kc_mbon.npz
with a KC×MBON synapse-count matrix, MBON ids/types/instances, and per-ROI
(primary ROI) synapse counts from the same adjacency call.

Requires: pip install neuprint-python
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

# Mushroom body output neurons are typed MBON… in hemibrain (e.g. MBON01).
MBON_TYPE_REGEX = r"MBON.*"

SERVER = "neuprint.janelia.org"
DATASET = "hemibrain:v1.2.1"

REPO_ROOT = Path(__file__).resolve().parents[1]
KC_NPZ_PATH = REPO_ROOT / "data" / "hemibrain_pn_kc.npz"
OUT_PATH = REPO_ROOT / "data" / "hemibrain_kc_mbon.npz"


def _label_string(value: object) -> str | None:
    """Return a cleaned type/instance string, or None if neuPrint left it missing.

    Biological meaning: neuron type and instance names label MBON identity
    (compartment and cell) in the connectome; missing labels cannot be used
    as column metadata.
    """
    if value is None:
        return None
    # NaN and pandas missing values compare unequal to themselves.
    try:
        if value != value:
            return None
    except TypeError:
        pass
    name = str(value).strip()
    if name == "" or name.lower() == "nan" or name == "<NA>":
        return None
    return name


def main() -> None:
    """Connect to neuPrint, pull KC→MBON synapses, save matrix + labels + ROI counts."""
    token = os.environ.get("NEUPRINT_TOKEN")
    if not token:
        print(
            "NEUPRINT_TOKEN is not set. Export your neuPrint auth token "
            "(Account menu on neuprint.janelia.org) and re-run.",
            file=sys.stderr,
        )
        sys.exit(1)

    from neuprint import Client, NeuronCriteria, fetch_adjacencies, fetch_neurons

    if not KC_NPZ_PATH.is_file():
        print(f"Missing KC id file: {KC_NPZ_PATH}", file=sys.stderr)
        sys.exit(1)

    kc_data = np.load(KC_NPZ_PATH)
    kc_ids = np.sort(np.asarray(kc_data["kc_ids"], dtype=np.int64))
    if kc_ids.size == 0:
        print("No KC ids in npz; aborting.", file=sys.stderr)
        sys.exit(1)

    # Token is passed in-memory only; never written to disk.
    client = Client(SERVER, dataset=DATASET, token=token)

    mbon_criteria = NeuronCriteria(
        type=MBON_TYPE_REGEX,
        regex=True,
        client=client,
    )
    mbon_df, _ = fetch_neurons(mbon_criteria, client=client)
    if mbon_df.empty:
        print("No MBONs matched; aborting.", file=sys.stderr)
        sys.exit(1)

    unique_mbon_types = sorted(mbon_df["type"].dropna().unique().tolist())
    print("Matched MBON types:")
    print(unique_mbon_types)

    # Same call returns per-ROI (primary ROI) weights for each KC→MBON pair.
    _, conn_df = fetch_adjacencies(
        sources=kc_ids.tolist(),
        targets=mbon_criteria,
        client=client,
    )

    # Stable id order for reproducible matrix layout.
    mbon_ids = np.sort(mbon_df["bodyId"].to_numpy(dtype=np.int64))
    kc_index = {int(b): i for i, b in enumerate(kc_ids)}
    mbon_index = {int(b): i for i, b in enumerate(mbon_ids)}

    type_by_id: dict[int, str] = {}
    instance_by_id: dict[int, str] = {}
    for body_id, mtype, minst in zip(
        mbon_df["bodyId"].tolist(),
        mbon_df["type"].tolist(),
        mbon_df["instance"].tolist(),
    ):
        bid = int(body_id)
        tname = _label_string(mtype)
        iname = _label_string(minst)
        if tname is None:
            print(f"MBON bodyId {bid} has no type name; aborting.", file=sys.stderr)
            sys.exit(1)
        if iname is None:
            print(
                f"MBON bodyId {bid} has no instance name; aborting.",
                file=sys.stderr,
            )
            sys.exit(1)
        previous_t = type_by_id.get(bid)
        if previous_t is not None and previous_t != tname:
            print(
                f"bodyId {bid} has two type names ({previous_t!r} and {tname!r}); "
                "aborting.",
                file=sys.stderr,
            )
            sys.exit(1)
        previous_i = instance_by_id.get(bid)
        if previous_i is not None and previous_i != iname:
            print(
                f"bodyId {bid} has two instance names ({previous_i!r} and "
                f"{iname!r}); aborting.",
                file=sys.stderr,
            )
            sys.exit(1)
        type_by_id[bid] = tname
        instance_by_id[bid] = iname

    mbon_types = np.array([type_by_id[int(b)] for b in mbon_ids], dtype=str)
    mbon_instances = np.array([instance_by_id[int(b)] for b in mbon_ids], dtype=str)

    n_kc = len(kc_ids)
    n_mbon = len(mbon_ids)
    counts = np.zeros((n_kc, n_mbon), dtype=np.float64)

    if conn_df.empty:
        roi_names = np.array([], dtype=str)
        roi_counts = np.zeros((n_kc, n_mbon, 0), dtype=np.float64)
    else:
        # Aggregate totals across ROIs (duplicate pre/post/roi rows summed).
        grouped_total = conn_df.groupby(["bodyId_pre", "bodyId_post"], as_index=False)[
            "weight"
        ].sum()
        for row in grouped_total.itertuples(index=False):
            pre = int(row.bodyId_pre)
            post = int(row.bodyId_post)
            if pre not in kc_index or post not in mbon_index:
                continue
            counts[kc_index[pre], mbon_index[post]] += float(row.weight)

        roi_names = np.array(sorted(conn_df["roi"].dropna().unique().tolist()), dtype=str)
        roi_index = {str(r): i for i, r in enumerate(roi_names)}
        roi_counts = np.zeros((n_kc, n_mbon, len(roi_names)), dtype=np.float64)
        grouped_roi = conn_df.groupby(
            ["bodyId_pre", "bodyId_post", "roi"], as_index=False
        )["weight"].sum()
        for row in grouped_roi.itertuples(index=False):
            pre = int(row.bodyId_pre)
            post = int(row.bodyId_post)
            roi = str(row.roi)
            if pre not in kc_index or post not in mbon_index or roi not in roi_index:
                continue
            roi_counts[kc_index[pre], mbon_index[post], roi_index[roi]] += float(
                row.weight
            )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT_PATH,
        counts=counts,
        kc_ids=kc_ids.astype(np.int64),
        mbon_ids=mbon_ids.astype(np.int64),
        mbon_types=mbon_types,
        mbon_instances=mbon_instances,
        roi_counts=roi_counts,
        roi_names=roi_names,
    )

    partners_per_kc = (counts > 0).sum(axis=1)
    frac_nonzero = float(np.count_nonzero(counts) / counts.size) if counts.size else 0.0

    print(f"Saved {OUT_PATH}")
    print(f"number of KCs: {n_kc}")
    print(f"number of MBONs: {n_mbon}")
    print(f"MBON types: {len(unique_mbon_types)}")
    print(f"ROI names in roi_counts ({len(roi_names)}): {roi_names.tolist()}")
    print(f"mean MBON partners per KC: {partners_per_kc.mean():.4f}")
    print(f"min MBON partners per KC: {int(partners_per_kc.min())}")
    print(f"max MBON partners per KC: {int(partners_per_kc.max())}")
    print(f"fraction nonzero: {frac_nonzero:.6f}")


if __name__ == "__main__":
    main()
