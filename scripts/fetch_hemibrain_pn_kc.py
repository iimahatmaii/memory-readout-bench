"""Fetch hemibrain uniglomerular PN → KC (calyx) synapse counts from neuPrint.

Reads the auth token only from the NEUPRINT_TOKEN environment variable.
Writes data/hemibrain_pn_kc.npz with synapse counts, neuron body IDs, and
PN type names in the same order as ``pn_ids`` (matrix columns).

Requires: pip install neuprint-python
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

# Uniglomerular PN types follow {glomerulus}_{lineage}PN (e.g. DA1_lPN);
# multiglomerular types start with M_, bi/multi-glomerular types contain '+'.
# See Virtual Fly Brain / neuprint-python NeuronCriteria type docs.
UPN_TYPE_REGEX = r"^(?!M_)(?!.*\+)[A-Za-z0-9]+_[a-z0-9]*PN$"
# Kenyon cell types are KC, KCab, KCg-m, etc.
KC_TYPE_REGEX = r"KC.*"

SERVER = "neuprint.janelia.org"
DATASET = "hemibrain:v1.2.1"
CALYX_ROI = "CA(R)"

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "data" / "hemibrain_pn_kc.npz"


def _pn_type_name(value: object) -> str | None:
    """Return a PN type string, or None if neuPrint left the type missing."""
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
    """Connect to neuPrint, pull PN→KC calyx synapses, save matrix + ids + types."""
    token = os.environ.get("NEUPRINT_TOKEN")
    if not token:
        print(
            "NEUPRINT_TOKEN is not set. Export your neuPrint auth token "
            "(Account menu on neuprint.janelia.org) and re-run.",
            file=sys.stderr,
        )
        sys.exit(1)

    from neuprint import Client, NeuronCriteria, fetch_adjacencies, fetch_neurons

    # Token is passed in-memory only; never written to disk.
    client = Client(SERVER, dataset=DATASET, token=token)

    pn_criteria = NeuronCriteria(
        type=UPN_TYPE_REGEX,
        regex=True,
        outputRois=[CALYX_ROI],
        client=client,
    )
    kc_criteria = NeuronCriteria(
        type=KC_TYPE_REGEX,
        regex=True,
        inputRois=[CALYX_ROI],
        client=client,
    )

    pn_df, _ = fetch_neurons(pn_criteria, client=client)
    kc_df, _ = fetch_neurons(kc_criteria, client=client)

    unique_pn_types = sorted(pn_df["type"].dropna().unique().tolist())
    kc_types = sorted(kc_df["type"].dropna().unique().tolist())
    print("Matched uniglomerular PN types:")
    print(unique_pn_types)
    print("Matched Kenyon cell types:")
    print(kc_types)

    if pn_df.empty or kc_df.empty:
        print("No PNs or KCs matched; aborting.", file=sys.stderr)
        sys.exit(1)

    _, conn_df = fetch_adjacencies(
        sources=pn_criteria,
        targets=kc_criteria,
        rois=[CALYX_ROI],
        client=client,
    )

    # Stable id order for reproducible matrix layout.
    pn_ids = np.sort(pn_df["bodyId"].to_numpy())
    kc_ids = np.sort(kc_df["bodyId"].to_numpy())
    pn_index = {int(b): i for i, b in enumerate(pn_ids)}
    kc_index = {int(b): i for i, b in enumerate(kc_ids)}

    # Type name of each PN column. Must follow sorted pn_ids so glomerulus
    # labels line up with columns of ``counts`` / ``load_real_J``.
    pn_type_by_id: dict[int, str] = {}
    for body_id, ptype in zip(pn_df["bodyId"].tolist(), pn_df["type"].tolist()):
        name = _pn_type_name(ptype)
        if name is None:
            continue
        bid = int(body_id)
        previous = pn_type_by_id.get(bid)
        if previous is not None and previous != name:
            print(
                f"bodyId {bid} has two type names ({previous!r} and {name!r}); aborting.",
                file=sys.stderr,
            )
            sys.exit(1)
        pn_type_by_id[bid] = name

    missing_ids = [int(b) for b in pn_ids if int(b) not in pn_type_by_id]
    if missing_ids:
        print(
            f"{len(missing_ids)} PNs have no type name "
            f"(e.g. bodyId {missing_ids[0]}); aborting.",
            file=sys.stderr,
        )
        sys.exit(1)
    pn_types = np.array([pn_type_by_id[int(b)] for b in pn_ids], dtype=str)

    n_pn = len(pn_ids)
    n_kc = len(kc_ids)
    counts = np.zeros((n_kc, n_pn), dtype=np.float64)

    if not conn_df.empty:
        # Aggregate in case duplicate pre/post rows appear across batches.
        grouped = conn_df.groupby(["bodyId_pre", "bodyId_post"], as_index=False)[
            "weight"
        ].sum()
        for row in grouped.itertuples(index=False):
            pre = int(row.bodyId_pre)
            post = int(row.bodyId_post)
            if pre not in pn_index or post not in kc_index:
                continue
            counts[kc_index[post], pn_index[pre]] += float(row.weight)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT_PATH,
        counts=counts,
        kc_ids=kc_ids.astype(np.int64),
        pn_ids=pn_ids.astype(np.int64),
        pn_types=pn_types,
    )

    partners_per_kc = (counts > 0).sum(axis=1)
    frac_nonzero = float(np.count_nonzero(counts) / counts.size)

    print(f"Saved {OUT_PATH}")
    print(f"number of KCs: {n_kc}")
    print(f"number of PNs: {n_pn}")
    print(f"PN type names saved: {len(pn_types)} (aligned to sorted pn_ids)")
    print(f"mean PN partners per KC: {partners_per_kc.mean():.4f}")
    print(f"min PN partners per KC: {int(partners_per_kc.min())}")
    print(f"max PN partners per KC: {int(partners_per_kc.max())}")
    print(f"fraction nonzero: {frac_nonzero:.6f}")


if __name__ == "__main__":
    main()
