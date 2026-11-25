"""Check: why the decoder without pre-learning weights misjudges the visible step.

Biologically: real Kenyon-cell-to-MBON synapse counts include a tail of weak
contacts (1 to 4 synapses) that a lognormal model of starting sizes cannot
produce. If the decoder's fitted step comes from that tail rather than from
learning, it should be about the same whether or not anything is visible,
and it should change when the starting sizes are redrawn from a lognormal
with the same mean and spread.

For 10 flies of Figure 19c (seeds 6000-6009, one memory in γ1pedc, real
odors, continuous noisy sizes) this fits the model-based decoder without
pre-learning weights on (a) the real hemibrain starting sizes and (b)
lognormal starting sizes with each channel's log-mean and log-sd, at five
(eta, v) cells including v = 0 (nothing visible). It writes one row per
fit and prints the median fitted step and the probability of naming the
trained odor. About 5 to 10 minutes on a desktop PC.

Usage:  python scripts/check_weak_contact_tail.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import skew

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import fig19c_y1pedc_visibility as f19c  # noqa: E402

OUT_CSV = REPO_ROOT / "results" / "check_weak_contact_tail.csv"
CELLS = ((0.6, 0.0), (0.6, 0.5), (0.6, 1.0), (0.9, 0.5), (0.9, 1.0))
VARIANTS = ("real", "lognormal")
LOGNORMAL_SEED = 12345
FIELDS = ["variant", "seed", "K", "eta", "v", "true_r", "r_hat", "correct_credit"]


def lognormal_like(W0: np.ndarray, seed: int = LOGNORMAL_SEED) -> np.ndarray:
    """Same connections; each channel's sizes redrawn from a fitted lognormal.

    Biologically: keeps which Kenyon cells contact each output channel and
    the channel's typical size and spread, but removes the tail of weak
    contacts that real synapse counts have.
    """
    rng = np.random.default_rng(seed)
    out = np.array(W0, dtype=float, copy=True)
    for m in range(out.shape[0]):
        con = out[m] > 0.0
        if not con.any():
            continue
        lw = np.log(out[m, con])
        out[m, con] = np.exp(rng.normal(lw.mean(), lw.std(), int(con.sum())))
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed-start", type=int, default=6000)
    parser.add_argument("--n-seeds", type=int, default=10)
    parser.add_argument("--out", type=Path, default=OUT_CSV)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    f19b = f19c.fig19b()
    f20 = f19c.fig20()
    f17 = f19c.fig17()
    J, W0_real, glomeruli, p_kc, type_names = f19b.load_circuit("degree")
    _n, _comp, _ppl1, mbon11 = f19b.mbon_channel_table(f19b.MBON_NPZ)
    door_pn, _names = f19b.load_door_pn(glomeruli)
    sigma, dropout = f17.microscope()
    n_active = f19c.n_active_kcs(int(J.shape[0]), f19c.F)
    k_catalog = f19b.fig18().encode_candidates(J, door_pn, "degree", n_active)

    row = W0_real[mbon11]
    lw = np.log(row[row > 0])
    weak = int(((row > 0) & (row <= 4)).sum())
    skews = [
        float(skew(np.log(W0_real[m, W0_real[m] > 0])))
        for m in range(W0_real.shape[0])
        if (W0_real[m] > 0).sum() > 20
    ]
    print(
        f"MBON11: {int((row > 0).sum())} contacts, {weak} with 1-4 synapses; "
        f"log-count skew {skew(lw):+.2f} (median over channels {np.median(skews):+.2f})"
    )

    K = 1
    rows: list[dict[str, object]] = []
    for variant in VARIANTS:
        W0 = W0_real if variant == "real" else lognormal_like(W0_real)
        connected = W0 > 0.0
        for seed in range(args.seed_start, args.seed_start + args.n_seeds):
            k_bg, ch_bg = f19c.sample_background(
                J, W0, glomeruli, seed, K, "degree", n_active
            )
            trained = f19b.trained_odor_index(seed)
            z, u = f19c.measurement_fields(W0, seed, K, sigma, dropout)
            codes, chans = f19c._stack_codes_channels(
                k_bg, ch_bg, k_catalog[trained], mbon11
            )
            hits = f19c.hits_from_codes(codes, chans, W0.shape[0], W0.shape[1])
            for eta, v in CELLS:
                W = f19c.train_weights(
                    W0, k_bg, ch_bg, k_catalog[trained], mbon11, eta
                )
                _vis, observed = f20.visible_and_observed(
                    W, W0, hits, eta, v, seed, K, f19c.OBS, sigma, dropout, z, u
                )
                safe = f17.log_safe(observed, W0)
                scores, _pred, info = f17.score_prior(
                    safe, connected, k_catalog, p_kc, dropout, None, None
                )
                credit, _rank = f19b.fig19().identification_credit(
                    np.asarray(scores, dtype=float).ravel(), trained
                )
                rows.append(
                    {
                        "variant": variant,
                        "seed": seed,
                        "K": K,
                        "eta": eta,
                        "v": v,
                        "true_r": float((1.0 - eta) ** v),
                        "r_hat": float(info["r"]),
                        "correct_credit": float(credit),
                    }
                )
            print(f"  {variant} seed={seed} done", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.out}")

    print("\nvisible shrink | real sizes: fitted step, P(correct) | lognormal sizes: fitted step, P(correct)")
    for eta, v in CELLS:
        parts = []
        for variant in VARIANTS:
            sel = [r for r in rows if r["variant"] == variant and r["eta"] == eta and r["v"] == v]
            r_med = float(np.median([r["r_hat"] for r in sel]))
            p_ok = float(np.mean([r["correct_credit"] for r in sel]))
            parts.append(f"{r_med:.2f}, {p_ok:.2f}")
        shrink = 1.0 - (1.0 - eta) ** v
        print(f"  {shrink:4.0%} (true step {(1 - eta) ** v:.2f}) | {parts[0]} | {parts[1]}")


if __name__ == "__main__":
    main()
