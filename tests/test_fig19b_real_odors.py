"""Tests for Figure 19b real-odor identification and shock-compartment search."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from mrb.circuit import F, n_active_kcs
from mrb.learning import apply_depression_channel, init_W_channels

REPO = Path(__file__).resolve().parents[1]
RAW_DIR = REPO / "data" / "door_raw"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_door():
    return _load_module(REPO / "scripts" / "door_odors.py", "door_odors_under_test")


def _load_fig19b():
    return _load_module(
        REPO / "scripts" / "fig19b_real_odors.py", "fig19b_under_test"
    )


def _load_fig19b_summary():
    return _load_module(
        REPO / "scripts" / "fig19b_summary.py", "fig19b_summary_under_test"
    )


def test_door_loader_sfr_clip_mean_na_unmatched_and_hash(tmp_path: Path):
    """SFR-subtracted PN drive: inhibition is 0, NA and unmatched glomeruli are 0.

    Biologically: a receptor firing below its spontaneous rate does not drive
    projection neurons; a glomerulus with no DoOR measurement is silent.
    """
    door = _load_door()
    hemibrain = ["DA1", "DM1", "VP4"]
    rec_to_glom = {"OrA": "DA1", "OrB": "DA1", "OrC": "DM1"}
    receptor_names = ["OrA", "OrB", "OrC"]
    sfr = np.array([0.2, 0.1, 0.0])
    # OrA 0.5 -> 0.3; OrB 0.05 -> clip 0; OrC NA; VP4 unmatched
    values = np.array([0.5, 0.05, np.nan])
    clipped = door.sfr_subtract_clip(values, sfr)
    assert clipped[0] == pytest.approx(0.3)
    assert clipped[1] == pytest.approx(0.0)
    assert np.isnan(clipped[2])
    drive, measured = door.glomerulus_drive(
        clipped, receptor_names, rec_to_glom, hemibrain
    )
    assert drive[0] == pytest.approx(0.15)  # nanmean of 0.3 and 0.0
    assert measured[0]
    assert drive[1] == pytest.approx(0.0)
    assert not measured[1]
    assert drive[2] == pytest.approx(0.0)
    assert not measured[2]

    p = tmp_path / "tiny.csv"
    p.write_bytes(b"abc")
    expected = hashlib.sha256(b"abc").hexdigest()
    door.verify_door_file(p, expected)
    p.write_bytes(b"abd")
    with pytest.raises(ValueError, match="sha256"):
        door.verify_door_file(p, expected)


def test_panel_deterministic_and_contains_named_odors():
    """The 32-odor panel is a fixed list that always includes the three named odors.

    Biologically: benzaldehyde is the challenge example; 3-octanol and
    4-methylcyclohexanol are the Hige et al. 2015 shock-conditioning pair.
    """
    if not RAW_DIR.is_dir() or not (RAW_DIR / "door_response_matrix.csv").is_file():
        pytest.skip("data/door_raw is missing; run scripts/fetch_door.py")
    door = _load_door()
    for name, expected in door.DOOR_SHA256.items():
        door.verify_door_file(RAW_DIR / name, expected)
    gloms = door.load_hemibrain_glomeruli().tolist()
    records = door._odor_records(RAW_DIR, gloms)
    panel_a = door.select_panel_32(records)
    panel_b = door.select_panel_32(records)
    names_a = [r["name"] for r in panel_a]
    names_b = [r["name"] for r in panel_b]
    assert names_a == names_b
    assert names_a[:3] == list(door.REQUIRED_ODORS)
    assert len(names_a) == 32
    for required in door.REQUIRED_ODORS:
        assert required in names_a
    assert "oil" not in names_a
    assert "water" not in names_a


def test_compartment_parser_examples_and_ppl1():
    """MBON11 (γ1pedc) is a PPL1 shock channel; MBON05 (γ4) is not.

    Biologically: PPL1 dopamine neurons write aversive memories into γ1pedc,
    γ2α'1, α'2α2, α'3 and α3, not into γ4 (PAM-targeted).
    """
    fig19b = _load_fig19b()
    assert fig19b.parse_dendritic_string("MBON11(y1pedc>a/B)(ADM05)_L") == "y1pedc"
    assert fig19b.parse_dendritic_string("MBON05(y4>y1y2)_R") == "y4"
    assert fig19b.parse_dendritic_string("MBON16-like(a'3a)_R") == "a'3a"
    mbon11 = fig19b.tokenize_compartments("y1pedc")
    mbon05 = fig19b.tokenize_compartments("y4")
    mbon28 = fig19b.tokenize_compartments("a'3a")
    assert mbon11 == ["y1", "pedc"]
    assert mbon05 == ["y4"]
    assert "a'3" in mbon28
    assert fig19b.channel_is_ppl1(mbon11)
    assert not fig19b.channel_is_ppl1(mbon05)
    assert fig19b.channel_is_ppl1(mbon28)
    type_names, compartments, ppl1_idx, mbon11_idx = fig19b.mbon_channel_table(
        REPO / "data" / "hemibrain_kc_mbon.npz"
    )
    assert type_names[mbon11_idx] == "MBON11"
    assert "MBON05" in type_names.tolist()
    mbon05_idx = int(np.flatnonzero(type_names == "MBON05")[0])
    assert mbon05_idx not in set(ppl1_idx.tolist())
    assert mbon11_idx in set(ppl1_idx.tolist())
    assert len(ppl1_idx) == 21
    assert compartments[mbon11_idx] == ["y1", "pedc"]


def test_background_and_microscope_identical_trained_channel_in_set():
    """Background weights and microscope noise are shared; only the trained pairing changes.

    Biologically: C1-C6 are the same fly's unknown history and the same EM
    noise draw. They differ in which odor was shocked and which compartment
    got the teaching signal.
    """
    fig19b = _load_fig19b()
    rng = np.random.default_rng(0)
    n_kc, n_pn = 12, 6
    J = (rng.random((n_kc, n_pn)) > 0.4).astype(float)
    J[J.sum(axis=1) == 0, 0] = 1.0
    W0 = rng.integers(1, 5, size=(4, n_kc)).astype(float)
    glomeruli = np.array(["A", "A", "B", "B", "C", "C"], dtype=str)
    seed, K = 6000, 3
    n_active = max(1, n_active_kcs(n_kc, 0.25))
    # encode_candidates asserts exact n_active with F=0.05; use the script helper
    # train_background uses fig18.encode_candidates with F. Build a J that
    # yields a stable coding level by going through train_background with the
    # real F on a larger fake circuit if needed. Here we compare W_bg only.
    W_list = []
    for _ in range(3):
        W_list.append(
            fig19b.train_background(
                J, W0, glomeruli, seed, K, "none", n_active_kcs(n_kc, F)
            )
        )
    # train_background uses fig18.encode_candidates which requires exactly
    # round(F*n_kc) winners. With n_kc=12, n_active=1. That works with normalize none.
    assert np.array_equal(W_list[0], W_list[1])
    assert np.array_equal(W_list[1], W_list[2])

    dummy_w = init_W_channels(W0)
    dummy_w = apply_depression_channel(
        dummy_w, (np.arange(n_kc) < 3).astype(float), 0, eta=0.8
    )
    obs = [
        fig19b.observe_labels_s1(dummy_w, W0, seed, K) for _ in range(3)
    ]
    assert np.array_equal(obs[0], obs[1])
    assert np.array_equal(obs[1], obs[2])

    ppl1_idx = np.array([1, 2], dtype=int)
    mbon11_idx = 1
    ch_any = fig19b.trained_channel_index(
        seed, K, "any", ppl1_idx, mbon11_idx, 4
    )
    ch_ppl1 = fig19b.trained_channel_index(
        seed, K, "ppl1", ppl1_idx, mbon11_idx, 4
    )
    ch_y = fig19b.trained_channel_index(
        seed, K, "y1pedc", ppl1_idx, mbon11_idx, 4
    )
    assert 0 <= ch_any < 4
    assert ch_ppl1 in set(ppl1_idx.tolist())
    assert ch_y == mbon11_idx


def test_search_restriction_equals_max_of_singleton_channel_scores():
    """Searching only S is the max of the per-channel scores on S.

    Biologically: the decoder that is told the memory is in a shock
    compartment simply ignores the other MBON channels' scores.
    """
    fig19b = _load_fig19b()
    f18 = fig19b.fig18()
    rng = np.random.default_rng(7)
    n_channels, n_kc, n_odors = 4, 16, 5
    W0 = rng.integers(1, 6, size=(n_channels, n_kc)).astype(float)
    W = W0.copy()
    k_codes = np.zeros((n_odors, n_kc), dtype=float)
    for i in range(n_odors):
        idx = rng.choice(n_kc, size=4, replace=False)
        k_codes[i, idx] = 1.0
        if i < 2:
            W = apply_depression_channel(W, k_codes[i], i, eta=0.8)
    observed = fig19b.observe_labels_s1(W, W0, seed=6000, K=2)
    connected = W0 > 0.0
    p_kc = np.full(n_kc, 0.05)
    _s, _p, prior_info = f18.fit_unknown_prior(
        observed, connected, k_codes, "labels_s1", p_kc, f18.LLR_FLOOR
    )
    S = np.array([0, 2], dtype=int)
    subset = fig19b.score_decoders_on_rows(
        observed, W0, connected, k_codes, p_kc, prior_info, S
    )
    singles = [
        fig19b.score_decoders_on_rows(
            observed,
            W0,
            connected,
            k_codes,
            p_kc,
            prior_info,
            np.array([m], dtype=int),
        )
        for m in S
    ]
    for decoder in fig19b.DECODERS:
        stacked = np.vstack([s[decoder] for s in singles])
        expected = stacked.max(axis=0)
        assert np.allclose(subset[decoder], expected, atol=1e-9), decoder


def test_grid_constants():
    """Figure 19b grid: 96 flies, three loads, six conditions, three decoders."""
    fig19b = _load_fig19b()
    assert fig19b.K_VALUES == [1, 20, 160]
    assert fig19b.SEED_START == 6000
    assert fig19b.N_SEEDS == 96
    seeds = fig19b.seeds_for_k(1, fig19b.SEED_START, fig19b.N_SEEDS)
    assert seeds == list(range(6000, 6096))
    assert fig19b.seeds_for_k(160, fig19b.SEED_START, fig19b.N_SEEDS) == seeds
    assert fig19b.CONDITIONS == (
        "random_any_all",
        "door_any_all",
        "door_ppl1_all",
        "door_ppl1_ppl1",
        "door_y1pedc_all",
        "door_y1pedc_y1pedc",
    )
    assert fig19b.DECODERS == ("binomial", "model_known", "model_unknown")
    assert fig19b.BACKGROUND_STREAM == 1951
    assert fig19b.TRAINED_CHANNEL_STREAM == 1952
    assert fig19b.RANDOM_ODOR_STREAM == 1953
    assert fig19b.MICROSCOPE_STREAM == 1954
    assert fig19b.expected_n_rows() == 18


def test_contrast_pairing_known_difference():
    """Paired C2-C1 difference is the same-fly credit gap, not an unpaired mean.

    Biologically: each contrast holds the fly fixed and changes one thing
    (here, a +0.25 credit for every even seed).
    """
    summary = _load_fig19b_summary()
    rows: list[dict[str, str]] = []
    for seed in range(6000, 6004):
        c1 = 0.25 if seed % 2 == 0 else 0.0
        c2 = c1 + 0.25
        for cond, credit in (("random_any_all", c1), ("door_any_all", c2)):
            rows.append(
                {
                    "seed": str(seed),
                    "K": "1",
                    "condition": cond,
                    "decoder": "binomial",
                    "trained_odor": "x",
                    "trained_channel": "MBON11",
                    "correct_credit": str(credit),
                    "rank": "1",
                }
            )
        # Fill the other conditions so contrasts() can still pair C3-C2 etc.
        for cond in summary.CONDITION_ORDER[2:]:
            rows.append(
                {
                    "seed": str(seed),
                    "K": "1",
                    "condition": cond,
                    "decoder": "binomial",
                    "trained_odor": "x",
                    "trained_channel": "MBON11",
                    "correct_credit": "0.0",
                    "rank": "2",
                }
            )
    # contrasts() iterates every decoder; add dummy rows for the other two
    # so C2-C1 for binomial is the only one we assert, but all pairs exist.
    extra: list[dict[str, str]] = []
    for row in rows:
        for decoder in ("model_known", "model_unknown"):
            copy = dict(row)
            copy["decoder"] = decoder
            extra.append(copy)
    rows.extend(extra)
    out = summary.contrasts(rows)
    c2c1 = [
        r
        for r in out
        if r["contrast"] == "C2-C1" and r["decoder"] == "binomial" and r["K"] == 1
    ]
    assert len(c2c1) == 1
    assert c2c1[0]["n_flies"] == 4
    assert c2c1[0]["mean_diff"] == pytest.approx(0.25)
    # All four diffs are exactly 0.25, so sd=0 and the interval collapses.
    assert c2c1[0]["ci_low"] == pytest.approx(0.25)
    assert c2c1[0]["ci_high"] == pytest.approx(0.25)
