"""Unit tests of quote sets, the regularity LP, the vanishing-bound sequence and the synthetic generator."""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.quotes import quote_set, remove_group
from src.regularity import regularity_margin
from src.vanishing import base_measure, call_bands, risk_moments, sequence_measure


def _norm() -> pd.DataFrame:
    kp = np.array([0.70, 0.75, 0.80, 0.84, 0.86, 0.88, 0.89, 0.91, 0.93, 0.95, 0.97, 1.0])
    kc = np.array([1.02, 1.05, 1.10])
    k = np.concatenate([kp, kc])
    return pd.DataFrame({"k": k, "cp": ["P"] * len(kp) + ["C"] * len(kc), "c_lo": 0.01, "c_hi": 0.02})


def test_quote_sets_are_nested_and_pair_straddles_threshold():
    norm = _norm()
    sets = {n: quote_set(norm, n) for n in config.QUOTE_SETS}
    pair = sets["put_pair"]
    assert len(pair) == 2 and pair["k"].min() <= config.K_CRASH < pair["k"].max()
    for a, b in zip(config.QUOTE_SETS[:-1], config.QUOTE_SETS[1:]):
        assert set(sets[a].index) <= set(sets[b].index)
    assert len(sets["local_eight"]) == 2 + config.N_NEAR_PUTS
    assert (sets["put_wing"]["cp"] == "P").all() and len(sets["all_otm"]) == len(norm)


def test_ablations_remove_the_documented_groups():
    norm = _norm()
    local, pair = quote_set(norm, "local_eight"), quote_set(norm, "put_pair")
    assert len(remove_group(norm, "near_puts")) == len(norm) - config.N_NEAR_PUTS
    assert (remove_group(norm, "calls")["cp"] == "P").all()
    far = remove_group(norm, "far_puts")
    assert set(far.index) == set(local.index) | set(norm.index[norm["cp"] == "C"])
    assert set(pair.index) <= set(far.index)


def test_regularity_margin_positive_for_interior_witness(synth):
    assert regularity_margin(synth["k"], synth["c_lo"], synth["c_hi"]) > 0


def test_regularity_margin_nonpositive_for_inconsistent_quotes():
    k = np.array([0.8, 0.95])
    c_lo, c_hi = np.array([0.30, 0.01]), np.array([0.31, 0.02])  # call price must decrease in k
    assert regularity_margin(k, c_lo, c_hi) <= 1e-9


def test_base_measure_unit_mass_and_mean():
    x, w = base_measure((0.3, 0.6, 0.85, 1.0, 1.2, 1.6, 2.0))
    assert w.sum() == pytest.approx(1.0) and w @ x == pytest.approx(1.0) and (w > 0).all()


def test_sequence_preserves_mass_and_mean_and_risks_vanish():
    x, p = base_measure((0.3, 0.6, 0.85, 1.0, 1.2, 1.6, 2.0))
    gamma = 2.0
    out = {}
    for H in (1e3, 1e5):
        s = sequence_measure(x, p, (0.55, 0.65), (1.5, 1.7), H, gamma)
        assert s["valid"]
        assert s["w"].sum() == pytest.approx(1.0, abs=1e-9) and s["w"] @ s["x"] == pytest.approx(1.0, abs=1e-9)
        out[H] = risk_moments(s["x"], s["w"], gamma)
    assert out[1e5]["M"] > out[1e3]["M"] > 1.0
    assert out[1e5]["q"] < out[1e3]["q"] and out[1e5]["l"] < out[1e3]["l"]


def test_jensen_blocks_denominator_for_small_gamma():
    x, p = base_measure((0.3, 0.6, 0.85, 1.0, 1.2, 1.6, 2.0))
    for gamma in (0.5, 1.0):
        assert p @ x**gamma <= 1.0 + 1e-12


def test_call_bands_strictly_contain_base_prices():
    x, p = base_measure((0.3, 0.6, 0.85, 1.0, 1.2, 1.6, 2.0))
    k = np.array([0.7, 0.9, 1.1])
    lo, hi = call_bands(x, p, k)
    price = ((x[None, :] - k[:, None]).clip(min=0) * p).sum(1)
    assert (lo < price).all() and (price < hi).all()


def test_synthetic_cross_section_is_arbitrage_free_witness(synth):
    assert synth["p"].sum() == pytest.approx(1.0) and synth["p"] @ synth["x"] == pytest.approx(1.0, abs=1e-8)
    assert (synth["c_lo"] < synth["price"]).all() and (synth["price"] < synth["c_hi"]).all()
