"""Properties of the pipeline on a reduced slice of real SPX quotes (three weeks, loaded once per session)."""

import pickle

import numpy as np
import pytest

from data.data_loader import load_spx_quotes
from src import config
from src.panel import build_panel, program_for
from src.quotes import quote_set

pytestmark = pytest.mark.market_data
SLICE = ("2023-06-14", "2023-06-28")


@pytest.fixture(scope="session")
def slice_panel(request):
    path = request.config.cache.mkdir("market_slice") / "raw.pkl"
    if path.exists():
        raw = pickle.loads(path.read_bytes())
    else:
        raw = load_spx_quotes(*SLICE)
        path.write_bytes(pickle.dumps(raw))
    return build_panel(raw)


def test_slice_has_all_horizons_and_valid_quotes(slice_panel):
    assert {s["horizon"] for s in slice_panel} == set(config.HORIZONS)
    for s in slice_panel:
        n = s["norm"]
        assert (n["k"] > 0).all() and (n["c_hi"] >= n["c_lo"]).all()
        assert s["disc"] > 0 and s["F"] > 0


def test_put_pair_straddles_threshold_and_sets_are_nested(slice_panel):
    sec = slice_panel[0]
    pair = quote_set(sec["norm"], "put_pair")
    assert len(pair) == 2 and pair["k"].min() <= config.K_CRASH <= pair["k"].max()
    sizes = [len(quote_set(sec["norm"], s)) for s in config.QUOTE_SETS]
    assert sizes == sorted(sizes)


def test_bounds_obey_theorem_2_2_and_width_shrinks_with_more_quotes(slice_panel):
    sec = slice_panel[0]
    widths = []
    for name in ("local_eight", "all_otm"):
        m = program_for(quote_set(sec["norm"], name)).marginal_bounds()
        assert 0 <= m["q_lo"] <= m["q_hi"] <= 1
        assert -1e-7 <= m["l_lo"] <= m["l_hi"] <= config.K_CRASH * m["q_hi"] + 1e-7
        widths.append(m["q_hi"] - m["q_lo"])
    assert widths[1] <= widths[0] + 1e-6


def test_depth_interval_in_zero_K(slice_panel):
    from src.panel import section_bounds

    b = section_bounds(program_for(quote_set(slice_panel[0]["norm"], "all_otm")))
    assert -1e-6 <= b["s_lo"] <= b["s_hi"] <= config.K_CRASH + 1e-6
