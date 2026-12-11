"""Shared pipeline over the SPX cross sections: panel construction, per-section bounds and cached tables.

Public interface:

    build_panel(raw)                                   -> list[dict]  one dict per cross section:
                                                          obs_date, expiry, horizon, disc, F, norm (see src/quotes.py)
    program_for(sub, K, gamma, B, unbounded)           -> CrashProgram built on a quote-set table (columns k, c_lo, c_hi)
    section_bounds(prog)                               -> dict(q_lo, q_hi, l_lo, l_hi, s_lo, s_hi, ok, n_inaccurate)
    set_bounds(sec, name, K, gamma, B)                 -> dict  bounds of one named nested quote set of a cross section
    cached_table(name, producer)                       -> DataFrame  pickled under /tmp (never inside the repository)
    parallel_map(fn, items, processes)                 -> list  multiprocessing map preserving order
"""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from data.data_loader import load_spx_quotes
from src import config
from src.crash_program import CrashProgram, SolverError
from src.quotes import prepare_cross_section, quote_set

CACHE_DIR = Path("/tmp/crash_frontier_cache/tables")


def build_panel(raw: pd.DataFrame) -> list[dict]:
    """Normalized cross sections, ordered by (observation date, horizon); unusable sections are dropped."""
    out = []
    for (d, e, h), df in raw.groupby(["obs_date", "expiry", "horizon"], sort=True):
        prep = prepare_cross_section(df)
        if prep is None:
            continue
        out.append({"obs_date": pd.Timestamp(d), "expiry": pd.Timestamp(e), "horizon": int(h), **prep})
    return out


def program_for(sub: pd.DataFrame, K: float = config.K_CRASH, gamma: int = config.GAMMA, B: float = config.SUPPORT_B,
                unbounded: bool = False) -> CrashProgram:
    """CrashProgram on the quotes of one quote set."""
    return CrashProgram(sub["k"].to_numpy(), sub["c_lo"].to_numpy(), sub["c_hi"].to_numpy(), K=K, B=B, gamma=gamma,
                        unbounded=unbounded)


def section_bounds(prog: CrashProgram, with_depth: bool = True) -> dict:
    """Algorithm 1, step 5: marginal bounds and (if q^+ > 0) the depth interval; `ok` is False if any program failed."""
    out = dict.fromkeys(("q_lo", "q_hi", "l_lo", "l_hi", "s_lo", "s_hi"), np.nan)
    out["ok"] = True
    try:
        out.update(prog.marginal_bounds())
        if with_depth and out["q_hi"] > config.ZERO_TOL:
            out["s_lo"], out["s_hi"] = prog.depth_interval()
    except SolverError:
        out["ok"] = False
    out["n_inaccurate"] = prog.n_inaccurate
    return out


def set_bounds(sec: dict, name: str, K: float = config.K_CRASH, gamma: int = config.GAMMA, B: float = config.SUPPORT_B,
               with_depth: bool = True) -> dict:
    """Bounds under one nested quote set of a cross section; rows have n_quotes = 0 and ok = False if the set is empty."""
    sub = quote_set(sec["norm"], name, K)
    if len(sub) < config.MIN_QUOTES_PER_SET:
        return {"q_lo": np.nan, "q_hi": np.nan, "l_lo": np.nan, "l_hi": np.nan, "s_lo": np.nan, "s_hi": np.nan,
                "ok": False, "n_inaccurate": 0, "n_quotes": len(sub)}
    return {**section_bounds(program_for(sub, K, gamma, B), with_depth), "n_quotes": len(sub)}


def cached_table(name: str, producer: Callable[[], pd.DataFrame]) -> pd.DataFrame:
    """Derived table stored outside the repository so reruns and later experiments reuse it."""
    path = CACHE_DIR / f"{name}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    df = producer()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_pickle(path)
    return df


def parallel_map(fn: Callable, items: list, processes: int = config.N_PROCESSES) -> list:
    """Order-preserving process-pool map (fork start so the panel is shared copy-on-write)."""
    if processes <= 1:
        return [fn(x) for x in items]
    with mp.get_context("fork").Pool(processes) as pool:
        return pool.map(fn, items, chunksize=1)


_PANEL: list[dict] = []


def _bounds_job(args: tuple) -> dict:
    i, name, K, gamma, B, with_depth = args
    sec = _PANEL[i]
    return {"i": i, "obs_date": sec["obs_date"], "horizon": sec["horizon"], "set": name,
            **set_bounds(sec, name, K, gamma, B, with_depth)}


def bounds_table(panel: list[dict], K: float = config.K_CRASH, gamma: int = config.GAMMA, B: float = config.SUPPORT_B,
                 sets: tuple[str, ...] = config.QUOTE_SETS, with_depth: bool = True, tag: str | None = None) -> pd.DataFrame:
    """Marginal bounds and depth intervals of every cross section under every quote set (cached under /tmp)."""
    def produce() -> pd.DataFrame:
        global _PANEL
        _PANEL = panel
        jobs = [(i, s, K, gamma, B, with_depth) for i in range(len(panel)) for s in sets]
        return pd.DataFrame(parallel_map(_bounds_job, jobs))

    key = tag or f"bounds_K{K:.2f}_g{gamma}_B{B:g}_{'-'.join(sets)}_{int(with_depth)}_{len(panel)}"
    return cached_table(key, produce)


def load_panel() -> list[dict]:
    """The normalized weekly SPX cross sections of the sample (raw quotes come from data/data_loader.py)."""
    raw = load_spx_quotes(config.SAMPLE_START, config.SAMPLE_END)
    return build_panel(raw)
