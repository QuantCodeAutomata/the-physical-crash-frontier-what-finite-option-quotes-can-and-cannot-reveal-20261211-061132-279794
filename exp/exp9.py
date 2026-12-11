"""Experiment 9: substitution between nearby puts, the far put wing and calls in constraining crash probability (Section 4.3).

Run from the repository root:  python -m exp.exp9
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.panel import (accepted_flag, bounds_table, cached_table, load_panel, parallel_map, program_for, robust_subsample)
from src.quotes import remove_group
from src.reporting import save_table

CONFIGS = ("all_otm", "minus_near_puts", "minus_far_puts", "minus_calls")
GROUP = {"minus_near_puts": "near_puts", "minus_far_puts": "far_puts", "minus_calls": "calls"}
_PANEL: list[dict] = []


def _job(args: tuple) -> dict:
    i, name = args
    sec = _PANEL[i]
    try:
        m = program_for(sec["norm"] if name == "all_otm" else remove_group(sec["norm"], GROUP[name])).marginal_bounds()
        return {"i": i, "horizon": sec["horizon"], "config": name, "q_lo": m["q_lo"], "q_hi": m["q_hi"], "ok": True}
    except Exception:
        return {"i": i, "horizon": sec["horizon"], "config": name, "q_lo": np.nan, "q_hi": np.nan, "ok": False}


def widening_table(panel: list[dict], idx: list[int]) -> pd.DataFrame:
    def produce() -> pd.DataFrame:
        global _PANEL
        _PANEL = panel
        return pd.DataFrame(parallel_map(_job, [(i, c) for i in idx for c in CONFIGS]))
    return cached_table(f"exp9_widths_{len(panel)}_{len(idx)}", produce)


def main() -> dict:
    panel = load_panel()
    idx = robust_subsample(bounds_table(panel, sets=("all_otm",)))
    t = widening_table(panel, idx)
    t["w"] = 100 * (t["q_hi"] - t["q_lo"])
    t["acc"] = t["ok"] & (t["q_hi"] >= t["q_lo"] - config.ZERO_TOL)
    acc = t.pivot(index="i", columns="config", values="acc")[list(CONFIGS)].all(axis=1)
    w = t[t["i"].isin(acc.index[acc])].pivot(index="i", columns="config", values="w")
    h = t.drop_duplicates("i").set_index("i")["horizon"].reindex(w.index)
    rows = []
    for hz in config.HORIZONS:
        g = w[h == hz]
        rows.append({"horizon": hz, "n": len(g), "median_width_all_otm_pp": g["all_otm"].median(),
                     **{f"widening_{c}_pp": (g[c] - g["all_otm"]).median() for c in CONFIGS[1:]}})
    out = pd.DataFrame(rows)
    save_table(out, "exp9_substitution")
    print(f"subsample size: {len(idx)}", out.to_string(index=False), sep="\n\n")
    return {"substitution": out}


if __name__ == "__main__":
    main()
