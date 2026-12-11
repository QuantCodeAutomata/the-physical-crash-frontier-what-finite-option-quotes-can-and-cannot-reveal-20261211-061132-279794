"""Experiment 7: kernel (gamma = 1 vs gamma = 2) and crash-threshold (K = 0.85) sensitivity of crash-risk bounds (Table 2).

Run from the repository root:  python -m exp.exp7
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.panel import accepted_flag, bounds_table, load_panel
from src.reporting import save_table

ONE = ("all_otm",)


def widths(bnd: pd.DataFrame) -> pd.DataFrame:
    """Per cross section: accepted flags, probability width (pp), shortfall width (% of forward), depth width (pp)."""
    b = bnd[bnd["set"] == "all_otm"].set_index("i")
    return pd.DataFrame({"horizon": b["horizon"], "acc": accepted_flag(b), "depth_ok": accepted_flag(b) & b["s_lo"].notna(),
                         "q_lo": 100 * b["q_lo"], "q_hi": 100 * b["q_hi"], "w_q": 100 * (b["q_hi"] - b["q_lo"]),
                         "w_l": 100 * (b["l_hi"] - b["l_lo"]), "w_s": 100 * (b["s_hi"] - b["s_lo"])})


def panel_a(w1: pd.DataFrame, w2: pd.DataFrame) -> pd.DataFrame:
    """Median widths under both kernels and the median proportional probability-width reduction (K = 0.90, common sections)."""
    common = w1["acc"] & w2["acc"] & (w1["w_q"] > 0)
    rows = []
    for h in config.HORIZONS:
        m = common & (w1["horizon"] == h)
        md = m & w1["depth_ok"] & w2["depth_ok"]
        red = 100 * (w1["w_q"] - w2["w_q"]) / w1["w_q"]
        rows.append({"horizon": h, "n": int(m.sum()), "n_depth": int(md.sum()),
                     "wq_gamma1": w1.loc[m, "w_q"].median(), "wq_gamma2": w2.loc[m, "w_q"].median(),
                     "wl_gamma1": w1.loc[m, "w_l"].median(), "wl_gamma2": w2.loc[m, "w_l"].median(),
                     "ws_gamma1": w1.loc[md, "w_s"].median(), "ws_gamma2": w2.loc[md, "w_s"].median(),
                     "q_width_reduction_pct": red[m].median()})
    return pd.DataFrame(rows)


def panel_b(w: pd.DataFrame) -> pd.DataFrame:
    """Median probability endpoints and widths and depth widths at K = 0.85, gamma = 2."""
    rows = []
    for h in config.HORIZONS:
        m, md = w["acc"] & (w["horizon"] == h), w["depth_ok"] & (w["horizon"] == h)
        rows.append({"horizon": h, "n_prob": int(m.sum()), "n_depth": int(md.sum()), "q_lo_pct": w.loc[m, "q_lo"].median(),
                     "q_hi_pct": w.loc[m, "q_hi"].median(), "wq_pp": w.loc[m, "w_q"].median(), "ws_pp": w.loc[md, "w_s"].median()})
    return pd.DataFrame(rows)


def main() -> dict:
    panel = load_panel()
    w2 = widths(bounds_table(panel, sets=ONE))
    w1 = widths(bounds_table(panel, gamma=1, sets=ONE))
    w85 = widths(bounds_table(panel, K=config.K_ALT, sets=ONE))
    a, b = panel_a(w1, w2), panel_b(w85)
    save_table(a, "exp7_panel_a")
    save_table(b, "exp7_panel_b")
    print(a.to_string(index=False), b.to_string(index=False), sep="\n\n")
    return {"panel_a": a, "panel_b": b}


if __name__ == "__main__":
    main()
