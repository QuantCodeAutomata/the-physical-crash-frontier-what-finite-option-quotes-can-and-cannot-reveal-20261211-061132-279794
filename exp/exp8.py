"""Experiment 8: support-cap sensitivity and the unbounded outer relaxation for crash probability and conditional depth (Figure 4).

Run from the repository root:  python -m exp.exp8
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.panel import (accepted_flag, bounds_table, cached_table, load_panel, parallel_map, program_for, robust_subsample)
from src.quotes import quote_set
from src.reporting import save_figure, save_table

_PANEL: list[dict] = []


def _relaxed_job(i: int) -> dict:
    """Unbounded outer relaxation (Eq. 18): q^- and the depth interval for the all-OTM quotes of section i."""
    sub = quote_set(_PANEL[i]["norm"], "all_otm")
    out = {"i": i, "q_lo": np.nan, "s_lo": np.nan, "s_hi": np.nan, "ok": True}
    try:
        prog = program_for(sub, unbounded=True)
        out["q_lo"] = max(-prog.support(-1.0, 0.0)[0], 0.0)
        out["s_lo"], out["s_hi"] = prog.depth_interval()
    except Exception:
        out["ok"] = False
    return out


def relaxed_table(panel: list[dict], idx: list[int]) -> pd.DataFrame:
    def produce() -> pd.DataFrame:
        global _PANEL
        _PANEL = panel
        return pd.DataFrame(parallel_map(_relaxed_job, idx))
    return cached_table(f"exp8_relaxed_{len(panel)}_{len(idx)}", produce)


def summarize(panel: list[dict], idx: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ratios to B = 5 (medians per horizon) and the B = 2 -> 10 change of the probability lower endpoint."""
    tabs = {B: bounds_table(panel, B=B, sets=("all_otm",)).set_index("i").loc[idx] for B in config.ROBUST_CAPS}
    rel = relaxed_table(panel, idx).set_index("i")
    base = tabs[5.0]
    ok = pd.Series(True, index=base.index)
    for t in tabs.values():
        ok &= accepted_flag(t.reset_index()).to_numpy() & t["s_lo"].notna().to_numpy()
    ok &= rel["ok"] & rel["s_lo"].notna()
    ws = {B: t["s_hi"] - t["s_lo"] for B, t in tabs.items()}
    ws["inf"] = rel["s_hi"] - rel["s_lo"]
    nest = ((tabs[5.0]["s_lo"] >= rel["s_lo"] - config.NEST_TOL) & (tabs[5.0]["s_hi"] <= rel["s_hi"] + config.NEST_TOL)
            & (rel["s_lo"] >= -config.NEST_TOL) & (rel["s_hi"] <= config.K_CRASH + config.NEST_TOL))
    rows, chg = [], []
    for h in config.HORIZONS:
        m = ok & (base["horizon"] == h)
        for key in (*config.ROBUST_CAPS, "inf"):
            qlo = rel["q_lo"] if key == "inf" else tabs[key]["q_lo"]
            qr = qlo[m] / base.loc[m, "q_lo"].where(base["q_lo"] > 1e-12)[m]
            rows.append({"horizon": h, "cap": key, "n": int(m.sum()), "median_q_lo_ratio_pct": 100 * qr.median(),
                         "median_q_lo_pct": 100 * qlo[m].median(),
                         "median_depth_width_ratio_pct": 100 * (ws[key][m] / ws[5.0][m]).median(),
                         "max_depth_width_ratio": float((ws[key][m] / ws[5.0][m]).max())})
        d = 100 * (tabs[2.0]["q_lo"] - tabs[10.0]["q_lo"])[m]
        chg.append({"horizon": h, "n": int(m.sum()), "median_q_lo_drop_pp": d.median(), "p95_q_lo_drop_pp": d.quantile(0.95),
                    "nesting_holds": int(nest[m].sum())})
    return pd.DataFrame(rows), pd.DataFrame(chg)


def main() -> dict:
    panel = load_panel()
    idx = robust_subsample(bounds_table(panel, sets=("all_otm",)))
    ratios, change = summarize(panel, idx)
    save_table(ratios, "exp8_ratios")
    save_table(change, "exp8_qlo_change")
    fig, ax = plt.subplots(figsize=(6, 4))
    for key, col in (("median_q_lo_ratio_pct", "tab:blue"), ("median_depth_width_ratio_pct", "gray")):
        for h in config.HORIZONS:
            s = ratios[ratios["horizon"] == h]
            ax.plot(range(len(s)), s[key].to_numpy(), color=col, marker="o", alpha=0.5 + 0.2 * config.HORIZONS.index(h))
    ax.set_xticks(range(4), ["B=2", "B=5", "B=10", "B=inf"])
    ax.set(ylabel="median ratio to B=5 (%)", title="Support-cap sensitivity (blue: q lower endpoint, gray: depth width)")
    save_figure(fig, "exp8_fig4_support_cap")
    print(f"subsample size: {len(idx)}", ratios.to_string(index=False), change.to_string(index=False), sep="\n\n")
    return {"ratios": ratios, "change": change}


if __name__ == "__main__":
    main()
