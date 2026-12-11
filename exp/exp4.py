"""Experiment 4: physical crash-risk bounds under nested quote sets and bootstrap uncertainty (Table 1).

Run from the repository root:  python -m exp.exp4
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.bootstrap import stratified_bootstrap
from src.panel import accepted_flag, bounds_table, load_panel
from src.reporting import save_table

SETS = config.QUOTE_SETS
LAYERS = (("put_pair", "local_eight"), ("local_eight", "put_wing"), ("put_wing", "all_otm"))


def wide_widths(bnd: pd.DataFrame) -> pd.DataFrame:
    """One row per cross section: probability widths (percentage points) under each quote set and acceptance flags."""
    b = bnd.assign(w_q=100 * (bnd["q_hi"] - bnd["q_lo"]),
                   acc=accepted_flag(bnd))
    w = b.pivot(index="i", columns="set", values="w_q")
    acc = b.pivot(index="i", columns="set", values="acc")
    meta = b[b["set"] == "all_otm"].set_index("i")[["obs_date", "horizon"]]
    out = meta.join(w.add_prefix("w_")).join(acc.add_prefix("acc_"))
    out["matched"] = acc[list(SETS)].all(axis=1)
    return out.sort_values(["horizon", "obs_date"])


def panel_a(bnd: pd.DataFrame) -> pd.DataFrame:
    """Medians of endpoints (q, l in percent; s in percentage points) by horizon and quote set (Table 1 Panel A)."""
    rows = []
    b = bnd[bnd["ok"] & bnd["q_hi"].notna()]
    for (h, s), g in b.groupby(["horizon", "set"]):
        d = g.dropna(subset=["s_lo", "s_hi"])
        rows.append({"horizon": h, "set": s, "n_prob": len(g), "n_depth": len(d), "median_quotes": g["n_quotes"].median(),
                     "q_lo_pct": 100 * g["q_lo"].median(), "q_hi_pct": 100 * g["q_hi"].median(),
                     "l_lo_pct": 100 * g["l_lo"].median(), "l_hi_pct": 100 * g["l_hi"].median(),
                     "s_lo_pp": 100 * d["s_lo"].median(), "s_hi_pp": 100 * d["s_hi"].median(),
                     "decline_lo_pct": 100 * ((1 - config.K_CRASH) + d["s_lo"].median()),
                     "decline_hi_pct": 100 * ((1 - config.K_CRASH) + d["s_hi"].median())})
    return pd.DataFrame(rows)


def reduction_stats(w: dict[int, np.ndarray]) -> dict[str, float]:
    """Medians by horizon of the total (Panel B) and layer (Panel C) proportional reductions; w[h] has columns SETS."""
    out = {}
    for h, a in w.items():
        pair, loc, wing, allo = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
        out[f"total_{h}"] = float(np.median(100 * (pair - allo) / pair))
        for name, (x, y) in zip(("pair_local8", "local8_wing", "wing_all"), ((pair, loc), (loc, wing), (wing, allo))):
            out[f"{name}_{h}"] = float(np.median(100 * (x - y) / x))
    return out


def panels_bc(widths: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Panel B (median widths, total reduction) and Panel C (layer reductions) with bootstrap intervals."""
    m = widths[widths["matched"] & (widths["w_put_pair"] > 0)]
    groups = {}
    for h in config.HORIZONS:
        g = m[m["horizon"] == h].sort_values("obs_date")
        groups[h] = g[[f"w_{s}" for s in SETS]].to_numpy()
    point = reduction_stats(groups)
    ci = stratified_bootstrap(groups, reduction_stats, config.BOOT_REPS, config.BOOT_BLOCK, config.BOOT_LEVEL, config.BOOT_SEED)
    rows_b, rows_c = [], []
    for h in config.HORIZONS:
        g = m[m["horizon"] == h]
        rows_b.append({"horizon": h, "n": len(g), **{f"median_w_{s}": g[f"w_{s}"].median() for s in SETS},
                       "total_reduction_pct": point[f"total_{h}"], "ci_lo": ci[f"total_{h}"][0], "ci_hi": ci[f"total_{h}"][1]})
        for name in ("pair_local8", "local8_wing", "wing_all"):
            rows_c.append({"horizon": h, "layer": name, "reduction_pct": point[f"{name}_{h}"],
                           "ci_lo": ci[f"{name}_{h}"][0], "ci_hi": ci[f"{name}_{h}"][1]})
    return pd.DataFrame(rows_b), pd.DataFrame(rows_c)


def main() -> dict:
    panel = load_panel()
    bnd = bounds_table(panel)
    widths = wide_widths(bnd)
    a, (b, c) = panel_a(bnd), panels_bc(widths)
    save_table(a, "exp4_panel_a")
    save_table(b, "exp4_panel_b")
    save_table(c, "exp4_panel_c")
    print(a.to_string(index=False), b.to_string(index=False), c.to_string(index=False), sep="\n\n")
    return {"panel_a": a, "panel_b": b, "panel_c": c}


if __name__ == "__main__":
    main()
