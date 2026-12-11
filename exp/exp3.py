"""Experiment 3: weekly SPX cross-section construction and interior-regularity verification (Assumption 3.1) by LP.

Run from the repository root:  python -m exp.exp3
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.panel import bounds_table, load_panel
from src.quotes import quote_set
from src.regularity import regularity_margin
from src.reporting import save_table


def regularity_table(panel: list[dict]) -> pd.DataFrame:
    """Optimal common margin of the regularity LP for every cross section and quote set."""
    rows = []
    for i, sec in enumerate(panel):
        for name in config.QUOTE_SETS:
            sub = quote_set(sec["norm"], name)
            margin = np.nan
            if len(sub) >= config.MIN_QUOTES_PER_SET:
                margin = regularity_margin(sub["k"].to_numpy(), sub["c_lo"].to_numpy(), sub["c_hi"].to_numpy())
            rows.append({"i": i, "obs_date": sec["obs_date"], "horizon": sec["horizon"], "set": name,
                         "n_quotes": len(sub), "margin": margin})
    return pd.DataFrame(rows)


def main() -> dict:
    panel = load_panel()
    reg = regularity_table(panel)
    bnd = bounds_table(panel)
    reg["regular"] = reg["margin"] > config.REG_MARGIN_MIN
    merged = reg.merge(bnd[["i", "set", "ok", "q_lo", "q_hi"]], on=["i", "set"])
    merged["accepted"] = merged["ok"] & merged["q_hi"].notna() & (merged["q_hi"] >= merged["q_lo"] - config.ZERO_TOL)

    all_otm = merged[merged["set"] == "all_otm"]
    wide = merged.pivot(index="i", columns="set", values="accepted")
    matched = wide[list(config.QUOTE_SETS)].all(axis=1)
    sec_h = pd.Series({i: s["horizon"] for i, s in enumerate(panel)})
    regular_all = reg.groupby("i")["regular"].all()
    weeks = pd.Series([s["obs_date"].to_period("W") for s in panel]).nunique()

    rows = []
    for h in (*config.HORIZONS, "all"):
        mask = pd.Series(True, index=sec_h.index) if h == "all" else sec_h == h
        a = all_otm.set_index("i")
        rows.append({
            "horizon": h,
            "sections": int(mask.sum()),
            "regular_all_otm": int(a.loc[mask[mask].index, "regular"].sum()),
            "regular_all_sets": int(regular_all[mask].sum()),
            "accepted_all_otm": int(a.loc[mask[mask].index, "accepted"].sum()),
            "matched_all_four_sets": int(matched[mask].sum()),
            "median_otm_quotes": float(a.loc[mask[mask].index, "n_quotes"].median()),
        })
    summary = pd.DataFrame(rows)
    summary["weeks"] = weeks
    margins = reg.groupby("set")["margin"].describe()[["count", "min", "50%", "max"]].reset_index()
    counts = reg.groupby("set")["n_quotes"].median().rename("median_quotes").reset_index()
    save_table(summary, "exp3_summary")
    save_table(margins.merge(counts, on="set"), "exp3_margins_by_quote_set")
    print(summary.to_string(index=False))
    return {"summary": summary}


if __name__ == "__main__":
    main()
