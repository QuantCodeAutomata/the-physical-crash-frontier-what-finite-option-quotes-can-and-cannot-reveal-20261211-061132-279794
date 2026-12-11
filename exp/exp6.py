"""Experiment 6: information beyond marginal intervals: normalized support gaps and quote-layer attribution (Figure 3).

Run from the repository root:  python -m exp.exp6
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.panel import bounds_table, cached_table, load_panel, matched_sections, parallel_map, program_for
from src.quotes import quote_set
from src.reporting import save_figure, save_table

SQ = 1.0 / np.sqrt(2.0)
LABELS = {(1, 1): "high q, high l", (1, -1): "high q, low l", (-1, 1): "low q, high l", (-1, -1): "low q, low l"}
_PANEL: list[dict] = []


def normalized_supports(sec: dict) -> dict:
    """Normalized supports (Eq. 20) of every quote set in the four diagonal directions, and the marginal rectangles.

    Coordinates: q_bar = (q - q_pair^-)/w_q^pair, l_bar = (l - l_pair^-)/w_l^pair.
    Returns dict with 'wq', 'wl' and, per set, 'H' (direction -> support) and 'box' (q_lo, q_hi, l_lo, l_hi normalized).
    """
    progs = {s: program_for(quote_set(sec["norm"], s)) for s in config.QUOTE_SETS}
    pair = progs["put_pair"].marginal_bounds()
    wq, wl = pair["q_hi"] - pair["q_lo"], pair["l_hi"] - pair["l_lo"]
    out = {"wq": wq, "wl": wl}
    for s, prog in progs.items():
        m = prog.marginal_bounds()
        H = {}
        for d in config.DIAG_DIRECTIONS:
            uq, ul = d[0] * SQ, d[1] * SQ
            h, _, _ = prog.support(uq / wq, ul / wl)
            H[d] = h - (uq * pair["q_lo"] / wq + ul * pair["l_lo"] / wl)
        out[s] = {"H": H, "box": ((m["q_lo"] - pair["q_lo"]) / wq, (m["q_hi"] - pair["q_lo"]) / wq,
                                  (m["l_lo"] - pair["l_lo"]) / wl, (m["l_hi"] - pair["l_lo"]) / wl)}
    return out


def box_support(box: tuple[float, float, float, float], u: tuple[float, float]) -> float:
    """Support function of the rectangle [q_lo, q_hi] x [l_lo, l_hi]."""
    return (u[0] * (box[1] if u[0] > 0 else box[0])) + (u[1] * (box[3] if u[1] > 0 else box[2]))


def _job(i: int) -> dict:
    try:
        r = normalized_supports(_PANEL[i])
    except Exception:  # a failed section is dropped, as it fails numerical acceptance
        return {"i": i, "ok": False}
    row = {"i": i, "ok": True, "wq": r["wq"], "wl": r["wl"]}
    for s in config.QUOTE_SETS:
        for d in config.DIAG_DIRECTIONS:
            row[f"H_{s}_{d[0]}_{d[1]}"] = r[s]["H"][d]
        row[f"HB_{s}_all"] = np.nan
    for d in config.DIAG_DIRECTIONS:
        u = (d[0] * SQ, d[1] * SQ)
        row[f"HB_all_otm_{d[0]}_{d[1]}"] = box_support(r["all_otm"]["box"], u)
    return row


def support_table(panel: list[dict], idx: list[int]) -> pd.DataFrame:
    """Per-section normalized supports for the matched sections (cached outside the repository)."""
    def produce() -> pd.DataFrame:
        global _PANEL
        _PANEL = panel
        return pd.DataFrame(parallel_map(_job, idx))
    return cached_table(f"exp6_supports_{len(panel)}_{len(idx)}", produce)


def gap_tables(t: pd.DataFrame, horizons: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Panel A (median gaps and unit conversions) and Panel B (layer contractions) by horizon and direction."""
    t = t[t["ok"]].assign(horizon=horizons.reindex(t["i"]).to_numpy())
    rows_a, rows_b = [], []
    layers = (("put_pair", "local_eight"), ("local_eight", "put_wing"), ("put_wing", "all_otm"))
    for d in config.DIAG_DIRECTIONS:
        key = f"{d[0]}_{d[1]}"
        g = t[f"HB_all_otm_{key}"] - t[f"H_all_otm_{key}"]
        prob_adj = 100 * g * t["wq"] / abs(d[0] * SQ)
        short_adj = 1e4 * g * t["wl"] / abs(d[1] * SQ)
        for h in config.HORIZONS:
            m = t["horizon"] == h
            rows_a.append({"direction": LABELS[d], "horizon": h, "n": int(m.sum()), "median_gap_pct": 100 * g[m].median(),
                           "median_prob_adjust_pp": prob_adj[m].median(), "median_shortfall_adjust_bp": short_adj[m].median()})
            for a, b in layers:
                c = t[f"H_{a}_{key}"] - t[f"H_{b}_{key}"]
                rows_b.append({"direction": LABELS[d], "horizon": h, "layer": f"{a}->{b}", "median_contraction_pct": 100 * c[m].median()})
    return pd.DataFrame(rows_a), pd.DataFrame(rows_b)


def main() -> dict:
    panel = load_panel()
    bnd = bounds_table(panel)
    idx = matched_sections(bnd)
    t = support_table(panel, idx)
    horizons = pd.Series({i: s["horizon"] for i, s in enumerate(panel)})
    a, b = gap_tables(t, horizons)
    save_table(a, "exp6_panel_a")
    save_table(b, "exp6_panel_b")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for d in config.DIAG_DIRECTIONS:
        s = a[a["direction"] == LABELS[d]]
        axes[0].plot(s["horizon"], s["median_gap_pct"], marker="o", label=LABELS[d])
        sb = b[(b["direction"] == LABELS[d])].groupby("layer", sort=False)["median_contraction_pct"].median()
        axes[1].plot(range(len(sb)), sb.to_numpy(), marker="o", label=LABELS[d])
    axes[1].set_xticks(range(3), ["pair->local8", "local8->wing", "wing->all"])
    axes[0].set(xlabel="horizon (days)", ylabel="median support gap (% of put-pair scale)", title="A: marginal rectangle vs frontier")
    axes[1].set(xlabel="quote layer", ylabel="median contraction (% of put-pair scale)", title="B: layer attribution")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    save_figure(fig, "exp6_fig3_support_gaps")
    print(f"matched sections used: {len(idx)}", a.to_string(index=False), b.to_string(index=False), sep="\n\n")
    return {"panel_a": a, "panel_b": b}


if __name__ == "__main__":
    main()
