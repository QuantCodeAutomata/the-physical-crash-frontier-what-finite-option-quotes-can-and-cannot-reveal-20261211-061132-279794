"""Experiment 5: joint physical crash frontiers across market states and scenario feasibility tests (Figures 1 and 2).

Run from the repository root:  python -m exp.exp5
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.frontier import trace_frontier
from src.panel import bounds_table, load_panel, program_for
from src.quotes import quote_set
from src.reporting import save_figure, save_table

SCENARIO_FRACTIONS = (0.5, 0.8, 0.95)  # proposed probabilities as fractions of the marginal upper bound; implementation choice


def find_section(panel: list[dict], date: str, horizon: int) -> int:
    """Index of the cross section observed on `date` at `horizon` days."""
    for i, s in enumerate(panel):
        if s["obs_date"] == pd.Timestamp(date) and s["horizon"] == horizon:
            return i
    raise KeyError(f"no cross section for {date} at {horizon} days")


def trace_all_sets(sec: dict) -> dict[str, dict]:
    """Frontiers under the four nested quote sets, scaled by the put-pair marginal widths (Section 4.2)."""
    pair = program_for(quote_set(sec["norm"], "put_pair"))
    m = pair.marginal_bounds()
    wq, wl = m["q_hi"] - m["q_lo"], m["l_hi"] - m["l_lo"]
    out = {}
    for name in config.QUOTE_SETS:
        prog = program_for(quote_set(sec["norm"], name))
        out[name] = trace_frontier(prog, wq, wl, q0=m["q_lo"], l0=m["l_lo"])
        out[name]["scale"] = (wq, wl)
    return out


def scenario_tests(sec: dict, name: str = "all_otm") -> pd.DataFrame:
    """Joint scenario test at fixed probability (Section 4.2): marginal-implied versus joint-allowed conditional decline."""
    prog = program_for(quote_set(sec["norm"], name))
    m = prog.marginal_bounds()
    pair = program_for(quote_set(sec["norm"], "put_pair")).marginal_bounds()
    wq, wl = pair["q_hi"] - pair["q_lo"], pair["l_hi"] - pair["l_lo"]
    K = config.K_CRASH
    rows = []
    for f in SCENARIO_FRACTIONS:
        q0 = m["q_lo"] + f * (m["q_hi"] - m["q_lo"])
        l_min, l_max = prog.l_range_at_q(q0)
        d_marg = m["l_hi"] / q0 + (1 - K)
        d_joint = l_max / q0 + (1 - K)
        l_corner = q0 * (d_marg - (1 - K))
        rows.append({"q0_pct": 100 * q0, "l_marginal_max_pct": 100 * m["l_hi"], "l_joint_max_pct": 100 * l_max,
                     "decline_marginal_pct": 100 * d_marg, "decline_joint_pct": 100 * d_joint,
                     "corner_feasible": prog.is_feasible(q0, l_corner, wq, wl),
                     "interior_feasible": prog.is_feasible(q0, 0.5 * (l_min + l_max), wq, wl),
                     "q0_in_marginal": bool(m["q_lo"] <= q0 <= m["q_hi"]), "l_in_marginal": True})
    return pd.DataFrame(rows)


def draw(ax: plt.Axes, fronts: dict[str, dict], title: str) -> None:
    """Outer envelopes (percent coordinates) of the nested quote sets on one axis."""
    colors = dict(zip(config.QUOTE_SETS, ("tab:blue", "tab:orange", "tab:green", "tab:red")))
    for name, f in fronts.items():
        poly = 100 * np.vstack([f["p_out"], f["p_out"][:1]])
        ax.plot(poly[:, 0], poly[:, 1], color=colors[name], label=name.replace("_", " "))
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("physical crash probability q (%)")
    ax.set_ylabel("unconditional shortfall l (% of forward)")


def figure(panel: list[dict], states: list[tuple[str, int]], fname: str, suptitle: str) -> list[dict]:
    """One panel per (date, horizon); returns gap diagnostics per state and quote set."""
    ncol = 2
    fig, axes = plt.subplots(-(-len(states) // ncol), ncol, figsize=(10, 4 * -(-len(states) // ncol)), squeeze=False)
    diag = []
    for ax, (date, h) in zip(axes.ravel(), states):
        fronts = trace_all_sets(panel[find_section(panel, date, h)])
        draw(ax, fronts, f"{date}, {h}-day")
        for name, f in fronts.items():
            diag.append({"date": date, "horizon": h, "set": name, "n_dir": f["n_dir"], "gap_pct_of_pair_scale": 100 * f["gap"],
                         "converged": f["converged"]})
    for ax in axes.ravel()[len(states):]:
        ax.axis("off")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(suptitle)
    fig.tight_layout()
    save_figure(fig, fname)
    return diag


def market_states(panel: list[dict]) -> list[tuple[str, int]]:
    """30-day states: the paper's 8 June 2022 selloff plus the calmest and most stressed available dates."""
    bnd = bounds_table(panel)
    a = bnd[(bnd["set"] == "all_otm") & (bnd["horizon"] == 30) & bnd["ok"]]
    calm, stress = a.loc[a["q_hi"].idxmin()], a.loc[a["q_hi"].idxmax()]
    dates = [*config.FIG1_DATES, str(calm["obs_date"].date()), str(stress["obs_date"].date())]
    return [(d, 30) for d in dict.fromkeys(dates)]


def main() -> dict:
    panel = load_panel()
    states = market_states(panel)
    diag = figure(panel, states, "exp5_fig1_market_states", "Physical crash frontiers across 30-day market states")
    diag += figure(panel, [(config.EXP5_SCENARIO_DATE, h) for h in config.HORIZONS], "exp5_fig2_horizons",
                   "Physical crash frontiers across horizons")
    gaps = pd.DataFrame(diag)
    sc = scenario_tests(panel[find_section(panel, config.EXP5_SCENARIO_DATE, 30)])
    save_table(gaps, "exp5_gaps")
    save_table(sc, "exp5_scenarios")
    print(gaps.to_string(index=False), sc.to_string(index=False), sep="\n\n")
    return {"gaps": gaps, "scenarios": sc}


if __name__ == "__main__":
    main()
