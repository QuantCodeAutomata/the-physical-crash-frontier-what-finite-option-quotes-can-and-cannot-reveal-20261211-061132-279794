"""Experiment 2: vanishing crash-risk lower bounds without right-tail control (Proposition 3.3) and the gamma = 2
unbounded outer relaxation (Eq. 18).  Run from the repository root:  python -m exp.exp2
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src import config
from src.crash_program import CrashProgram
from src.reporting import save_figure, save_table
from src.vanishing import base_measure, call_bands, quote_slack, risk_moments, sequence_measure

U_MINUS = (0.30, 0.60)  # open interval U_- inside (0, 1) away from strikes and K; implementation choice
U_PLUS = (1.15, 1.30)  # open interval U_+ inside (1, inf) away from strikes; implementation choice


def sequence_table(x0, p0, k, c_lo, c_hi) -> pd.DataFrame:
    """Q_H diagnostics for every gamma > 1 and H in the grid (Appendix A.3)."""
    rows = []
    for g in (g for g in config.EXP2_GAMMAS if g > 1):
        base = risk_moments(x0, p0, g)
        for H in config.EXP2_H_GRID:
            s = sequence_measure(x0, p0, U_MINUS, U_PLUS, H, g)
            m = risk_moments(s["x"], s["w"], g)
            rows.append({
                "gamma": g, "H": H, "valid": s["valid"], "mass_error": abs(s["w"].sum() - 1.0),
                "mean_error": abs(s["w"] @ s["x"] - 1.0), "quote_slack": quote_slack(s["x"], s["w"], k, c_lo, c_hi),
                "M_gamma": m["M"], "M_pred": base["M"] + H ** ((g - 1) / 2), "q": m["q"], "l": m["l"], "s": m["s"],
                "A_bound_ok": 0 <= m["A_g"] <= config.K_CRASH ** g + 1e-12,
            })
    return pd.DataFrame(rows)


def small_gamma_table(x0, p0, k, c_lo, c_hi, rng: np.random.Generator) -> pd.DataFrame:
    """Jensen check for gamma <= 1: M_gamma <= 1 for the same distant-atom constructions and random unit-mean measures."""
    rows = []
    for g in (g for g in config.EXP2_GAMMAS if g <= 1):
        base = risk_moments(x0, p0, g)
        max_M = base["M"]
        min_s = base["s"]
        for H in config.EXP2_H_GRID:
            for eps in (None, 1e-3, 1e-5):
                s = sequence_measure(x0, p0, U_MINUS, U_PLUS, H, 2.0, eps=eps)
                if not s["valid"]:
                    continue
                m = risk_moments(s["x"], s["w"], g)
                max_M = max(max_M, m["M"])
                min_s = min(min_s, m["s"])
        for _ in range(2000):  # random unit-mean measures with a distant atom
            n = int(rng.integers(3, 12))
            x = np.append(rng.uniform(0, 3, n), 10 ** rng.uniform(1, 6))
            w = rng.dirichlet(np.ones(n + 1))
            w *= 1.0 / (w @ x)  # unit mean via rescaling, then renormalize mass below
            if w.sum() > 1:
                continue
            x = np.append(x, 0.0)  # mass at zero absorbs the remainder
            w = np.append(w, 1.0 - w.sum())
            max_M = max(max_M, float(w @ x**g))
        rows.append({"gamma": g, "max_M_gamma": max_M, "jensen_bound": 1.0, "base_depth_s": base["s"], "min_depth_s": min_s,
                     "bounded_below_one": max_M <= 1.0 + 1e-12})
    return pd.DataFrame(rows)


def relaxation_table(k, c_lo, c_hi) -> tuple[pd.DataFrame, dict]:
    """Bounded (B = 5) versus unbounded outer-relaxation depth interval and probability lower endpoints."""
    K = config.K_CRASH
    bounded = CrashProgram(k, c_lo, c_hi)
    relaxed = CrashProgram(k, c_lo, c_hi, unbounded=True)
    mb_b, mb_r = bounded.marginal_bounds(), relaxed.marginal_bounds()
    sb, sr = bounded.depth_interval(), relaxed.depth_interval()
    out = {
        "q_lo_B5": mb_b["q_lo"], "q_hi_B5": mb_b["q_hi"], "q_lo_relaxed": mb_r["q_lo"], "q_hi_relaxed": mb_r["q_hi"],
        "s_lo_B5": sb[0], "s_hi_B5": sb[1], "s_lo_relaxed": sr[0], "s_hi_relaxed": sr[1],
        "width_ratio_relaxed_to_B5": (sr[1] - sr[0]) / (sb[1] - sb[0]),
        "nested_B5_in_relaxed": sr[0] <= sb[0] + config.NEST_TOL and sb[1] <= sr[1] + config.NEST_TOL,
        "relaxed_in_0_K": -config.NEST_TOL <= sr[0] and sr[1] <= K + config.NEST_TOL,
    }
    return pd.DataFrame([out]), out


def main() -> dict:
    x0, p0 = base_measure(config.EXP2_BASE_ATOMS)
    k = np.asarray(config.EXP2_STRIKES, float)
    c_lo, c_hi = call_bands(x0, p0, k)
    seq = sequence_table(x0, p0, k, c_lo, c_hi)
    small = small_gamma_table(x0, p0, k, c_lo, c_hi, np.random.default_rng(config.EXP2_SEED))
    relax_df, relax = relaxation_table(k, c_lo, c_hi)
    save_table(seq, "exp2_sequence")
    save_table(small, "exp2_small_gamma")
    save_table(relax_df, "exp2_relaxation")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for g, d in seq.groupby("gamma"):
        axes[0].loglog(d["H"], d["M_gamma"], marker="o", label=f"gamma={g}")
        axes[1].loglog(d["H"], d["q"], marker="o", label=f"gamma={g}")
        axes[2].loglog(d["H"], d["l"], marker="o", label=f"gamma={g}")
    for ax, t in zip(axes, ("M_gamma(Q_H)", "crash probability q", "shortfall l")):
        ax.set_xlabel("H")
        ax.set_ylabel(t)
        ax.set_title(t + " along Q_H")
        ax.legend(fontsize=7)
    save_figure(fig, "exp2_sequence")
    print(seq.to_string())
    print(small.to_string())
    print(relax_df.T.to_string())
    return {"seq": seq, "small": small, "relax": relax}


if __name__ == "__main__":
    main()
