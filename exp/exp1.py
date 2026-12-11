"""Experiment 1: exact SOCP representation of the physical crash frontier and Algorithm 1 on synthetic quotes.

Validates Theorem 3.2 / Algorithm 1 at gamma = 2 on a synthetic cross section that satisfies Assumption 3.1.
Run from the repository root:  python -m exp.exp1
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data.generate_synthetic import synthetic_cross_section
from src import config
from src.crash_program import CrashProgram
from src.frontier import direction_angles, polygon_support, trace_frontier
from src.reference_lp import grid_support
from src.reporting import save_figure, save_table


def main() -> dict:
    syn = synthetic_cross_section()
    K = config.K_CRASH
    prog = CrashProgram(syn["k"], syn["c_lo"], syn["c_hi"])
    mb = prog.marginal_bounds()
    wq, wl = mb["q_hi"] - mb["q_lo"], mb["l_hi"] - mb["l_lo"]
    origin, scale = np.array([mb["q_lo"], mb["l_lo"]]), np.array([wq, wl])
    rows: list[dict] = []

    def add(check: str, value, passed: bool, detail: str = "") -> None:
        rows.append({"check": check, "value": value, "passed": bool(passed), "detail": detail})

    # (b) Theorem 2.2 and the witness measure Q*
    x, p = syn["x"], syn["p"]
    M = p @ x**2
    A2, A3 = p @ (x**2 * (x <= K)), p @ (x**3 * (x <= K))
    q_w, l_w = A2 / M, (K * A2 - A3) / M
    add("marginal q_lo", mb["q_lo"], mb["q_lo"] >= 0)
    add("marginal q_hi", mb["q_hi"], mb["q_hi"] <= 1)
    add("marginal l_lo", mb["l_lo"], mb["l_lo"] >= 0)
    add("marginal l_hi", mb["l_hi"], mb["l_hi"] <= K * mb["q_hi"] + 1e-9, "l <= K q")
    add("witness (q*, l*) inside rectangle", f"({q_w:.5f}, {l_w:.6f})",
        mb["q_lo"] - 1e-7 <= q_w <= mb["q_hi"] + 1e-7 and mb["l_lo"] - 1e-7 <= l_w <= mb["l_hi"] + 1e-7)
    add("witness feasible with both targets fixed", prog.distance_to(q_w, l_w, wq, wl), prog.is_feasible(q_w, l_w, wq, wl))

    # (c) support values against an independent brute-force LP over measures on a fine grid
    diffs = []
    for t in direction_angles(16):
        h, _, _ = prog.support(np.cos(t) / wq, np.sin(t) / wl)
        h_ref, _, _ = grid_support(syn["k"], syn["c_lo"], syn["c_hi"], np.cos(t) / wq, np.sin(t) / wl)
        diffs.append(h - h_ref)
    add("SOCP support minus grid-LP support, min over 16 directions (>= -1e-6)", min(diffs), min(diffs) >= -1e-6,
        "SOCP is an outer bound of any grid measure set")
    add("SOCP support minus grid-LP support, max over 16 directions", max(diffs), max(diffs) < 1e-2)

    # (a), (d) polygons and geometric gap under grid doubling
    gap_rows = []
    for n in (8, 16, 32, 64, 128):
        r = trace_frontier(prog, wq, wl, mb["q_lo"], mb["l_lo"], n0=n, n_max=n, tol=0.0)
        gap_rows.append({"n_dir": n, "gap_fraction_of_scale": r["gap"]})
    gaps = [g["gap_fraction_of_scale"] for g in gap_rows]
    add("gap decreases under doubling", gaps, all(a > b for a, b in zip(gaps[:-1], gaps[1:])))
    res = trace_frontier(prog, wq, wl, mb["q_lo"], mb["l_lo"])
    add("Algorithm 1 gap <= 1 percent", res["gap"], res["converged"], f"n_dir={res['n_dir']}")
    ang = direction_angles(1440)
    p_in, p_out = (res["p_in"] - origin) / scale, (res["p_out"] - origin) / scale
    add("P_in inside P_out (min support difference)", float((polygon_support(p_out, ang) - polygon_support(p_in, ang)).min()),
        np.all(polygon_support(p_in, ang) <= polygon_support(p_out, ang) + 1e-4))
    sweep = [prog.support(np.cos(t) / wq, np.sin(t) / wl)[0] - (np.cos(t) * mb["q_lo"] / wq + np.sin(t) * mb["l_lo"] / wl)
             for t in direction_angles(64)[1::2]]
    sup_out = polygon_support(p_out, direction_angles(64)[1::2])
    sup_in = polygon_support(p_in, direction_angles(64)[1::2])
    add("dense sweep: P_in <= H_Theta <= P_out", float(np.max(np.array(sweep) - sup_out)),
        np.all(np.array(sweep) <= sup_out + 1e-4) and np.all(sup_in <= np.array(sweep) + 1e-4))

    # (e) depth endpoints
    s_lo, s_hi = prog.depth_interval()
    add("depth interval in [0, K]", f"[{s_lo:.4f}, {s_hi:.4f}]", 0 <= s_lo <= s_hi <= K)
    add("witness depth inside depth interval", K - A3 / A2, s_lo - 1e-6 <= K - A3 / A2 <= s_hi + 1e-6)
    add("conditional average decline range", f"[{(1 - K) + s_lo:.4f}, {(1 - K) + s_hi:.4f}]", True, "(1 - K) + s")

    # (f) scenario tests
    q0 = 0.5 * (mb["q_lo"] + mb["q_hi"])
    lmin, lmax = prog.l_range_at_q(q0)
    add("conditional-depth interval at q0", f"[{(lmin / q0):.4f}, {(lmax / q0):.4f}]", 0 <= lmin <= lmax <= K * q0 + 1e-9)
    inside = [0.5 * (pt + res["points_in"][0]) for pt in res["points_in"][::8]]
    add("interior points of P_in feasible with fixed targets",
        sum(prog.is_feasible(q, l, wq, wl) for q, l in inside), all(prog.is_feasible(q, l, wq, wl) for q, l in inside))
    corner_q, corner_l = mb["q_hi"], mb["l_hi"]
    q_near = 0.97 * corner_q
    _, lmax_near = prog.l_range_at_q(q_near)
    infeasible = not prog.is_feasible(q_near, corner_l, wq, wl)
    add("rectangle corner (0.97 q_hi, l_hi) infeasible", prog.distance_to(q_near, corner_l, wq, wl), infeasible,
        f"joint l_max at q={q_near:.4f} is {lmax_near:.5f} < marginal l_hi {corner_l:.5f}")
    add("each coordinate satisfies its marginal bound", f"q={q_near:.4f}, l={corner_l:.5f}",
        mb["q_lo"] <= q_near <= mb["q_hi"] and mb["l_lo"] <= corner_l <= mb["l_hi"])

    table = pd.DataFrame(rows)
    save_table(table, "exp1_validation")
    save_table(pd.DataFrame(gap_rows), "exp1_gap_vs_grid")
    save_table(pd.DataFrame([{**mb, "s_lo": s_lo, "s_hi": s_hi, "q_witness": q_w, "l_witness": l_w, "gamma": config.GAMMA,
                              "K": K, "B": config.SUPPORT_B}]), "exp1_bounds")

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.fill(*(res["p_out"] * 100).T, alpha=0.2, color="C0", label="P_out")
    ax.fill(*(res["p_in"] * 100).T, alpha=0.5, color="C1", label="P_in")
    ax.plot([mb["q_lo"] * 100, mb["q_hi"] * 100, mb["q_hi"] * 100, mb["q_lo"] * 100, mb["q_lo"] * 100],
            [mb["l_lo"] * 100, mb["l_lo"] * 100, mb["l_hi"] * 100, mb["l_hi"] * 100, mb["l_lo"] * 100], "k--", label="marginal rectangle")
    ax.plot([q_w * 100], [l_w * 100], "r*", label="witness Q*")
    ax.plot([q_near * 100], [corner_l * 100], "kx", label="infeasible combination")
    ax.set_xlabel("crash probability q (%)")
    ax.set_ylabel("unconditional shortfall l (% of forward)")
    ax.set_title("Synthetic frontier (gamma=2, K=0.90)")
    ax.legend(fontsize=8)
    save_figure(fig, "exp1_frontier")
    print(table.to_string())
    return {"table": table, "all_passed": bool(table["passed"].all())}


if __name__ == "__main__":
    out = main()
    assert out["all_passed"], "validation checks failed"
