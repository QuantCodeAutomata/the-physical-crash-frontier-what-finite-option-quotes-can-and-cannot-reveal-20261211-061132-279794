"""Brute-force reference for the support program: Charnes-Cooper LP over discrete measures on a fine grid (gamma = 2).

    grid_support(k, c_lo, c_hi, u_q, u_l, K, B, n_grid) -> (H, q, l)
        max of u_q*q + u_l*l over measures supported on a grid of [0, B] (always an inner approximation of the identified set,
        with the grid containing K so the threshold atom is represented).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from src import config


def grid_support(k, c_lo, c_hi, u_q: float, u_l: float, K: float = config.K_CRASH, B: float = config.SUPPORT_B,
                 n_grid: int = config.EXP1_REF_GRID) -> tuple[float, float, float]:
    """Support value of the grid-restricted identified set in direction (u_q, u_l); see module docstring."""
    k, c_lo, c_hi = (np.asarray(a, float) for a in (k, c_lo, c_hi))
    x = np.union1d(np.linspace(0.0, B, n_grid), np.r_[K, k[(k > 0) & (k < B)]])
    pay = np.maximum(x[None, :] - k[:, None], 0.0)
    crash = x <= K + 1e-12
    qv = np.where(crash, x**2, 0.0)
    lv = np.where(crash, K * x**2 - x**3, 0.0)
    # variables: ytilde_g = rho*p_g (G), rho
    G = len(x)
    A_eq = np.vstack([np.r_[np.ones(G), -1.0], np.r_[x, -1.0], np.r_[x**2, 0.0]])
    b_eq = np.array([0.0, 0.0, 1.0])
    A_ub = np.vstack([np.c_[-pay, c_lo], np.c_[pay, -c_hi]])
    b_ub = np.zeros(2 * len(k))
    res = linprog(c=-np.r_[u_q * qv + u_l * lv, 0.0], A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=[(0, None)] * G + [(1.0 / B, 1.0)], method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    y = res.x[:G]
    return float(-res.fun), float(qv @ y), float(lv @ y)
