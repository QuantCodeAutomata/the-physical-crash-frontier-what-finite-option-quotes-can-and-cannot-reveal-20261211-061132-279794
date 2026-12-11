"""Interior-regularity check (Assumption 3.1) by linear programming (Section 4.1).

    regularity_margin(k, c_lo, c_hi, K, B) -> float
        Optimal common margin t of the LP: maximize t over discrete measures p_g >= 0 on a grid of [0, B] that avoids
        neighbourhoods of all strikes, K and the forward, subject to total mass 1, mean 1, positive mass >= REG_MASS_MIN
        on (0, 1) and (1, B), and c_i + t <= sum_g (x_g - k_i)^+ p_g <= c_hi_i - t. A positive margin verifies Assumption 3.1.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from src import config


def _grid(k: np.ndarray, K: float, B: float) -> np.ndarray:
    x = np.linspace(0.0, B, config.REG_GRID_N)
    blocked = np.concatenate([np.asarray(k, float), [K, 1.0]])
    keep = np.min(np.abs(x[:, None] - blocked[None, :]), axis=1) > config.REG_GRID_EPS
    # Points just outside every blocked neighbourhood: a payoff is affine between strikes, so these points let the
    # discrete measure match quote bands that are only a few ticks wide.
    near = np.concatenate([blocked - 2 * config.REG_GRID_EPS, blocked + 2 * config.REG_GRID_EPS])
    near = near[(near > 0.0) & (near < B)]
    return np.unique(np.concatenate([x[keep], near]))


def regularity_margin(k, c_lo, c_hi, K: float = config.K_CRASH, B: float = config.SUPPORT_B) -> float:
    """Optimal common bid-ask margin of the regularity LP (negative or zero when no interior witness exists)."""
    k, c_lo, c_hi = (np.asarray(a, float) for a in (k, c_lo, c_hi))
    x = _grid(k, K, B)
    G = len(x)
    pay = np.maximum(x[None, :] - k[:, None], 0.0)
    ones = np.ones(G)
    # variables: p (G), t; maximize t  ->  minimize -t
    A_ub = np.vstack([np.c_[-pay, np.ones(len(k))],        # c_lo + t - pay@p <= 0
                      np.c_[pay, np.ones(len(k))],         # pay@p + t - c_hi <= 0
                      np.r_[-(x < 1.0).astype(float), 0.0][None, :],
                      np.r_[-(x > 1.0).astype(float), 0.0][None, :]])
    b_ub = np.r_[-c_lo, c_hi, -config.REG_MASS_MIN, -config.REG_MASS_MIN]
    A_eq = np.vstack([np.r_[ones, 0.0], np.r_[x, 0.0]])
    b_eq = np.array([1.0, 1.0])
    res = linprog(c=np.r_[np.zeros(G), -1.0], A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=[(0, None)] * G + [(None, None)], method="highs")
    if res.status == 2:  # infeasible even with arbitrarily negative margin cannot occur; mass constraints may be infeasible
        return -np.inf
    if res.status != 0:
        raise RuntimeError(f"regularity LP failed: {res.message}")
    return float(res.x[-1])
