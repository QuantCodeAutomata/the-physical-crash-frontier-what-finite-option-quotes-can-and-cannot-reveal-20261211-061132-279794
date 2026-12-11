"""Frontier-tracing algorithm (Algorithm 1, Section 3.2): support-function maximization over an adaptive direction grid.

Public interface:

    trace_frontier(prog, wq, wl, q0=0.0, l0=0.0, n0, n_max, tol) -> dict
        keys: 'marginals' (dict q_lo, q_hi, l_lo, l_hi), 'directions' (angles, rescaled coords), 'H' (support values),
              'points_in' (optimizer (q, l) per direction), 'p_in' (hull vertices, original coords),
              'p_out' (outer-polygon vertices, original coords), 'gap' (max geometric gap in rescaled units),
              'n_dir', 'converged'
    polygon_support(vertices, angles)    -> support function of a convex polygon in the given unit directions
    outer_polygon(A, b)                  -> vertices of {w : A w <= b}
    direction_angles(n)                  -> n uniformly spaced angles containing the four coordinate directions

Coordinates are rescaled as w' = ((q - q0)/wq, (l - l0)/wl); directions are unit vectors in w' space, so a direction
u' = (cos t, sin t) corresponds to the original direction (cos t/wq, sin t/wl). The geometric gap is the maximum over a
dense sweep of unit directions of h_out(v) - h_in(v) in w' space, where wq, wl are the put-pair scales.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection

from src import config
from src.crash_program import CrashProgram


def direction_angles(n: int) -> np.ndarray:
    """n uniformly spaced angles in [0, 2*pi); n must be a multiple of 4 so the coordinate directions are included."""
    if n % 4:
        raise ValueError("n must be a multiple of 4")
    return 2.0 * np.pi * np.arange(n) / n


def polygon_support(vertices: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Support function max_v <u, v> of the polygon with the given vertices, for unit directions at `angles`."""
    u = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    return (u @ vertices.T).max(axis=1)


def outer_polygon(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vertices of the bounded polygon {w : A w <= b}, using a Chebyshev center as interior point."""
    norm = np.linalg.norm(A, axis=1)
    res = linprog(c=[0, 0, -1], A_ub=np.c_[A, norm], b_ub=b, bounds=[(None, None)] * 2 + [(0, None)], method="highs")
    if res.status != 0:
        raise ValueError("outer polygon has no interior point")
    center = res.x[:2]
    hs = HalfspaceIntersection(np.c_[A, -b], center)
    v = hs.intersections
    return v[ConvexHull(v).vertices]


def _gap(p_in: np.ndarray, p_out: np.ndarray) -> float:
    ang = direction_angles(config.GAP_SWEEP)
    return float(np.max(polygon_support(p_out, ang) - polygon_support(p_in, ang)))


def _solve_directions(prog: CrashProgram, angles, wq: float, wl: float, q0: float, l0: float):
    """Support values and optimizer points for the unit directions `angles` in rescaled coordinates."""
    H, pts = [], []
    for t in angles:
        uq, ul = np.cos(t), np.sin(t)
        h, q, l = prog.support(uq / wq, ul / wl)
        H.append(h - (uq * q0 / wq + ul * l0 / wl))
        pts.append(((q - q0) / wq, (l - l0) / wl))
    return np.array(H), np.array(pts)


def trace_frontier(prog: CrashProgram, wq: float, wl: float, q0: float = 0.0, l0: float = 0.0,
                   n0: int = config.GRID_START, n_max: int = config.GRID_MAX, tol: float = config.GAP_TOL) -> dict:
    """Algorithm 1 steps (3)-(5): solve the support program in each direction, build P_in and P_out, double the grid
    until the geometric gap (rescaled coordinates) is within `tol` or `n_max` is reached.
    """
    if wq <= 0 or wl <= 0:
        raise ValueError("coordinate scales must be positive")
    marg = prog.marginal_bounds()
    angles = direction_angles(n0)
    H, pts = _solve_directions(prog, angles, wq, wl, q0, l0)
    while True:
        u = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        hull = pts[ConvexHull(pts).vertices] if len(pts) >= 3 else pts
        p_out = outer_polygon(u, H)
        gap = _gap(hull, p_out)
        n = len(angles)
        if gap <= tol or 2 * n > n_max:
            break
        new = direction_angles(2 * n)[1::2]
        Hn, ptsn = _solve_directions(prog, new, wq, wl, q0, l0)
        angles = np.concatenate([angles, new])
        order = np.argsort(angles)
        angles, H, pts = angles[order], np.concatenate([H, Hn])[order], np.concatenate([pts, ptsn])[order]
    back = np.array([wq, wl])
    return {"marginals": marg, "directions": angles, "H": H, "points_in": pts * back + [q0, l0],
            "p_in": hull * back + [q0, l0], "p_out": p_out * back + [q0, l0], "gap": gap, "n_dir": n,
            "converged": gap <= tol}
