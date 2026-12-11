"""Exact second-order cone representation F(I) of the physical crash frontier (Theorem 3.2, Section 3.1).

Public interface (all quantities normalized by the forward F and discount factor D, see src/quotes.py):

    CrashProgram(k, c_lo, c_hi, K, B, gamma=2, unbounded=False)
        .support(u_q, u_l)            -> (H, q, l)   max over F(I) of u_q*q + u_l*l; q, l at the optimizer
        .marginal_bounds()            -> dict(q_lo, q_hi, l_lo, l_hi)  coordinate-direction support programs
        .depth_interval()             -> (s_lo, s_hi) or None when q_hi == 0  (two depth programs, lambda = 1/A_gamma)
        .l_range_at_q(q0)             -> (l_min, l_max) over F(I) subject to q = q0
        .distance_to(q0, l0, wq, wl)  -> t >= 0, smallest scaled sup-distance of (q0, l0) to the target image
        .is_feasible(q0, l0, wq, wl)  -> bool, distance <= FEAS_TOL

gamma = 2 follows the rho = 1/M rescaling (Charnes-Cooper); gamma = 1 has M_1 = E_Q[X] = 1 so no rescaling is needed
(moments through order two below K, order one elsewhere). `unbounded=True` builds the outer moment relaxation (Eq. 18):
the last cell is the half-line [a, inf) carrying only the 2x2 PSD condition and y1 >= a*y0, and rho >= 1/B is dropped.
"""

from __future__ import annotations

import warnings

import cvxpy as cp
import numpy as np
import scipy.sparse as sp

from src import config

_ATOL = 1e-12


class SolverError(RuntimeError):
    """The conic solver did not return an optimal status."""


def make_knots(k: np.ndarray, K: float, B: float, unbounded: bool) -> np.ndarray:
    """Sorted unique knots 0 < ... < B (B omitted if unbounded) containing K and every retained strike in (0, B)."""
    pts = [0.0, K] + [x for x in np.asarray(k, float) if 0.0 < x < B]
    if not unbounded:
        pts.append(B)
    pts = np.sort(np.asarray(pts))
    keep = np.concatenate([[True], np.diff(pts) > 1e-9])
    knots = pts[keep]
    j = int(np.argmin(np.abs(knots - K)))
    knots[j] = K  # a strike within 1e-9 of K is merged into the threshold knot
    return knots


def _soc_psd2(a, r, t):
    """SOC form of [[a, r], [r, t]] >= 0 (elementwise over vectors): ||(2r, a - t)|| <= a + t."""
    return cp.SOC(a + t, cp.vstack([2 * r, a - t]), axis=0)


class CrashProgram:
    """Feasible region F(I) in local truncated Hausdorff moments and the programs defined on it."""

    def __init__(self, k, c_lo, c_hi, K: float = config.K_CRASH, B: float = config.SUPPORT_B,
                 gamma: int = config.GAMMA, unbounded: bool = False) -> None:
        if gamma not in (1, 2):
            raise ValueError("gamma must be 1 or 2")
        if unbounded and gamma != 2:
            raise ValueError("the unbounded relaxation is defined for gamma = 2")
        self.k = np.asarray(k, float)
        self.c_lo = np.asarray(c_lo, float)
        self.c_hi = np.asarray(c_hi, float)
        if not (self.k.shape == self.c_lo.shape == self.c_hi.shape) or self.k.ndim != 1:
            raise ValueError("k, c_lo, c_hi must be 1-d arrays of equal length")
        if np.any(self.c_lo > self.c_hi + 1e-15) or np.any(self.c_lo < 0):
            raise ValueError("quote bands must satisfy 0 <= c_lo <= c_hi")
        if not 0 < K < 1:
            raise ValueError("K must lie in (0, 1)")
        self.K, self.B, self.gamma, self.unbounded = float(K), float(B), int(gamma), bool(unbounded)
        self.knots = make_knots(self.k, self.K, self.B, unbounded)
        self.jK = int(np.argmin(np.abs(self.knots - self.K)))
        self.n_cells = len(self.knots) if unbounded else len(self.knots) - 1
        self._joint = None
        self._depth = None
        self._fix = None
        self._cond = None
        self.n_inaccurate = 0

    # ------------------------------------------------------------------ construction
    def _quote_matrices(self):
        """Indicator matrix M (quotes x cells) of cells with left endpoint b_j >= k_i."""
        left = self.knots[: self.n_cells]
        inside = (self.k > 0.0) & ((self.k < self.B) if not self.unbounded else np.ones_like(self.k, bool))
        k = self.k[inside]
        M = sp.csr_matrix((left[None, :] >= k[:, None] - _ATOL).astype(float))
        return M, k, self.c_lo[inside], self.c_hi[inside]

    def _build(self, mode: str):
        """Variables, constraints and target expressions of F(I); mode is 'joint' (rho) or 'depth' (lambda)."""
        g, K, jK, J = self.gamma, self.K, self.jK, self.n_cells
        kn = self.knots
        Yb = cp.Variable((jK, g + 2))
        Ya = cp.Variable((J - jK, g + 1))
        aK = cp.Variable(nonneg=True)
        s = cp.Variable(nonneg=True)  # rho (joint) or lambda (depth)
        cons = []

        y0 = cp.hstack([Yb[:, 0], Ya[:, 0]])
        y1 = cp.hstack([Yb[:, 1], Ya[:, 1]])
        cons += [cp.sum(y0) == s, cp.sum(y1) == s]
        if mode == "joint":
            if g == 2:
                cons.append(cp.sum(Yb[:, 2]) + cp.sum(Ya[:, 2]) == 1)
                cons.append(s <= 1)
                if not self.unbounded:
                    cons.append(s >= 1.0 / self.B)
            else:
                cons.append(s == 1)
        else:
            cons.append(cp.sum(Yb[:, g]) + K**g * aK == 1)
            cons.append(s <= config.LAMBDA_CAP)

        M, kq, lo, hi = self._quote_matrices()
        if len(kq):
            C = M @ y1 - cp.multiply(kq, M @ y0)
            cons += [C >= s * lo, C <= s * hi]

        a_b, b_b = kn[:jK], kn[1 : jK + 1]
        if g == 2:
            p, r, t = Yb[:, 1] - cp.multiply(a_b, Yb[:, 0]), Yb[:, 2] - cp.multiply(a_b, Yb[:, 1]), Yb[:, 3] - cp.multiply(a_b, Yb[:, 2])
            cons.append(_soc_psd2(p, r, t))
            p, r, t = cp.multiply(b_b, Yb[:, 0]) - Yb[:, 1], cp.multiply(b_b, Yb[:, 1]) - Yb[:, 2], cp.multiply(b_b, Yb[:, 2]) - Yb[:, 3]
            cons.append(_soc_psd2(p, r, t))
        else:
            cons += self._order2(Yb[:, 0], Yb[:, 1], Yb[:, 2], a_b, b_b)

        e0 = np.zeros(J - jK)
        e0[0] = 1.0
        r0 = Ya[:, 0] - aK * e0
        r1 = Ya[:, 1] - K * aK * e0
        a_a = kn[jK:J]
        b_a = kn[jK + 1 : J + 1] if not self.unbounded else np.append(kn[jK + 1 :], np.inf)
        nb = len(a_a) - (1 if self.unbounded else 0)  # cells with a finite right endpoint
        if g == 2:
            r2 = Ya[:, 2] - K**2 * aK * e0
            cons.append(_soc_psd2(r0, r1, r2))
            cons.append(r1 >= cp.multiply(a_a, r0))
            if nb:
                cons += [r1[:nb] <= cp.multiply(b_a[:nb], r0[:nb]),
                         r2[:nb] <= cp.multiply(a_a[:nb] + b_a[:nb], r1[:nb]) - cp.multiply(a_a[:nb] * b_a[:nb], r0[:nb])]
        else:
            cons += [r1 >= cp.multiply(a_a, r0), r1 <= cp.multiply(b_a, r0)]

        A = cp.sum(Yb[:, g]) + K**g * aK
        q = A
        l = K * cp.sum(Yb[:, g]) - cp.sum(Yb[:, g + 1])
        return {"cons": cons, "q": q, "l": l, "s": s}

    # ------------------------------------------------------------------ solve helper
    def _solve(self, prob: cp.Problem) -> None:
        """Solve at the tightest tolerance in SOLVER_TOLS that Clarabel can certify; accuracy is recorded in n_inaccurate."""
        last = "no attempt"
        for tol in config.SOLVER_TOLS:
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message="Solution may be inaccurate")
                    prob.solve(solver=config.SOLVER, tol_gap_abs=tol, tol_gap_rel=tol, tol_feas=tol)
            except cp.error.SolverError as exc:
                last = str(exc)
                continue
            if prob.status == "optimal":
                return
            if prob.status == "optimal_inaccurate":
                self.n_inaccurate += 1
                return
            last = prob.status
        raise SolverError(last)

    # ------------------------------------------------------------------ joint (q, l) programs
    def _joint_problem(self):
        if self._joint is None:
            m = self._build("joint")
            uq, ul = cp.Parameter(), cp.Parameter()
            prob = cp.Problem(cp.Maximize(uq * m["q"] + ul * m["l"]), m["cons"])
            self._joint = (prob, uq, ul, m)
        return self._joint

    def support(self, u_q: float, u_l: float) -> tuple[float, float, float]:
        """H_Theta(u) = max over F(I) of u_q*q + u_l*l, with the optimizer's (q, l)."""
        prob, uq, ul, m = self._joint_problem()
        uq.value, ul.value = float(u_q), float(u_l)
        self._solve(prob)
        return float(prob.value), float(m["q"].value), float(m["l"].value)

    def marginal_bounds(self) -> dict[str, float]:
        """Coordinate-direction support programs: q^-, q^+, l^-, l^+ (Algorithm 1, step 5)."""
        q_hi = self.support(1.0, 0.0)[0]
        q_lo = -self.support(-1.0, 0.0)[0]
        l_hi = self.support(0.0, 1.0)[0]
        l_lo = -self.support(0.0, -1.0)[0]
        return {"q_lo": max(q_lo, 0.0), "q_hi": q_hi, "l_lo": max(l_lo, 0.0), "l_hi": l_hi}

    # ------------------------------------------------------------------ depth programs
    def depth_interval(self) -> tuple[float, float]:
        """[s^-, s^+] = inf/sup of l under the lambda = 1/A_gamma scaling (conditional depth, Eq. 16)."""
        if self._depth is None:
            m = self._build("depth")
            d = cp.Parameter()
            self._depth = (cp.Problem(cp.Minimize(d * m["l"]), m["cons"]), d, m)
        prob, d, m = self._depth
        out = []
        for sign in (1.0, -1.0):
            d.value = sign
            self._solve(prob)
            out.append(sign * float(prob.value))
        return out[0], out[1]

    # ------------------------------------------------------------------ scenario programs
    def l_range_at_q(self, q0: float) -> tuple[float, float]:
        """min and max of l over F(I) subject to q = q0 (joint scenario test at fixed probability)."""
        if self._cond is None:
            m = self._build("joint")
            p, d = cp.Parameter(), cp.Parameter()
            prob = cp.Problem(cp.Minimize(d * m["l"]), m["cons"] + [m["q"] == p])
            self._cond = (prob, p, d, m)
        prob, p, d, m = self._cond
        p.value = float(q0)
        out = []
        for sign in (1.0, -1.0):
            d.value = sign
            self._solve(prob)
            out.append(sign * float(prob.value))
        return out[0], out[1]

    def distance_to(self, q0: float, l0: float, wq: float, wl: float) -> float:
        """Smallest t with a point of F(I)'s image within t (in units wq, wl, sup norm) of (q0, l0)."""
        if self._fix is None:
            m = self._build("joint")
            t = cp.Variable(nonneg=True)
            iq, il, pq, pl = cp.Parameter(), cp.Parameter(), cp.Parameter(), cp.Parameter()
            cons = m["cons"] + [cp.abs(iq * m["q"] - pq) <= t, cp.abs(il * m["l"] - pl) <= t]
            self._fix = (cp.Problem(cp.Minimize(t), cons), t, iq, il, pq, pl)
        prob, t, iq, il, pq, pl = self._fix
        iq.value, il.value, pq.value, pl.value = 1.0 / wq, 1.0 / wl, q0 / wq, l0 / wl
        self._solve(prob)
        return float(max(t.value, 0.0))

    def is_feasible(self, q0: float, l0: float, wq: float, wl: float) -> bool:
        """(q0, l0) belongs to the closed identified set (up to FEAS_TOL in scaled units)."""
        return self.distance_to(q0, l0, wq, wl) <= config.FEAS_TOL

    @staticmethod
    def _order2(y0, y1, y2, a, b):
        """Hausdorff moment conditions of order two on [a, b] (elementwise over cells)."""
        return [_soc_psd2(y0, y1, y2), y1 >= cp.multiply(a, y0), y1 <= cp.multiply(b, y0),
                y2 <= cp.multiply(a + b, y1) - cp.multiply(a * b, y0)]
