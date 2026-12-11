"""Vanishing crash-risk lower bounds without right-tail control (Proposition 3.3, Appendix A.3) and the
small-gamma Jensen check (Section 3.3).

Public interface:

    base_measure(atoms)                          -> (x, p)    discrete unit-mean base measure Q degree on the given atoms
    call_bands(x, p, k, band)                    -> (c_lo, c_hi)  quote bands strictly containing Q degree's prices
    sequence_measure(x, p, U_minus, U_plus, H, gamma, eps=None)
                                                  -> dict(x, w, eps, a, b, valid)   Q_H = Q + eps*delta_H + a*nu_- - b*nu_+
    risk_moments(x, w, gamma, K)                 -> dict(M, A_g, A_g1, q, l, s)
    quote_slack(x, w, k, c_lo, c_hi)             -> float  smallest distance of Q_H's prices to the band edges
"""

from __future__ import annotations

import numpy as np

from src import config


def base_measure(atoms: tuple[float, ...] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strictly positive masses on `atoms` with unit mean and unit total mass (exponential tilt of uniform masses)."""
    x = np.asarray(atoms, float)
    if not (x.min() < 1.0 < x.max()):
        raise ValueError("atoms must straddle the forward")
    theta = 0.0
    for _ in range(200):
        w = np.exp(theta * (x - 1.0))
        w /= w.sum()
        g = w @ x - 1.0
        if abs(g) < 1e-14:
            break
        theta -= g / (w @ (x - w @ x) ** 2)
    assert abs(w.sum() - 1) < 1e-12 and abs(w @ x - 1) < 1e-10
    return x, w


def call_prices(x: np.ndarray, w: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Normalized call prices E[(X - k)^+] of a discrete measure."""
    return np.maximum(x[None, :] - np.asarray(k, float)[:, None], 0.0) @ w


def call_bands(x: np.ndarray, p: np.ndarray, k: np.ndarray, band: float = config.EXP2_BAND) -> tuple[np.ndarray, np.ndarray]:
    """Bid-ask bands (1 -/+ band) * price around Q degree's call prices, so every quote has strictly positive slack."""
    price = call_prices(x, p, k)
    return (1.0 - band) * price, (1.0 + band) * price


def sequence_measure(x: np.ndarray, p: np.ndarray, U_minus: tuple[float, float], U_plus: tuple[float, float],
                     H: float, gamma: float, eps: float | None = None) -> dict:
    """Q_H = Q degree + eps*delta_H + a*nu_- - b*nu_+ with eps = H^{-(1+gamma)/2}, a = eps (H - mu_+)/d,
    b = eps (H - mu_-)/d, d = mu_+ - mu_- (Appendix A.3); nu_-/+ are the conditional laws of Q degree on U_-/+.
    """
    in_m = (x > U_minus[0]) & (x < U_minus[1])
    in_p = (x > U_plus[0]) & (x < U_plus[1])
    if not in_m.any() or not in_p.any() or not (U_minus[1] < 1.0 < U_plus[0]):
        raise ValueError("U_- and U_+ must contain atoms and lie on the two sides of the forward")
    nu_m = np.where(in_m, p, 0.0) / p[in_m].sum()
    nu_p = np.where(in_p, p, 0.0) / p[in_p].sum()
    mu_m, mu_p = float(nu_m @ x), float(nu_p @ x)
    d = mu_p - mu_m
    eps = float(H ** (-(1.0 + gamma) / 2.0)) if eps is None else float(eps)
    a, b = eps * (H - mu_p) / d, eps * (H - mu_m) / d
    xs = np.append(x, H)
    w = np.append(p + a * nu_m - b * nu_p, eps)
    return {"x": xs, "w": w, "eps": eps, "a": a, "b": b, "valid": bool(np.all(w >= 0.0)), "mu_minus": mu_m, "mu_plus": mu_p}


def risk_moments(x: np.ndarray, w: np.ndarray, gamma: float, K: float = config.K_CRASH) -> dict:
    """M_gamma, A_gamma, A_{gamma+1} by direct summation and q = A_g/M, l = (K A_g - A_{g+1})/M, s = K - A_{g+1}/A_g."""
    below = x <= K
    M = float(w @ x**gamma)
    A_g = float(w[below] @ x[below] ** gamma)
    A_g1 = float(w[below] @ x[below] ** (gamma + 1.0))
    s = K - A_g1 / A_g if A_g > 0 else float("nan")
    return {"M": M, "A_g": A_g, "A_g1": A_g1, "q": A_g / M, "l": (K * A_g - A_g1) / M, "s": s}


def quote_slack(x: np.ndarray, w: np.ndarray, k: np.ndarray, c_lo: np.ndarray, c_hi: np.ndarray) -> float:
    """Smallest margin min_i min(price_i - c_lo_i, c_hi_i - price_i); positive means strictly inside every band."""
    price = call_prices(x, w, k)
    return float(np.min(np.minimum(price - c_lo, c_hi - price)))
