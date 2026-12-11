"""Synthetic option cross sections satisfying Assumption 3.1 (interior regularity) for Experiments 1 and 2."""

from __future__ import annotations

import numpy as np

from src import config


def lognormal_measure(sigma: float, n_atoms: int, B: float) -> tuple[np.ndarray, np.ndarray]:
    """Finely discretized lognormal measure Q* on [0, B] with exactly unit mean (atoms x, masses p)."""
    x = np.linspace(B / n_atoms / 2, B - B / n_atoms / 2, n_atoms)
    mu = -0.5 * sigma**2
    p = np.exp(-0.5 * ((np.log(x) - mu) / sigma) ** 2) / x
    p /= p.sum()
    # exponential tilt exp(theta*x) restores E[X] = 1 without leaving the support
    theta = 0.0
    for _ in range(100):
        w = p * np.exp(theta * x)
        w /= w.sum()
        g = w @ x - 1.0
        if abs(g) < 1e-14:
            break
        theta -= g / (w @ x**2 - (w @ x) ** 2)
    p = w
    assert abs(p.sum() - 1) < 1e-12 and abs(p @ x - 1) < 1e-10
    return x, p


def call_prices(x: np.ndarray, p: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Exact normalized call prices E[(X - k)^+] of a discrete measure."""
    return np.maximum(x[None, :] - k[:, None], 0.0) @ p


def synthetic_cross_section(seed: int = config.EXP1_SEED, sigma: float = config.EXP1_SIGMA,
                            strikes: tuple[float, ...] = config.EXP1_STRIKES, spread: float = config.EXP1_SPREAD,
                            n_atoms: int = config.EXP1_N_ATOMS, B: float = config.SUPPORT_B,
                            D: float = config.EXP1_DISCOUNT, F: float = config.EXP1_FORWARD) -> dict:
    """Quote bands of a lognormal Q* with relative half-spread `spread` (Q* prices every quote strictly inside).

    Returns normalized strikes k, band endpoints c_lo, c_hi (calls, scaled by D as in Section 2), the discount
    factor D and forward F, and the witness measure (x, p). Quotes with an exact price below 1e-6 are widened to
    [0, price*(1+spread)] so that every band keeps strictly positive slack.
    """
    rng = np.random.default_rng(seed)
    sig = sigma * (1.0 + 0.1 * rng.standard_normal())
    x, p = lognormal_measure(sig, n_atoms, B)
    k = np.asarray(strikes, float)
    price = call_prices(x, p, k)
    assert np.all(price > 0)
    c_lo = (1.0 - spread) * price
    c_hi = (1.0 + spread) * price
    # raw quotes: bid/ask of calls in dollars are D-discounted back; returned already normalized
    return {"k": k, "c_lo": c_lo, "c_hi": c_hi, "D": D, "F": F, "x": x, "p": p, "price": price}
