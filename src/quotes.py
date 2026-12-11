"""Quote filters, normalization and nested quote sets of one option cross section (paper Sections 2 and 4.1).

Public interface:

    filter_quotes(df)                       -> DataFrame     positive strike and volume, bid >= 0, ask > 0, bid <= ask
    discount_and_forward(df)                -> (disc, F)     put-call-parity regression on the strikes with smallest |C - P|
    normalize_cross_section(df, disc, F)    -> DataFrame     rows (cp, k, c_lo, c_hi): calls scaled by 1/(disc*F),
                                                             puts converted to calls by adding (1 - k)
    quote_set(norm, name, K)                -> DataFrame     one of config.QUOTE_SETS (nested)
    prepare_cross_section(df)               -> dict | None   disc, F, normalized table (None if parity fit is impossible)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def filter_quotes(df: pd.DataFrame) -> pd.DataFrame:
    """Section 4.1 filters: positive strike and volume, nonnegative bid, positive ask, uncrossed spread (bid <= ask)."""
    keep = (df["strike"] > 0) & (df["volume"] > 0) & (df["bid"] >= 0) & (df["ask"] > 0) & (df["bid"] <= df["ask"])
    return df.loc[keep].reset_index(drop=True)


def discount_and_forward(df: pd.DataFrame, n_strikes: int = config.PARITY_N) -> tuple[float, float]:
    """Discount factor and forward from C - P = disc*(F - kappa) over strikes quoted as both call and put.

    The n_strikes strikes with the smallest |C - P| (closest to the forward) enter an OLS fit of the mid-price
    difference on the strike; slope = -disc, intercept = disc*F.
    """
    mid = df.assign(mid=0.5 * (df["bid"] + df["ask"]))
    calls = mid[mid["cp"] == "C"].groupby("strike")["mid"].mean()
    puts = mid[mid["cp"] == "P"].groupby("strike")["mid"].mean()
    both = calls.index.intersection(puts.index)
    if len(both) < 3:
        raise ValueError("fewer than three strikes quoted as both call and put")
    diff = (calls[both] - puts[both]).sort_values(key=np.abs).iloc[:n_strikes]
    slope, intercept = np.polyfit(diff.index.to_numpy(float), diff.to_numpy(float), 1)
    disc, F = -slope, intercept / -slope
    if not (0.5 < disc < 1.5 and F > 0):
        raise ValueError(f"implausible parity fit: disc={disc}, F={F}")
    return float(disc), float(F)


def normalize_cross_section(df: pd.DataFrame, disc: float, F: float) -> pd.DataFrame:
    """Normalized quote bands of OTM options on the call-price scale E_Q[(X - k)^+].

    k = kappa/F; a call band is bid/(disc*F), ask/(disc*F); a put band is converted to a call by adding (1 - k).
    OTM puts have k <= 1 and OTM calls have k > 1; only quotes with 0 < k < B are retained (calls above B are worth zero).
    """
    scale = 1.0 / (disc * F)
    k = df["strike"].to_numpy(float) / F
    is_put = (df["cp"] == "P").to_numpy()
    add = np.where(is_put, 1.0 - k, 0.0)
    out = pd.DataFrame({"cp": df["cp"].to_numpy(), "k": k,
                        "c_lo": df["bid"].to_numpy(float) * scale + add,
                        "c_hi": df["ask"].to_numpy(float) * scale + add})
    otm = np.where(is_put, k <= 1.0, k > 1.0)
    out = out[otm & (out["k"] < config.SUPPORT_B)]
    return out.sort_values("k", ignore_index=True)


def quote_set(norm: pd.DataFrame, name: str, K: float = config.K_CRASH, n_near: int = config.N_NEAR_PUTS) -> pd.DataFrame:
    """Nested quote sets of Section 4.1.

    put_pair: closest retained put on each side of K (largest k <= K and smallest k > K);
    local_eight: the pair plus the n_near additional puts nearest to K;
    put_wing: all retained OTM puts; all_otm: the put wing plus OTM calls.
    """
    puts = norm[norm["cp"] == "P"]
    if name == "all_otm":
        return norm
    if name == "put_wing":
        return puts
    below, above = puts[puts["k"] <= K], puts[puts["k"] > K]
    if below.empty or above.empty:
        return puts.iloc[0:0]
    pair = pd.concat([below.iloc[[-1]], above.iloc[[0]]])
    if name == "put_pair":
        return pair
    if name == "local_eight":
        rest = puts.drop(pair.index)
        near = rest.iloc[np.argsort(np.abs(rest["k"].to_numpy() - K), kind="stable")[:n_near]]
        return pd.concat([pair, near]).sort_values("k")
    raise ValueError(f"unknown quote set {name}")


def remove_group(norm: pd.DataFrame, group: str, K: float = config.K_CRASH, n_near: int = config.N_NEAR_PUTS) -> pd.DataFrame:
    """Ablated quote sets of Section 4.3 starting from all OTM quotes.

    'near_puts': drop the n_near nearest puts; 'far_puts': drop puts beyond the local eight (calls kept);
    'calls': drop OTM calls.
    """
    local = quote_set(norm, "local_eight", K, n_near)
    pair = quote_set(norm, "put_pair", K, n_near)
    puts = norm[norm["cp"] == "P"]
    if group == "near_puts":
        return norm.drop(local.index.difference(pair.index))
    if group == "far_puts":
        return norm.drop(puts.index.difference(local.index))
    if group == "calls":
        return puts
    raise ValueError(f"unknown group {group}")


def prepare_cross_section(df: pd.DataFrame) -> dict | None:
    """Filter, fit (disc, F) and normalize one raw cross section; None if the cross section cannot be normalized."""
    f = filter_quotes(df)
    if f.empty:
        return None
    try:
        disc, F = discount_and_forward(f)
    except ValueError:
        return None
    return {"disc": disc, "F": F, "norm": normalize_cross_section(f, disc, F), "n_raw": len(f)}
