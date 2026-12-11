"""Market-data loading for the SPX option cross sections (paper Section 4.1).

* Option contracts, daily option bars (volume) and end-of-day option quotes come from the Massive REST API.
* The SPY daily close (OHLCV) comes from the QuantX Dataloader and is used only as a coarse proxy of the
  index level to bound the strike range that is requested.
Raw responses are cached under CACHE_DIR (outside the repository) and never committed.
"""

from __future__ import annotations

import gzip
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from src import config

MASSIVE_ROOT = "https://api.massive.com"
DATALOADER_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
CACHE_DIR = Path(os.environ.get("CRASH_FRONTIER_CACHE", "/tmp/crash_frontier_cache"))
NY = ZoneInfo("America/New_York")
RETRY_STATUSES = {429, 500, 502, 503, 504}


class DataError(RuntimeError):
    """A failed request or a response that does not match the documented schema."""


def _key(name: str) -> str:
    load_dotenv()
    value = os.environ.get(name)
    if not value:
        raise DataError(f"{name} must be set in the environment")
    return value


_SESSION = requests.Session()


def _massive_get(url: str, params: dict | None = None) -> dict:
    """GET a Massive REST route (path or full next_url) with bounded retries; returns the JSON body."""
    if url.startswith("/"):
        url = MASSIVE_ROOT + url
    headers = {"Authorization": f"Bearer {_key('MASSIVE_API_KEY')}"}
    for attempt in range(6):
        try:
            resp = _SESSION.get(url, params=params, headers=headers, timeout=60)
        except requests.RequestException:
            time.sleep(1.5 * 2**attempt)
            continue
        if resp.status_code in RETRY_STATUSES:
            time.sleep(float(resp.headers.get("Retry-After") or 1.5 * 2**attempt))
            continue
        if resp.status_code != 200:
            raise DataError(f"Massive {url.split('?')[0]}: HTTP {resp.status_code} {resp.text[:200]}")
        return resp.json()
    raise DataError(f"Massive {url.split('?')[0]}: retries exhausted")


def _cached(path: Path, producer):
    """Return the JSON stored at path, computing and storing it first if absent."""
    if path.exists():
        with gzip.open(path, "rt") as fh:
            return json.load(fh)
    value = producer()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with gzip.open(tmp, "wt") as fh:
        json.dump(value, fh)
    tmp.replace(path)
    return value


def load_spy_close(start: str, end: str) -> pd.Series:
    """Daily SPY close (not dividend-adjusted), indexed by New York trading date.

    Used only to bound the strike range that is requested; option strikes and prices never use it.
    """
    headers = {
        "Authorization": f"Bearer {_key('DATALOADER_API_KEY')}",
        "X-Massive-Api-Key": _key("MASSIVE_API_KEY"),
    }
    body = {"tickers": ["SPY"], "timeframe": "1d", "start_date": start, "end_date": end,
            "source": "massive", "adjust_dividends": False, "yahoo_backstop": False}
    # Market data: QuantX Dataloader — https://quantx.limex.pro/
    #
    # Price history in this project is loaded through the QuantX Dataloader, a
    # research-ready market-data service available through a REST API and as an
    # MCP server for AI agents. It is built on market data from Massive
    # (https://massive.com/) and prepares every stock history for backtesting:
    #   - prices adjusted for dividends, ready for total-return research;
    #   - one continuous history when a company changes its ticker;
    #   - clean separation when a ticker has belonged to different companies;
    #   - careful corporate-action handling and fine-grained data polishing.
    #
    # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
    # MASSIVE_API_KEY at https://massive.com/.
    resp = requests.post(DATALOADER_ROOT + "/fetch-ohlcvs", json=body, headers=headers, timeout=900)
    if resp.status_code != 200:
        raise DataError(f"Dataloader fetch-ohlcvs: HTTP {resp.status_code} {resp.text[:200]}")
    result = resp.json()["result"]
    if result.get("data_stored"):
        raise DataError("SPY answer was stored instead of inline; request a shorter window")
    rows = pd.DataFrame(result["ohlcv_df"]["rows"])
    stamps = pd.to_datetime(rows["timestamp"], utc=True).dt.tz_convert(NY).dt.normalize().dt.tz_localize(None)
    close = pd.Series(rows["close"].to_numpy(dtype=float), index=stamps, name="SPY").dropna()
    if close.empty or (close <= 0).any():
        raise DataError("SPY close is empty or non-positive")
    return close


def wednesdays(start: str, end: str) -> list[date]:
    """All Wednesdays between start and end (inclusive)."""
    days = pd.date_range(start, end, freq="W-WED")
    return [d.date() for d in days]


def observation_plan(start: str, end: str, horizons: tuple[int, ...]) -> list[tuple[date, date, int]]:
    """(observation date, expiry, horizon) triples: Wednesday d with expiry exactly h calendar days later."""
    return [(d, d + timedelta(days=h), h) for d in wednesdays(start, end) for h in horizons]


def _list_contracts(expiry: date) -> list[dict]:
    """All SPX / SPXW option contracts expiring on `expiry` (reference data, includes expired contracts)."""
    out: list[dict] = []
    url = "/v3/reference/options/contracts"
    params = {"underlying_ticker": "SPX", "expiration_date": expiry.isoformat(), "expired": "true", "limit": 1000}
    while url:
        body = _massive_get(url, params)
        out.extend(body.get("results", []))
        url, params = body.get("next_url"), None
    return [c for c in out if c["ticker"].startswith(("O:SPX2", "O:SPXW"))]


def _daily_volume(ticker: str, first: date, last: date) -> dict[str, float]:
    """Daily traded volume of one option contract by New York date over [first, last]."""
    body = _massive_get(f"/v2/aggs/ticker/{ticker}/range/1/day/{first}/{last}", {"adjusted": "false", "limit": 50})
    vols = {}
    for bar in body.get("results", []):
        day = datetime.fromtimestamp(bar["t"] / 1000, tz=timezone.utc).astimezone(NY).date()
        vols[day.isoformat()] = float(bar["v"])
    return vols


def _eod_quote(ticker: str, day: date) -> list | None:
    """Last NBBO quote at or before 16:00 New York time on `day`; [bid, ask, bid_size, ask_size] or None."""
    close = datetime(day.year, day.month, day.day, 16, 0, tzinfo=NY).astimezone(timezone.utc)
    open_ = close - timedelta(hours=7)
    params = {"timestamp.gte": int(open_.timestamp() * 1e9), "timestamp.lte": int(close.timestamp() * 1e9),
              "order": "desc", "sort": "timestamp", "limit": 1}
    body = _massive_get(f"/v3/quotes/{ticker}", params)
    res = body.get("results", [])
    if not res:
        return None
    q = res[0]
    return [q["bid_price"], q["ask_price"], q.get("bid_size", 0), q.get("ask_size", 0)]


def _parse(ticker: str) -> tuple[str, str, float]:
    """(root, 'C'|'P', strike) from an OCC-style Massive ticker such as O:SPXW200424P02400000."""
    body = ticker[2:]
    i = next(k for k, ch in enumerate(body) if ch.isdigit())
    root = body[:i]
    return root, body[i + 6], int(body[i + 7:]) / 1000.0


def _expiry_volumes(expiry: date, dates: list[date], proxy: float, pool: ThreadPoolExecutor) -> dict:
    """Contracts of one expiry inside the strike window with their daily volume on the observation dates."""
    contracts = _list_contracts(expiry)
    lo, hi = config.STRIKE_WINDOW[0] * proxy, config.STRIKE_WINDOW[1] * proxy
    keep = []
    for c in contracts:
        root, cp, strike = _parse(c["ticker"])
        is_put = cp == "P"
        if not lo <= strike <= hi:
            continue
        if (is_put and strike > config.OTM_CALL_PUT_LIMIT * proxy) or (not is_put and strike < proxy / config.OTM_CALL_PUT_LIMIT):
            continue
        keep.append((c["ticker"], root, cp, strike))
    first, last = min(dates), max(dates)
    vols = list(pool.map(lambda t: _daily_volume(t[0], first, last), keep))
    wanted = {d.isoformat() for d in dates}
    rows = [{"ticker": t, "root": r, "cp": cp, "strike": s, "vol": {d: v for d, v in vol.items() if d in wanted}}
            for (t, r, cp, s), vol in zip(keep, vols)]
    return {"expiry": expiry.isoformat(), "contracts": rows}


def _pick_root(rows: list[dict]) -> str:
    """One option root per expiry: the one with the larger total volume (SPX AM-settled vs SPXW PM-settled)."""
    total: dict[str, float] = {}
    for r in rows:
        total[r["root"]] = total.get(r["root"], 0.0) + sum(r["vol"].values())
    return max(total, key=total.get)


def build_raw_cross_sections(start: str, end: str, horizons: tuple[int, ...], threads: int, log=print) -> pd.DataFrame:
    """Raw end-of-day quotes (before the paper's quote filters) for every Wednesday observation.

    Columns: obs_date, expiry, horizon, root, cp, strike, bid, ask, bid_size, ask_size, volume.
    Contracts without volume on the observation date are not queried for quotes (the paper keeps positive volume only).
    """
    proxy_close = load_spy_close((pd.Timestamp(start) - pd.Timedelta(days=10)).strftime("%Y-%m-%d"), end)
    plan = observation_plan(start, end, horizons)
    by_expiry: dict[date, list[tuple[date, int]]] = {}
    for d, e, h in plan:
        by_expiry.setdefault(e, []).append((d, h))
    frames = []
    with ThreadPoolExecutor(threads) as pool:
        for n, (expiry, obs) in enumerate(sorted(by_expiry.items())):
            dates = [d for d, _ in obs]
            idx = proxy_close.index.searchsorted(pd.Timestamp(dates[len(dates) // 2]), side="right") - 1
            proxy = 10.0 * float(proxy_close.iloc[idx])
            tag = "_".join(sorted(d.isoformat() for d in dates))
            vols = _cached(CACHE_DIR / "volumes" / f"{expiry}_{tag}.json.gz",
                           lambda: _expiry_volumes(expiry, dates, proxy, pool))
            if not vols["contracts"]:
                log(f"[{n}] {expiry}: no contracts")
                continue
            root = _pick_root(vols["contracts"])
            for d, h in obs:
                qpath = CACHE_DIR / "quotes" / f"{d}_{expiry}.json.gz"
                traded = [c for c in vols["contracts"] if c["root"] == root and c["vol"].get(d.isoformat(), 0) > 0]

                def produce(traded=traded, d=d):
                    quotes = list(pool.map(lambda c: _eod_quote(c["ticker"], d), traded))
                    return [{"ticker": c["ticker"], "q": q} for c, q in zip(traded, quotes)]

                quotes = _cached(qpath, produce)
                qmap = {x["ticker"]: x["q"] for x in quotes}
                for c in traded:
                    q = qmap.get(c["ticker"])
                    if q is None:
                        continue
                    frames.append((d, expiry, h, c["root"], c["cp"], c["strike"], q[0], q[1], q[2], q[3], c["vol"][d.isoformat()]))
            log(f"[{n + 1}/{len(by_expiry)}] expiry {expiry} root {root} done")
    cols = ["obs_date", "expiry", "horizon", "root", "cp", "strike", "bid", "ask", "bid_size", "ask_size", "volume"]
    return pd.DataFrame(frames, columns=cols)


def load_spx_quotes(start: str, end: str, horizons: tuple[int, ...] = config.HORIZONS,
                    threads: int = config.DOWNLOAD_THREADS) -> pd.DataFrame:
    """Raw SPX option quotes for the Wednesday observations of the sample (see build_raw_cross_sections)."""
    return build_raw_cross_sections(start, end, horizons, threads)
