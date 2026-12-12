"""Daily index/ETF benchmarks used in HTML backtest reports.

The Nasdaq public quote API provides daily closes for SPY, QQQ, and DIA without an
API key. DIA is the SPDR Dow Jones Industrial Average ETF and serves as the Dow Jones
proxy because the index itself is not exposed under the same endpoint.

Cached CSVs live under ``data/benchmarks/``. Network failures are non-fatal: reports
simply omit the benchmark section.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import requests

LOGGER = logging.getLogger(__name__)

BENCHMARKS: Tuple[Dict[str, str], ...] = (
    {"symbol": "SPY", "assetclass": "etf", "name": "S&P 500 (SPY)"},
    {"symbol": "QQQ", "assetclass": "etf", "name": "Nasdaq-100 (QQQ)"},
    {"symbol": "DIA", "assetclass": "etf", "name": "Dow Jones (DIA)"},
)
API_URL = "https://api.nasdaq.com/api/quote/{symbol}/historical"
CACHE_DIR = Path("data/benchmarks")
CACHE: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}


def _parse_rows(rows: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    """Parse Nasdaq historical rows into a sorted date/close frame."""
    if not rows:
        return pd.DataFrame(columns=["close"])
    frame = pd.DataFrame(rows)
    frame["date"] = pd.to_datetime(frame["date"], format="%m/%d/%Y", errors="raise")
    frame["close"] = (
        frame["close"]
        .astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .astype(float)
    )
    return frame.set_index("date")[["close"]].sort_index()


def _fetch_history(
    symbol: str,
    assetclass: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    cache_dir: Path = CACHE_DIR,
) -> pd.DataFrame:
    """Load cached daily closes or fetch the requested range from Nasdaq."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{symbol.lower()}_daily.csv"
    cached = pd.DataFrame(columns=["close"], index=pd.DatetimeIndex([], name="date"))
    if cache_path.exists():
        cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        cached.index.name = "date"
        cached = cached[["close"]].sort_index()

    start_date = pd.Timestamp(start).normalize()
    end_date = pd.Timestamp(end).normalize()
    if not cached.empty:
        recent_enough = cached.index.max() >= end_date - pd.Timedelta(days=7)
        early_enough = cached.index.min() <= start_date
        if recent_enough and early_enough:
            return cached

    params = {
        "assetclass": assetclass,
        "fromdate": start_date.strftime("%Y-%m-%d"),
        "todate": end_date.strftime("%Y-%m-%d"),
        "limit": 9999,
    }
    response = requests.get(
        API_URL.format(symbol=symbol),
        params=params,
        headers={
            "User-Agent": "Mozilla/5.0",
            "Accept": "application/json",
        },
        timeout=12,
    )
    response.raise_for_status()
    payload = response.json()
    data = payload.get("data")
    if not data or not data.get("tradesTable", {}).get("rows"):
        raise ValueError(f"Nasdaq returned no historical rows for {symbol}")

    fetched = _parse_rows(data["tradesTable"]["rows"])
    frames = [frame for frame in (cached, fetched) if not frame.empty]
    combined = pd.concat(frames)
    combined.index.name = "date"
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    combined.to_csv(cache_path)
    return combined


def _summarize(
    history: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    symbol: str,
    name: str,
) -> Dict[str, Any]:
    """Compute buy-and-hold total return, CAGR, and max drawdown for a window."""
    if history.empty:
        raise ValueError(f"No benchmark history for {symbol}")
    window = history.loc[: pd.Timestamp(end)]
    if window.empty:
        raise ValueError(f"No benchmark prices on or before {end} for {symbol}")
    start_window = window.loc[: pd.Timestamp(start)]
    start_date = start_window.index[-1] if not start_window.empty else window.index[0]
    start_price = float(history.loc[start_date, "close"])
    end_date = window.index[-1]
    end_price = float(window.iloc[-1]["close"])
    if start_price <= 0:
        raise ValueError(f"Invalid benchmark price for {symbol}")

    total_return = end_price / start_price - 1
    days = max((end_date - start_date).days, 1)
    annual_return = (1 + total_return) ** (365 / days) - 1
    equity = window.loc[start_date:, "close"]
    drawdown = (equity / equity.cummax() - 1).min()
    return {
        "symbol": symbol,
        "name": name,
        "total_return_pct": round(total_return * 100, 2),
        "annual_return_pct": round(annual_return * 100, 2),
        "max_drawdown_pct": round(float(drawdown) * 100, 2),
        "start_date": str(start_date.date()),
        "end_date": str(end_date.date()),
    }


def load_benchmark_references(
    start: pd.Timestamp,
    end: pd.Timestamp,
    cache_dir: Path = CACHE_DIR,
) -> List[Dict[str, Any]]:
    """Return benchmark summaries, omitting failures instead of failing the report."""
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    if start_ts.tzinfo is not None:
        start_ts = start_ts.tz_convert(None)
    if end_ts.tzinfo is not None:
        end_ts = end_ts.tz_convert(None)
    key = (str(start_ts.date()), str(end_ts.date()))
    if key in CACHE:
        return [dict(item) for item in CACHE[key]]

    summaries: List[Dict[str, Any]] = []
    for spec in BENCHMARKS:
        try:
            history = _fetch_history(
                spec["symbol"], spec["assetclass"], start_ts, end_ts, cache_dir
            )
            summaries.append(_summarize(history, start_ts, end_ts, spec["symbol"], spec["name"]))
        except Exception as exc:  # Network and parsing failures are non-fatal.
            LOGGER.warning("Benchmark %s unavailable: %s", spec["symbol"], exc)
    CACHE[key] = summaries
    return [dict(item) for item in summaries]
