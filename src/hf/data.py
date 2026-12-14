"""Enriched Binance market data for medium/high-frequency research.

Perpetual and spot klines are cached with the full Binance payload:

    open, high, low, close, volume, quote_volume, trades,
    taker_buy_base, taker_buy_quote

The taker-buy columns enable bar-level order-flow features without needing
tick or order-book data.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
import requests

LOGGER = logging.getLogger("hf.data")

FAPI_BASE = "https://fapi.binance.com"
SPOT_BASE = "https://api.binance.com"

DEFAULT_INTERVAL_MINUTES = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "1h": 60,
    "2h": 120,
    "4h": 240,
    "1d": 1440,
}

# Order book liquidity candidates used by the existing perp research track.
DEFAULT_UNIVERSE = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "ADAUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "DOTUSDT",
]

CANDIDATES = DEFAULT_UNIVERSE + [
    "LTCUSDT",
    "TRXUSDT",
    "BCHUSDT",
    "ETCUSDT",
    "XLMUSDT",
    "ATOMUSDT",
    "FILUSDT",
    "NEARUSDT",
    "UNIUSDT",
    "AAVEUSDT",
]

KLINE_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trades",
    "taker_buy_base",
    "taker_buy_quote",
]


class RateLimiter:
    """Simple weighted token bucket keyed by Binance request weight per minute."""

    def __init__(self, weight_per_minute: int = 1800) -> None:
        self.weight_per_minute = weight_per_minute
        self._lock = threading.Lock()
        self._events: list[tuple[float, int]] = []

    def acquire(self, weight: int) -> None:
        while True:
            now = time.monotonic()
            with self._lock:
                cutoff = now - 60.0
                self._events = [(ts, w) for ts, w in self._events if ts > cutoff]
                used = sum(w for _, w in self._events)
                if used + weight <= self.weight_per_minute:
                    self._events.append((now, weight))
                    return
                oldest = self._events[0][0]
                sleep_for = max(0.05, 60.0 - (now - oldest) + 0.05)
            time.sleep(min(sleep_for, 5.0))


def _klines_weight(limit: int) -> int:
    if limit <= 100:
        return 1
    if limit <= 500:
        return 2
    if limit <= 1000:
        return 5
    return 10


class EnrichedFetcher:
    """Fetch full kline payloads for Binance spot or USDⓈ-M perpetuals."""

    def __init__(
        self,
        cache_dir: str | Path = "data/historical",
        limiter: Optional[RateLimiter] = None,
        timeout: float = 20.0,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.limiter = limiter or RateLimiter()
        self.timeout = timeout

    # ------------------------------------------------------------------ fetch
    def _request(self, base_url: str, path: str, params: dict, session: requests.Session) -> list:
        limit = int(params.get("limit", 500))
        weight = _klines_weight(limit)
        last_error: Optional[Exception] = None
        for attempt in range(5):
            self.limiter.acquire(weight)
            try:
                response = session.get(f"{base_url}{path}", params=params, timeout=self.timeout)
                if response.status_code in (418, 429):
                    retry_after = float(response.headers.get("Retry-After", 2**attempt))
                    time.sleep(min(max(retry_after, 1.0), 30.0))
                    continue
                response.raise_for_status()
                return response.json()
            except (requests.RequestException, ValueError) as exc:
                last_error = exc
                time.sleep(min(2.0**attempt, 10.0))
        raise RuntimeError(f"Binance request failed: {last_error}")

    def fetch_frame(
        self,
        symbol: str,
        interval: str,
        days: int,
        kind: str,
        end_ms: Optional[int] = None,
    ) -> pd.DataFrame:
        """Return closed enriched candles indexed by UTC open time."""
        if interval not in DEFAULT_INTERVAL_MINUTES:
            raise ValueError(f"Unsupported interval: {interval}")
        if kind not in {"perp", "spot"}:
            raise ValueError(f"Unsupported kind: {kind}")
        base_url = FAPI_BASE if kind == "perp" else SPOT_BASE
        path = "/fapi/v1/klines" if kind == "perp" else "/api/v3/klines"
        end_ms = end_ms or int(time.time() * 1000)
        cursor = end_ms - days * 86_400_000
        rows: list = []
        session = requests.Session()
        # Binance spot caps /api/v3/klines at 1000 rows per request; USDⓈ-M
        # futures allow 1500. Using the wrong limit silently truncates to one
        # page because the pagination loop sees a short batch.
        page_limit = 1000 if kind == "spot" else 1500
        while cursor < end_ms:
            batch = self._request(
                base_url,
                path,
                {
                    "symbol": symbol.upper(),
                    "interval": interval,
                    "startTime": cursor,
                    "limit": page_limit,
                },
                session,
            )
            if not batch:
                break
            rows.extend(batch)
            cursor = int(batch[-1][0]) + 1
            if len(batch) < page_limit:
                break
        closed = [row for row in rows if int(row[6]) < end_ms]
        if not closed:
            raise RuntimeError(f"No closed candles for {kind} {symbol} {interval}")
        frame = pd.DataFrame(
            {
                "open": [float(row[1]) for row in closed],
                "high": [float(row[2]) for row in closed],
                "low": [float(row[3]) for row in closed],
                "close": [float(row[4]) for row in closed],
                "volume": [float(row[5]) for row in closed],
                "quote_volume": [float(row[7]) for row in closed],
                "trades": [int(row[8]) for row in closed],
                "taker_buy_base": [float(row[9]) for row in closed],
                "taker_buy_quote": [float(row[10]) for row in closed],
            },
            index=pd.to_datetime([int(row[0]) for row in closed], unit="ms", utc=True),
        )
        frame.index.name = "timestamp"
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        return frame

    def cache_path(self, kind: str, symbol: str, interval: str, days: int) -> Path:
        return self.cache_dir / f"{kind}_full_{symbol.upper()}_{interval}_{days}d.csv"

    def fetch_and_cache(
        self,
        symbol: str,
        interval: str,
        days: int,
        kind: str,
        force: bool = False,
    ) -> Path:
        path = self.cache_path(kind, symbol, interval, days)
        if path.exists() and not force:
            return path
        frame = self.fetch_frame(symbol, interval, days, kind)
        tmp = path.with_suffix(".tmp")
        frame.to_csv(tmp)
        tmp.replace(path)
        LOGGER.info(
            "Cached %s %s %s: %d bars (%s -> %s)",
            kind,
            symbol,
            interval,
            len(frame),
            frame.index.min(),
            frame.index.max(),
        )
        return path


# -------------------------------------------------------------------- loading
def load_full(
    symbol: str,
    interval: str,
    days: int,
    kind: str = "perp",
    cache_dir: str | Path = "data/historical",
) -> pd.DataFrame:
    """Load a cached enriched candle frame."""
    path = Path(cache_dir) / f"{kind}_full_{symbol.upper()}_{interval}_{days}d.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}; run scripts/fetch_hf_data.py to cache enriched klines"
        )
    frame = pd.read_csv(path, index_col="timestamp", parse_dates=True)
    frame.index = pd.to_datetime(frame.index, utc=True)
    return frame.sort_index()


def load_funding(symbol: str, days: int, cache_dir: str | Path = "data/historical") -> pd.Series:
    """Load cached funding rates indexed by settlement time."""
    path = Path(cache_dir) / f"funding_{symbol.upper()}_{days}d.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    series = pd.read_csv(path, index_col=0, parse_dates=True)["funding_rate"]
    series.index = pd.to_datetime(series.index, utc=True)
    series.index = series.index.floor("min")
    return series[~series.index.duplicated(keep="last")].sort_index().rename(symbol)


def load_panel(
    symbols: Iterable[str],
    interval: str,
    days: int,
    kind: str = "perp",
    cache_dir: str | Path = "data/historical",
) -> dict[str, pd.DataFrame]:
    """Load enriched frames for a list of symbols, skipping missing files."""
    frames: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        try:
            frames[symbol] = load_full(symbol, interval, days, kind, cache_dir)
        except FileNotFoundError:
            LOGGER.warning("Missing %s %s %s data", kind, symbol, interval)
    return frames


def closes_from_frames(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build an aligned close-price panel."""
    if not frames:
        raise ValueError("No price frames supplied")
    return pd.concat({s: f["close"] for s, f in frames.items()}, axis=1).sort_index()


def funding_matrix(
    symbols: Iterable[str],
    index: pd.DatetimeIndex,
    days: int,
    cache_dir: str | Path = "data/historical",
) -> pd.DataFrame:
    """Return funding events aligned to the bar index (zero on non-settlement bars)."""
    columns: dict[str, pd.Series] = {}
    for symbol in symbols:
        try:
            series = load_funding(symbol, days, cache_dir)
        except FileNotFoundError:
            columns[symbol] = pd.Series(0.0, index=index)
            continue
        floored = series.copy()
        floored.index = floored.index.floor("h")
        aligned = floored.reindex(index).fillna(0.0)
        columns[symbol] = aligned
    return pd.DataFrame(columns).reindex(index).fillna(0.0)
