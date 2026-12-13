"""Binance USDⓈ-M perpetual data loading with local caching."""

import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

LOGGER = logging.getLogger("perp.data")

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

DEFAULT_CANDIDATES = DEFAULT_UNIVERSE + [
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

INTERVAL_MINUTES = {"5m": 5, "15m": 15, "1h": 60, "2h": 120, "4h": 240, "1d": 1440}
FAPI_BASE = os.environ.get("BINANCE_FAPI_BASE", "https://fapi.binance.com")


class PerpDataFetcher:
    """Fetch and cache Binance USDⓈ-M klines and funding rates."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        cache_dir: str = "data/historical",
        timeout: float = 20.0,
        session: Optional[requests.Session] = None,
    ):
        self.base_url = (base_url or FAPI_BASE).rstrip("/")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.session = session or requests.Session()

    def _get(self, path: str, params: dict) -> list:
        last_error = None
        for attempt in range(4):
            try:
                response = self.session.get(
                    f"{self.base_url}{path}", params=params, timeout=self.timeout
                )
                if response.status_code == 429:
                    time.sleep(2**attempt)
                    continue
                response.raise_for_status()
                return response.json()
            except (requests.RequestException, ValueError) as exc:
                last_error = exc
                time.sleep(0.5 * (2**attempt))
        raise RuntimeError(f"Binance futures request failed: {last_error}")

    def fetch_klines(self, symbol: str, interval: str = "4h", days: int = 1825) -> pd.DataFrame:
        """Return closed perpetual candles indexed by UTC open time."""
        if interval not in INTERVAL_MINUTES:
            raise ValueError(f"Unsupported interval: {interval}")
        now_ms = int(time.time() * 1000)
        cursor = now_ms - days * 86_400_000
        rows = []
        while cursor < now_ms:
            batch = self._get(
                "/fapi/v1/klines",
                {
                    "symbol": symbol.upper(),
                    "interval": interval,
                    "startTime": cursor,
                    "limit": 1500,
                },
            )
            if not batch:
                break
            rows.extend(batch)
            cursor = int(batch[-1][0]) + 1
            if len(batch) < 1500:
                break

        closed = [row for row in rows if int(row[6]) < now_ms]
        if not closed:
            raise RuntimeError(f"No closed candles for {symbol}")
        frame = pd.DataFrame(
            {
                "open": [float(row[1]) for row in closed],
                "high": [float(row[2]) for row in closed],
                "low": [float(row[3]) for row in closed],
                "close": [float(row[4]) for row in closed],
                "volume": [float(row[5]) for row in closed],
            },
            index=pd.to_datetime([int(row[0]) for row in closed], unit="ms", utc=True),
        )
        frame.index.name = "timestamp"
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        return frame

    def fetch_funding(self, symbol: str, days: int = 1825) -> pd.Series:
        """Return historical funding rates indexed by funding time."""
        now_ms = int(time.time() * 1000)
        cursor = now_ms - days * 86_400_000
        rows = []
        while cursor < now_ms:
            batch = self._get(
                "/fapi/v1/fundingRate",
                {"symbol": symbol.upper(), "startTime": cursor, "limit": 1000},
            )
            if not batch:
                break
            rows.extend(batch)
            cursor = int(batch[-1]["fundingTime"]) + 1
            if len(batch) < 1000:
                break
        if not rows:
            return pd.Series(dtype=float)
        series = pd.Series(
            [float(row["fundingRate"]) for row in rows],
            index=pd.to_datetime([int(row["fundingTime"]) for row in rows], unit="ms", utc=True),
            name="funding_rate",
        )
        series.index = series.index.floor("min")
        series = series[~series.index.duplicated(keep="last")].sort_index()
        return series

    def load_or_fetch(
        self, symbol: str, interval: str = "4h", days: int = 1825
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Load cached klines/funding, fetching only when missing."""
        kline_path = self.cache_dir / f"perp_{symbol}_{interval}_{days}d.csv"
        funding_path = self.cache_dir / f"funding_{symbol}_{days}d.csv"
        if kline_path.exists() and funding_path.exists():
            frame = pd.read_csv(kline_path, index_col="timestamp", parse_dates=True)
            funding = pd.read_csv(funding_path, index_col=0, parse_dates=True)["funding_rate"]
            funding.index = funding.index.floor("min")
            LOGGER.info("Loaded cache for %s: %d bars", symbol, len(frame))
            return frame, funding
        frame = self.fetch_klines(symbol, interval, days)
        funding = self.fetch_funding(symbol, days)
        frame.to_csv(kline_path)
        funding.rename_axis("timestamp").to_frame().to_csv(funding_path)
        LOGGER.info("Cached %s: %d bars, %d funding points", symbol, len(frame), len(funding))
        return frame, funding


def fetch_universe(
    symbols: list[str], interval: str = "4h", days: int = 1825, cache_dir: str = "data/historical"
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.Series]]:
    """Fetch a universe of symbols, skipping failures with a warning."""
    fetcher = PerpDataFetcher(cache_dir=cache_dir)
    prices: dict[str, pd.DataFrame] = {}
    funding: dict[str, pd.Series] = {}
    for symbol in symbols:
        try:
            frame, series = fetcher.load_or_fetch(symbol, interval, days)
            prices[symbol] = frame
            funding[symbol] = series
        except Exception as exc:
            LOGGER.warning("Skipping %s: %s", symbol, exc)
    return prices, funding


def days_ago(days: int) -> datetime:
    """Return a UTC timestamp N days ago."""
    return datetime.now(timezone.utc) - timedelta(days=days)
