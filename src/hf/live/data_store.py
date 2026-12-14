"""Cached futures kline panel for the HF testnet execution layer.

The store keeps one CSV per symbol under ``cache_dir`` and only ever stores
closed candles. ``update`` performs an incremental fetch from the last cached
bar (or a full history fetch for new symbols), drops any unclosed bar, writes
the cache atomically, and returns aligned close/volume panels.

Fetcher contract::

    fetch_candles_range(symbol, interval, start_ms, end_ms=None) -> pd.DataFrame

returning OHLCV columns indexed by UTC open time (closed bars only). The store
still filters unclosed bars defensively using ``open + interval <= now_ms``.
"""

from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional, Sequence

import pandas as pd

LOGGER = logging.getLogger("hf.live.data_store")

INTERVAL_MS: dict[str, int] = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "8h": 28_800_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}
REQUIRED_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")
BTC_REFERENCE = "BTCUSDT"


def interval_ms(interval: str) -> int:
    """Return the duration of a supported kline interval in milliseconds."""
    try:
        return INTERVAL_MS[str(interval).lower()]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported interval {interval!r}; supported: {sorted(INTERVAL_MS)}"
        ) from exc


def _empty_ohlcv() -> pd.DataFrame:
    index = pd.DatetimeIndex([], tz="UTC", name="timestamp")
    return pd.DataFrame(columns=list(REQUIRED_COLUMNS), index=index, dtype=float)


def _normalize_ohlcv(frame: Optional[pd.DataFrame], what: str = "kline frame") -> pd.DataFrame:
    """Validate and normalize an OHLCV frame (UTC index, sorted, deduplicated)."""
    if frame is None or len(frame) == 0:
        return _empty_ohlcv()
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{what} must be a pandas DataFrame, got {type(frame).__name__}")
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{what} is missing required columns: {missing}")
    out = frame.loc[:, list(REQUIRED_COLUMNS)].astype(float).copy()
    if pd.api.types.is_integer_dtype(frame.index):
        index = pd.to_datetime(frame.index.astype("int64"), unit="ms", utc=True)
    else:
        index = pd.to_datetime(frame.index, utc=True)
    out.index = pd.DatetimeIndex(index, name="timestamp")
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def _open_ms(index: pd.DatetimeIndex) -> pd.Series:
    """Open timestamps of a UTC DatetimeIndex in milliseconds."""
    return pd.Series(index.asi8 // 1_000_000, index=index)


def _drop_unclosed(frame: pd.DataFrame, now_ms: int, step_ms: int) -> pd.DataFrame:
    """Drop bars whose close time is after ``now_ms`` (``open + interval > now``)."""
    if frame.empty:
        return frame
    keep = (_open_ms(frame.index) + step_ms) <= int(now_ms)
    return frame.loc[keep.to_numpy()]


class FuturesKlineStore:
    """Incremental on-disk cache for USDⓈ-M futures klines.

    Parameters
    ----------
    fetcher:
        Object exposing ``fetch_candles_range(symbol, interval, start_ms, end_ms=None)``.
    symbols:
        Symbols to keep in the panel (order is preserved in the returned frames).
    cache_dir:
        Directory for ``futures_<SYMBOL>_<interval>.csv`` cache files.
    interval:
        Kline interval, e.g. ``"1h"``.
    history_days:
        History depth fetched for missing caches (and for ``force=True``).
    workers:
        Size of the thread pool used for the per-symbol fetches.
    """

    def __init__(
        self,
        fetcher: Any,
        symbols: Sequence[str],
        cache_dir: str | Path,
        interval: str = "1h",
        history_days: int = 730,
        workers: int = 4,
    ) -> None:
        if not symbols:
            raise ValueError("symbols must not be empty")
        if history_days <= 0:
            raise ValueError("history_days must be positive")
        if workers < 1:
            raise ValueError("workers must be >= 1")
        self.fetcher = fetcher
        self.symbols: list[str] = list(dict.fromkeys(str(s).strip().upper() for s in symbols))
        self.cache_dir = Path(cache_dir)
        self.interval = str(interval).lower()
        self.history_days = int(history_days)
        self.workers = int(workers)
        self._step_ms = interval_ms(self.interval)
        self._closes: Optional[pd.DataFrame] = None
        self._volumes: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------ cache
    def cache_path(self, symbol: str) -> Path:
        """Return the per-symbol cache CSV path."""
        return self.cache_dir / f"futures_{str(symbol).upper()}_{self.interval}.csv"

    def _read_cache(self, symbol: str) -> pd.DataFrame:
        path = self.cache_path(symbol)
        if not path.exists():
            return _empty_ohlcv()
        frame = pd.read_csv(path, index_col=0, parse_dates=True)
        return _normalize_ohlcv(frame, what=f"cache file {path}")

    def _write_cache(self, symbol: str, frame: pd.DataFrame) -> None:
        """Write the cache atomically (temp file in the same directory + replace)."""
        path = self.cache_path(symbol)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        try:
            frame.to_csv(temporary, index_label="timestamp")
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()

    # ------------------------------------------------------------------ fetch
    def _fetch(self, symbol: str, start_ms: int, now_ms: int) -> pd.DataFrame:
        frame = self.fetcher.fetch_candles_range(symbol, self.interval, start_ms, now_ms)
        return _normalize_ohlcv(frame, what=f"fetched klines for {symbol}")

    def _update_symbol(self, symbol: str, now_ms: int, force: bool) -> pd.DataFrame:
        cached = _empty_ohlcv() if force else self._read_cache(symbol)
        if cached.empty:
            start_ms = int(now_ms) - self.history_days * 86_400_000
            fetched = self._fetch(symbol, start_ms, now_ms)
            if fetched.empty:
                raise RuntimeError(
                    f"No klines returned for {symbol} {self.interval} "
                    f"(requested {start_ms}..{now_ms})"
                )
            merged = fetched
        else:
            last_open_ms = int(cached.index[-1].value // 1_000_000)
            fetched = self._fetch(symbol, last_open_ms, now_ms)
            if fetched.empty:
                merged = cached
            else:
                merged = pd.concat([cached, fetched])
                merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        merged = _drop_unclosed(merged, now_ms, self._step_ms)
        if merged.empty:
            raise RuntimeError(
                f"No closed klines available for {symbol} {self.interval} at now_ms={now_ms}"
            )
        merged.index.name = "timestamp"
        self._write_cache(symbol, merged)
        return merged

    # ------------------------------------------------------------------ panels
    def _align(self, frames: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Align per-symbol frames into sorted close/volume panels (union index)."""
        if not frames:
            raise ValueError("No symbol frames to align")
        closes = pd.concat(
            {symbol: frame["close"].rename(symbol) for symbol, frame in frames.items()},
            axis=1,
            join="outer",
        ).sort_index()
        volumes = pd.concat(
            {symbol: frame["volume"].rename(symbol) for symbol, frame in frames.items()},
            axis=1,
            join="outer",
        ).sort_index()
        closes = closes.reindex(columns=self.symbols)
        volumes = volumes.reindex(index=closes.index, columns=self.symbols)
        closes.index = pd.DatetimeIndex(pd.to_datetime(closes.index, utc=True), name="timestamp")
        volumes.index = closes.index
        return closes, volumes

    def update(
        self, now_ms: Optional[int] = None, force: bool = False
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Refresh every symbol cache and return aligned ``(closes, volumes)``.

        Missing caches fetch ``history_days`` of history; existing caches fetch
        incrementally from the last cached open time. ``force=True`` refetches
        the full history window for every symbol. Per-symbol fetches run in a
        thread pool; results are aligned on the union of timestamps.
        """
        now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        frames: dict[str, pd.DataFrame] = {}
        max_workers = max(1, min(self.workers, len(self.symbols)))
        with ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="futures-kline"
        ) as pool:
            futures = {
                symbol: pool.submit(self._update_symbol, symbol, now_ms, bool(force))
                for symbol in self.symbols
            }
            for symbol in self.symbols:
                frames[symbol] = futures[symbol].result()
        closes, volumes = self._align(frames)
        self._closes, self._volumes = closes, volumes
        return closes, volumes

    def load_panel(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Load aligned ``(closes, volumes)`` from the on-disk cache.

        Symbols without a cache file are returned as all-NaN columns. Raises
        ``FileNotFoundError`` when no symbol has been cached yet.
        """
        frames: dict[str, pd.DataFrame] = {}
        missing: list[str] = []
        for symbol in self.symbols:
            if not self.cache_path(symbol).exists():
                missing.append(symbol)
                continue
            frames[symbol] = self._read_cache(symbol)
        if not frames:
            raise FileNotFoundError(
                f"No cached futures klines in {self.cache_dir} for {self.symbols}; "
                "run FuturesKlineStore.update() first"
            )
        if missing:
            LOGGER.warning("Missing cached klines for symbols: %s", missing)
        return self._align(frames)

    def _panel(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        if self._closes is not None and self._volumes is not None:
            return self._closes, self._volumes
        return self.load_panel()

    # ------------------------------------------------------------------- clock
    def expected_closed_ts(self, now_ms: Optional[int] = None) -> pd.Timestamp:
        """Expected open time of the latest closed bar: ``floor(now) - interval``."""
        now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        expected_ms = (now_ms // self._step_ms) * self._step_ms - self._step_ms
        return pd.Timestamp(expected_ms, unit="ms", tz="UTC")

    def latest_closed_ts(self, now_ms: Optional[int] = None) -> pd.Timestamp:
        """Latest closed bar open time available in the cache.

        Bars are considered closed when ``open + interval <= now``. The
        reference series is ``BTCUSDT`` when present; otherwise the latest
        timestamp common to all symbols is used. The result is capped at
        ``floor(now) - interval``, so stale caches surface their actual latest
        closed bar instead of the wall-clock expectation. Falls back to the
        wall-clock expectation when no cache exists yet.
        """
        now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
        expected = self.expected_closed_ts(now_ms)
        try:
            closes, _ = self._panel()
        except FileNotFoundError:
            return expected
        if closes.empty:
            return expected

        if BTC_REFERENCE in closes.columns and closes[BTC_REFERENCE].notna().any():
            candidates = closes[BTC_REFERENCE].dropna().index
        else:
            common = closes.notna().all(axis=1)
            candidates = closes.index[common] if common.any() else closes.index
        if len(candidates) == 0:
            return expected
        closed = candidates[(candidates.asi8 // 1_000_000) + self._step_ms <= now_ms]
        if len(closed) == 0:
            return expected
        latest = pd.Timestamp(closed.max())
        return min(latest, expected)


__all__ = [
    "BTC_REFERENCE",
    "INTERVAL_MS",
    "FuturesKlineStore",
    "interval_ms",
]
