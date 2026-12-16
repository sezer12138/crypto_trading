"""Funding-rate and open-interest downloads for Quandora follow-up tests.

The official Binance Vision archive stores open-interest metrics only as
daily per-symbol zip files, which is impractical for a broad universe. This
module can instead mirror the Binance-Vision-derived Hugging Face dataset
``ismatsamadov/binance-usdt-archive`` (https://huggingface.co/datasets/ismatsamadov/binance-usdt-archive, CC BY-NC-SA 4.0), which packages the
same metrics and funding history into one Parquet file per symbol. The data
is research-only and is not committed to the repository.

Open interest is reduced to the last observation of each UTC day. Funding is
summed by UTC day; the raw 8h settlement events are preserved as a count.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Optional, Sequence

import pandas as pd
import requests

LOGGER = logging.getLogger("quandora.aux")

HF_DATASET = "ismatsamadov/binance-usdt-archive"
HF_BASE = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main"
METRICS_PATH = "um_metrics/{symbol}.parquet"
FUNDING_PATH = "um_funding/{symbol}.parquet"


class QuandoraAuxFetcher:
    """Download and reduce daily funding and OI series per symbol."""

    def __init__(
        self,
        cache_dir: str | Path = "data/quandora",
        workers: int = 4,
        timeout: float = 120.0,
        force: bool = False,
        keep_raw: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.raw_metrics_dir = self.cache_dir / "raw_aux" / "metrics"
        self.raw_funding_dir = self.cache_dir / "raw_aux" / "funding"
        self.oi_dir = self.cache_dir / "oi_daily"
        self.funding_dir = self.cache_dir / "funding_daily"
        self.workers = max(1, int(workers))
        self.timeout = timeout
        self.force = force
        self.keep_raw = keep_raw

    # ------------------------------------------------------------------ paths
    def raw_metrics_path(self, symbol: str) -> Path:
        return self.raw_metrics_dir / f"{symbol.upper()}.parquet"

    def raw_funding_path(self, symbol: str) -> Path:
        return self.raw_funding_dir / f"{symbol.upper()}.parquet"

    def oi_path(self, symbol: str) -> Path:
        return self.oi_dir / f"{symbol.upper()}.csv"

    def funding_path(self, symbol: str) -> Path:
        return self.funding_dir / f"{symbol.upper()}.csv"

    # --------------------------------------------------------------- download
    def _download(self, url: str, path: Path, session: requests.Session) -> bool:
        """Download one file atomically. Return False for a 404."""
        if path.exists() and not self.force:
            return True
        path.parent.mkdir(parents=True, exist_ok=True)
        last_error: Optional[Exception] = None
        for attempt in range(5):
            try:
                response = session.get(url, timeout=self.timeout, stream=True)
                if response.status_code == 404:
                    return False
                if response.status_code in (429, 500, 502, 503, 504):
                    raise requests.RequestException(f"HTTP {response.status_code}")
                response.raise_for_status()
                tmp = path.with_suffix(".download")
                with tmp.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        if chunk:
                            handle.write(chunk)
                tmp.replace(path)
                return True
            except Exception as exc:  # noqa: BLE001 - retried below
                last_error = exc
                if attempt < 4:
                    time.sleep(min(2.0**attempt, 10.0))
        raise RuntimeError(f"Failed to download {url}: {last_error}")

    # ------------------------------------------------------------------ parse
    @staticmethod
    def _daily_oi(path: Path) -> pd.DataFrame:
        frame = pd.read_parquet(path, columns=["time", "open_interest_value"])
        if frame.empty:
            return pd.DataFrame(columns=["oi_value"])
        frame["time"] = pd.to_datetime(frame["time"], utc=True)
        frame = frame.drop_duplicates(subset=["time"], keep="last").sort_values("time")
        frame["date"] = frame["time"].dt.floor("D")
        daily = frame.groupby("date")["open_interest_value"].last().rename("oi_value")
        daily.index.name = "date"
        return daily.to_frame()

    @staticmethod
    def _daily_funding(path: Path) -> pd.DataFrame:
        frame = pd.read_parquet(path, columns=["funding_time", "rate"])
        if frame.empty:
            return pd.DataFrame(columns=["funding_rate_sum", "funding_rate_mean", "funding_events"])
        frame["funding_time"] = pd.to_datetime(frame["funding_time"], utc=True)
        frame = frame.drop_duplicates(subset=["funding_time"], keep="last").sort_values(
            "funding_time"
        )
        frame["date"] = frame["funding_time"].dt.floor("D")
        grouped = frame.groupby("date")["rate"]
        daily = pd.DataFrame(
            {
                "funding_rate_sum": grouped.sum(),
                "funding_rate_mean": grouped.mean(),
                "funding_events": grouped.count(),
            }
        )
        daily.index.name = "date"
        return daily

    # --------------------------------------------------------------- per symbol
    def _process_oi(self, symbol: str, session: requests.Session) -> bool:
        out = self.oi_path(symbol)
        if out.exists() and not self.force:
            return True
        raw = self.raw_metrics_path(symbol)
        found = self._download(f"{HF_BASE}/{METRICS_PATH.format(symbol=symbol)}", raw, session)
        if not found:
            return False
        daily = self._daily_oi(raw)
        self.oi_dir.mkdir(parents=True, exist_ok=True)
        daily.to_csv(out)
        if not self.keep_raw:
            raw.unlink(missing_ok=True)
        return True

    def _process_funding(self, symbol: str, session: requests.Session) -> bool:
        out = self.funding_path(symbol)
        if out.exists() and not self.force:
            return True
        raw = self.raw_funding_path(symbol)
        found = self._download(f"{HF_BASE}/{FUNDING_PATH.format(symbol=symbol)}", raw, session)
        if not found:
            return False
        daily = self._daily_funding(raw)
        self.funding_dir.mkdir(parents=True, exist_ok=True)
        daily.to_csv(out)
        if not self.keep_raw:
            raw.unlink(missing_ok=True)
        return True

    def fetch_symbol(self, symbol: str) -> tuple[str, bool, bool]:
        symbol = symbol.upper()
        session = requests.Session()
        try:
            oi_ok = self._process_oi(symbol, session)
            funding_ok = self._process_funding(symbol, session)
        finally:
            session.close()
        return symbol, oi_ok, funding_ok

    def fetch(self, symbols: Sequence[str]) -> dict[str, tuple[bool, bool]]:
        results: dict[str, tuple[bool, bool]] = {}
        completed = 0
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = {pool.submit(self.fetch_symbol, symbol): symbol.upper() for symbol in symbols}
            for future in as_completed(futures):
                symbol = futures[future]
                completed += 1
                try:
                    _, oi_ok, funding_ok = future.result()
                    results[symbol] = (oi_ok, funding_ok)
                    LOGGER.info(
                        "[%d/%d] %s: oi=%s funding=%s",
                        completed,
                        len(symbols),
                        symbol,
                        oi_ok,
                        funding_ok,
                    )
                except Exception as exc:  # noqa: BLE001
                    LOGGER.error("[%d/%d] %s failed: %s", completed, len(symbols), symbol, exc)
                    results[symbol] = (False, False)
        return results


def load_funding_panel(
    symbols: Sequence[str],
    cache_dir: str | Path = "data/quandora",
    column: str = "funding_rate_sum",
) -> pd.DataFrame:
    """Load daily funding columns as a date x symbol DataFrame."""
    root = Path(cache_dir) / "funding_daily"
    columns = {}
    for symbol in symbols:
        path = root / f"{symbol.upper()}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path, index_col=0, parse_dates=True)
        if column in frame.columns:
            columns[symbol.upper()] = frame[column]
    if not columns:
        return pd.DataFrame()
    panel = pd.concat(columns, axis=1).sort_index()
    panel.index = pd.to_datetime(panel.index, utc=True)
    return panel


def load_oi_panel(
    symbols: Sequence[str],
    cache_dir: str | Path = "data/quandora",
    column: str = "oi_value",
) -> pd.DataFrame:
    """Load daily open-interest-value columns as a date x symbol DataFrame."""
    root = Path(cache_dir) / "oi_daily"
    columns = {}
    for symbol in symbols:
        path = root / f"{symbol.upper()}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path, index_col=0, parse_dates=True)
        if column in frame.columns:
            columns[symbol.upper()] = frame[column]
    if not columns:
        return pd.DataFrame()
    panel = pd.concat(columns, axis=1).sort_index()
    panel.index = pd.to_datetime(panel.index, utc=True)
    return panel
