"""Download and cache Binance USDⓈ-M 1h klines for Quandora research.

The public archive at ``data.binance.vision`` has monthly zipped 1h klines.
Keeping the raw monthly zips makes the download resumable and cheap to
refresh; a per-symbol combined CSV is used by the factor/backtest code.
"""

from __future__ import annotations

import io
import logging
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Optional, Sequence

import pandas as pd
import requests

LOGGER = logging.getLogger("quandora.data")

ARCHIVE_ROOT = "https://data.binance.vision/data/futures/um"

# Broad list of USDⓈ-M perpetuals that have been listed on Binance. Symbols
# that do not exist in the archive are skipped. The list deliberately includes
# expired contracts (LUNAUSDT, SRMUSDT) as well as later listings so the
# monthly liquidity filter is not built from today's survivors only.
INITIAL_CANDIDATE_SYMBOLS: tuple[str, ...] = (
    # Original 87-name candidate list used by the first reconstruction. 83 had
    # archived data. It is kept separate so that study remains reproducible.
    "BTCUSDT",
    "ETHUSDT",
    "BNBUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "ADAUSDT",
    "DOGEUSDT",
    "AVAXUSDT",
    "DOTUSDT",
    "LINKUSDT",
    "LTCUSDT",
    "TRXUSDT",
    "ETCUSDT",
    "BCHUSDT",
    "XLMUSDT",
    "ATOMUSDT",
    "FILUSDT",
    "NEARUSDT",
    "UNIUSDT",
    "AAVEUSDT",
    "ALGOUSDT",
    "MANAUSDT",
    "SANDUSDT",
    "AXSUSDT",
    "EOSUSDT",
    "THETAUSDT",
    "ICPUSDT",
    "ZECUSDT",
    "RUNEUSDT",
    "GRTUSDT",
    "CRVUSDT",
    "SNXUSDT",
    "MKRUSDT",
    "COMPUSDT",
    "SUSHIUSDT",
    "YFIUSDT",
    "1INCHUSDT",
    "ENJUSDT",
    "CHZUSDT",
    "BATUSDT",
    "ZILUSDT",
    "VETUSDT",
    "NEOUSDT",
    "IOTAUSDT",
    "QTUMUSDT",
    "ONTUSDT",
    "WAVESUSDT",
    "GMTUSDT",
    "APEUSDT",
    "GALAUSDT",
    "DYDXUSDT",
    "IMXUSDT",
    "LDOUSDT",
    "OPUSDT",
    "ARBUSDT",
    "LUNAUSDT",
    "SRMUSDT",
    "MATICUSDT",
    "APTUSDT",
    "INJUSDT",
    "SUIUSDT",
    "SEIUSDT",
    "TIAUSDT",
    "WLDUSDT",
    "PEPEUSDT",
    "ORDIUSDT",
    "BLURUSDT",
    "JTOUSDT",
    "RENDERUSDT",
    "WIFUSDT",
    "SHIBUSDT",
    "LUNCUSDT",
    "HNTUSDT",
    "OKBUSDT",
    "FTMUSDT",
    "TONUSDT",
    "ARUSDT",
    "KSMUSDT",
    "DASHUSDT",
    "KNCUSDT",
    "ZRXUSDT",
    "BANDUSDT",
    "OCEANUSDT",
    "ANKRUSDT",
    "CELOUSDT",
    "ROSEUSDT",
    "KAVAUSDT",
)

CANDIDATE_SYMBOLS: tuple[str, ...] = (
    # Broad USDⓈ-M perpetual list. Delisted contracts and later listings are
    # included so the liquidity universe is not built only from today's names.
    "BTCUSDT",
    "ETHUSDT",
    "BNBUSDT",
    "SOLUSDT",
    "XRPUSDT",
    "ADAUSDT",
    "DOGEUSDT",
    "AVAXUSDT",
    "DOTUSDT",
    "LINKUSDT",
    "LTCUSDT",
    "TRXUSDT",
    "ETCUSDT",
    "BCHUSDT",
    "XLMUSDT",
    "ATOMUSDT",
    "FILUSDT",
    "NEARUSDT",
    "UNIUSDT",
    "AAVEUSDT",
    "ALGOUSDT",
    "MANAUSDT",
    "SANDUSDT",
    "AXSUSDT",
    "EOSUSDT",
    "THETAUSDT",
    "ICPUSDT",
    "ZECUSDT",
    "RUNEUSDT",
    "GRTUSDT",
    "CRVUSDT",
    "SNXUSDT",
    "MKRUSDT",
    "COMPUSDT",
    "SUSHIUSDT",
    "YFIUSDT",
    "1INCHUSDT",
    "ENJUSDT",
    "CHZUSDT",
    "BATUSDT",
    "ZILUSDT",
    "VETUSDT",
    "NEOUSDT",
    "IOTAUSDT",
    "QTUMUSDT",
    "ONTUSDT",
    "WAVESUSDT",
    "GMTUSDT",
    "APEUSDT",
    "GALAUSDT",
    "DYDXUSDT",
    "IMXUSDT",
    "LDOUSDT",
    "OPUSDT",
    "ARBUSDT",
    "LUNAUSDT",
    "SRMUSDT",
    "MATICUSDT",
    "APTUSDT",
    "INJUSDT",
    "SUIUSDT",
    "SEIUSDT",
    "TIAUSDT",
    "WLDUSDT",
    "ORDIUSDT",
    "BLURUSDT",
    "JTOUSDT",
    "RENDERUSDT",
    "WIFUSDT",
    "HNTUSDT",
    "FTMUSDT",
    "TONUSDT",
    "ARUSDT",
    "KSMUSDT",
    "DASHUSDT",
    "KNCUSDT",
    "ZRXUSDT",
    "BANDUSDT",
    "OCEANUSDT",
    "ANKRUSDT",
    "CELOUSDT",
    "ROSEUSDT",
    "KAVAUSDT",
    "1000SHIBUSDT",
    "1000PEPEUSDT",
    "1000FLOKIUSDT",
    "1000BONKUSDT",
    "1000LUNCUSDT",
    "1000SATSUSDT",
    "1000XECUSDT",
    "1000RATSUSDT",
    "1000BTTUSDT",
    "1000CATUSDT",
    "AGLDUSDT",
    "ALICEUSDT",
    "ALPHAUSDT",
    "ARPAUSDT",
    "ASTRUSDT",
    "BELUSDT",
    "BLZUSDT",
    "C98USDT",
    "CKBUSDT",
    "COTIUSDT",
    "CTSIUSDT",
    "DGBUSDT",
    "DODOUSDT",
    "DUSKUSDT",
    "FIDAUSDT",
    "FLMUSDT",
    "GTCUSDT",
    "HOTUSDT",
    "IDUSDT",
    "LINAUSDT",
    "LPTUSDT",
    "LRCUSDT",
    "ONEUSDT",
    "PERPUSDT",
    "RSRUSDT",
    "SCRTUSDT",
    "STGUSDT",
    "STORJUSDT",
    "SUPERUSDT",
    "SXPUSDT",
    "TOMOUSDT",
    "TRBUSDT",
    "UMAUSDT",
    "YGGUSDT",
    "KEEPUSDT",
    "RAYUSDT",
    "RENUSDT",
    "CFXUSDT",
    "FETUSDT",
    "PENDLEUSDT",
    "PYTHUSDT",
    "JUPUSDT",
    "MANTAUSDT",
    "MEMEUSDT",
    "BOMEUSDT",
    "ENAUSDT",
)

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


def months_between(start: str, end: str) -> list[str]:
    """Return inclusive ``YYYY-MM`` month labels between two month strings."""
    periods = pd.period_range(
        start=pd.Period(start, freq="M"), end=pd.Period(end, freq="M"), freq="M"
    )
    return [str(period) for period in periods]


def monthly_zip_url(symbol: str, month: str) -> str:
    """Public URL of one monthly 1h kline archive."""
    symbol = symbol.upper()
    return f"{ARCHIVE_ROOT}/monthly/klines/{symbol}/1h/{symbol}-1h-{month}.zip"


def _parse_month_zip(content: bytes) -> pd.DataFrame:
    """Parse one Binance monthly kline zip into the research schema."""
    raw_columns = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "quote_volume",
        "count",
        "taker_buy_volume",
        "taker_buy_quote_volume",
        "ignore",
    ]
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        csv_names = [name for name in archive.namelist() if name.endswith(".csv")]
        if not csv_names:
            raise ValueError("Zip archive does not contain a CSV file")
        with archive.open(csv_names[0]) as handle:
            first_line = handle.readline()
        has_header = first_line.lstrip().startswith(b"open_time")
        with archive.open(csv_names[0]) as handle:
            if has_header:
                frame = pd.read_csv(handle)
            else:
                frame = pd.read_csv(handle, header=None, names=raw_columns)
    rename = {
        "open_time": "timestamp",
        "count": "trades",
        "taker_buy_volume": "taker_buy_base",
        "taker_buy_quote_volume": "taker_buy_quote",
    }
    frame = frame.rename(columns=rename)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="ms", utc=True)
    frame = frame.set_index("timestamp").sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]
    return frame[KLINE_COLUMNS].astype(float)


class QuandoraDataFetcher:
    """Resumable downloader for monthly Binance USDⓈ-M 1h klines."""

    def __init__(
        self,
        cache_dir: str | Path = "data/quandora",
        timeout: float = 30.0,
        workers: int = 8,
        force: bool = False,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.raw_dir = self.cache_dir / "raw_klines_1h"
        self.combined_dir = self.cache_dir / "klines_1h"
        self.timeout = timeout
        self.workers = max(1, int(workers))
        self.force = force

    def raw_path(self, symbol: str, month: str) -> Path:
        symbol = symbol.upper()
        return self.raw_dir / symbol / f"{symbol}-1h-{month}.zip"

    def missing_marker(self, symbol: str, month: str) -> Path:
        return self.raw_path(symbol, month).with_suffix(".missing")

    def combined_path(self, symbol: str) -> Path:
        return self.combined_dir / f"{symbol.upper()}.csv"

    def _download_one(
        self, session: requests.Session, symbol: str, month: str
    ) -> tuple[bool, bool]:
        """Return ``(downloaded, unavailable)`` for one symbol/month."""
        raw = self.raw_path(symbol, month)
        if raw.exists() and not self.force:
            return False, False
        if self.missing_marker(symbol, month).exists() and not self.force:
            return False, True
        last_error: Optional[Exception] = None
        for attempt in range(5):
            try:
                response = session.get(monthly_zip_url(symbol, month), timeout=self.timeout)
                if response.status_code == 404:
                    raw.parent.mkdir(parents=True, exist_ok=True)
                    self.missing_marker(symbol, month).write_text("404\n", encoding="utf-8")
                    return False, True
                if response.status_code in (418, 429, 500, 502, 503, 504):
                    raise requests.RequestException(f"HTTP {response.status_code}")
                response.raise_for_status()
                raw.parent.mkdir(parents=True, exist_ok=True)
                tmp = raw.with_suffix(".download")
                tmp.write_bytes(response.content)
                tmp.replace(raw)
                return True, False
            except Exception as exc:  # noqa: BLE001 - retried below
                last_error = exc
                if attempt < 4:
                    import time

                    time.sleep(min(2.0**attempt, 10.0))
        raise RuntimeError(f"Failed to download {symbol} {month}: {last_error}")

    def _combine(self, symbol: str, months: Iterable[str]) -> None:
        frames = []
        for month in months:
            raw = self.raw_path(symbol, month)
            if raw.exists():
                frames.append(_parse_month_zip(raw.read_bytes()))
        if not frames:
            self._journal_missing(symbol)
            return
        combined = pd.concat(frames).sort_index()
        combined = combined[~combined.index.duplicated(keep="last")]
        self.combined_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.combined_path(symbol).with_suffix(".tmp")
        combined.to_csv(tmp)
        tmp.replace(self.combined_path(symbol))

    def _journal_missing(self, symbol: str) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / "unavailable_symbols.txt"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"{symbol}\n")

    def fetch_symbol(self, symbol: str, months: Sequence[str]) -> tuple[str, int, int]:
        symbol = symbol.upper()
        session = requests.Session()
        downloaded = 0
        unavailable = 0
        try:
            for month in months:
                did_download, was_unavailable = self._download_one(session, symbol, month)
                downloaded += int(did_download)
                unavailable += int(was_unavailable)
        finally:
            session.close()
        combined = self.combined_path(symbol)
        if combined.exists() and not self.force and downloaded == 0:
            return symbol, downloaded, unavailable
        self._combine(symbol, months)
        return symbol, downloaded, unavailable

    def fetch(self, symbols: Sequence[str], months: Sequence[str]) -> list[Path]:
        symbols = [symbol.upper() for symbol in symbols]
        results: list[Path] = []
        completed = 0
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = {pool.submit(self.fetch_symbol, symbol, months): symbol for symbol in symbols}
            for future in as_completed(futures):
                symbol = futures[future]
                completed += 1
                try:
                    _, downloaded, unavailable = future.result()
                    LOGGER.info(
                        "[%d/%d] %s: downloaded=%d unavailable=%d",
                        completed,
                        len(symbols),
                        symbol,
                        downloaded,
                        unavailable,
                    )
                except Exception as exc:  # noqa: BLE001
                    LOGGER.error("[%d/%d] %s failed: %s", completed, len(symbols), symbol, exc)
                    continue
                path = self.combined_path(symbol)
                if path.exists():
                    results.append(path)
        return results


def load_hourly(symbol: str, cache_dir: str | Path = "data/quandora") -> pd.DataFrame:
    """Load the combined 1h kline CSV for one symbol."""
    path = Path(cache_dir) / "klines_1h" / f"{symbol.upper()}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; run scripts/fetch_quandora_data.py first")
    frame = pd.read_csv(path, index_col="timestamp", parse_dates=True)
    frame.index = pd.to_datetime(frame.index, utc=True)
    return frame.sort_index()[KLINE_COLUMNS]


def load_hourly_panel(
    symbols: Sequence[str], cache_dir: str | Path = "data/quandora"
) -> dict[str, pd.DataFrame]:
    """Load all available 1h frames, skipping symbols without a cache file."""
    frames: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        try:
            frames[symbol.upper()] = load_hourly(symbol, cache_dir)
        except FileNotFoundError:
            LOGGER.warning("No cached klines for %s", symbol)
    return frames
