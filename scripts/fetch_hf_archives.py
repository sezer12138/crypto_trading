#!/usr/bin/env python3
"""Build HF research caches from Binance's public monthly data archives.

The regular ``fetch_hf_data.py`` path uses the live Binance REST API, which is
unavailable in some networks.  ``data.binance.vision`` exposes the same
USD(S)-M and spot klines plus funding history as monthly zip files.  This
script downloads those archives and writes the exact CSV cache formats consumed
by ``hf.data.load_full`` and ``hf.data.load_funding``:

    data/historical/perp_full_<SYMBOL>_1h_3650d.csv
    data/historical/spot_full_<SYMBOL>_1h_3650d.csv
    data/historical/funding_<SYMBOL>_3650d.csv

Monthly zips are kept under ``tmp/hf_archive`` by default so an interrupted run
can be resumed without re-downloading completed months.
"""

from __future__ import annotations

import argparse
import io
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hf.data import CANDIDATES  # noqa: E402

BASE_URL = "https://data.binance.vision"
INTERVAL = "1h"
DAYS = 3650
# BTC/ETH spot feeds the carry factor; SOL spot is needed by the built-in
# Momentum strategy used as an optional portfolio sleeve.
SPOT_SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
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
KLINE_ARCHIVE_COLUMNS = [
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
FUNDING_ARCHIVE_COLUMNS = ["calc_time", "funding_interval_hours", "last_funding_rate"]


def _months(start: str, end: str) -> list[pd.Period]:
    month_start = pd.Period(start, freq="M")
    month_end = pd.Period(end, freq="M")
    result = []
    current = month_start
    while current <= month_end:
        result.append(current)
        current += 1
    return result


def _download(
    url: str,
    local_path: Path,
    force: bool,
    timeout: float = 60.0,
) -> Optional[bytes]:
    """Return archive bytes, or None for a missing month/archive."""
    if local_path.exists() and not force:
        return local_path.read_bytes()
    local_path.parent.mkdir(parents=True, exist_ok=True)
    last_error: Optional[Exception] = None
    for attempt in range(5):
        try:
            response = requests.get(url, timeout=timeout)
            if response.status_code == 404:
                return None
            response.raise_for_status()
            local_path.write_bytes(response.content)
            return response.content
        except requests.RequestException as exc:
            last_error = exc
            time.sleep(min(2.0**attempt, 10.0))
    raise RuntimeError(f"download failed for {url}: {last_error}")


def _read_csv_from_zip(payload: bytes, archive_columns: list[str]) -> pd.DataFrame:
    """Read a monthly CSV, accepting both headers and headerless archives."""
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"expected exactly one CSV in archive, found {names}")
        with archive.open(names[0]) as handle:
            frame = pd.read_csv(handle, header=None, dtype=str)
    first_cell = str(frame.iat[0, 0]).strip().lower() if not frame.empty else ""
    if first_cell == archive_columns[0]:
        frame.columns = [str(column).strip().lower() for column in frame.iloc[0]]
        frame = frame.iloc[1:].reset_index(drop=True)
    else:
        if frame.shape[1] != len(archive_columns):
            raise ValueError(
                f"unexpected archive shape {frame.shape}, expected {len(archive_columns)} columns"
            )
        frame.columns = archive_columns
    frame = frame.apply(pd.to_numeric, errors="coerce")
    if frame.isna().any().any():
        raise ValueError("archive CSV contains missing or non-numeric values")
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    return frame


def _archive_path(root: Path, kind: str, symbol: str, month: pd.Period, data_type: str) -> Path:
    filename = f"{symbol}-{month.strftime('%Y-%m')}.zip"
    if data_type == "funding":
        return root / "funding" / symbol / filename
    return root / kind / symbol / filename


def _fetch_klines(
    symbol: str,
    kind: str,
    months: list[pd.Period],
    archive_root: Path,
    cache_dir: Path,
    force: bool,
) -> tuple[str, int, str, str]:
    frames = []
    for month in months:
        label = month.strftime("%Y-%m")
        archive_url = (
            f"{BASE_URL}/data/{'futures/um' if kind == 'perp' else 'spot'}/monthly/"
            f"klines/{symbol}/{INTERVAL}/{symbol}-{INTERVAL}-{label}.zip"
        )
        local = _archive_path(archive_root, kind, symbol, month, "klines")
        payload = _download(archive_url, local, force)
        if payload is None:
            continue
        frame = _read_csv_from_zip(payload, KLINE_ARCHIVE_COLUMNS)
        frame.columns = [column.lower() for column in frame.columns]
        if "count" in frame.columns and "trades" not in frame.columns:
            frame = frame.rename(columns={"count": "trades"})
        if "taker_buy_volume" in frame.columns and "taker_buy_base" not in frame.columns:
            frame = frame.rename(columns={"taker_buy_volume": "taker_buy_base"})
        if "taker_buy_quote_volume" in frame.columns and "taker_buy_quote" not in frame.columns:
            frame = frame.rename(columns={"taker_buy_quote_volume": "taker_buy_quote"})
        # Some spot monthly archives switched to microseconds after 2024; perp
        # archives stay in milliseconds. Pick the timestamp unit from magnitude.
        open_times = frame["open_time"].astype("int64")
        if open_times.max() > 10**17:
            time_unit = "ns"
        elif open_times.max() > 10**14:
            time_unit = "us"
        else:
            time_unit = "ms"
        frame["timestamp"] = pd.to_datetime(open_times, unit=time_unit, utc=True)
        missing = [column for column in KLINE_COLUMNS if column not in frame.columns]
        if missing:
            raise ValueError(f"{symbol} {label}: missing archive columns {missing}")
        frames.append(frame[["timestamp"] + KLINE_COLUMNS])
        print(f"{kind} {symbol} {label}: {len(frame)} bars", flush=True)

    if not frames:
        raise RuntimeError(f"no {kind} kline archives found for {symbol}")
    result = pd.concat(frames, ignore_index=True)
    result = result.drop_duplicates(subset=["timestamp"], keep="last")
    result = result.sort_values("timestamp").reset_index(drop=True)
    path = cache_dir / f"{kind}_full_{symbol}_{INTERVAL}_{DAYS}d.csv"
    result.to_csv(path, index=False)
    return symbol, len(result), str(result["timestamp"].iloc[0]), str(result["timestamp"].iloc[-1])


def _fetch_funding(
    symbol: str,
    months: list[pd.Period],
    archive_root: Path,
    cache_dir: Path,
    force: bool,
) -> tuple[str, int, str, str]:
    frames = []
    for month in months:
        label = month.strftime("%Y-%m")
        archive_url = (
            f"{BASE_URL}/data/futures/um/monthly/fundingRate/{symbol}/"
            f"{symbol}-fundingRate-{label}.zip"
        )
        local = _archive_path(archive_root, "funding", symbol, month, "funding")
        payload = _download(archive_url, local, force)
        if payload is None:
            continue
        frame = _read_csv_from_zip(payload, FUNDING_ARCHIVE_COLUMNS)
        if "calc_time" not in frame.columns or "last_funding_rate" not in frame.columns:
            raise ValueError(f"{symbol} {label}: unexpected funding columns {list(frame.columns)}")
        frame["timestamp"] = pd.to_datetime(frame["calc_time"], unit="ms", utc=True)
        frame = frame.rename(columns={"last_funding_rate": "funding_rate"})
        frames.append(frame[["timestamp", "funding_rate"]])
        print(f"funding {symbol} {label}: {len(frame)} settlements", flush=True)

    if not frames:
        raise RuntimeError(f"no funding archives found for {symbol}")
    result = pd.concat(frames, ignore_index=True)
    result["timestamp"] = result["timestamp"].dt.floor("min")
    result = result.drop_duplicates(subset=["timestamp"], keep="last")
    result = result.sort_values("timestamp").reset_index(drop=True)
    path = cache_dir / f"funding_{symbol}_{DAYS}d.csv"
    result.to_csv(path, index=False)
    return symbol, len(result), str(result["timestamp"].iloc[0]), str(result["timestamp"].iloc[-1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-month", default="2019-01")
    parser.add_argument("--end-month", default="2026-11")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache-dir", default=str(PROJECT_ROOT / "data" / "historical"))
    parser.add_argument("--archive-root", default=str(PROJECT_ROOT / "tmp" / "hf_archive"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    months = _months(args.start_month, args.end_month)
    cache_dir = Path(args.cache_dir)
    archive_root = Path(args.archive_root)
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Fetching {len(CANDIDATES)} perp kline + funding series and "
        f"{len(SPOT_SYMBOLS)} spot kline series for {args.start_month}..{args.end_month}",
        flush=True,
    )

    tasks = []
    for symbol in CANDIDATES:
        tasks.append(("klines", "perp", symbol))
        tasks.append(("funding", "funding", symbol))
    for symbol in SPOT_SYMBOLS:
        tasks.append(("klines", "spot", symbol))

    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for data_type, kind, symbol in tasks:
            if data_type == "funding":
                future = pool.submit(
                    _fetch_funding, symbol, months, archive_root, cache_dir, args.force
                )
            else:
                future = pool.submit(
                    _fetch_klines, symbol, kind, months, archive_root, cache_dir, args.force
                )
            futures[future] = (data_type, kind, symbol)

        for future in as_completed(futures):
            data_type, kind, symbol = futures[future]
            try:
                _, rows, first, last = future.result()
                print(
                    f"DONE {data_type} {kind} {symbol}: {rows} rows [{first} -> {last}]",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                failures.append((data_type, kind, symbol, str(exc)))
                print(f"FAILED {data_type} {kind} {symbol}: {exc}", flush=True)

    if failures:
        for item in failures:
            print("FAILURE", item, file=sys.stderr)
        return 1
    print("All HF archive caches are ready.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
