#!/usr/bin/env python3
"""Incrementally refresh Binance 1h klines and funding for the 13-factor live pipeline.

Default: refresh every cached hourly series (139 candidate perps, 20 core perps,
BTC/ETH/SOL spot) and both funding caches.  Only closed hourly candles are added.
Use ``--event-only`` for the 20 event perps in the hourly scheduler.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from hf.data import CANDIDATES  # noqa: E402

COLS = [
    "timestamp",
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
CORE = list(CANDIDATES)
SPOT = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]


def _now_ms() -> int:
    return int(time.time() * 1000)


def _parse_utc(values: pd.Series) -> pd.Series:
    """Parse cached timestamps even when old and new rows have mixed precision."""
    return pd.to_datetime(values, utc=True, format="mixed")


def _funding_skip_message(response: requests.Response, symbol: str) -> str | None:
    """Return a skip message for Binance's invalid-symbol response, else None."""
    if response.status_code != 400:
        return None
    try:
        payload = response.json()
    except ValueError:
        return None
    if str(payload.get("code")) == "-1121":
        return f"{symbol} skipped: not listed on Binance USDⓈ-M"
    return None


def _fetch_klines(
    session: requests.Session, kind: str, symbol: str, start_ms: int, end_ms: int, now_ms: int
) -> pd.DataFrame | str:
    url = (
        "https://fapi.binance.com/fapi/v1/klines"
        if kind == "perp"
        else "https://api.binance.com/api/v3/klines"
    )
    rows = []
    cursor = start_ms
    while cursor <= end_ms:
        response = session.get(
            url,
            params={
                "symbol": symbol,
                "interval": "1h",
                "startTime": cursor,
                "endTime": end_ms,
                "limit": 1000,
            },
            timeout=30,
        )
        skip_message = _funding_skip_message(response, symbol)
        if skip_message:
            return skip_message
        response.raise_for_status()
        batch = response.json()
        if not batch:
            break
        rows.extend(batch)
        last_open = int(batch[-1][0])
        if len(batch) < 1000 or last_open < cursor:
            break
        cursor = last_open + 1
    if not rows:
        return pd.DataFrame(columns=COLS)
    frame = pd.DataFrame(rows)
    frame = frame[frame[6] <= now_ms]  # only closed candles
    if frame.empty:
        return pd.DataFrame(columns=COLS)
    frame["timestamp"] = pd.to_datetime(frame[0], unit="ms", utc=True)
    frame = frame.rename(
        columns=dict(
            enumerate(
                [
                    "open_time",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "close_time",
                    "quote_volume",
                    "trades",
                    "taker_buy_base",
                    "taker_buy_quote",
                    "ignore",
                ]
            )
        )
    )
    return frame[COLS].copy()


def _update_kline(
    path: Path, kind: str, symbol: str, now_ms: int, workers_session: requests.Session
) -> str:
    old = pd.read_csv(path)
    old["timestamp"] = _parse_utc(old["timestamp"])
    last = old["timestamp"].max()
    start = last + pd.Timedelta(hours=1)
    end = pd.Timestamp(now_ms, unit="ms", tz="UTC").floor("h")
    if start >= end:
        return f"{symbol} up-to-date {last}"
    new = _fetch_klines(
        workers_session,
        kind,
        symbol,
        int(start.timestamp() * 1000),
        int(end.timestamp() * 1000) - 1,
        now_ms,
    )
    if isinstance(new, str):
        return new
    if new.empty:
        return f"{symbol} no new closed bars"
    merged = (
        pd.concat([old, new]).drop_duplicates("timestamp", keep="last").sort_values("timestamp")
    )
    tmp = path.with_suffix(".csv.tmp")
    merged.to_csv(tmp, index=False)
    tmp.replace(path)
    return f"{symbol} {len(new)} bars -> {merged.timestamp.max()}"


def _update_funding_raw(path: Path, symbol: str, now_ms: int) -> str:
    old = pd.read_csv(path)
    old["timestamp"] = _parse_utc(old["timestamp"])
    last = old["timestamp"].max()
    start = int((last + pd.Timedelta(milliseconds=1)).timestamp() * 1000)
    response = requests.get(
        "https://fapi.binance.com/fapi/v1/fundingRate",
        params={"symbol": symbol, "startTime": start, "endTime": now_ms, "limit": 1000},
        timeout=30,
    )
    skip_message = _funding_skip_message(response, symbol)
    if skip_message:
        return skip_message
    response.raise_for_status()
    data = response.json()
    if not data:
        return f"{symbol} funding up-to-date"
    new = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([int(x["fundingTime"]) for x in data], unit="ms", utc=True),
            "funding_rate": [float(x["fundingRate"]) for x in data],
        }
    )
    merged = (
        pd.concat([old, new]).drop_duplicates("timestamp", keep="last").sort_values("timestamp")
    )
    # Binance fundingTime can carry milliseconds (e.g. 08:00:00.004). Writing a
    # mixture of second and millisecond strings makes the next pandas read
    # fail format inference; always write one uniform microsecond format.
    merged["timestamp"] = merged["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S.%f%z")
    tmp = path.with_suffix(".csv.tmp")
    merged.to_csv(tmp, index=False)
    tmp.replace(path)
    return f"{symbol} funding {len(new)} -> {merged.timestamp.max()}"


def _update_funding_daily(path: Path, symbol: str, now_ms: int) -> str:
    old = pd.read_csv(path)
    old["date"] = _parse_utc(old["date"])
    last_date = old["date"].max()
    start = int(last_date.timestamp() * 1000)
    response = requests.get(
        "https://fapi.binance.com/fapi/v1/fundingRate",
        params={"symbol": symbol, "startTime": start, "endTime": now_ms, "limit": 1000},
        timeout=30,
    )
    skip_message = _funding_skip_message(response, symbol)
    if skip_message:
        return skip_message
    response.raise_for_status()
    data = response.json()
    if not data:
        return f"{symbol} daily funding up-to-date"
    raw = pd.DataFrame(
        {
            "funding_time": pd.to_datetime(
                [int(x["fundingTime"]) for x in data], unit="ms", utc=True
            ),
            "funding_rate": [float(x["fundingRate"]) for x in data],
        }
    )
    raw["date"] = raw["funding_time"].dt.floor("D")
    grouped = raw.groupby("date")["funding_rate"].agg(["sum", "mean", "count"])
    grouped.columns = ["funding_rate_sum", "funding_rate_mean", "funding_events"]
    # Existing last date was partial in the old daily cache only if it is today.
    grouped = grouped.reset_index()
    merged = pd.concat([old, grouped]).drop_duplicates("date", keep="last").sort_values("date")
    tmp = path.with_suffix(".csv.tmp")
    merged.to_csv(tmp, index=False)
    tmp.replace(path)
    return f"{symbol} daily funding -> {merged.date.max()}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-only", action="store_true", help="only refresh the 20 event perps")
    parser.add_argument("--skip-funding", action="store_true")
    args = parser.parse_args()
    now_ms = _now_ms()
    session = requests.Session()
    tasks: list[tuple[Path, str, str]] = []
    for path in sorted((PROJECT_ROOT / "data/quandora/klines_1h").glob("*.csv")):
        tasks.append((path, "perp", path.stem))
    for symbol in CORE:
        tasks.append(
            (PROJECT_ROOT / f"data/historical/perp_full_{symbol}_1h_3650d.csv", "perp", symbol)
        )
    if not args.event_only:
        for symbol in SPOT:
            tasks.append(
                (PROJECT_ROOT / f"data/historical/spot_full_{symbol}_1h_3650d.csv", "spot", symbol)
            )
    if args.event_only:
        event_set = set(CORE)
        tasks = [task for task in tasks if task[2] in event_set and task[1] == "perp"]
    errors = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {
            pool.submit(_update_kline, path, kind, symbol, now_ms, session): symbol
            for path, kind, symbol in tasks
        }
        for future in as_completed(futures):
            try:
                print(future.result(), flush=True)
            except Exception as exc:
                errors.append((futures[future], str(exc)))
                print("FAIL", futures[future], exc, flush=True)
    if not args.skip_funding:
        fund_tasks = [
            (PROJECT_ROOT / f"data/historical/funding_{s}_3650d.csv", "raw", s) for s in CORE
        ]
        fund_tasks += [
            (p, "daily", p.stem)
            for p in sorted((PROJECT_ROOT / "data/quandora/funding_daily").glob("*.csv"))
        ]
        if args.event_only:
            fund_tasks = [t for t in fund_tasks if t[1] == "raw"]
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {
                pool.submit(
                    _update_funding_raw if kind == "raw" else _update_funding_daily,
                    path,
                    symbol,
                    now_ms,
                ): symbol
                for path, kind, symbol in fund_tasks
            }
            for future in as_completed(futures):
                try:
                    print(future.result(), flush=True)
                except Exception as exc:
                    errors.append((futures[future], str(exc)))
                    print("FAIL FUNDING", futures[future], exc, flush=True)
    if errors:
        print(
            f"{len(errors)} refresh failures; keeping files untouched for those symbols", flush=True
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
