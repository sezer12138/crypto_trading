#!/usr/bin/env python3
"""Refresh cached Binance klines/funding from public data.binance.vision archives.

This is the fallback when the REST API is unreachable.  It appends only new
rows to the existing normalized caches; no existing evidence is replaced.
"""

from __future__ import annotations

import argparse
import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from quandora.data import _parse_month_zip  # noqa: E402

ARCHIVE_ROOT = "https://data.binance.vision/data"


def _date_range(start: str, end: str) -> list[str]:
    first = date.fromisoformat(start)
    last = date.fromisoformat(end)
    return [str(first + timedelta(days=offset)) for offset in range((last - first).days + 1)]


def _kline_groups() -> dict[tuple[str, str], list[Path]]:
    groups: dict[tuple[str, str], list[Path]] = {}
    for path in sorted((PROJECT_ROOT / "data/quandora/klines_1h").glob("*.csv")):
        groups.setdefault(("perp", path.stem), []).append(path)
    for path in sorted((PROJECT_ROOT / "data/historical").glob("perp_full_*_1h_3650d.csv")):
        symbol = path.name.removeprefix("perp_full_").removesuffix("_1h_3650d.csv")
        groups.setdefault(("perp", symbol), []).append(path)
    for path in sorted((PROJECT_ROOT / "data/historical").glob("spot_full_*_1h_3650d.csv")):
        symbol = path.name.removeprefix("spot_full_").removesuffix("_1h_3650d.csv")
        groups.setdefault(("spot", symbol), []).append(path)
    return groups


def _fetch_daily(session: requests.Session, kind: str, symbol: str, day: str) -> pd.DataFrame:
    market = "futures/um" if kind == "perp" else "spot"
    url = f"{ARCHIVE_ROOT}/{market}/daily/klines/{symbol}/1h/{symbol}-1h-{day}.zip"
    response = session.get(url, timeout=30)
    if response.status_code == 404:
        return pd.DataFrame()
    response.raise_for_status()
    if kind == "spot":
        archive = zipfile.ZipFile(io.BytesIO(response.content))
        name = next(name for name in archive.namelist() if name.endswith(".csv"))
        raw = pd.read_csv(archive.open(name), header=None)
        raw = raw.rename(
            columns={
                0: "timestamp",
                1: "open",
                2: "high",
                3: "low",
                4: "close",
                5: "volume",
                6: "close_time",
                7: "quote_volume",
                8: "trades",
                9: "taker_buy_base",
                10: "taker_buy_quote",
            }
        )
        # Spot daily archives use microseconds; perp daily archives use
        # milliseconds.  The shared parser expects milliseconds.
        raw["timestamp"] = pd.to_datetime(raw["timestamp"], unit="us", utc=True)
        return raw.set_index("timestamp")[
            [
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
        ]
    return _parse_month_zip(response.content)


def _update_group(
    kind: str,
    symbol: str,
    paths: list[Path],
    days: list[str],
) -> tuple[str, int]:
    session = requests.Session()
    frames = []
    for day in days:
        frame = _fetch_daily(session, kind, symbol, day)
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return symbol, 0
    new = pd.concat(frames).sort_index()
    new = new[~new.index.duplicated(keep="last")]
    added = 0
    for path in paths:
        old = pd.read_csv(path, index_col="timestamp", parse_dates=True)
        old.index = pd.to_datetime(old.index, utc=True)
        merged = pd.concat([old, new])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        added = max(added, len(merged) - len(old))
        tmp = path.with_suffix(".csv.tmp")
        merged.to_csv(tmp)
        tmp.replace(path)
    return symbol, added


def _funding_groups() -> dict[str, list[tuple[str, Path]]]:
    groups: dict[str, list[tuple[str, Path]]] = {}
    for path in sorted((PROJECT_ROOT / "data/quandora/funding_daily").glob("*.csv")):
        groups.setdefault(path.stem, []).append(("daily", path))
    for path in sorted((PROJECT_ROOT / "data/historical").glob("funding_*_3650d.csv")):
        symbol = path.name.removeprefix("funding_").removesuffix("_3650d.csv")
        groups.setdefault(symbol, []).append(("raw", path))
    return groups


def _fetch_funding_month(
    session: requests.Session, symbol: str, month: str
) -> pd.DataFrame:
    url = (
        f"{ARCHIVE_ROOT}/futures/um/monthly/fundingRate/{symbol}/"
        f"{symbol}-fundingRate-{month}.zip"
    )
    response = session.get(url, timeout=30)
    if response.status_code == 404:
        return pd.DataFrame()
    response.raise_for_status()
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    name = next(name for name in archive.namelist() if name.endswith(".csv"))
    frame = pd.read_csv(archive.open(name))
    frame["timestamp"] = (
        pd.to_datetime(frame["calc_time"], unit="ms", utc=True).dt.floor("h")
    )
    return frame[["timestamp", "last_funding_rate"]].rename(
        columns={"last_funding_rate": "funding_rate"}
    )


def _update_funding_group(
    symbol: str, targets: list[tuple[str, Path]], months: list[str]
) -> tuple[str, int]:
    session = requests.Session()
    frames = []
    for month in months:
        frame = _fetch_funding_month(session, symbol, month)
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return symbol, 0
    raw = pd.concat(frames).sort_values("timestamp")
    raw = raw.drop_duplicates("timestamp", keep="last")
    added = 0
    for kind, path in targets:
        old = pd.read_csv(path, index_col=0, parse_dates=True)
        old.index = pd.to_datetime(old.index, utc=True)
        if kind == "raw":
            new = raw.set_index("timestamp")
            new.index.name = "timestamp"
        else:
            grouped = raw.copy()
            grouped["date"] = grouped["timestamp"].dt.floor("D")
            new = grouped.groupby("date")["funding_rate"].agg(
                funding_rate_sum="sum", funding_rate_mean="mean", funding_events="count"
            )
            new.index.name = "date"
        merged = pd.concat([old, new])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        added = max(added, len(merged) - len(old))
        tmp = path.with_suffix(".csv.tmp")
        merged.to_csv(tmp)
        tmp.replace(path)
    return symbol, added


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2026-12-01")
    parser.add_argument("--end", default="2026-12-20")
    parser.add_argument("--funding-months", default="2026-10,2026-11,2026-12")
    parser.add_argument(
        "--symbols",
        default="",
        help="Optional comma-separated symbol filter for kline refresh.",
    )
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--skip-klines", action="store_true")
    parser.add_argument("--skip-funding", action="store_true")
    args = parser.parse_args()

    if not args.skip_klines:
        days = _date_range(args.start, args.end)
        groups = _kline_groups()
        if args.symbols:
            wanted = {item.strip().upper() for item in args.symbols.split(",") if item.strip()}
            groups = {
                (kind, symbol): paths
                for (kind, symbol), paths in groups.items()
                if symbol in wanted
            }
        print(f"Refreshing {len(groups)} kline groups x {len(days)} days", flush=True)
        errors = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(_update_group, kind, symbol, paths, days): symbol
                for (kind, symbol), paths in groups.items()
            }
            for future in as_completed(futures):
                try:
                    symbol, added = future.result()
                    if added:
                        print(f"{symbol}: +{added} bars", flush=True)
                except Exception as exc:  # noqa: BLE001
                    errors.append((futures[future], str(exc)))
                    print("FAIL", futures[future], exc, flush=True)
        if errors:
            print(f"{len(errors)} kline failures", flush=True)
            return 1

    if not args.skip_funding:
        months = [month.strip() for month in args.funding_months.split(",") if month.strip()]
        groups = _funding_groups()
        print(f"Refreshing funding for {len(groups)} symbols x {len(months)} months", flush=True)
        errors = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(_update_funding_group, symbol, targets, months): symbol
                for symbol, targets in groups.items()
            }
            for future in as_completed(futures):
                try:
                    symbol, added = future.result()
                    if added:
                        print(f"{symbol}: +{added} funding rows", flush=True)
                except Exception as exc:  # noqa: BLE001
                    errors.append((futures[future], str(exc)))
                    print("FAIL FUNDING", futures[future], exc, flush=True)
        if errors:
            print(f"{len(errors)} funding failures", flush=True)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
