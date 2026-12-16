#!/usr/bin/env python3
"""Fetch monthly Binance USDⓈ-M 1h klines for the Quandora factor backtest."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from quandora.data import (  # noqa: E402
    CANDIDATE_SYMBOLS,
    QuandoraDataFetcher,
    months_between,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2021-06", help="First inclusive YYYY-MM month")
    parser.add_argument("--end", default="2026-11", help="Last inclusive YYYY-MM month")
    parser.add_argument(
        "--symbols",
        default="",
        help="Comma-separated symbols; default is the built-in candidate universe",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--cache-dir", default="data/quandora")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    args = parse_args()
    symbols = (
        [symbol.strip().upper() for symbol in args.symbols.split(",") if symbol.strip()]
        if args.symbols
        else list(CANDIDATE_SYMBOLS)
    )
    months = months_between(args.start, args.end)
    logging.info(
        "Fetching %d symbols x %d months (%s..%s)", len(symbols), len(months), args.start, args.end
    )
    fetcher = QuandoraDataFetcher(cache_dir=args.cache_dir, workers=args.workers, force=args.force)
    paths = fetcher.fetch(symbols, months)
    logging.info("Done: %d symbol files available", len(paths))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
