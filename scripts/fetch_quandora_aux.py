#!/usr/bin/env python3
"""Download daily funding and open-interest data for Quandora follow-up tests."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from quandora.aux_data import QuandoraAuxFetcher  # noqa: E402
from quandora.data import CANDIDATE_SYMBOLS  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", default="", help="Comma-separated symbols")
    parser.add_argument("--symbols-file", default="", help="File with one symbol per line")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache-dir", default="data/quandora")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-raw", action="store_true", help="Delete raw Parquet after reduction")
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    args = parse_args()
    symbols: list[str] = []
    if args.symbols_file:
        symbols.extend(
            line.strip().upper()
            for line in Path(args.symbols_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    if args.symbols:
        symbols.extend(item.strip().upper() for item in args.symbols.split(",") if item.strip())
    if not symbols:
        symbols = list(CANDIDATE_SYMBOLS)
    symbols = list(dict.fromkeys(symbols))
    logging.info("Fetching funding/OI for %d symbols", len(symbols))
    fetcher = QuandoraAuxFetcher(
        cache_dir=args.cache_dir,
        workers=args.workers,
        force=args.force,
        keep_raw=not args.no_raw,
    )
    results = fetcher.fetch(symbols)
    oi_ok = sum(1 for item in results.values() if item[0])
    funding_ok = sum(1 for item in results.values() if item[1])
    logging.info("Done: oi=%d funding=%d of %d symbols", oi_ok, funding_ok, len(symbols))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
