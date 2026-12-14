#!/usr/bin/env python3
"""Fetch and cache enriched spot/perp klines for HF strategy research."""

from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hf.data import (  # noqa: E402
    CANDIDATES,
    DEFAULT_UNIVERSE,
    EnrichedFetcher,
    RateLimiter,
)

LOGGER = logging.getLogger("hf.fetch")

PRESETS: dict[str, dict] = {
    "perp-1m-2y": {
        "kind": "perp",
        "interval": "1m",
        "days": 730,
        "symbols": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
    },
    "perp-5m-2y": {"kind": "perp", "interval": "5m", "days": 730, "symbols": DEFAULT_UNIVERSE},
    "perp-15m-2y": {"kind": "perp", "interval": "15m", "days": 730, "symbols": DEFAULT_UNIVERSE},
    "perp-1h-10y": {"kind": "perp", "interval": "1h", "days": 3650, "symbols": CANDIDATES},
    "perp-4h-10y": {"kind": "perp", "interval": "4h", "days": 3650, "symbols": CANDIDATES},
    "spot-1h-10y": {"kind": "spot", "interval": "1h", "days": 3650, "symbols": CANDIDATES},
    "spot-5m-2y": {"kind": "spot", "interval": "5m", "days": 730, "symbols": DEFAULT_UNIVERSE},
    "spot-15m-2y": {"kind": "spot", "interval": "15m", "days": 730, "symbols": DEFAULT_UNIVERSE},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        action="append",
        default=[],
        help="Named dataset preset; repeatable. Use 'all' for every preset.",
    )
    parser.add_argument("--kind", choices=["perp", "spot"], default=None)
    parser.add_argument("--interval", default=None)
    parser.add_argument("--days", type=int, default=None)
    parser.add_argument("--symbols", default=None, help="Comma-separated symbols")
    parser.add_argument("--force", action="store_true", help="Refetch cached files")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--weight-per-minute",
        type=int,
        default=2100,
        help="Conservative Binance request-weight budget per minute",
    )
    return parser.parse_args()


def build_jobs(args: argparse.Namespace) -> list[dict]:
    presets = list(args.preset)
    if "all" in presets:
        presets = list(PRESETS)
    jobs: list[dict] = []
    for name in presets:
        if name not in PRESETS:
            raise SystemExit(f"Unknown preset: {name}")
        spec = PRESETS[name]
        for symbol in spec["symbols"]:
            jobs.append(
                {
                    "kind": spec["kind"],
                    "interval": spec["interval"],
                    "days": spec["days"],
                    "symbol": symbol,
                }
            )
    if args.interval:
        if not (args.kind and args.days and args.symbols):
            raise SystemExit("Custom fetch requires --kind, --interval, --days, --symbols")
        for symbol in [s.strip().upper() for s in args.symbols.split(",") if s.strip()]:
            jobs.append(
                {
                    "kind": args.kind,
                    "interval": args.interval,
                    "days": args.days,
                    "symbol": symbol,
                }
            )
    if not jobs:
        raise SystemExit("No jobs requested; pass --preset or custom arguments")
    # Deduplicate while preserving order.
    seen = set()
    unique = []
    for job in jobs:
        key = (job["kind"], job["symbol"], job["interval"], job["days"])
        if key not in seen:
            seen.add(key)
            unique.append(job)
    return unique


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    args = parse_args()
    jobs = build_jobs(args)
    limiter = RateLimiter(weight_per_minute=args.weight_per_minute)
    fetcher = EnrichedFetcher(limiter=limiter)

    def run(job: dict) -> tuple[str, str]:
        path = fetcher.fetch_and_cache(
            symbol=job["symbol"],
            interval=job["interval"],
            days=job["days"],
            kind=job["kind"],
            force=args.force,
        )
        return job["symbol"], str(path)

    LOGGER.info("Fetching %d datasets with %d threads", len(jobs), args.threads)
    failures = []
    done = 0
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        futures = {pool.submit(run, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            done += 1
            try:
                symbol, path = future.result()
                LOGGER.info("[%d/%d] ready %s -> %s", done, len(jobs), symbol, path)
            except Exception as exc:  # noqa: BLE001
                failures.append((job, str(exc)))
                LOGGER.error("[%d/%d] FAILED %s: %s", done, len(jobs), job, exc)
    if failures:
        LOGGER.error("%d datasets failed", len(failures))
        return 1
    LOGGER.info("All %d datasets cached", len(jobs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
