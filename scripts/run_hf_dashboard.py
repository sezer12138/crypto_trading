#!/usr/bin/env python3
"""Read-only local web dashboard for the HF carry + event testnet runner."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None  # type: ignore[assignment]

from hf.live.cli import build_clients  # noqa: E402
from hf.live.config import load_config  # noqa: E402
from hf.live.dashboard import DashboardService, create_server  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/hf_testnet.yaml")
    parser.add_argument("--mode", choices=["testnet", "live"], default=None)
    parser.add_argument(
        "--host", default="127.0.0.1", help="Bind address (default: localhost only)"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--cache-seconds", type=float, default=3.0)
    parser.add_argument("--fills-cache-seconds", type=float, default=15.0)
    parser.add_argument("--journal-limit", type=int, default=3000)
    parser.add_argument("--fills-limit", type=int, default=100)
    parser.add_argument("--no-fills", action="store_true", help="Skip exchange fill queries")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if load_dotenv is not None:
        load_dotenv()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    config = load_config(Path(args.config), mode=args.mode)
    spot, futures = build_clients(config)
    service = DashboardService(
        config,
        spot,
        futures,
        cache_seconds=args.cache_seconds,
        fills_cache_seconds=args.fills_cache_seconds,
        journal_limit=args.journal_limit,
        fills_limit=args.fills_limit,
        fetch_fills=not args.no_fills,
    )
    try:
        server = create_server(service, host=args.host, port=args.port)
    except OSError as exc:
        print(f"Could not bind {args.host}:{args.port}: {exc}", file=sys.stderr)
        return 1
    print(f"HF testnet dashboard (read-only): http://{args.host}:{args.port}/", flush=True)
    print(
        f"config={args.config} mode={config.mode} state={config.state_path} "
        f"journal={config.journal_path}",
        flush=True,
    )
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        print(
            "WARNING: dashboard is bound to a non-local address; it has no authentication.",
            flush=True,
        )
    if config.mode == "live":
        print("WARNING: dashboard is showing LIVE account data (read-only).", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard...", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
