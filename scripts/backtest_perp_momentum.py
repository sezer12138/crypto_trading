#!/usr/bin/env python3
"""Run multi-asset long/short perpetual Momentum research backtests."""

import argparse
import json
import logging
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from perp.data import DEFAULT_UNIVERSE, fetch_universe
from perp.momentum import PerpBacktestConfig, run_perp_momentum_backtest

LOGGER = logging.getLogger("perp.backtest")


def parse_symbols(value: str) -> list[str]:
    """Parse a comma-separated symbol list."""
    return [item.strip().upper() for item in value.split(",") if item.strip()]


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", default=",".join(DEFAULT_UNIVERSE))
    parser.add_argument("--interval", default="4h", choices=["1h", "2h", "4h", "1d"])
    parser.add_argument("--days", type=int, default=1825)
    parser.add_argument("--mode", default="both", choices=["ts", "xs", "both"])
    parser.add_argument("--capital", type=float, default=10_000.0)
    parser.add_argument("--gross-leverage", type=float, default=1.0)
    parser.add_argument("--target-vol", type=float, default=0.30)
    parser.add_argument("--max-asset-weight", type=float, default=0.35)
    parser.add_argument("--roc-period", type=int, default=4)
    parser.add_argument("--momentum-period", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.055)
    parser.add_argument("--trend-window", type=int, default=375)
    parser.add_argument("--vol-lookback", type=int, default=180)
    parser.add_argument("--n-long", type=int, default=3)
    parser.add_argument("--n-short", type=int, default=3)
    parser.add_argument("--long-only", action="store_true", help="Disable short legs")
    parser.add_argument(
        "--portfolio-target-vol",
        type=float,
        default=0.0,
        help="Scale gross exposure toward this annualized portfolio vol; 0 disables",
    )
    parser.add_argument(
        "--rebalance-every",
        type=int,
        default=0,
        help="Bars between rebalances; 0 uses 1 for TS and 6 for XS",
    )
    parser.add_argument("--fee", type=float, default=0.0005)
    parser.add_argument("--slippage", type=float, default=0.0002)
    parser.add_argument("--output-prefix", default="results/perp_momentum")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def build_config(args, mode: str) -> PerpBacktestConfig:
    return PerpBacktestConfig(
        initial_capital=args.capital,
        fee_rate=args.fee,
        slippage=args.slippage,
        gross_leverage=args.gross_leverage,
        target_vol=args.target_vol,
        max_asset_weight=args.max_asset_weight,
        roc_period=args.roc_period,
        momentum_period=args.momentum_period,
        threshold=args.threshold,
        trend_window=args.trend_window,
        vol_lookback=args.vol_lookback,
        mode=mode,
        n_long=args.n_long,
        n_short=args.n_short,
        portfolio_target_vol=args.portfolio_target_vol,
        rebalance_every=args.rebalance_every or (1 if mode == "ts" else 6),
        allow_short=not args.long_only,
    )


def save_chart(result, prefix: Path, title: str) -> Path:
    path = prefix.with_name(prefix.name + "_equity.png")
    drawdown = result.equity / result.equity.cummax() - 1.0
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(result.equity.index, result.equity.values, color="#1f77b4")
    axes[0].axhline(result.config.initial_capital, color="gray", linestyle="--", linewidth=0.8)
    axes[0].set_title(title)
    axes[0].set_ylabel("Equity (USDT)")
    axes[0].grid(alpha=0.2)
    axes[1].fill_between(drawdown.index, drawdown.values * 100, 0, color="#d62728", alpha=0.4)
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv=None) -> None:
    args = parse_arguments(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    symbols = parse_symbols(args.symbols)
    prices, funding = fetch_universe(symbols, args.interval, args.days)
    if not prices:
        raise SystemExit("No perp data fetched")

    output_prefix = Path(args.output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    modes = ["ts", "xs"] if args.mode == "both" else [args.mode]
    summary = {"symbols": list(prices), "interval": args.interval, "days": args.days}
    for mode in modes:
        config = build_config(args, mode)
        result = run_perp_momentum_backtest(prices, funding, config)
        label = f"{mode}_{args.interval}_{args.days}d"
        prefix = output_prefix.with_name(f"{output_prefix.name}_{label}")
        result.equity.to_csv(prefix.with_name(prefix.name + "_equity.csv"))
        result.per_year.to_csv(prefix.with_name(prefix.name + "_per_year.csv"))
        chart = save_chart(result, prefix, f"Perp Momentum ({mode.upper()}) - {args.interval}")
        summary[mode] = result.metrics
        summary[mode]["per_year"] = {
            str(index.year): float(value * 100) for index, value in result.per_year.items()
        }
        print(f"\n[{mode.upper()}]")
        print(result.summary())
        print("per_year_pct:", summary[mode]["per_year"])
        print(f"equity: {prefix.with_name(prefix.name + '_equity.csv')}")
        print(f"chart:  {chart}")

    summary_path = output_prefix.with_name(
        output_prefix.name + f"_{args.interval}_{args.days}d.json"
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nsummary: {summary_path}")


if __name__ == "__main__":
    main()
