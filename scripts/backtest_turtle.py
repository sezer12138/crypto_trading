#!/usr/bin/env python3
"""Backtest the classic Turtle Trading systems on the default majors universe.

Hourly Binance perp candles are resampled to UTC daily bars.  Turtle signals
use only completed daily data; orders are submitted to the margin-aware
``ContractBacktestEngine`` for the next daily open.  Funding is the sum of the
day's funding settlements.  Both the 20/10 System 1 and the 55/20 System 2 are
run from the same settings unless ``--system`` selects one.

The default Turtle factor universe is BTCUSDT, ETHUSDT and SOLUSDT, with 1%
equity risk per unit.  Pass ``--symbols all`` to run the 20-perp research
universe from the earlier experiment.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hf.data import CANDIDATES, load_full, load_funding  # noqa: E402
from hf.portfolio import series_metrics  # noqa: E402
from perp_backtest import (  # noqa: E402
    ContractBacktestConfig,
    ContractBacktestEngine,
    ContractSpec,
    MarginMode,
    RebalancePolicy,
    TURTLE_DEFAULT_UNIVERSE,
    TurtleConfig,
    build_turtle_plan,
)


def _daily_bars(
    cache_dir: Path, symbols: list[str]
) -> tuple[dict[str, pd.DataFrame], pd.DatetimeIndex]:
    raw = {symbol: load_full(symbol, "1h", 3650, "perp", cache_dir) for symbol in symbols}
    start = min(frame.index.min() for frame in raw.values()).normalize()
    end = max(frame.index.max() for frame in raw.values()).normalize()
    daily_index = pd.date_range(start, end, freq="D", tz="UTC")
    bars: dict[str, pd.DataFrame] = {}
    for symbol, frame in raw.items():
        daily = frame.resample("1D").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        )
        daily = daily.reindex(daily_index)
        # Ten symbols have a five-day hole in the public archive in 2022.  Carry
        # the last observed OHLC across that hole; never fill before listing.
        daily[["open", "high", "low", "close"]] = daily[["open", "high", "low", "close"]].ffill(
            limit=5
        )
        bars[symbol] = daily
        first = daily["open"].first_valid_index()
        if (
            first is not None
            and daily.loc[first:, ["open", "high", "low", "close"]].isna().any().any()
        ):
            raise ValueError(f"{symbol}: unrepaired daily OHLC gap after listing")
    return bars, daily_index


def _daily_funding(
    symbols: list[str], daily_index: pd.DatetimeIndex, cache_dir: Path
) -> pd.DataFrame:
    columns = {}
    for symbol in symbols:
        series = load_funding(symbol, 3650, cache_dir)
        daily = series.groupby(series.index.floor("D")).sum()
        columns[symbol] = daily.reindex(daily_index).fillna(0.0)
    return pd.DataFrame(columns, index=daily_index)


def _period_metrics(result, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, float]:
    hourly_returns = result.returns.loc[start:end]
    equity = result.equity.loc[start:end]
    peak = equity.cummax()
    return {
        "total_return_pct": float((equity.iloc[-1] / equity.iloc[0] - 1.0) * 100.0),
        "max_drawdown_pct": float((equity / peak - 1.0).min() * 100.0),
        "bars": int(len(equity)),
        "fills": int(
            ((result.fills["timestamp"] >= start) & (result.fills["timestamp"] <= end)).sum()
        ),
    }


def _compact_metrics(result, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, float]:
    returns = result.returns.loc[start:end]
    daily = returns.resample("1D").sum()
    return series_metrics(daily)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default=str(PROJECT_ROOT / "data" / "historical"))
    parser.add_argument("--results-dir", default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--system", choices=["s1", "s2", "both"], default="both")
    parser.add_argument(
        "--symbols",
        default=",".join(TURTLE_DEFAULT_UNIVERSE),
        help="Comma-separated symbols, or 'all' for all 20 research perps.",
    )
    parser.add_argument("--initial-capital", type=float, default=10_000.0)
    parser.add_argument("--leverage", type=float, default=5.0)
    parser.add_argument("--maintenance-margin-rate", type=float, default=0.005)
    parser.add_argument("--risk-per-unit", type=float, default=0.01)
    parser.add_argument("--max-units", type=int, default=4)
    parser.add_argument("--start", default=None, help="Optional evaluation start (ISO date)")
    parser.add_argument("--end", default=None, help="Optional evaluation end (ISO date)")
    parser.add_argument("--prefix", default="turtle")
    args = parser.parse_args()
    cache_dir = Path(args.cache_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    if args.symbols.strip().lower() == "all":
        symbols = list(CANDIDATES)
    else:
        symbols = [symbol.strip() for symbol in args.symbols.split(",") if symbol.strip()]
    bars, daily_index = _daily_bars(cache_dir, symbols)
    funding = _daily_funding(symbols, daily_index, cache_dir)
    eval_start = pd.Timestamp(args.start, tz="UTC") if args.start else daily_index.min()
    eval_end = pd.Timestamp(args.end, tz="UTC") if args.end else daily_index.max()

    systems = []
    if args.system in ("s1", "both"):
        systems.append(("s1", TurtleConfig.system1()))
    if args.system in ("s2", "both"):
        systems.append(("s2", TurtleConfig.system2()))

    engine_config = ContractBacktestConfig(
        initial_capital=args.initial_capital,
        fee_rate=0.0005,
        slippage_rate=0.0002,
        liquidation_fee_rate=0.0005,
        rebalance_policy=RebalancePolicy.ON_CHANGE,
    )
    spec = ContractSpec(
        leverage=args.leverage,
        maintenance_margin_rate=args.maintenance_margin_rate,
        margin_mode=MarginMode.CROSS,
    )
    engine = ContractBacktestEngine(config=engine_config, default_spec=spec)
    summary: dict = {
        "data_start": str(daily_index.min()),
        "data_end": str(daily_index.max()),
        "evaluation_start": str(eval_start),
        "evaluation_end": str(eval_end),
        "symbols": symbols,
        "engine": {
            "initial_capital": args.initial_capital,
            "leverage": args.leverage,
            "maintenance_margin_rate": args.maintenance_margin_rate,
            "perp_taker_fee_rate": engine_config.fee_rate,
            "perp_slippage_rate": engine_config.slippage_rate,
            "liquidation_fee_rate": engine_config.liquidation_fee_rate,
            "rebalance_policy": "on_change",
        },
        "systems": {},
    }

    for name, config in systems:
        config = replace(
            config,
            risk_per_unit=args.risk_per_unit,
            max_units=args.max_units,
        )
        print(f"Running Turtle {name}: {config}; symbols={len(symbols)}", flush=True)
        plan = build_turtle_plan(bars, config)
        result = engine.run(
            ohlcv=bars,
            target_weights=plan.target_weights,
            funding=funding,
            stop_prices=plan.stop_prices,
        )
        metrics = _compact_metrics(result, eval_start, eval_end)
        summary["systems"][name] = {
            "config": asdict(config),
            "metrics": result.metrics,
            "evaluation_metrics": metrics,
            "evaluation_detail": _period_metrics(result, eval_start, eval_end),
            "fills": int(len(result.fills)),
            "rejections": int(len(result.rejections)),
            "liquidations": int(len(result.liquidations)),
        }
        result.equity.to_frame("equity").to_csv(results_dir / f"{args.prefix}_{name}_equity.csv")
        result.fills.to_csv(results_dir / f"{args.prefix}_{name}_fills.csv", index=False)
        result.liquidations.to_csv(
            results_dir / f"{args.prefix}_{name}_liquidations.csv", index=False
        )
        result.rejections.to_csv(results_dir / f"{args.prefix}_{name}_rejections.csv", index=False)
        plan.target_weights.to_csv(results_dir / f"{args.prefix}_{name}_weights.csv")
        plan.stop_prices.to_csv(results_dir / f"{args.prefix}_{name}_stops.csv")
        print(
            json.dumps(
                summary["systems"][name]["evaluation_metrics"],
                indent=2,
                default=str,
            ),
            flush=True,
        )
        print(
            f"{name}: fills={len(result.fills)} rejections={len(result.rejections)} "
            f"liquidations={len(result.liquidations)}",
            flush=True,
        )

    (results_dir / f"{args.prefix}_summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    print(f"Saved Turtle artifacts with prefix {results_dir / args.prefix}_*")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
