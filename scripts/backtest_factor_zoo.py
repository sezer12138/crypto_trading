#!/usr/bin/env python3
"""Backtest the nine factor-zoo strategies with the margin-aware contract engine.

The nine builders live in ``src/perp_backtest/factor_zoo.py``.  This script
loads the same daily perp/funding caches as the Turtle backtest, adds the
BTC/ETH spot caches for the spot-perp carry factor, and evaluates every factor
through the actual ``ContractBacktestEngine`` with costs, slippage, funding and
5x cross margin.

All factor weights are decided at a daily close and executed at the next open.
The full sample is 2020-01-01 -> 2026-11-30; the development period is
2020-01-01 -> 2023-12-31 and the holdout is 2024-01-01 -> 2026-11-30.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from backtest_turtle import _daily_bars, _daily_funding  # noqa: E402
from hf.data import CANDIDATES, load_full  # noqa: E402
from hf.portfolio import series_metrics  # noqa: E402
from perp_backtest import (  # noqa: E402
    ContractBacktestConfig,
    ContractBacktestEngine,
    ContractSpec,
    MarginMode,
    RebalancePolicy,
)
from perp_backtest.factor_zoo import (  # noqa: E402
    FACTOR_NAMES,
    FACTOR_SPECS,
    MAJOR_SYMBOLS,
    SPOT_SYMBOL_BY_PERP,
    build_factor_weights,
)

UNIVERSE_LABELS = {
    "majors": "BTC/ETH/SOL majors",
    "all20": "20 perps",
    "spot_carry": "BTC/ETH spot + perp",
}
DEV_START = pd.Timestamp("2020-01-01", tz="UTC")
DEV_END = pd.Timestamp("2023-12-31", tz="UTC")
OOS_START = pd.Timestamp("2024-01-01", tz="UTC")
OOS_END = pd.Timestamp("2026-11-30", tz="UTC")


def _spot_daily(symbol: str, cache_dir: Path, index: pd.DatetimeIndex) -> pd.DataFrame:
    raw = pd.read_csv(
        cache_dir / f"spot_full_{symbol}_1h_3650d.csv",
        parse_dates=["timestamp"],
        index_col="timestamp",
    )
    daily = raw.resample("1D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    return daily.reindex(index)


def _spot_carry_bars(
    perp_bars: dict[str, pd.DataFrame],
    index: pd.DatetimeIndex,
    cache_dir: Path,
) -> dict[str, pd.DataFrame]:
    bars: dict[str, pd.DataFrame] = {}
    for symbol in ("BTCUSDT", "ETHUSDT"):
        bars[symbol] = perp_bars[symbol]
        spot_symbol = SPOT_SYMBOL_BY_PERP[symbol]
        bars[spot_symbol] = _spot_daily(symbol, cache_dir, index)[
            ["open", "high", "low", "close", "volume"]
        ]
    return bars


def _spot_carry_funding(funding: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(0.0, index=funding.index, columns=list(SPOT_SYMBOL_BY_PERP.values()))
    out["BTCUSDT"] = funding["BTCUSDT"]
    out["ETHUSDT"] = funding["ETHUSDT"]
    return out[["BTCUSDT", "ETHUSDT", "SPOTBTC", "SPOTETH"]]


def _daily_taker_buy_share(
    symbols: list[str], index: pd.DatetimeIndex, cache_dir: Path
) -> pd.DataFrame:
    columns = {}
    for symbol in symbols:
        hourly = load_full(symbol, "1h", 3650, "perp", cache_dir)
        daily = hourly.resample("1D").agg({"taker_buy_quote": "sum", "quote_volume": "sum"})
        columns[symbol] = (
            daily["taker_buy_quote"] / daily["quote_volume"].replace(0, float("nan"))
        ).reindex(index)
    return pd.DataFrame(columns, index=index)


def _metrics(result, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    daily = result.returns.loc[start:end].resample("1D").sum()
    return series_metrics(daily)


def _engine() -> ContractBacktestEngine:
    return ContractBacktestEngine(
        config=ContractBacktestConfig(
            initial_capital=10_000.0,
            fee_rate=0.0005,
            slippage_rate=0.0002,
            liquidation_fee_rate=0.0005,
            rebalance_policy=RebalancePolicy.ON_CHANGE,
        ),
        default_spec=ContractSpec(
            leverage=5.0,
            maintenance_margin_rate=0.005,
            margin_mode=MarginMode.CROSS,
        ),
    )


def _run_factor(name: str, bars, funding, taker_buy_share: pd.DataFrame):
    weights = build_factor_weights(name, bars, taker_buy_share=taker_buy_share)
    symbols = list(weights.columns)
    weights = weights.reindex(index=next(iter(bars.values())).index, columns=symbols).fillna(0.0)
    result = _engine().run(
        ohlcv={symbol: bars[symbol] for symbol in symbols},
        target_weights=weights,
        funding=funding[symbols],
    )
    return weights, result


def _record(weights: pd.DataFrame, result, universe: str, symbols: list[str]) -> dict:
    full = _metrics(result, result.equity.index.min(), result.equity.index.max())
    dev = _metrics(result, DEV_START, DEV_END)
    oos = _metrics(result, OOS_START, OOS_END)
    metrics = result.metrics
    return {
        "universe": universe,
        "symbols": symbols,
        "full": full,
        "dev": dev,
        "oos": oos,
        "avg_gross_leverage": float(metrics.get("avg_gross_leverage", 0.0)),
        "max_gross_leverage": float(metrics.get("max_gross_leverage", 0.0)),
        "avg_margin_utilization": float(metrics.get("avg_margin_utilization", 0.0)),
        "max_margin_utilization": float(metrics.get("max_margin_utilization", 0.0)),
        "fills": int(len(result.fills)),
        "liquidations": int(metrics.get("liquidation_count", 0)),
        "rejections": int(metrics.get("rejected_order_count", 0)),
        "fees": float(metrics.get("total_trading_fees", 0.0)),
        "funding": float(metrics.get("total_funding_cost", 0.0)),
        "turnover_annual": float(metrics.get("turnover_annual", 0.0)),
        "final_equity": float(result.equity.iloc[-1]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default=str(PROJECT_ROOT / "data" / "historical"))
    parser.add_argument("--results-dir", default=str(PROJECT_ROOT / "results"))
    parser.add_argument(
        "--factors", default="", help="Comma-separated factor names (default: all nine)"
    )
    args = parser.parse_args()
    cache_dir = Path(args.cache_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    names = [name.strip() for name in args.factors.split(",") if name.strip()] or list(FACTOR_NAMES)
    unknown = sorted(set(names) - set(FACTOR_NAMES))
    if unknown:
        raise SystemExit(f"Unknown factors: {unknown}")

    all_symbols = list(CANDIDATES)
    all_bars, index = _daily_bars(cache_dir, all_symbols)
    all_funding = _daily_funding(all_symbols, index, cache_dir)
    major_bars = {symbol: all_bars[symbol] for symbol in MAJOR_SYMBOLS}
    major_funding = all_funding[list(MAJOR_SYMBOLS)]
    taker_share = _daily_taker_buy_share(all_symbols, index, cache_dir)
    spot_bars = _spot_carry_bars(all_bars, index, cache_dir)
    spot_funding = _spot_carry_funding(all_funding)

    summary = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "sample": {
            "full": [str(index.min().date()), str(index.max().date())],
            "dev": [str(DEV_START.date()), str(DEV_END.date())],
            "oos": [str(OOS_START.date()), str(OOS_END.date())],
        },
        "engine": {
            "initial_capital": 10_000.0,
            "leverage": 5.0,
            "maintenance_margin_rate": 0.005,
            "fee_rate": 0.0005,
            "slippage_rate": 0.0002,
            "liquidation_fee_rate": 0.0005,
            "rebalance_policy": "on_change",
            "margin_mode": "cross",
        },
        "factors": {},
    }
    daily_returns: dict[str, pd.Series] = {}

    for name in names:
        spec = FACTOR_SPECS[name]
        if spec.universe == "majors":
            bars, funding = major_bars, major_funding
        elif spec.universe == "all20":
            bars, funding = all_bars, all_funding
        elif spec.universe == "spot_carry":
            bars, funding = spot_bars, spot_funding
        else:  # pragma: no cover - guarded by FACTOR_NAMES
            raise AssertionError(spec.universe)
        universe = UNIVERSE_LABELS[spec.universe]
        print(f"Running {name} ({universe})", flush=True)
        weights, result = _run_factor(name, bars, funding, taker_share)
        record = _record(weights, result, universe, list(weights.columns))
        record["title"] = spec.title
        summary["factors"][name] = record
        weights.to_csv(results_dir / f"factor_zoo_{name}_weights.csv")
        result.equity.to_csv(results_dir / f"factor_zoo_{name}_equity.csv")
        daily_returns[name] = result.returns.resample("1D").sum()
        print(
            f"  full Sharpe {record['full'].get('sharpe', float('nan')):.2f} | "
            f"dev {record['dev'].get('sharpe', float('nan')):.2f} | "
            f"OOS {record['oos'].get('sharpe', float('nan')):.2f} | "
            f"maxDD {record['full'].get('max_drawdown_pct', float('nan')):.1f}% | "
            f"fills {record['fills']} | liq {record['liquidations']} | rej {record['rejections']}",
            flush=True,
        )

    (results_dir / "factor_zoo_summary.json").write_text(json.dumps(summary, indent=2))
    flat = []
    for name, rec in summary["factors"].items():
        flat.append(
            {
                "factor": name,
                "title": rec["title"],
                "universe": rec["universe"],
                "full_sharpe": rec["full"].get("sharpe"),
                "dev_sharpe": rec["dev"].get("sharpe"),
                "oos_sharpe": rec["oos"].get("sharpe"),
                "full_cagr_pct": rec["full"].get("cagr_pct"),
                "full_annual_vol_pct": rec["full"].get("annual_vol_pct"),
                "full_max_drawdown_pct": rec["full"].get("max_drawdown_pct"),
                "full_total_return_pct": rec["full"].get("total_return_pct"),
                "avg_gross_leverage": rec["avg_gross_leverage"],
                "max_gross_leverage": rec["max_gross_leverage"],
                "fills": rec["fills"],
                "liquidations": rec["liquidations"],
                "rejections": rec["rejections"],
                "fees": rec["fees"],
                "funding": rec["funding"],
                "turnover_annual": rec["turnover_annual"],
            }
        )
    pd.DataFrame(flat).to_csv(results_dir / "factor_zoo_summary.csv", index=False)
    pd.DataFrame(daily_returns).corr().to_csv(results_dir / "factor_zoo_correlation.csv")
    print(f"Saved factor-zoo summary to {results_dir / 'factor_zoo_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
