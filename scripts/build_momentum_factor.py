#!/usr/bin/env python3
"""Build the daily return sleeve for the built-in Momentum strategy.

This reconstructs the repository's default Momentum strategy on BTC/ETH/SOL
spot 1h data:

* ROC / momentum base signal (16/12/5.5% default profile);
* 1500-hour trend filter;
* 30% annualized volatility target with a 720-hour lookback;
* the default spot BacktestEngine settings (10 bps fee, 10 bps slippage, 5%
  stop, minimum holding period, max six trades per day).

The Momentum sleeve is the equal-weight daily average of the three standalone
coin backtests (only available coins are included before SOL's listing).  The
output is aligned to the factor-zoo daily index and starts at $10,000 on
2020-01-01, with the first row's return set to zero to match the other factor
equity files.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from backtest import BacktestEngine  # noqa: E402
from hf.data import load_full  # noqa: E402
from hf.portfolio import series_metrics  # noqa: E402
from strategies.momentum_profiles import build_momentum_strategy  # noqa: E402

MOMENTUM_SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
START = pd.Timestamp("2020-01-01", tz="UTC")


def _daily_target_weights(result) -> pd.Series:
    """Return target weights at each daily decision close.

    The BacktestEngine decision log records the position held at each hourly
    close.  A target chosen at the close of day D becomes the position after
    the first open of D+1, so shift that post-open weight back one day.
    """

    rows = pd.DataFrame(result.decision_log)
    if rows.empty:
        return pd.Series(dtype=float)
    stamps = pd.to_datetime(rows["timestamp"], utc=True)
    value = (
        pd.to_numeric(rows["position"], errors="coerce")
        * pd.to_numeric(rows["price"], errors="coerce")
        / pd.to_numeric(rows["total_value"], errors="coerce").replace(0.0, float("nan"))
    )
    hourly = pd.Series(value.to_numpy(), index=stamps).dropna()
    first_after_open = hourly.groupby(hourly.index.floor("D")).first()
    target = first_after_open.copy()
    target.index = target.index - pd.Timedelta(days=1)
    return target.sort_index()


def _run_coin(symbol: str, cache_dir: Path) -> tuple[pd.Series, pd.Series, dict]:
    frame = load_full(symbol, "1h", 3650, "spot", cache_dir)
    frame = frame[["open", "high", "low", "close", "volume"]].copy()
    strategy = build_momentum_strategy(symbol.replace("USDT", "").lower(), "1h", use_overlays=True)
    engine = BacktestEngine(
        initial_capital=10_000.0,
        drawdown_breaker_enabled=False,
        loss_cooldown_enabled=False,
        log_decisions=True,
    )
    result = engine.run_backtest(frame, strategy, coin=symbol)
    equity = result.equity_curve.resample("1D").last().dropna()
    equity = equity.loc[START:]
    daily = equity.pct_change()
    target_weights = _daily_target_weights(result).reindex(daily.index).fillna(0.0)
    return daily, target_weights, {
        "total_return_pct": float((equity.iloc[-1] / equity.iloc[0] - 1.0) * 100.0),
        "sharpe": float(daily.mean() / daily.std() * np.sqrt(365.0)),
        "annual_vol_pct": float(daily.std() * np.sqrt(365.0) * 100.0),
        "max_drawdown_pct": float((equity / equity.cummax() - 1.0).min() * 100.0),
        "first_bar": str(frame.index.min()),
        "last_bar": str(frame.index.max()),
        "bars": int(len(frame)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default=str(PROJECT_ROOT / "data" / "historical"))
    parser.add_argument("--results-dir", default=str(PROJECT_ROOT / "results"))
    args = parser.parse_args()
    cache_dir = Path(args.cache_dir)
    results_dir = Path(args.results_dir)
    logging.getLogger("backtest").setLevel(logging.WARNING)

    per_symbol = {}
    returns = {}
    weights = {}
    for symbol in MOMENTUM_SYMBOLS:
        print(f"Running built-in Momentum: {symbol}", flush=True)
        daily, target_weights, metrics = _run_coin(symbol, cache_dir)
        returns[symbol] = daily
        weights[symbol] = target_weights
        per_symbol[symbol] = metrics

    end = max(series.index.max() for series in returns.values())
    panel = pd.DataFrame(returns).reindex(pd.date_range(START, end, freq="D", tz="UTC"))
    momentum = panel.mean(axis=1, skipna=True)
    momentum.iloc[0] = 0.0
    available = panel.notna().sum(axis=1).replace(0, np.nan)
    target_panel = pd.DataFrame(weights).reindex(panel.index).fillna(0.0)
    target_panel = target_panel.div(available, axis=0).fillna(0.0)
    equity = (1.0 + momentum).cumprod() * 10_000.0
    summary = {
        "factor": "momentum",
        "description": (
            "equal-weight daily return of the built-in MomentumStrategy on "
            "BTC/ETH/SOL spot 1h with the default 1500h trend filter and 30% "
            "volatility target"
        ),
        "window": [str(START.date()), str(end.date())],
        "symbols": list(MOMENTUM_SYMBOLS),
        "per_symbol": per_symbol,
        "combined": series_metrics(momentum),
        "combined_first_day_zeroed": True,
        "daily_returns": {str(k.date()): float(v) for k, v in momentum.items()},
    }
    pd.DataFrame({"equity": equity}).to_csv(results_dir / "factor_momentum_equity.csv")
    target_panel.to_csv(results_dir / "factor_momentum_weights.csv")
    (results_dir / "factor_momentum_summary.json").write_text(json.dumps(summary, indent=2))
    print("Momentum combined:", {k: round(v, 3) for k, v in summary["combined"].items()})
    print("Wrote", results_dir / "factor_momentum_equity.csv")
    print("Wrote", results_dir / "factor_momentum_weights.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
