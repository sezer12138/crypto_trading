#!/usr/bin/env python3
"""Rolling walk-forward evaluation for Momentum variants and overlays."""

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
import pandas as pd

from optimization.walk_forward import (
    Candidate,
    rolling_windows,
    run_walk_forward,
    write_outputs,
)
from strategies.momentum import MomentumStrategy
from strategies.overlays import TrendFilterOverlay, VolatilityTargetOverlay

BARS_PER_DAY = {"1m": 1440, "5m": 288, "15m": 96, "1h": 24, "4h": 6, "1d": 1}
BARS_PER_YEAR = {"1m": 525600, "5m": 105120, "15m": 35040, "1h": 8760, "4h": 2190, "1d": 365}


def parse_list(value: str, cast):
    """Parse a comma-separated list."""
    return [cast(item) for item in value.split(",") if item.strip()]


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coin", default="btc")
    parser.add_argument("--interval", default="1h", choices=list(BARS_PER_DAY))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--train-days", type=int, default=180)
    parser.add_argument("--test-days", type=int, default=90)
    parser.add_argument("--step-days", type=int, default=90)
    parser.add_argument("--capital", type=float, default=10_000)
    parser.add_argument("--train-subfolds", type=int, default=3)
    parser.add_argument("--min-round-trips", type=int, default=1)
    parser.add_argument("--roc-periods", default="12,16,24")
    parser.add_argument("--momentum-period", type=int, default=12)
    parser.add_argument("--thresholds", default="0.045,0.055,0.065")
    parser.add_argument("--trend-windows", default="1500,2000")
    parser.add_argument("--target-vols", default="0.15,0.20")
    parser.add_argument("--trailing-multipliers", default="3,4")
    parser.add_argument("--time-stop-days", type=int, default=30)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def prepare_data(path: Path, interval: str, trend_windows: list[int]) -> pd.DataFrame:
    """Load OHLCV and precompute causal regime, volatility, and ATR columns."""
    data = pd.read_csv(path, index_col="timestamp", parse_dates=True).sort_index()
    required = {"open", "high", "low", "close", "volume"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing OHLCV columns: {sorted(missing)}")
    if data.index.duplicated().any() or not data.index.is_monotonic_increasing:
        raise ValueError("Timestamps must be unique and sorted")

    close = data["close"]
    for window in trend_windows:
        data[f"trend_{window}"] = close > close.rolling(window).mean()
    data["vol_720"] = close.pct_change().rolling(720).std() * np.sqrt(BARS_PER_YEAR[interval])
    previous = close.shift(1)
    true_range = pd.concat(
        [
            data["high"] - data["low"],
            (data["high"] - previous).abs(),
            (data["low"] - previous).abs(),
        ],
        axis=1,
    ).max(axis=1)
    data["atr"] = true_range.ewm(span=14, adjust=False).mean()
    return data


def build_candidates(args) -> list[Candidate]:
    """Create base parameter grid crossed with the overlay variants."""
    rocs = parse_list(args.roc_periods, int)
    thresholds = parse_list(args.thresholds, float)
    trend_windows = parse_list(args.trend_windows, int)
    target_vols = parse_list(args.target_vols, float)
    trailing = parse_list(args.trailing_multipliers, float)
    bars_per_day = BARS_PER_DAY[args.interval]
    time_stop_bars = args.time_stop_days * bars_per_day

    candidates: list[Candidate] = []

    def add(name, factory, engine_kwargs=None):
        candidates.append(Candidate(name, factory, engine_kwargs or {}))

    for roc in rocs:
        for threshold in thresholds:
            params = {
                "buy_roc_period": roc,
                "sell_roc_period": roc,
                "buy_momentum_period": args.momentum_period,
                "sell_momentum_period": args.momentum_period,
                "buy_threshold": threshold,
                "sell_threshold": threshold,
            }
            stem = f"r{roc}_t{threshold:g}"
            add(
                f"plain_{stem}",
                lambda p=params: MomentumStrategy(**p),
            )
            for window in trend_windows:
                add(
                    f"trend{window}_{stem}",
                    lambda p=params, w=window: TrendFilterOverlay(MomentumStrategy(**p), window=w),
                )
            for target in target_vols:
                add(
                    f"vol{target:g}_{stem}",
                    lambda p=params, v=target: VolatilityTargetOverlay(
                        MomentumStrategy(**p), target_vol=v, lookback=720
                    ),
                )
            for multiplier in trailing:
                add(
                    f"trail{multiplier:g}_{stem}",
                    lambda p=params: MomentumStrategy(**p),
                    {
                        "use_atr_trailing_stop": True,
                        "atr_trailing_multiplier": multiplier,
                    },
                )
                add(
                    f"trail{multiplier:g}_time_{stem}",
                    lambda p=params: MomentumStrategy(**p),
                    {
                        "use_atr_trailing_stop": True,
                        "atr_trailing_multiplier": multiplier,
                        "max_holding_bars": time_stop_bars,
                    },
                )
            if 2000 in trend_windows and 0.20 in target_vols:
                add(
                    f"trend2000_vol20_{stem}",
                    lambda p=params: VolatilityTargetOverlay(
                        TrendFilterOverlay(MomentumStrategy(**p), window=2000),
                        target_vol=0.20,
                        lookback=720,
                    ),
                )
            if 2000 in trend_windows and 4.0 in trailing:
                add(
                    f"trend2000_trail4_{stem}",
                    lambda p=params: TrendFilterOverlay(MomentumStrategy(**p), window=2000),
                    {
                        "use_atr_trailing_stop": True,
                        "atr_trailing_multiplier": 4.0,
                    },
                )
    return candidates


def main():
    """Run walk-forward selection and write evidence artifacts."""
    args = parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    data_path = args.data or Path(f"data/historical/{args.coin.lower()}_{args.interval}_730d.csv")
    trend_windows = parse_list(args.trend_windows, int)
    data = prepare_data(data_path, args.interval, trend_windows)

    bars_per_day = BARS_PER_DAY[args.interval]
    windows = rolling_windows(
        len(data),
        args.train_days * bars_per_day,
        args.test_days * bars_per_day,
        args.step_days * bars_per_day,
    )
    candidates = build_candidates(args)
    baseline = Candidate(
        "baseline_16_12_5.5",
        lambda: MomentumStrategy(
            buy_roc_period=16,
            sell_roc_period=16,
            buy_momentum_period=12,
            sell_momentum_period=12,
            buy_threshold=0.055,
            sell_threshold=0.055,
        ),
    )
    print(
        f"{args.coin.upper()} {args.interval}: {len(data)} bars, {len(windows)} folds, "
        f"{len(candidates)} candidates",
        flush=True,
    )
    evidence = run_walk_forward(
        data,
        candidates,
        baseline,
        windows,
        capital=args.capital,
        train_subfolds=args.train_subfolds,
        min_round_trips=args.min_round_trips,
    )
    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    output = args.output or Path(
        f"results/walk_forward_momentum_{args.coin.lower()}_{args.interval}_{stamp}"
    )
    evidence["identity"] = {
        "coin": args.coin.lower(),
        "interval": args.interval,
        "data_path": str(data_path.resolve()),
        "rows": len(data),
        "start": str(data.index[0]),
        "end": str(data.index[-1]),
        "train_days": args.train_days,
        "test_days": args.test_days,
        "step_days": args.step_days,
        "capital": args.capital,
        "costs": {"commission_rate": 0.001, "slippage": 0.001},
        "risk": {
            "stop_loss_pct": 0.05,
            "min_holding_bars": 5,
            "max_trades_per_day": 6,
            "drawdown_breaker_enabled": False,
            "loss_cooldown_enabled": False,
        },
        "train_subfolds": args.train_subfolds,
        "min_round_trips": args.min_round_trips,
    }
    evidence["candidates"] = [candidate.name for candidate in candidates]
    evidence["data"] = data
    write_outputs(output, evidence)

    selected = evidence["selected_summary"]
    base = evidence["baseline_summary"]
    print(
        f"Adaptive OOS: {selected['total_return_pct']:+.2f}% | Sharpe {selected['sharpe_ratio']:.2f} "
        f"| DD {selected['max_drawdown_pct']:.2f}% | RT {evidence['selected_round_trips']}",
        flush=True,
    )
    print(
        f"Baseline OOS: {base['total_return_pct']:+.2f}% | Sharpe {base['sharpe_ratio']:.2f} "
        f"| DD {base['max_drawdown_pct']:.2f}% | RT {evidence['baseline_round_trips']}",
        flush=True,
    )
    print(f"Selections: {evidence['selection_counts']}", flush=True)
    print(f"Report: {(output / 'report.html').resolve()}", flush=True)


if __name__ == "__main__":
    main()
