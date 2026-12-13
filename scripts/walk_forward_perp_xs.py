#!/usr/bin/env python3
"""Walk-forward validation for the cross-sectional perp Momentum strategy."""

import argparse
import json
import logging
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from perp.data import DEFAULT_UNIVERSE, fetch_universe
from perp.momentum import (
    PerpBacktestConfig,
    metrics_for_period,
    run_perp_momentum_backtest,
)

LOGGER = logging.getLogger("perp.walk_forward")


def parse_list(value: str, cast):
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", default=",".join(DEFAULT_UNIVERSE))
    parser.add_argument("--interval", default="4h", choices=["1h", "2h", "4h", "1d"])
    parser.add_argument("--days", type=int, default=1825)
    parser.add_argument("--train-start", default="2021-12-14")
    parser.add_argument("--train-end", default="2024-12-14")
    parser.add_argument("--validation-end", default="2025-12-14")
    parser.add_argument("--thresholds", default="0.02,0.035,0.055")
    parser.add_argument("--n-values", default="1,2,3,4")
    parser.add_argument("--portfolio-target-vol", type=float, default=0.20)
    parser.add_argument("--gross-leverage", type=float, default=1.0)
    parser.add_argument("--fee", type=float, default=0.0005)
    parser.add_argument("--slippage", type=float, default=0.0002)
    parser.add_argument("--rebalance-every", type=int, default=6)
    parser.add_argument("--output-prefix", default="results/walk_forward_perp_xs")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def period(start: pd.Timestamp, end: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    return start, end - pd.Timedelta(nanoseconds=1)


def build_config(args, threshold: float, n_side: int, cost_multiplier: float = 1.0):
    return PerpBacktestConfig(
        fee_rate=args.fee * cost_multiplier,
        slippage=args.slippage * cost_multiplier,
        gross_leverage=args.gross_leverage,
        portfolio_target_vol=args.portfolio_target_vol,
        threshold=threshold,
        mode="xs",
        n_long=n_side,
        n_short=n_side,
        rebalance_every=args.rebalance_every,
    )


def main(argv=None) -> None:
    args = parse_arguments(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    symbols = parse_list(args.symbols, str)
    thresholds = parse_list(args.thresholds, float)
    n_values = parse_list(args.n_values, int)
    prices, funding = fetch_universe(symbols, args.interval, args.days)
    if not prices:
        raise SystemExit("No perp data fetched")

    index = pd.concat([frame["close"] for frame in prices.values()], axis=1).index
    train_start = pd.Timestamp(args.train_start, tz="UTC")
    train_end = pd.Timestamp(args.train_end, tz="UTC")
    validation_end = pd.Timestamp(args.validation_end, tz="UTC")
    test_end = index.max()
    train_period = period(train_start, train_end)
    validation_period = period(train_end, validation_end)
    test_period = period(validation_end, test_end)

    rows = []
    results = {}
    for threshold in thresholds:
        for n_side in n_values:
            config = build_config(args, threshold, n_side)
            result = run_perp_momentum_backtest(prices, funding, config)
            train_metrics = metrics_for_period(result, *train_period)
            validation_metrics = metrics_for_period(result, *validation_period)
            test_metrics = metrics_for_period(result, *test_period)
            key = f"th={threshold:.3f},n={n_side}"
            results[key] = result
            for split, metrics in (
                ("train", train_metrics),
                ("validation", validation_metrics),
                ("test", test_metrics),
            ):
                rows.append(
                    {
                        "config": key,
                        "threshold": threshold,
                        "n_side": n_side,
                        "split": split,
                        **metrics,
                    }
                )

    grid = pd.DataFrame(rows)
    output_prefix = Path(args.output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    grid.to_csv(output_prefix.with_name(output_prefix.name + "_grid.csv"), index=False)

    validation = grid[grid["split"] == "validation"].copy()
    eligible = validation[
        (validation["sharpe_ratio"] > 0.0)
        & (validation["annual_return_pct"] > 0.0)
        & (validation["max_drawdown_pct"] > -30.0)
        & (validation["pct_time_invested"] > 3.0)
    ]
    if eligible.empty:
        eligible = validation
    selected = eligible.sort_values(["sharpe_ratio", "annual_return_pct"], ascending=False).iloc[0]
    selected_key = selected["config"]
    selected_result = results[selected_key]
    selected_config = selected_result.config
    selected_test = metrics_for_period(selected_result, *test_period)
    selected_train = metrics_for_period(selected_result, *train_period)
    selected_validation = metrics_for_period(selected_result, *validation_period)

    double_config = build_config(
        args,
        float(selected["threshold"]),
        int(selected["n_side"]),
        cost_multiplier=2.0,
    )
    double_funding = {symbol: series * 2.0 for symbol, series in funding.items()}
    double_result = run_perp_momentum_backtest(prices, double_funding, double_config)
    double_validation = metrics_for_period(double_result, *validation_period)
    double_test = metrics_for_period(double_result, *test_period)

    yearly = {}
    for year in range(2022, test_end.year + 1):
        start = pd.Timestamp(f"{year}-01-01", tz="UTC")
        end = min(pd.Timestamp(f"{year + 1}-01-01", tz="UTC"), test_end + pd.Timedelta(seconds=1))
        yearly[str(year)] = metrics_for_period(selected_result, start, end)

    summary = {
        "selected": selected_key,
        "selection_rule": "max validation Sharpe with positive validation return, DD > -30%, time invested > 3%",
        "train": selected_train,
        "validation": selected_validation,
        "test": selected_test,
        "double_costs_validation": double_validation,
        "double_costs_test": double_test,
        "yearly": yearly,
        "windows": {
            "train": [str(train_period[0]), str(train_period[1])],
            "validation": [str(validation_period[0]), str(validation_period[1])],
            "test": [str(test_period[0]), str(test_period[1])],
        },
    }
    summary_path = output_prefix.with_name(output_prefix.name + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nWalk-forward grid (validation, 1x costs):")
    cols = ["config", "annual_return_pct", "sharpe_ratio", "max_drawdown_pct", "pct_time_invested"]
    print(validation[cols].sort_values("sharpe_ratio", ascending=False).to_string(index=False))
    print(f"\nSelected: {selected_key}")
    print(
        f"  train:      CAGR={selected_train['annual_return_pct']:.2f}% "
        f"Sharpe={selected_train['sharpe_ratio']:.2f} "
        f"DD={selected_train['max_drawdown_pct']:.2f}%"
    )
    print(
        f"  validation: CAGR={selected_validation['annual_return_pct']:.2f}% "
        f"Sharpe={selected_validation['sharpe_ratio']:.2f} "
        f"DD={selected_validation['max_drawdown_pct']:.2f}%"
    )
    print(
        f"  test:       CAGR={selected_test['annual_return_pct']:.2f}% "
        f"Sharpe={selected_test['sharpe_ratio']:.2f} "
        f"DD={selected_test['max_drawdown_pct']:.2f}%"
    )
    print(
        f"  2x costs test: CAGR={double_test['annual_return_pct']:.2f}% "
        f"Sharpe={double_test['sharpe_ratio']:.2f} "
        f"DD={double_test['max_drawdown_pct']:.2f}%"
    )
    print("\nSelected per-year:")
    for year, metrics in yearly.items():
        if metrics:
            print(
                f"  {year}: return={metrics['total_return_pct']:.2f}% "
                f"Sharpe={metrics['sharpe_ratio']:.2f} "
                f"DD={metrics['max_drawdown_pct']:.2f}% "
                f"time={metrics['pct_time_invested']:.1f}%"
            )
    print(f"\nGrid:    {output_prefix.with_name(output_prefix.name + '_grid.csv')}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
