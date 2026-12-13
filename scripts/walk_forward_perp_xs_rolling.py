#!/usr/bin/env python3
"""Rolling 2y/6m/6m walk-forward and parameter ensemble for XS perp Momentum."""

import argparse
import json
import logging
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from perp.attribution import concentration_stats, extract_trades
from perp.data import DEFAULT_CANDIDATES, fetch_universe
from perp.momentum import PerpBacktestConfig, metrics_for_period, run_perp_momentum_backtest
from perp.universe import build_dynamic_universe, expand_universe_mask

LOGGER = logging.getLogger("perp.rolling")


def parse_list(value: str, cast):
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", default=",".join(DEFAULT_CANDIDATES))
    parser.add_argument("--interval", default="4h", choices=["1h", "2h", "4h", "1d"])
    parser.add_argument("--days", type=int, default=1825)
    parser.add_argument("--train-years", type=int, default=2)
    parser.add_argument("--validation-months", type=int, default=6)
    parser.add_argument("--test-months", type=int, default=6)
    parser.add_argument("--step-months", type=int, default=6)
    parser.add_argument("--thresholds", default="0.02,0.035,0.055")
    parser.add_argument("--n-values", default="1,2,3")
    parser.add_argument("--dynamic-universe", action="store_true", default=True)
    parser.add_argument("--fixed-universe", action="store_true")
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--lookback-days", type=int, default=30)
    parser.add_argument("--min-history-days", type=int, default=30)
    parser.add_argument("--entry-rank", type=int, default=8)
    parser.add_argument("--exit-rank", type=int, default=12)
    parser.add_argument("--min-hold-months", type=int, default=2)
    parser.add_argument("--roc-period", type=int, default=0)
    parser.add_argument("--momentum-period", type=int, default=0)
    parser.add_argument("--trend-window", type=int, default=0)
    parser.add_argument("--vol-lookback", type=int, default=0)
    parser.add_argument("--portfolio-target-vol", type=float, default=0.20)
    parser.add_argument("--gross-leverage", type=float, default=1.0)
    parser.add_argument("--fee", type=float, default=0.0005)
    parser.add_argument("--slippage", type=float, default=0.0002)
    parser.add_argument("--rebalance-every", type=int, default=6)
    parser.add_argument("--output-prefix", default="results/walk_forward_perp_xs_rolling")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def generate_folds(
    data_start: pd.Timestamp,
    data_end: pd.Timestamp,
    train_years: int = 2,
    validation_months: int = 6,
    test_months: int = 6,
    step_months: int = 6,
) -> list[dict]:
    """Generate chronological rolling folds that fit inside the data."""
    folds = []
    start = data_start
    while True:
        train_end = start + pd.DateOffset(years=train_years)
        validation_end = train_end + pd.DateOffset(months=validation_months)
        test_end = validation_end + pd.DateOffset(months=test_months)
        if validation_end >= data_end:
            break
        actual_test_end = min(test_end, data_end)
        folds.append(
            {
                "train_start": start,
                "train_end": train_end,
                "validation_end": validation_end,
                "test_end": actual_test_end,
            }
        )
        start = start + pd.DateOffset(months=step_months)
    return folds


def interval_defaults(interval: str) -> dict:
    """Time-equivalent lookbacks for the supported intervals."""
    return {
        "1h": {"roc_period": 16, "momentum_period": 12, "trend_window": 1500, "vol_lookback": 720},
        "2h": {"roc_period": 8, "momentum_period": 6, "trend_window": 750, "vol_lookback": 360},
        "4h": {"roc_period": 4, "momentum_period": 3, "trend_window": 375, "vol_lookback": 180},
        "1d": {"roc_period": 1, "momentum_period": 1, "trend_window": 63, "vol_lookback": 30},
    }[interval]


def build_config(
    args, threshold: float, n_side: int, cost_multiplier: float = 1.0
) -> PerpBacktestConfig:
    defaults = interval_defaults(args.interval)
    return PerpBacktestConfig(
        fee_rate=args.fee * cost_multiplier,
        slippage=args.slippage * cost_multiplier,
        gross_leverage=args.gross_leverage,
        portfolio_target_vol=args.portfolio_target_vol,
        threshold=threshold,
        roc_period=args.roc_period or defaults["roc_period"],
        momentum_period=args.momentum_period or defaults["momentum_period"],
        trend_window=args.trend_window or defaults["trend_window"],
        vol_lookback=args.vol_lookback or defaults["vol_lookback"],
        mode="xs",
        n_long=n_side,
        n_short=n_side,
        rebalance_every=args.rebalance_every,
    )


def bars_per_year(index: pd.DatetimeIndex) -> float:
    if len(index) < 2:
        return 0.0
    minutes = (index[1] - index[0]).total_seconds() / 60.0
    return 365.0 * 24.0 * 60.0 / minutes


def summarize(
    returns: pd.Series,
    weights: pd.DataFrame,
    costs: pd.Series,
    funding: pd.Series,
    initial_capital: float = 10_000.0,
) -> dict:
    returns = returns.dropna()
    if len(returns) < 2:
        return {}
    equity = (1.0 + returns).cumprod()
    years = max(len(returns) / bars_per_year(returns.index), 1e-9)
    total = float(equity.iloc[-1] - 1.0)
    annual = (1.0 + total) ** (1.0 / years) - 1.0
    vol = float(returns.std() * math.sqrt(bars_per_year(returns.index)))
    sharpe = (
        float(returns.mean() / returns.std() * math.sqrt(bars_per_year(returns.index)))
        if returns.std() > 0
        else 0.0
    )
    dd = float((equity / equity.cummax() - 1.0).min())
    gross = weights.abs().sum(axis=1).reindex(returns.index).fillna(0.0)
    return {
        "total_return_pct": total * 100,
        "annual_return_pct": annual * 100,
        "annual_vol_pct": vol * 100,
        "sharpe_ratio": sharpe,
        "max_drawdown_pct": dd * 100,
        "avg_gross_exposure": float(gross.mean()),
        "pct_time_invested": float((gross > 1e-9).mean() * 100),
        "fee_drag_pct": float(costs.reindex(returns.index).fillna(0.0).sum() * 100),
        "funding_drag_pct": float(funding.reindex(returns.index).fillna(0.0).sum() * 100),
        "bars": int(len(returns)),
    }


def mask_period(index: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp):
    return (index >= start) & (index < end)


def main(argv=None) -> None:
    args = parse_arguments(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    symbols = parse_list(args.symbols, str)
    thresholds = parse_list(args.thresholds, float)
    n_values = parse_list(args.n_values, int)
    prices, funding = fetch_universe(symbols, args.interval, args.days)
    if not prices:
        raise SystemExit("No perp data fetched")

    full_index = pd.concat([frame["close"] for frame in prices.values()], axis=1).index
    universe_mask = None
    if args.dynamic_universe and not args.fixed_universe:
        monthly_mask = build_dynamic_universe(
            prices,
            top_n=args.top_n,
            lookback_days=args.lookback_days,
            min_history_days=args.min_history_days,
            entry_rank=args.entry_rank,
            exit_rank=args.exit_rank,
            min_hold_months=args.min_hold_months,
        )
        universe_mask = expand_universe_mask(monthly_mask, full_index)
        LOGGER.info(
            "Dynamic universe: %d symbols, %d monthly selections",
            universe_mask.shape[1],
            len(monthly_mask),
        )
    data_start = full_index.min()
    data_end = full_index.max()
    folds = generate_folds(
        data_start,
        data_end,
        args.train_years,
        args.validation_months,
        args.test_months,
        args.step_months,
    )
    if not folds:
        raise SystemExit("No walk-forward folds fit the data")

    results = {}
    stress_results = {}
    stress_funding = {symbol: series * 2.0 for symbol, series in funding.items()}
    for threshold in thresholds:
        for n_side in n_values:
            key = f"th={threshold:.3f},n={n_side}"
            results[key] = run_perp_momentum_backtest(
                prices,
                funding,
                build_config(args, threshold, n_side),
                universe_mask=universe_mask,
            )
            stress_results[key] = run_perp_momentum_backtest(
                prices,
                stress_funding,
                build_config(args, threshold, n_side, 2.0),
                universe_mask=universe_mask,
            )

    fold_rows = []
    grid_rows = []
    selected_test_returns = []
    selected_test_weights = []
    selected_test_costs = []
    selected_test_funding = []
    ensemble_test_returns = []
    ensemble_test_weights = []
    ensemble_test_costs = []
    ensemble_test_funding = []
    stress_test_returns = []
    stress_test_weights = []
    stress_test_costs = []
    stress_test_funding = []
    selections = []

    for fold_number, fold in enumerate(folds):
        train_start, train_end = fold["train_start"], fold["train_end"]
        validation_end, test_end = fold["validation_end"], fold["test_end"]
        validation = []
        for key, result in results.items():
            train_metrics = metrics_for_period(result, train_start, train_end)
            validation_metrics = metrics_for_period(result, train_end, validation_end)
            test_metrics = metrics_for_period(result, validation_end, test_end)
            grid_rows.extend(
                [
                    {"fold": fold_number, "config": key, "split": "train", **train_metrics},
                    {
                        "fold": fold_number,
                        "config": key,
                        "split": "validation",
                        **validation_metrics,
                    },
                    {"fold": fold_number, "config": key, "split": "test", **test_metrics},
                ]
            )
            validation.append((key, validation_metrics))

        eligible = [
            (key, metrics)
            for key, metrics in validation
            if metrics.get("annual_return_pct", -1) > 0
            and metrics.get("sharpe_ratio", -1) > 0
            and metrics.get("max_drawdown_pct", -100) > -30
            and metrics.get("pct_time_invested", 0) > 3
        ]
        if not eligible:
            eligible = validation
        selected_key, selected_metrics = max(
            eligible, key=lambda item: (item[1]["sharpe_ratio"], item[1]["annual_return_pct"])
        )
        selected_result = results[selected_key]
        test_metrics = metrics_for_period(selected_result, validation_end, test_end)
        selections.append(
            {"fold": fold_number, "config": selected_key, "validation": selected_metrics}
        )

        mask = mask_period(full_index, validation_end, test_end)
        selected_test_returns.append(selected_result.returns[mask])
        selected_test_weights.append(selected_result.weights[mask])
        selected_test_costs.append(selected_result.costs[mask])
        selected_test_funding.append(selected_result.funding_cost[mask])

        ensemble_returns = pd.concat(
            [result.returns[mask] for result in results.values()], axis=1
        ).mean(axis=1)
        ensemble_weights = (
            pd.concat([result.weights[mask] for result in results.values()], axis=1)
            .T.groupby(level=0)
            .mean()
            .T
        )
        ensemble_costs = pd.concat(
            [result.costs[mask] for result in results.values()], axis=1
        ).mean(axis=1)
        ensemble_funding = pd.concat(
            [result.funding_cost[mask] for result in results.values()], axis=1
        ).mean(axis=1)
        ensemble_test_returns.append(ensemble_returns)
        ensemble_test_weights.append(ensemble_weights)
        ensemble_test_costs.append(ensemble_costs)
        ensemble_test_funding.append(ensemble_funding)

        stress_returns = pd.concat(
            [result.returns[mask] for result in stress_results.values()], axis=1
        ).mean(axis=1)
        stress_weights = (
            pd.concat([result.weights[mask] for result in stress_results.values()], axis=1)
            .T.groupby(level=0)
            .mean()
            .T
        )
        stress_costs = pd.concat(
            [result.costs[mask] for result in stress_results.values()], axis=1
        ).mean(axis=1)
        stress_funding_cost = pd.concat(
            [result.funding_cost[mask] for result in stress_results.values()], axis=1
        ).mean(axis=1)
        stress_test_returns.append(stress_returns)
        stress_test_weights.append(stress_weights)
        stress_test_costs.append(stress_costs)
        stress_test_funding.append(stress_funding_cost)

        fold_rows.append(
            {
                "fold": fold_number,
                "train_start": str(train_start),
                "train_end": str(train_end),
                "validation_end": str(validation_end),
                "test_end": str(test_end),
                "selected": selected_key,
                "validation_sharpe": selected_metrics["sharpe_ratio"],
                "test_annual_return_pct": test_metrics["annual_return_pct"],
                "test_sharpe": test_metrics["sharpe_ratio"],
                "test_max_drawdown_pct": test_metrics["max_drawdown_pct"],
                "ensemble_test_annual_return_pct": summarize(
                    ensemble_returns,
                    ensemble_weights,
                    ensemble_costs,
                    ensemble_funding,
                )["annual_return_pct"],
                "ensemble_test_sharpe": summarize(
                    ensemble_returns,
                    ensemble_weights,
                    ensemble_costs,
                    ensemble_funding,
                )["sharpe_ratio"],
            }
        )

    def stitch(parts):
        series = pd.concat(parts).sort_index()
        return series[~series.index.duplicated(keep="last")]

    selected_returns = stitch(selected_test_returns)
    selected_weights = pd.concat(selected_test_weights).sort_index()
    selected_weights = selected_weights[~selected_weights.index.duplicated(keep="last")]
    selected_costs = stitch(selected_test_costs)
    selected_funding = stitch(selected_test_funding)
    ensemble_returns = stitch(ensemble_test_returns)
    ensemble_weights = pd.concat(ensemble_test_weights).sort_index()
    ensemble_weights = ensemble_weights[~ensemble_weights.index.duplicated(keep="last")]
    ensemble_costs = stitch(ensemble_test_costs)
    ensemble_funding = stitch(ensemble_test_funding)

    selected_oos = summarize(selected_returns, selected_weights, selected_costs, selected_funding)
    ensemble_oos = summarize(ensemble_returns, ensemble_weights, ensemble_costs, ensemble_funding)

    stress_returns = stitch(stress_test_returns)
    stress_weights = pd.concat(stress_test_weights).sort_index()
    stress_weights = stress_weights[~stress_weights.index.duplicated(keep="last")]
    stress_costs = stitch(stress_test_costs)
    stress_funding_cost = stitch(stress_test_funding)
    ensemble_oos_2x = summarize(stress_returns, stress_weights, stress_costs, stress_funding_cost)
    ensemble_yearly = {}
    for year in range(2024, data_end.year + 1):
        start = pd.Timestamp(f"{year}-01-01", tz="UTC")
        end = min(
            pd.Timestamp(f"{year + 1}-01-01", tz="UTC"),
            data_end + pd.Timedelta(seconds=1),
        )
        mask = mask_period(ensemble_returns.index, start, end)
        if mask.sum() > 1:
            ensemble_yearly[str(year)] = summarize(
                ensemble_returns[mask],
                ensemble_weights[mask],
                ensemble_costs[mask],
                ensemble_funding[mask],
            )

    first_test_start = folds[0]["validation_end"]
    ensemble_trades = []
    for result in results.values():
        trades = extract_trades(result, scale=1.0 / len(results))
        if not trades.empty:
            trades = trades[trades["entry"] >= first_test_start]
            ensemble_trades.append(trades)
    ensemble_trades = (
        pd.concat(ensemble_trades, ignore_index=True) if ensemble_trades else pd.DataFrame()
    )
    concentration = concentration_stats(ensemble_trades)

    summary = {
        "folds": fold_rows,
        "selections": selections,
        "selected_oos": selected_oos,
        "ensemble_oos": ensemble_oos,
        "ensemble_oos_2x": ensemble_oos_2x,
        "ensemble_yearly": ensemble_yearly,
        "ensemble_concentration_oos": concentration,
        "configs": list(results),
    }
    output_prefix = Path(args.output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(grid_rows).to_csv(
        output_prefix.with_name(output_prefix.name + "_grid.csv"), index=False
    )
    pd.DataFrame(fold_rows).to_csv(
        output_prefix.with_name(output_prefix.name + "_folds.csv"), index=False
    )
    if universe_mask is not None:
        monthly_mask.to_csv(output_prefix.with_name(output_prefix.name + "_universe.csv"))
        changes = (monthly_mask.astype(int).diff().abs().sum(axis=1) / 2).dropna()
        summary["dynamic_universe"] = {
            "candidate_symbols": len(monthly_mask.columns),
            "top_n": args.top_n,
            "entry_rank": args.entry_rank,
            "exit_rank": args.exit_rank,
            "min_hold_months": args.min_hold_months,
            "months": len(monthly_mask),
            "avg_holdings": float(monthly_mask.sum(axis=1).mean()),
            "avg_monthly_changes": float(changes.mean()) if len(changes) else 0.0,
            "median_monthly_changes": float(changes.median()) if len(changes) else 0.0,
        }
    summary_path = output_prefix.with_name(output_prefix.name + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    equity = (1.0 + ensemble_returns).cumprod() * 10_000.0
    equity.to_csv(output_prefix.with_name(output_prefix.name + "_ensemble_oos_equity.csv"))
    stress_equity = (1.0 + stress_returns).cumprod() * 10_000.0
    stress_equity.to_csv(
        output_prefix.with_name(output_prefix.name + "_ensemble_oos_2x_equity.csv")
    )
    drawdown = equity / equity.cummax() - 1.0
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(equity.index, equity.values, color="#1f77b4")
    axes[0].set_title("XS perp Momentum ensemble - stitched OOS")
    axes[0].set_ylabel("Equity (USDT)")
    axes[0].grid(alpha=0.2)
    axes[1].fill_between(drawdown.index, drawdown.values * 100, 0, color="#d62728", alpha=0.4)
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    chart_path = output_prefix.with_name(output_prefix.name + "_ensemble_oos.png")
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)

    print("\nFolds:")
    print(
        pd.DataFrame(fold_rows)[
            [
                "fold",
                "selected",
                "validation_sharpe",
                "test_annual_return_pct",
                "test_sharpe",
                "test_max_drawdown_pct",
            ]
        ].to_string(index=False)
    )
    print("\nSelected OOS:", {k: round(v, 3) for k, v in selected_oos.items()})
    print("Ensemble OOS:", {k: round(v, 3) for k, v in ensemble_oos.items()})
    print("Ensemble OOS 2x costs:", {k: round(v, 3) for k, v in ensemble_oos_2x.items()})
    print("Ensemble yearly:")
    for year, metrics in ensemble_yearly.items():
        print(
            f"  {year}: return={metrics['total_return_pct']:.2f}% "
            f"Sharpe={metrics['sharpe_ratio']:.2f} "
            f"DD={metrics['max_drawdown_pct']:.2f}%"
        )
    print("Ensemble concentration OOS:", {k: round(v, 3) for k, v in concentration.items()})
    print(f"\nGrid:    {output_prefix.with_name(output_prefix.name + '_grid.csv')}")
    print(f"Folds:   {output_prefix.with_name(output_prefix.name + '_folds.csv')}")
    print(f"Summary: {summary_path}")
    print(f"Ensemble chart: {chart_path}")


if __name__ == "__main__":
    main()
