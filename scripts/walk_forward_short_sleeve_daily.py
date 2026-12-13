#!/usr/bin/env python3
"""Daily trend-short sleeve walk-forward search."""

import argparse
import json
import math
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from perp.data import DEFAULT_CANDIDATES, fetch_universe
from perp.short_sleeve import ShortSleeveConfig, run_short_sleeve
from perp.universe import build_dynamic_universe, expand_universe_mask


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=3650)
    parser.add_argument("--train-start", default="2021-01-01")
    parser.add_argument("--output-prefix", default="results/wf_short_sleeve_1d")
    return parser.parse_args(argv)


def make_folds(start, end):
    folds = []
    cursor = pd.Timestamp(start, tz="UTC")
    while True:
        train_end = cursor + pd.DateOffset(years=2)
        validation_end = train_end + pd.DateOffset(months=6)
        test_end = validation_end + pd.DateOffset(months=6)
        if validation_end >= end:
            break
        folds.append((cursor, train_end, validation_end, min(test_end, end)))
        cursor = cursor + pd.DateOffset(months=6)
    return folds


def period_metrics(result, start, end):
    mask = (result.returns.index >= start) & (result.returns.index < end)
    returns = result.returns[mask]
    if len(returns) < 2:
        return {}
    equity = (1.0 + returns).cumprod()
    years = len(returns) / 365.0
    total = float(equity.iloc[-1] - 1.0)
    cagr = (1.0 + total) ** (1.0 / years) - 1.0
    vol = float(returns.std() * math.sqrt(365.0))
    sharpe = float(returns.mean() / returns.std() * math.sqrt(365.0)) if returns.std() > 0 else 0.0
    dd = float((equity / equity.cummax() - 1.0).min())
    trades = result.trades[(result.trades["entry"] >= start) & (result.trades["entry"] < end)]
    return {
        "total_return_pct": total * 100.0,
        "annual_return_pct": cagr * 100.0,
        "annual_vol_pct": vol * 100.0,
        "sharpe_ratio": sharpe,
        "max_drawdown_pct": dd * 100.0,
        "trades": len(trades),
        "win_rate_pct": (trades["pnl"] > 0).mean() * 100.0 if len(trades) else 0.0,
        "profit_factor": (
            trades.loc[trades["pnl"] > 0, "pnl"].sum()
            / abs(trades.loc[trades["pnl"] < 0, "pnl"].sum())
            if len(trades) and (trades["pnl"] < 0).any()
            else float("inf")
        ),
    }


def main(argv=None):
    args = parse_args(argv)
    prices, funding = fetch_universe(DEFAULT_CANDIDATES, "1d", args.days)
    index = pd.concat([f["close"] for f in prices.values()], axis=1).index
    monthly = build_dynamic_universe(
        prices,
        top_n=10,
        lookback_days=30,
        min_history_days=30,
        entry_rank=8,
        exit_rank=12,
        min_hold_months=2,
    )
    mask = expand_universe_mask(monthly, index)
    folds = make_folds(args.train_start, index.max())

    configs = []
    for threshold in (0.08, 0.10, 0.15):
        for roc in (10, 20):
            for momentum in (10, 20):
                for trend in (50, 100):
                    for stop in (0.10, 0.15):
                        for hold in (30, 60):
                            for regime in (True, False):
                                configs.append(
                                    ShortSleeveConfig(
                                        threshold=threshold,
                                        roc_period=roc,
                                        momentum_period=momentum,
                                        trend_window=trend,
                                        vol_lookback=30,
                                        btc_trend_window=200,
                                        stop_loss_pct=stop,
                                        max_hold_bars=hold,
                                        use_regime=regime,
                                        short_gross=0.25,
                                        n_short=3,
                                    )
                                )
    results = [run_short_sleeve(prices, funding, mask, c) for c in configs]

    rows = []
    selections = []
    test_parts = []
    for fold_number, (train_start, train_end, validation_end, test_end) in enumerate(folds):
        validation = []
        for config, result in zip(configs, results):
            key = (
                f"th={config.threshold:.2f},roc={config.roc_period},mom={config.momentum_period},"
                f"trend={config.trend_window},stop={config.stop_loss_pct:.2f},"
                f"hold={config.max_hold_bars},regime={config.use_regime}"
            )
            train = period_metrics(result, train_start, train_end)
            val = period_metrics(result, train_end, validation_end)
            test = period_metrics(result, validation_end, test_end)
            for split, metrics in (("train", train), ("validation", val), ("test", test)):
                rows.append({"fold": fold_number, "config": key, "split": split, **metrics})
            validation.append((key, val, result))
        eligible = [
            x
            for x in validation
            if x[1].get("trades", 0) >= 5
            and x[1].get("annual_return_pct", -1) > 0
            and x[1].get("sharpe_ratio", -1) > 0
        ]
        if not eligible:
            eligible = [x for x in validation if x[1].get("trades", 0) >= 5] or validation
        key, val, result = max(eligible, key=lambda x: x[1].get("sharpe_ratio", -99))
        test = period_metrics(result, validation_end, test_end)
        selections.append({"fold": fold_number, "config": key, "validation": val, "test": test})
        test_parts.append(
            result.returns[
                (result.returns.index >= validation_end) & (result.returns.index < test_end)
            ]
        )

    stitched = pd.concat(test_parts).sort_index()
    stitched = stitched[~stitched.index.duplicated(keep="last")]
    equity = (1.0 + stitched).cumprod()
    years = len(stitched) / 365.0
    total = float(equity.iloc[-1] - 1.0)
    cagr = (1.0 + total) ** (1.0 / years) - 1.0
    vol = float(stitched.std() * math.sqrt(365.0))
    sharpe = float(stitched.mean() / stitched.std() * math.sqrt(365.0))
    dd = float((equity / equity.cummax() - 1.0).min())
    summary = {
        "folds": selections,
        "selected_oos": {
            "total_return_pct": total * 100.0,
            "annual_return_pct": cagr * 100.0,
            "annual_vol_pct": vol * 100.0,
            "sharpe_ratio": sharpe,
            "max_drawdown_pct": dd * 100.0,
            "bars": len(stitched),
        },
    }
    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(prefix.with_name(prefix.name + "_grid.csv"), index=False)
    summary_path = prefix.with_name(prefix.name + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(pd.DataFrame(selections).to_string(index=False))
    print("Selected OOS:", summary["selected_oos"])
    print(f"Grid: {prefix.with_name(prefix.name + '_grid.csv')}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
