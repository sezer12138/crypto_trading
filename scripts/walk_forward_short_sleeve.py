#!/usr/bin/env python3
"""Walk-forward parameter search for the independent short sleeve."""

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

THRESHOLDS = [0.02, 0.035, 0.055, 0.08]
STOPS = [0.03, 0.05, 0.10]
HOLDS = [0, 18, 42]
VOL_FILTERS = [(0.0, float("inf"), "none"), (0.0, 0.01, "low_vol<=1%")]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=3650)
    parser.add_argument("--train-start", default="2021-01-01")
    parser.add_argument("--train-years", type=int, default=2)
    parser.add_argument("--validation-months", type=int, default=6)
    parser.add_argument("--test-months", type=int, default=6)
    parser.add_argument("--step-months", type=int, default=6)
    parser.add_argument("--short-gross", type=float, default=0.25)
    parser.add_argument("--n-short", type=int, default=3)
    parser.add_argument("--output-prefix", default="results/wf_short_sleeve")
    return parser.parse_args(argv)


def make_folds(args, data_end: pd.Timestamp):
    folds = []
    start = pd.Timestamp(args.train_start, tz="UTC")
    while True:
        train_end = start + pd.DateOffset(years=args.train_years)
        validation_end = train_end + pd.DateOffset(months=args.validation_months)
        test_end = validation_end + pd.DateOffset(months=args.test_months)
        if validation_end >= data_end:
            break
        folds.append(
            {
                "train_start": start,
                "train_end": train_end,
                "validation_end": validation_end,
                "test_end": min(test_end, data_end),
            }
        )
        start = start + pd.DateOffset(months=args.step_months)
    return folds


def period_metrics(result, start, end):
    mask = (result.returns.index >= start) & (result.returns.index < end)
    returns = result.returns[mask]
    if len(returns) < 2:
        return {}
    equity = (1.0 + returns).cumprod()
    years = len(returns) / (365.0 * 6.0)
    total = float(equity.iloc[-1] - 1.0)
    cagr = (1.0 + total) ** (1.0 / years) - 1.0
    vol = float(returns.std() * math.sqrt(365.0 * 6.0))
    sharpe = (
        float(returns.mean() / returns.std() * math.sqrt(365.0 * 6.0)) if returns.std() > 0 else 0.0
    )
    drawdown = float((equity / equity.cummax() - 1.0).min())
    trades = result.trades[(result.trades["entry"] >= start) & (result.trades["entry"] < end)]
    wins = trades[trades["pnl"] > 0]
    losses = trades[trades["pnl"] < 0]
    pf = (
        wins["pnl"].sum() / abs(losses["pnl"].sum())
        if len(losses) and losses["pnl"].sum() != 0
        else float("inf")
    )
    return {
        "total_return_pct": total * 100.0,
        "annual_return_pct": cagr * 100.0,
        "annual_vol_pct": vol * 100.0,
        "sharpe_ratio": sharpe,
        "max_drawdown_pct": drawdown * 100.0,
        "trades": len(trades),
        "win_rate_pct": (trades["pnl"] > 0).mean() * 100.0 if len(trades) else 0.0,
        "profit_factor": pf,
    }


def main(argv=None):
    args = parse_args(argv)
    prices, funding = fetch_universe(DEFAULT_CANDIDATES, "4h", args.days)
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
    folds = make_folds(args, index.max())
    if not folds:
        raise SystemExit("No folds fit the data")

    configs = []
    for threshold in THRESHOLDS:
        for stop in STOPS:
            for hold in HOLDS:
                for regime in (True, False):
                    for vol_min, vol_max, vol_label in VOL_FILTERS:
                        configs.append(
                            ShortSleeveConfig(
                                threshold=threshold,
                                stop_loss_pct=stop,
                                max_hold_bars=hold,
                                use_regime=regime,
                                short_gross=args.short_gross,
                                n_short=args.n_short,
                                vol_min=vol_min,
                                vol_max=vol_max,
                            )
                        )
    results = [run_short_sleeve(prices, funding, mask, config) for config in configs]

    rows = []
    selections = []
    test_returns = []
    for fold_number, fold in enumerate(folds):
        validation = []
        for config, result in zip(configs, results):
            key = (
                f"th={config.threshold:.3f},stop={config.stop_loss_pct:.2f},"
                f"hold={config.max_hold_bars},regime={config.use_regime},"
                f"vol={'low' if config.vol_max < float('inf') else 'none'}"
            )
            val = period_metrics(result, fold["train_end"], fold["validation_end"])
            test = period_metrics(result, fold["validation_end"], fold["test_end"])
            train = period_metrics(result, fold["train_start"], fold["train_end"])
            for split, metrics in (("train", train), ("validation", val), ("test", test)):
                rows.append({"fold": fold_number, "config": key, "split": split, **metrics})
            validation.append((key, config, result, val))
        eligible = [
            item
            for item in validation
            if item[3].get("trades", 0) >= 5
            and item[3].get("annual_return_pct", -1) > 0
            and item[3].get("sharpe_ratio", -1) > 0
        ]
        if not eligible:
            eligible = [item for item in validation if item[3].get("trades", 0) >= 5]
        if not eligible:
            eligible = validation
        selected_key, selected_config, selected_result, selected_val = max(
            eligible, key=lambda item: item[3].get("sharpe_ratio", -99)
        )
        test = period_metrics(selected_result, fold["validation_end"], fold["test_end"])
        selections.append(
            {
                "fold": fold_number,
                "config": selected_key,
                "validation": selected_val,
                "test": test,
                "train_start": str(fold["train_start"]),
                "validation_end": str(fold["validation_end"]),
                "test_end": str(fold["test_end"]),
            }
        )
        part = selected_result.returns[
            (selected_result.returns.index >= fold["validation_end"])
            & (selected_result.returns.index < fold["test_end"])
        ]
        test_returns.append(part)

    grid = pd.DataFrame(rows)
    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    grid.to_csv(prefix.with_name(prefix.name + "_grid.csv"), index=False)

    stitched = pd.concat(test_returns).sort_index()
    stitched = stitched[~stitched.index.duplicated(keep="last")]
    equity = (1.0 + stitched).cumprod()
    years = len(stitched) / (365.0 * 6.0)
    total = float(equity.iloc[-1] - 1.0)
    cagr = (1.0 + total) ** (1.0 / years) - 1.0
    vol = float(stitched.std() * math.sqrt(365.0 * 6.0))
    sharpe = float(stitched.mean() / stitched.std() * math.sqrt(365.0 * 6.0))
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
        "selection_counts": pd.Series([s["config"] for s in selections]).value_counts().to_dict(),
    }
    summary_path = prefix.with_name(prefix.name + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(pd.DataFrame([{**s, "config": s["config"]} for s in selections]).to_string(index=False))
    print("Selected OOS:", summary["selected_oos"])
    print("Selection counts:", summary["selection_counts"])
    print(f"Grid:    {prefix.with_name(prefix.name + '_grid.csv')}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
