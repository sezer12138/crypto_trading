#!/usr/bin/env python3
"""Explore a separately parameterized short sleeve."""

import argparse
import json
import math
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from perp.data import DEFAULT_CANDIDATES, fetch_universe
from perp.momentum import PerpBacktestConfig, run_perp_momentum_backtest
from perp.short_sleeve import ShortSleeveConfig, run_short_sleeve
from perp.universe import build_dynamic_universe, expand_universe_mask

THRESHOLDS = [0.02, 0.035, 0.055, 0.08]
STOPS = [0.03, 0.05, 0.10]
HOLDS = [0, 18, 42, 84]
VOL_FILTERS = [(0.0, float("inf"), "none"), (0.0, 0.01, "low_vol<=1%")]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=3650)
    parser.add_argument("--short-gross", type=float, default=0.25)
    parser.add_argument("--n-short", type=int, default=3)
    parser.add_argument("--output-prefix", default="results/short_sleeve")
    return parser.parse_args(argv)


def perf(returns: pd.Series) -> dict:
    returns = returns.dropna()
    if len(returns) < 2:
        return {}
    equity = (1.0 + returns).cumprod()
    years = len(returns) / (365.0 * 6.0)  # 4h bars
    total = float(equity.iloc[-1] - 1.0)
    cagr = (1.0 + total) ** (1.0 / years) - 1.0
    vol = float(returns.std() * math.sqrt(365.0 * 6.0))
    sharpe = (
        float(returns.mean() / returns.std() * math.sqrt(365.0 * 6.0)) if returns.std() > 0 else 0.0
    )
    dd = float((equity / equity.cummax() - 1.0).min())
    return {
        "total_return_pct": total * 100,
        "annual_return_pct": cagr * 100,
        "annual_vol_pct": vol * 100,
        "sharpe_ratio": sharpe,
        "max_drawdown_pct": dd * 100,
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

    rows = []
    best = None
    for threshold in THRESHOLDS:
        for stop in STOPS:
            for hold in HOLDS:
                for regime in (True, False):
                    for vol_min, vol_max, vol_label in VOL_FILTERS:
                        config = ShortSleeveConfig(
                            threshold=threshold,
                            stop_loss_pct=stop,
                            max_hold_bars=hold,
                            use_regime=regime,
                            short_gross=args.short_gross,
                            n_short=args.n_short,
                            vol_min=vol_min,
                            vol_max=vol_max,
                        )
                        result = run_short_sleeve(prices, funding, mask, config)
                        row = {
                            "threshold": threshold,
                            "stop": stop,
                            "hold_bars": hold,
                            "regime": regime,
                            "vol_filter": vol_label,
                            **result.metrics,
                        }
                        rows.append(row)
                        if best is None or row["sharpe_ratio"] > best["sharpe_ratio"]:
                            best = row
    grid = pd.DataFrame(rows).sort_values("sharpe_ratio", ascending=False)
    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    grid.to_csv(prefix.with_name(prefix.name + "_grid.csv"), index=False)

    # Long-only XS ensemble with full gross (short slots are not reserved).
    long_returns = []
    for threshold in (0.02, 0.035, 0.055):
        for n_long in (1, 2, 3):
            config = PerpBacktestConfig(
                fee_rate=0.0005,
                slippage=0.0002,
                gross_leverage=1.0,
                portfolio_target_vol=0.20,
                threshold=threshold,
                mode="xs",
                n_long=n_long,
                n_short=3,
                allow_short=False,
                rebalance_every=6,
            )
            result = run_perp_momentum_backtest(prices, funding, config, universe_mask=mask)
            long_returns.append(result.returns)
    long_series = pd.concat(long_returns, axis=1).mean(axis=1)
    best_config = ShortSleeveConfig(
        threshold=best["threshold"],
        stop_loss_pct=best["stop"],
        max_hold_bars=best["hold_bars"],
        use_regime=best["regime"],
        short_gross=args.short_gross,
        n_short=args.n_short,
        vol_min=0.0 if best["vol_filter"] == "none" else 0.0,
        vol_max=float("inf") if best["vol_filter"] == "none" else 0.01,
    )
    short_result = run_short_sleeve(prices, funding, mask, best_config)
    common = long_series.index.intersection(short_result.returns.index)
    long_only = long_series.loc[common]
    short_only = short_result.returns.loc[common]
    combined = 0.75 * long_only + short_only  # short sleeve already sized at short_gross
    summary = {
        "best_short": best,
        "long_only": perf(long_only),
        "short_only": perf(short_only),
        "combined_75_25": perf(combined),
        "correlation": float(long_only.corr(short_only)),
        "grid_top": grid.head(15).to_dict(orient="records"),
    }
    path = prefix.with_name(prefix.name + "_summary.json")
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(grid.head(20).to_string(index=False))
    print("\nBest short:", best)
    print("Long only:", summary["long_only"])
    print("Short only:", summary["short_only"])
    print("Combined 75/25:", summary["combined_75_25"])
    print("Correlation:", summary["correlation"])
    print(f"Grid: {prefix.with_name(prefix.name + '_grid.csv')}")
    print(f"Summary: {path}")


if __name__ == "__main__":
    main()
