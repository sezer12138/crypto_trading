#!/usr/bin/env python3
"""Evaluate whether adding the built-in Momentum sleeve improves the factor portfolio.

The baseline is the committed ten-factor bounded regression portfolio.  We
refit the same 1%-50% box-constrained Sharpe objective after adding a
``momentum`` sleeve, and also run a relaxed zero-minimum sensitivity because
the 1% floor can mask whether a new sleeve earns capital.  Weights are fitted
on 2020-01-01 -> 2023-12-31 only; 2024-01-01 -> 2026-11-30 is frozen holdout.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hf.portfolio import series_metrics  # noqa: E402
from perp_backtest.factor_portfolio import (  # noqa: E402
    EXTENDED_FACTOR_PORTFOLIO_NAMES,
    FACTOR_PORTFOLIO_NAMES,
    fit_bounded_sharpe_weights,
    fit_ols_weights,
    load_factor_returns,
    simulate_daily_rebalanced_portfolio,
)

DEV_START = pd.Timestamp("2020-01-01", tz="UTC")
DEV_END = pd.Timestamp("2023-12-31", tz="UTC")
OOS_START = pd.Timestamp("2024-01-01", tz="UTC")
OOS_END = pd.Timestamp("2026-11-30", tz="UTC")
FIVE_YEAR_START = pd.Timestamp("2021-12-01", tz="UTC")


def _metrics(returns: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    return series_metrics(returns.loc[start:end])


def _record(returns: pd.DataFrame, weights: pd.Series, cost_bps: float) -> dict:
    net, turnover = simulate_daily_rebalanced_portfolio(returns, weights, cost_bps=cost_bps)
    return {
        "weights": {name: float(weight) for name, weight in weights.items()},
        "full": _metrics(net, returns.index.min(), returns.index.max()),
        "dev": _metrics(net, DEV_START, DEV_END),
        "oos": _metrics(net, OOS_START, OOS_END),
        "five_year": _metrics(net, FIVE_YEAR_START, OOS_END),
        "avg_weight_turnover_annual": float(turnover.mean() * 365.0),
        "gross_full_sharpe": float(
            (returns @ weights).mean() / (returns @ weights).std() * 365**0.5
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--cost-bps", type=float, default=5.0)
    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    r10 = load_factor_returns(results_dir)
    r11 = load_factor_returns(results_dir, include_momentum=True)
    dev = r11.loc[DEV_START:DEV_END]

    variants = {
        "baseline_10_min1": (
            r10,
            fit_bounded_sharpe_weights(r10.loc[DEV_START:DEV_END], lower=0.01, upper=0.50),
        ),
        "with_momentum_11_min1": (
            r11,
            fit_bounded_sharpe_weights(dev, lower=0.01, upper=0.50),
        ),
        "baseline_10_no_floor": (
            r10,
            fit_bounded_sharpe_weights(r10.loc[DEV_START:DEV_END], lower=0.0, upper=0.50),
        ),
        "with_momentum_11_no_floor": (
            r11,
            fit_bounded_sharpe_weights(dev, lower=0.0, upper=0.50),
        ),
        "with_momentum_11_ols": (r11, fit_ols_weights(dev)),
    }
    summary = {
        "fit_period": [str(DEV_START.date()), str(DEV_END.date())],
        "oos_period": [str(OOS_START.date()), str(OOS_END.date())],
        "five_year_period": [str(FIVE_YEAR_START.date()), str(OOS_END.date())],
        "cost_bps": args.cost_bps,
        "baseline_names": list(FACTOR_PORTFOLIO_NAMES),
        "extended_names": list(EXTENDED_FACTOR_PORTFOLIO_NAMES),
        "variants": {},
    }
    rows = []
    for name, (returns, weights) in variants.items():
        rec = _record(returns, weights, args.cost_bps)
        summary["variants"][name] = rec
        row = {"variant": name}
        for period in ("full", "dev", "oos", "five_year"):
            row[f"{period}_sharpe"] = rec[period]["sharpe"]
            row[f"{period}_cagr_pct"] = rec[period]["cagr_pct"]
            row[f"{period}_max_drawdown_pct"] = rec[period]["max_drawdown_pct"]
        rows.append(row)

    print("\nSame constraint (min 1%, max 50%)")
    for name in ("baseline_10_min1", "with_momentum_11_min1"):
        rec = summary["variants"][name]
        print(
            f"{name:28s} full Sharpe {rec['full']['sharpe']:5.2f} | "
            f"OOS {rec['oos']['sharpe']:5.2f} | 5y {rec['five_year']['sharpe']:5.2f} | "
            f"vol {rec['full']['annual_vol_pct']:5.2f}% | "
            f"maxDD {rec['full']['max_drawdown_pct']:5.2f}%"
        )
    print("\nRelaxed zero-min sensitivity (max 50%)")
    for name in ("baseline_10_no_floor", "with_momentum_11_no_floor"):
        rec = summary["variants"][name]
        print(
            f"{name:28s} full Sharpe {rec['full']['sharpe']:5.2f} | "
            f"OOS {rec['oos']['sharpe']:5.2f} | 5y {rec['five_year']['sharpe']:5.2f} | "
            f"vol {rec['full']['annual_vol_pct']:5.2f}% | "
            f"maxDD {rec['full']['max_drawdown_pct']:5.2f}%"
        )
        print("  nonzero:", {k: round(v, 4) for k, v in rec["weights"].items() if v > 1e-4})
    print("\nMomentum weights:")
    for name in ("with_momentum_11_min1", "with_momentum_11_no_floor", "with_momentum_11_ols"):
        print(f"  {name}: {summary['variants'][name]['weights'].get('momentum', 0):.4%}")

    (results_dir / "factor_portfolio_momentum_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    pd.DataFrame(rows).to_csv(results_dir / "factor_portfolio_momentum_comparison.csv", index=False)
    pd.DataFrame(
        {
            "factor": EXTENDED_FACTOR_PORTFOLIO_NAMES,
            "with_momentum_11_min1": [
                summary["variants"]["with_momentum_11_min1"]["weights"].get(name, 0.0)
                for name in EXTENDED_FACTOR_PORTFOLIO_NAMES
            ],
            "with_momentum_11_no_floor": [
                summary["variants"]["with_momentum_11_no_floor"]["weights"].get(name, 0.0)
                for name in EXTENDED_FACTOR_PORTFOLIO_NAMES
            ],
        }
    ).to_csv(results_dir / "factor_portfolio_momentum_weights.csv", index=False)
    print(f"Saved momentum comparison to {results_dir / 'factor_portfolio_momentum_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
